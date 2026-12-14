"""Runtime controls preserve defaults and reach execution/serialization boundaries."""

from dataclasses import asdict
from unittest.mock import Mock

import pytest
import torch

from decoderlab.config import (
    GPTConfig,
    HellaSwagOverrides,
    ResumeConfig,
    TrainConfig,
)
from decoderlab.runtime.precision import get_amp_dtype
from decoderlab.training.resume import apply_resume_overrides


@pytest.mark.parametrize(
    "device,precision,supports_bf16",
    [
        ("cpu", "auto", False),
        ("cpu", "fp32", False),
        ("cpu", "fp16", False),
        ("cpu", "bf16", False),
        ("cuda:0", "auto", False),
        ("cuda:0", "fp32", False),
        ("cuda:0", "fp16", False),
        ("cuda:0", "bf16", False),
        ("cuda:0", "bf16", True),
    ],
)
def test_precision_policy_without_gpu_execution(
    device, precision, supports_bf16, monkeypatch
):
    cuda_initialized_before = torch.cuda.is_initialized()
    initialize = Mock(
        side_effect=AssertionError("Precision policy attempted CUDA initialization")
    )
    monkeypatch.setattr(torch.cuda, "_lazy_init", initialize)
    capability = Mock(return_value=supports_bf16)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", capability)
    if (device == "cpu" and precision in ("fp16", "bf16")) or (
        device.startswith("cuda") and precision == "bf16" and not supports_bf16
    ):
        with pytest.raises(ValueError, match="CUDA|supported"):
            get_amp_dtype(device, precision=precision)
    else:
        expected = (
            None
            if device == "cpu" or precision == "fp32"
            else torch.bfloat16
            if precision == "bf16"
            else torch.float16
        )
        assert get_amp_dtype(device, precision=precision) == expected
    assert capability.call_count == int(
        device.startswith("cuda") and precision == "bf16"
    )
    if device.startswith("cuda") and precision == "auto":
        # Legacy auto+bf16 request falls back when unsupported, unlike explicit bf16.
        for supported, expected in [(False, torch.float16), (True, torch.bfloat16)]:
            capability.return_value = supported
            assert get_amp_dtype(device, bf16=True) == expected
        assert capability.call_count == 2
    if device == "cpu" and precision == "auto":
        with pytest.raises(ValueError, match="Unknown precision"):
            get_amp_dtype(device, precision="invalid")
    from decoderlab.training.factory import build_scaler

    construct = Mock(return_value=object())
    monkeypatch.setattr(torch.amp, "GradScaler", construct)
    for dtype in (None, torch.float16, torch.bfloat16):
        assert build_scaler(device, dtype) is construct.return_value
        construct.assert_called_with(device, enabled=dtype == torch.float16)
    initialize.assert_not_called()
    assert torch.cuda.is_initialized() == cuda_initialized_before


@pytest.mark.parametrize(
    "field,value",
    [
        ("gradient_clip_norm", 0.0),
        ("status_interval_seconds", 0.0),
        ("precision", "fp32"),
        ("eval_precision", "auto"),
    ],
)
def test_runtime_resume_omission_then_override(field, value):
    config = TrainConfig()
    original = asdict(config)
    resume = ResumeConfig(checkpoint_dir="ckpt", device=None, train_tokens=100)
    apply_resume_overrides(config, resume)
    assert asdict(config) == original
    setattr(resume, field, value)
    apply_resume_overrides(config, resume)
    assert getattr(config, field) == value


@pytest.mark.parametrize("limit", [0.0, 0.25, 1.0])
def test_training_step_obeys_clipping_policy(prepared, tmp_path, limit, monkeypatch):
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training.initialization import create_fresh_context
    from decoderlab.training.step import training_step

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "run"),
        batch_size=2,
        train_tokens=32,
        device="cpu",
        gradient_clip_norm=limit,
    )
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    context = create_fresh_context(model, config, DistributedContext(False, 0, 0, 1))
    clip = Mock(wraps=torch.nn.utils.clip_grad_norm_)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    assert torch.isfinite(training_step(context))
    assert clip.call_count == (0 if limit == 0 else 1)
    if limit:
        assert clip.call_args.kwargs["max_norm"] == limit


def test_train_resume_persists_runtime_controls_and_logger_interval(
    prepared, tmp_path, monkeypatch
):
    import importlib

    module = importlib.import_module("decoderlab.training.train")
    from decoderlab.checkpoints.loading import load_checkpoint

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "run"),
        batch_size=2,
        train_tokens=32,
        eval_tokens=16,
        eval_iters=1,
        checkpoint_tokens=16,
        device="cpu",
        gradient_clip_norm=0,
        precision="fp32",
        eval_precision="auto",
        status_interval_seconds=0,
    )
    config.lr_scheduler.warmup_tokens = 0
    logger = Mock(wraps=module.TrainingLogger)
    monkeypatch.setattr(module, "TrainingLogger", logger)
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    module.train(model, config)
    module.train(
        resume_config=ResumeConfig(
            checkpoint_dir=config.out_dir,
            device="cpu",
            train_tokens=64,
            gradient_clip_norm=0.3,
            status_interval_seconds=0.25,
            eval_precision="fp32",
        )
    )
    assert [c.kwargs["status_interval_seconds"] for c in logger.call_args_list] == [
        0,
        0.25,
    ]
    _, saved, _, state = load_checkpoint(config.out_dir, "cpu")
    assert (
        saved.precision,
        saved.eval_precision,
        saved.gradient_clip_norm,
        saved.status_interval_seconds,
    ) == ("fp32", "fp32", 0.3, 0.25)
    assert state["tokens_seen"] == 64


@pytest.mark.parametrize("has_scaler_state", [False, True])
def test_resume_fp16_scaler_state_routing(
    prepared, tmp_path, monkeypatch, has_scaler_state
):
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training import factory, resume
    from decoderlab.training.train import train

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "run"),
        batch_size=2,
        train_tokens=16,
        eval_iters=1,
        device="cpu",
        precision="fp32",
    )
    config.lr_scheduler.warmup_tokens = 0
    train(
        GPTConfig(
            vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
        ),
        config,
    )
    saved_scaler = {"scale": 1024.0}
    if has_scaler_state:
        checkpoint = tmp_path / "run" / "latest.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state["scaler"] = saved_scaler
        torch.save(state, checkpoint)
    # Exercise scaler state routing without initializing CUDA or doing FP16 compute.
    monkeypatch.setattr(resume, "get_amp_dtype", lambda *a, **kw: torch.float16)
    scaler = Mock()
    monkeypatch.setattr(factory, "build_scaler", Mock(return_value=scaler))
    resume.create_resume_context(
        ResumeConfig(checkpoint_dir=config.out_dir, device="cpu", train_tokens=32),
        DistributedContext(False, 0, 0, 1),
    )
    if has_scaler_state:
        scaler.load_state_dict.assert_called_once_with(saved_scaler)
    else:
        scaler.load_state_dict.assert_not_called()


def test_resume_rejects_inactive_options_and_preserves_omitted_settings():
    config = TrainConfig()
    resume = ResumeConfig(
        checkpoint_dir="r",
        device=None,
        train_tokens=64,
        hellaswag=HellaSwagOverrides(max_examples=2),
    )
    with pytest.raises(ValueError, match="effectively enabled"):
        apply_resume_overrides(config, resume)
    resume.hellaswag = HellaSwagOverrides()
    apply_resume_overrides(config, resume)
    assert not config.hellaswag.enabled
