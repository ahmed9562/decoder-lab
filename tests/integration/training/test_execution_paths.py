"""Combinations selected by routing decisions, rather than arbitrary numeric values."""

from unittest.mock import Mock

import pytest

from decoderlab.config import ResumeConfig, TrainConfig
from decoderlab.training.factory import maybe_compile
from decoderlab.training.resume import apply_resume_overrides

# saved benchmark, CLI overrides, loss path, benchmark path; None means rejection.


@pytest.mark.parametrize(
    "saved_enabled,override,mode,expected",
    [
        (False, None, None, False),
        (True, None, None, True),
        (False, True, None, True),
        (True, False, None, False),
        (True, True, None, True),
        (False, False, None, False),
        (True, None, "default", True),
        (True, None, "max-autotune", True),
        (True, None, "max-autotune-no-cudagraphs", True),
        (False, True, "reduce-overhead", True),
        (False, None, "default", None),
        (True, False, "default", None),
    ],
)
def test_resume_compilation_routes(
    saved_enabled, override, mode, expected, monkeypatch
):
    import torch

    saved = TrainConfig(compile=saved_enabled)
    resume = ResumeConfig(
        checkpoint_dir="checkpoint",
        device=None,
        train_tokens=100,
        compile=override,
        compile_mode=mode,
    )
    compile_call = Mock(return_value=Mock())
    monkeypatch.setattr(torch, "compile", compile_call)
    if expected is None:
        with pytest.raises(ValueError, match="requires enabled"):
            apply_resume_overrides(saved, resume)
        compile_call.assert_not_called()
        return
    apply_resume_overrides(saved, resume)
    model = Mock()
    result = maybe_compile(model, saved.compile, saved.compile_mode)
    if expected:
        compile_call.assert_called_once_with(
            model, mode=mode or "default", fullgraph=True
        )
        assert result is compile_call.return_value
    else:
        compile_call.assert_not_called()
        assert result is model


def test_disabled_compile_never_invokes_backend(monkeypatch):
    import torch

    backend = Mock(side_effect=AssertionError("Disabled compile reached backend"))
    monkeypatch.setattr(torch, "compile", backend)
    model = Mock()
    assert maybe_compile(model, False, "max-autotune") is model
    backend.assert_not_called()


def test_invalid_training_request_fails_before_distributed_initialization(monkeypatch):
    import importlib

    module = importlib.import_module("decoderlab.training.train")
    initialize = Mock()
    monkeypatch.setattr(module, "create_distributed_context", initialize)
    with pytest.raises(ValueError, match="gpt_config is required"):
        module.train()
    initialize.assert_not_called()


def test_resume_cuda_unavailable_fails_before_checkpoint_loading(monkeypatch):
    import torch

    from decoderlab.checkpoints import loading
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training import resume

    load = Mock()
    monkeypatch.setattr(loading, "load_checkpoint", load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = ResumeConfig(
        checkpoint_dir="missing",
        device="cuda",
        train_tokens=100,
    )
    distributed = DistributedContext(False, 0, 0, 1)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resume.create_resume_context(config, distributed)
    load.assert_not_called()


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_model_factory_places_parameters_and_rope_buffers(device):
    from decoderlab.config import GPTConfig
    from decoderlab.training.factory import build_model

    model = build_model(GPTConfig(8, 4, 8, 2, 1, 0.0), device)
    assert {parameter.device.type for parameter in model.parameters()} == {device}
    assert model.rope.cos.device.type == model.rope.sin.device.type == device


@pytest.mark.parametrize("stage", ["fresh", "resume"])
def test_context_construction_routes_runtime_and_dataset_dependencies(
    prepared, tmp_path, monkeypatch, stage
):
    """Assembly policy on CPU; mocked compilation/DDP imply no GPU verification."""
    import torch

    from decoderlab.checkpoints.saving import save_checkpoint
    from decoderlab.config import GPTConfig
    from decoderlab.runtime import rng
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training import factory, initialization, resume
    from decoderlab.training.context import restore_rng_state

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "context"),
        seed=73,
        precision="fp32",
        compile=True,
        compile_mode="reduce-overhead",
        train_tokens=128,
        batch_size=2,
        device="cpu",
    )
    config.lr_scheduler.warmup_tokens = 0
    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    distributed = DistributedContext(True, 1, 1, 2)
    module = initialization if stage == "fresh" else resume
    monkeypatch.setattr(initialization, "get_local_device", lambda: "cpu")
    monkeypatch.setattr(resume, "get_local_device", lambda: "cpu")
    monkeypatch.setattr(initialization, "wrap_model", lambda model, context: model)
    monkeypatch.setattr(resume, "wrap_model", lambda model, context: model)
    if stage == "resume":
        # Set up a real portable checkpoint before observing reconstruction.
        with monkeypatch.context() as setup:
            setup.setattr(factory, "maybe_compile", lambda model, *args: model)
            fresh = initialization.create_fresh_context(
                model_config, config, distributed
            )
        save_checkpoint(
            fresh.raw_model,
            fresh.tokenizer,
            model_config,
            config,
            fresh.optimizer,
            fresh.lr_scheduler,
            fresh.scaler,
            config.out_dir,
            2,
            64,
            1.0,
            sampler_state=fresh.train_ds.state_dict(),
            rng_state_by_rank=[rng.capture_rng(), rng.capture_rng()],
            dataset_identity={
                "train": fresh.train_ds.identity,
                "validation": fresh.val_ds.identity,
            },
        )
    seed = Mock(wraps=rng.set_seed)
    monkeypatch.setattr(rng, "set_seed", seed)
    datasets = Mock(wraps=module.build_datasets)
    monkeypatch.setattr(module, "build_datasets", datasets)
    build = Mock(wraps=factory.build_model)
    monkeypatch.setattr(factory, "build_model", build)
    # Inject a distinctive resolver result to test forwarding only. This does
    # not claim this precision is supported by the production CPU policy.
    precision = Mock(return_value=torch.bfloat16)
    monkeypatch.setattr(module, "get_amp_dtype", precision)
    scaler = Mock(return_value=torch.amp.GradScaler("cpu", enabled=False))
    monkeypatch.setattr(factory, "build_scaler", scaler)
    compiled = Mock(side_effect=lambda model, enabled, mode: model)
    monkeypatch.setattr(factory, "maybe_compile", compiled)
    restored_rng = Mock(wraps=restore_rng_state)
    if stage == "fresh":
        context = initialization.create_fresh_context(model_config, config, distributed)
    else:
        monkeypatch.setattr(resume, "restore_rng_state", restored_rng)
        context = resume.create_resume_context(
            ResumeConfig(checkpoint_dir=config.out_dir, device="cpu", train_tokens=192),
            distributed,
        )
        assert restored_rng.call_args.kwargs == {
            "rank": 1,
            "world_size": 2,
            "device": "cpu",
        }
        assert context.train_config.out_dir == config.out_dir
        assert context.train_config.tokenizer_path == str(
            tmp_path / "context" / "tokenizer.json"
        )
    seed.assert_called_once_with(74)
    assert datasets.call_args.args[2:] == (tokenizer.vocab_size, distributed)
    assert datasets.call_args.kwargs["tokenizer"] is context.tokenizer
    build.assert_called_once_with(context.gpt_config, "cpu")
    precision.assert_called_once_with("cpu", precision="fp32")
    scaler.assert_called_once_with("cpu", torch.bfloat16)
    compiled.assert_called_once_with(context.raw_model, True, "reduce-overhead")
    # Factory policy only: these CUDA device strings never allocate on a GPU.
    # The real CPU optimizer construction above remains part of this test.
    parameters = tuple(context.raw_model.parameters())
    for device, fused in (("cpu", False), ("cuda:0", True), ("cuda:1", True)):
        constructor = Mock(return_value=object())
        with monkeypatch.context() as scoped:
            scoped.setattr(torch.optim, "AdamW", constructor)
            assert (
                factory.build_optimizer(context.raw_model, config, device)
                is constructor.return_value
            )
        constructor.assert_called_once()
        assert all(
            actual is expected
            for actual, expected in zip(
                constructor.call_args.args[0], parameters, strict=True
            )
        )
        assert constructor.call_args.kwargs == {
            "lr": config.learning_rate,
            "weight_decay": config.weight_decay,
            "betas": config.betas,
            "fused": fused,
        }
