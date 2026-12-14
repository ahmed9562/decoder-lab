"""Evaluation naming, batch fallback, resume overrides and checkpoint compatibility."""

from unittest.mock import Mock

import pytest
import yaml

from decoderlab.config import (
    GPTConfig,
    ResumeConfig,
    TrainConfig,
    load_checkpoint_config,
    save_config,
)
from decoderlab.config_schema import parse_payload, render_template, training_configs
from decoderlab.training.resume import apply_resume_overrides


@pytest.mark.parametrize("task", ["train", "resume"])
@pytest.mark.parametrize("name", ["iterations", "batches"])
def test_iteration_name_and_legacy_alias(task, name):
    raw = yaml.safe_load(render_template(task))
    raw["evaluation"] = {name: 7, "batch_size": 3}
    snapshot = yaml.safe_dump(raw)
    _, parsed, _ = parse_payload(raw)
    assert parsed["evaluation"]["iterations"] == 7
    assert "batches" not in parsed["evaluation"]
    _, train, resume = training_configs(raw)
    effective = train if task == "train" else resume
    assert effective is not None
    assert effective.eval_iters == 7 and effective.eval_batch_size == 3
    assert yaml.safe_dump(raw) == snapshot


@pytest.mark.parametrize("task", ["train", "resume"])
@pytest.mark.parametrize("second", [7, 8])
def test_duplicate_iteration_names_always_rejected(task, second):
    raw = yaml.safe_load(render_template(task))
    raw["evaluation"] = {"iterations": 7, "batches": second}
    with pytest.raises(ValueError, match="not both"):
        parse_payload(raw)


@pytest.mark.parametrize("size", [None, 3])
def test_evaluation_settings_checkpoint_roundtrip(size, tmp_path):
    config = TrainConfig(batch_size=8, eval_iters=7, eval_batch_size=size)
    path = tmp_path / "config.yaml"
    save_config(GPTConfig(vocab_size=32), config, path)
    payload = yaml.safe_load(path.read_text())
    assert payload["evaluation"]["iterations"] == 7
    assert "batches" not in payload["evaluation"]
    assert ("batch_size" in payload["evaluation"]) is (size is not None)
    _, loaded = load_checkpoint_config(path)
    assert loaded.eval_batch_size == size and loaded.eval_iters == 7
    # Historical grouped checkpoints omit the new field and use the old name.
    payload["evaluation"]["batches"] = payload["evaluation"].pop("iterations")
    payload["evaluation"].pop("batch_size", None)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    _, legacy = load_checkpoint_config(path)
    assert legacy.eval_iters == 7 and legacy.eval_batch_size is None


@pytest.mark.parametrize("saved", [None, 4])
@pytest.mark.parametrize("override", [None, 2])
def test_resume_retains_or_overrides_evaluation_batch(saved, override):
    config = TrainConfig(batch_size=8, eval_batch_size=saved, eval_iters=7)
    resume = ResumeConfig(
        checkpoint_dir="ckpt", device=None, train_tokens=100, eval_batch_size=override
    )
    apply_resume_overrides(config, resume)
    assert config.eval_batch_size == (saved if override is None else override)
    assert config.batch_size == 8 and config.eval_iters == 7


@pytest.mark.parametrize("override", [None, 2])
def test_resume_iteration_override(override):
    config = TrainConfig(eval_iters=7)
    resume = ResumeConfig(
        checkpoint_dir="ckpt", device=None, train_tokens=100, eval_iters=override
    )
    apply_resume_overrides(config, resume)
    assert config.eval_iters == (7 if override is None else override)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
@pytest.mark.parametrize("kind", ["train", "resume"])
def test_runtime_evaluation_batch_validation(kind, value):
    with pytest.raises(ValueError, match="eval_batch_size"):
        if kind == "train":
            TrainConfig(eval_batch_size=value)
        else:
            ResumeConfig(
                checkpoint_dir="ckpt",
                device=None,
                train_tokens=100,
                eval_batch_size=value,
            )


def test_real_training_and_resume_use_and_save_separate_evaluation_batch(
    prepared, tmp_path, monkeypatch
):
    from decoderlab.checkpoints.loading import load_checkpoint
    from decoderlab.training import evaluation
    from decoderlab.training.train import train

    tokenizer_path, tokenizer, data = prepared
    config = TrainConfig(
        tokenizer_path=str(tokenizer_path),
        tokens_path=str(data),
        out_dir=str(tmp_path / "run"),
        batch_size=2,
        eval_batch_size=1,
        eval_iters=1,
        train_tokens=32,
        eval_tokens=16,
        checkpoint_tokens=16,
        device="cpu",
    )
    config.lr_scheduler.warmup_tokens = 0
    model = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=8, n_embd=8, n_head=2, n_layer=1
    )
    estimate = Mock(wraps=evaluation.estimate_loss)
    monkeypatch.setattr(evaluation, "estimate_loss", estimate)
    train(model, config)
    assert estimate.call_count > 0
    assert all(call.kwargs["batch_size"] == 1 for call in estimate.call_args_list)
    estimate.reset_mock()
    train(
        resume_config=ResumeConfig(
            checkpoint_dir=config.out_dir,
            device="cpu",
            train_tokens=64,
            eval_batch_size=3,
            eval_iters=2,
        )
    )
    assert estimate.call_count > 0
    assert all(
        call.kwargs["batch_size"] == 3 and call.kwargs["eval_iters"] == 2
        for call in estimate.call_args_list
    )
    _, saved, _, state = load_checkpoint(config.out_dir, "cpu")
    assert (
        saved.batch_size == 2 and saved.eval_batch_size == 3 and saved.eval_iters == 2
    )
    assert state["tokens_seen"] == 64
