from pathlib import Path

import pytest
import yaml

from decoderlab.config import TrainConfig, load_checkpoint_config, load_config
from decoderlab.config_schema import parse_payload, render_template
from tests.helpers import required

ROOT = Path(__file__).resolve().parents[2]


def minimum_train():
    return {
        "task": "train",
        "data": {"tokenizer_path": "data/tokenizer.json", "shards_dir": "data/shards"},
        "training": {"total_tokens": 128},
        "checkpoint": {"directory": "runs/test"},
    }


@pytest.mark.parametrize("task", ["train", "resume", "tokenizer", "prepare"])
def test_templates_are_generated_from_schema_and_load(task):
    text = (ROOT / "configs" / f"{task}.yaml").read_text(encoding="utf-8")
    assert text == render_template(task)
    parsed_task, _config, _ = parse_payload(yaml.safe_load(text))
    assert parsed_task == task


def test_defaults_and_one_shared_seed(tmp_path):
    raw = minimum_train()
    raw["training"]["seed"] = 77
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw))
    model, train, resume = load_config(path)
    assert model is not None and train is not None
    assert train.seed == train.sampling.seed == 77
    assert train.compile is False
    assert train.batch_size == 64
    assert (
        model.vocab_size == 1
    )  # Placeholder is inferred at runtime, not user-configurable.
    assert resume is None
    raw["data"]["sampling"] = {"strategy": "random"}
    path.write_text(yaml.safe_dump(raw))
    assert required(load_config(path)[1]).sampling.seed == 77
    assert TrainConfig(seed=19).sampling.seed == 19


@pytest.mark.parametrize("field", ["data", "training", "checkpoint"])
def test_required_sections_fail_early(field):
    raw = minimum_train()
    del raw[field]
    with pytest.raises(ValueError, match="Missing required"):
        parse_payload(raw)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"training": {"total_tokens": "16 * 4"}}, "literal"),
        ({"training": {"total_tokens": True}}, "must be int"),
        ({"training": {"total_tokens": 0}}, ">="),
        ({"runtime": {"device": "gpu"}}, "one of"),
        ({"runtime": {"device": None}}, "cannot be null"),
        ({"runtime": None}, "mapping"),
        ({"optimizer": {"batch_szie": 4}}, "Unknown"),
        ({"optimizer": {"betas": [0.9, 1]}}, "betas"),
        ({"optimizer": {"learning_rate": float("nan")}}, "finite"),
        (
            {
                "data": {
                    "tokenizer_path": "a",
                    "shards_dir": "b",
                    "sampling": {"strategy": "random", "shuffle": False},
                }
            },
            "only to epoch",
        ),
        (
            {"runtime": {"compile": {"enabled": False, "mode": "default"}}},
            "requires enabled",
        ),
    ],
)
def test_invalid_values_and_conditions(update, match):
    raw = minimum_train()
    raw.update(update)
    expected_error = (
        TypeError if update.get("runtime", "not-null") is None else ValueError
    )
    with pytest.raises(expected_error, match=match):
        parse_payload(raw)


def test_resume_omission_and_explicit_false_zero(tmp_path):
    path = tmp_path / "resume.yaml"
    raw = {
        "task": "resume",
        "resume": {"checkpoint_dir": "runs/test", "total_tokens": 256},
    }
    path.write_text(yaml.safe_dump(raw))
    resume = required(load_config(path)[2])
    assert resume.device is None and resume.compile is None
    assert resume.lr_scheduler.learning_rate is None
    raw.update(runtime={"compile": {"enabled": False}}, scheduler={"warmup_tokens": 0})
    path.write_text(yaml.safe_dump(raw))
    resume = required(load_config(path)[2])
    assert resume.compile is False and resume.lr_scheduler.warmup_tokens == 0


def test_yaml_cli_workflow(tmp_path, monkeypatch):
    from decoderlab.checkpoints.loading import load_checkpoint
    from decoderlab.cli.prepare import main as prepare_main
    from decoderlab.cli.resume import main as resume_main
    from decoderlab.cli.train import main as train_main
    from decoderlab.cli.train_tokenizer import main as tokenizer_main
    from decoderlab.evaluation.service import evaluate_checkpoint
    from decoderlab.generation.service import generate

    def run(main, name, payload):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(payload))
        monkeypatch.setattr("sys.argv", [name, "--config", str(path)])
        main()
        return path

    source = tmp_path / "corpus.txt"
    source.write_text("Once upon a time a little robot learned to read stories.\n" * 30)
    tokenizer = tmp_path / "tokenizer.json"
    shards = tmp_path / "shards"
    checkpoint = tmp_path / "checkpoints"
    run(
        tokenizer_main,
        "tokenizer",
        {
            "task": "tokenizer",
            "source": {"type": "local", "path": str(source)},
            "tokenizer": {"vocab_size": 96},
            "output": {"tokenizer_path": str(tokenizer)},
        },
    )
    run(
        prepare_main,
        "prepare",
        {
            "task": "prepare",
            "source": {"type": "local", "path": str(source)},
            "data": {"tokenizer_path": str(tokenizer)},
            "output": {"directory": str(shards)},
            "preparation": {"validation_every": 5, "target_tokens_per_shard": 256},
        },
    )
    raw = minimum_train()
    raw.update(
        data={"tokenizer_path": str(tokenizer), "shards_dir": str(shards)},
        model={"block_size": 8, "embedding_dim": 8, "heads": 2, "layers": 1},
        training={"total_tokens": 64, "batch_size": 2, "seed": 77},
        checkpoint={"directory": str(checkpoint), "interval_tokens": 32},
        evaluation={"interval_tokens": 32, "iterations": 1},
        runtime={"device": "cpu"},
        scheduler={"warmup_tokens": 0},
    )
    run(train_main, "train", raw)
    model, config = load_checkpoint_config(checkpoint / "config.yaml")
    assert model.vocab_size > 1
    assert config.seed == config.sampling.seed == 77
    saved = yaml.safe_load((checkpoint / "config.yaml").read_text())
    assert saved["resolved"]["vocab_size"] == model.vocab_size
    assert saved["runtime"]["device"] == "cpu"
    run(
        resume_main,
        "resume",
        {
            "task": "resume",
            "resume": {"checkpoint_dir": str(checkpoint), "total_tokens": 96},
        },
    )
    _, config, _, state = load_checkpoint(checkpoint, "cpu")
    assert state["tokens_seen"] == 96
    assert config.device == "cpu" and config.train_tokens == 96
    assert (
        yaml.safe_load((checkpoint / "config.yaml").read_text())["resolved"]["device"]
        == "cpu"
    )
    assert config.compile is False
    assert evaluate_checkpoint(str(checkpoint), device="cpu", eval_iters=1)["val"] > 0
    assert generate(
        str(checkpoint), "Once", 2, temperature=1.0, top_k=5, device="cpu"
    ).startswith("Once")


def test_legacy_explicit_sampling_seed_survives_saved_config(tmp_path):
    from decoderlab.config import GPTConfig, SamplingConfig, save_config

    model = GPTConfig(vocab_size=16)
    train = TrainConfig(seed=17, sampling=SamplingConfig(seed=29), compile=False)
    path = tmp_path / "config.yaml"
    save_config(model, train, path)
    _, restored = load_checkpoint_config(path)
    assert restored.seed == 17 and restored.sampling.seed == 29


def test_conditional_compile_and_random_defaults():
    raw = minimum_train()
    raw["runtime"] = {"compile": {"enabled": True, "mode": "reduce-overhead"}}
    parse_payload(raw)
    raw["runtime"]["compile"]["mode"] = "bad-mode"
    with pytest.raises(ValueError, match="one of"):
        parse_payload(raw)


def test_disabled_compile_mode_roundtrips_as_resolved_metadata(tmp_path):
    from decoderlab.config import GPTConfig, save_config

    config = TrainConfig(compile=False, compile_mode="reduce-overhead")
    path = tmp_path / "config.yaml"
    save_config(GPTConfig(vocab_size=16), config, path, resolved_device="cpu")
    _, restored = load_checkpoint_config(path)
    assert restored.compile is False and restored.compile_mode == "reduce-overhead"


def test_shared_sampling_seed_has_no_separate_user_override():
    raw = minimum_train()
    raw["data"]["sampling"] = {"strategy": "epoch", "seed": 99}
    with pytest.raises(ValueError, match="Unknown"):
        parse_payload(raw)


@pytest.mark.parametrize("device", ["cuda:0", "cuda:1", "cuda:12"])
def test_old_indexed_cuda_checkpoint_is_portable_on_load(tmp_path, device):
    from decoderlab.config import GPTConfig
    from decoderlab.config_schema import resolved_training_payload

    raw = resolved_training_payload(GPTConfig(vocab_size=16), TrainConfig())
    raw["runtime"]["device"] = device
    raw["resolved"]["device"] = device
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    _, restored = load_checkpoint_config(path)
    assert restored.device == "cuda"
    # Loading does not rewrite the user's checkpoint file.
    assert yaml.safe_load(path.read_text())["runtime"]["device"] == device


def test_saving_indexed_cuda_keeps_runtime_portable(tmp_path):
    from decoderlab.config import GPTConfig, save_config

    path = tmp_path / "config.yaml"
    config = TrainConfig(device="cuda")
    config.device = "cuda:1"  # Reproduce the old resume-time mutation.
    save_config(GPTConfig(vocab_size=16), config, path, resolved_device="cuda:1")
    raw = yaml.safe_load(path.read_text())
    assert raw["runtime"]["device"] == "cuda"
    assert raw["resolved"]["device"] == "cuda:1"
    assert load_checkpoint_config(path)[1].device == "cuda"


def test_user_yaml_still_rejects_indexed_cuda():
    raw = minimum_train()
    raw["runtime"] = {"device": "cuda:0"}
    with pytest.raises(ValueError, match="runtime.device"):
        parse_payload(raw)
