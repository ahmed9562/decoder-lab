"""Validation rules plus complete YAML-to-runtime binding contracts."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from decoderlab.config import (
    GPTConfig,
    HellaSwagConfig,
    HellaSwagOverrides,
    ResumeConfig,
    SamplingConfig,
    TrainConfig,
    load_checkpoint_config,
    load_config,
    save_config,
)
from decoderlab.config_schema import (
    MISSING,
    SCHEMAS,
    configuration_json_schema,
    parse_payload,
    preparation_options,
    render_template,
    resolved_training_payload,
    training_configs,
)
from decoderlab.training.resume import apply_resume_overrides
from tests.helpers import required

ROOT = Path(__file__).resolve().parents[2]


def leaves(schema, prefix=()):
    for key, spec in schema.items():
        if isinstance(spec, dict):
            yield from leaves(spec, (*prefix, key))
        else:
            yield (*prefix, key), spec


def at(raw, path):
    for key in path:
        raw = raw[key]
    return raw


def test_generated_json_schema_covers_all_tasks_and_forbids_unknown_fields():
    schema = configuration_json_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["discriminator"]["propertyName"] == "task"
    assert len(schema["oneOf"]) == 4
    train_schema = schema["$defs"]["TrainFileConfig"]
    assert train_schema["additionalProperties"] is False
    assert "model" in train_schema["properties"]
    resume_runtime = schema["$defs"]["ResumeRuntimeFileConfig"]["properties"]
    assert resume_runtime["device"]["type"] == "string"
    assert "anyOf" not in resume_runtime["device"]
    dropout = schema["$defs"]["ModelFileConfig"]["properties"]["dropout"]
    assert dropout["minimum"] == 0
    assert dropout["exclusiveMaximum"] == 1
    betas = schema["$defs"]["OptimizerFileConfig"]["properties"]["betas"]
    assert (betas["minItems"], betas["maxItems"]) == (2, 2)
    assert betas["items"]["minimum"] == 0
    assert betas["items"]["exclusiveMaximum"] == 1


def test_checked_in_json_schema_is_generated_from_pydantic_models():
    schema_path = ROOT / "schemas" / "config.schema.json"
    assert (
        json.loads(schema_path.read_text(encoding="utf-8"))
        == configuration_json_schema()
    )


def test_artifact_generator_writes_all_templates_and_supports_check(tmp_path):
    script = ROOT / "scripts" / "generate_config_artifacts.py"
    command = [
        sys.executable,
        str(script),
        "--output-dir",
        str(tmp_path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)

    for task in SCHEMAS:
        assert (tmp_path / "configs" / f"{task}.yaml").read_text(
            encoding="utf-8"
        ) == render_template(task)
    assert (
        json.loads(
            (tmp_path / "schemas" / "config.schema.json").read_text(encoding="utf-8")
        )
        == configuration_json_schema()
    )
    subprocess.run([*command, "--check"], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("task", SCHEMAS)
def test_full_templates_and_all_explicit_options_reach_adapter(task, tmp_path):
    raw = yaml.safe_load(render_template(task))
    if task in ("train", "resume"):
        raw.setdefault("runtime", {})["compile"] = {
            "enabled": True,
            "mode": "reduce-overhead",
        }
        raw.setdefault("evaluation", {})["hellaswag"] = {
            "enabled": True,
            "path": "benchmark.jsonl",
            "interval_tokens": 127,
            "max_examples": 0,
            "batch_size": 7,
            "batching": "cross_example",
        }
    # Supply every declared leaf; dependent options enabled above stay valid.
    for path, spec in leaves(SCHEMAS[task]):
        parent = raw
        for key in path[:-1]:
            parent = parent.setdefault(key, {})
        if path[-1] not in parent:
            value = spec.example if spec.example is not None else spec.default
            if value is not MISSING and value is not None:
                parent[path[-1]] = deepcopy(value)
    if task in ("tokenizer", "prepare"):
        raw["source"].pop("path", None)
        raw["source"].pop("max_tokens", None)
    parse_payload(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    if task in ("tokenizer", "prepare"):
        result = preparation_options(path, task)
        assert result["input_path"] is None
        assert result["max_documents"] == raw["source"]["max_documents"]
        assert result["max_tokens"] is None
        assert (
            result["config" if task == "tokenizer" else "dataset_config"]
            == raw["source"]["dataset_config"]
        )
        if task == "tokenizer":
            assert result["vocab_size"] == raw["tokenizer"]["vocab_size"]
            assert result["output_path"] == raw["output"]["tokenizer_path"]
        else:
            assert result["tokenizer_path"] == raw["data"]["tokenizer_path"]
            assert result["output_dir"] == raw["output"]["directory"]
            assert result["split"] == raw["source"]["split"]
            for key, value in raw["preparation"].items():
                assert result[key] == value
    elif task == "train":
        model, train, _ = load_config(path)
        assert model is not None and train is not None
        save_config(model, train, tmp_path / "saved.yaml")
        model2, train2 = load_checkpoint_config(tmp_path / "saved.yaml")
        assert asdict(model2) == asdict(model)
        assert asdict(train2) == asdict(train)
        assert (
            train.hellaswag.batch_size == 7 and train.compile_mode == "reduce-overhead"
        )
    else:
        _, _, resume = load_config(path)
        assert resume is not None
        assert resume.hellaswag.batching == "cross_example"
        assert resume.lr_scheduler.reset == raw["scheduler"]["reset"]
        assert resume.train_tokens == raw["resume"]["total_tokens"]


@pytest.mark.parametrize("task", ["tokenizer", "prepare"])
def test_source_condition_matrix(task):
    raw = yaml.safe_load(render_template(task))
    raw["source"] = {"type": "fineweb", "max_documents": 2, "max_tokens": 3}
    with pytest.raises(ValueError, match="not both"):
        parse_payload(raw)
    raw["source"] = {"type": "fineweb", "path": "corpus.txt"}
    with pytest.raises(ValueError, match="only to local"):
        parse_payload(raw)
    raw["source"] = {"type": "local"}
    with pytest.raises(ValueError, match="source.path"):
        parse_payload(raw)
    raw["source"]["path"] = "corpus.txt"
    parse_payload(raw)
    raw["source"]["max_tokens"] = 32
    if task == "tokenizer":
        with pytest.raises(ValueError, match="not max_tokens"):
            parse_payload(raw)
    else:
        parse_payload(raw)
    raw["source"].pop("max_tokens")
    for key in (
        ("dataset_config", "split") if task == "prepare" else ("dataset_config",)
    ):
        invalid = deepcopy(raw)
        invalid["source"][key] = "train"
        with pytest.raises(ValueError, match="only to fineweb"):
            parse_payload(invalid)


@pytest.mark.parametrize("task", ["train", "resume"])
@pytest.mark.parametrize(
    "key", ["path", "interval_tokens", "max_examples", "batch_size", "batching"]
)
def test_disabled_benchmark_rejects_each_scoring_override(task, key):
    raw = yaml.safe_load(render_template(task))
    spec = SCHEMAS[task]["evaluation"]["hellaswag"][key]
    value = spec.example if spec.example is not None else spec.default
    raw["evaluation"] = {"hellaswag": {"enabled": False, key: value}}
    with pytest.raises(ValueError, match="require enabled"):
        parse_payload(raw)


@pytest.mark.parametrize("payload", [None, [], "train", 12])
def test_payload_must_be_mapping(payload):
    with pytest.raises((TypeError, ValueError), match="mapping"):
        parse_payload(payload)


@pytest.mark.parametrize(
    "text,error",
    [
        ("", ValueError),
        ("[]", TypeError),
        ("a: 1\na: 2", ValueError),
        ("a:\n  x: 1\n  x: 2", ValueError),
        ("1: value", TypeError),
        ('task: !expr "2 * 3"', yaml.YAMLError),
    ],
)
def test_yaml_document_rejections(tmp_path, text, error):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(error):
        load_config(path)


@pytest.mark.parametrize("task", [None, "typo", 3, True])
def test_unknown_task(task):
    with pytest.raises(ValueError, match="task must"):
        parse_payload({"task": task})


@pytest.mark.parametrize(
    "betas",
    [
        [],
        [0.9],
        [0.9, 0.8, 0.7],
        [True, 0.9],
        [-0.1, 0.9],
        [0.9, 1.0],
        [float("nan"), 0.9],
    ],
)
def test_beta_cross_validation(betas):
    raw = yaml.safe_load(render_template("train"))
    raw["optimizer"] = {"betas": betas}
    with pytest.raises(ValueError, match="betas"):
        training_configs(raw)


@pytest.mark.parametrize("model", [{"dropout": 1.0}, {"embedding_dim": 7, "heads": 2}])
def test_model_cross_validation(model):
    raw = yaml.safe_load(render_template("train"))
    raw["model"] = model
    with pytest.raises(ValueError, match="dropout|divisible"):
        training_configs(raw)


# External YAML names deliberately differ from internal runtime names.
TRAIN_BINDINGS = {
    "optimizer.gradient_clip_norm": "gradient_clip_norm",
    "runtime.precision": "precision",
    "evaluation.precision": "eval_precision",
    "monitoring.status_interval_seconds": "status_interval_seconds",
    "data.tokenizer_path": "tokenizer_path",
    "data.shards_dir": "tokens_path",
    "data.prefetch_batches": "prefetch_batches",
    "data.preload": "preload",
    "data.preload_workers": "preload_workers",
    "data.sampling.strategy": "sampling.strategy",
    "data.sampling.shuffle": "sampling.shuffle",
    "training.total_tokens": "train_tokens",
    "training.batch_size": "batch_size",
    "training.gradient_accumulation_steps": "gradient_accumulation_steps",
    "training.seed": "seed",
    "optimizer.learning_rate": "learning_rate",
    "optimizer.weight_decay": "weight_decay",
    "optimizer.betas": "betas",
    "scheduler.type": "lr_scheduler.type",
    "scheduler.warmup_tokens": "lr_scheduler.warmup_tokens",
    "scheduler.min_learning_rate": "lr_scheduler.min_learning_rate",
    "evaluation.interval_tokens": "eval_tokens",
    "evaluation.iterations": "eval_iters",
    "evaluation.batch_size": "eval_batch_size",
    "checkpoint.directory": "out_dir",
    "checkpoint.interval_tokens": "checkpoint_tokens",
    "runtime.device": "device",
    "runtime.compile.enabled": "compile",
    "runtime.compile.mode": "compile_mode",
    "monitoring.profiling": "profile_performance",
    "monitoring.warmup_tokens": "throughput_warmup_tokens",
    "monitoring.interval_tokens": "throughput_interval_tokens",
    **{
        "evaluation.hellaswag." + key: "hellaswag." + key
        for key in SCHEMAS["train"]["evaluation"]["hellaswag"]
    },
}
MODEL_BINDINGS = {
    "block_size": "block_size",
    "embedding_dim": "n_embd",
    "heads": "n_head",
    "layers": "n_layer",
    "dropout": "dropout",
}
RESUME_BINDINGS = {
    "optimizer.gradient_clip_norm": "gradient_clip_norm",
    "runtime.precision": "precision",
    "evaluation.precision": "eval_precision",
    "monitoring.status_interval_seconds": "status_interval_seconds",
    "evaluation.iterations": "eval_iters",
    "evaluation.batch_size": "eval_batch_size",
    "resume.checkpoint_dir": "checkpoint_dir",
    "resume.total_tokens": "train_tokens",
    "data.shards_dir": "tokens_path",
    "data.prefetch_batches": "prefetch_batches",
    "data.preload": "preload",
    "data.preload_workers": "preload_workers",
    "runtime.device": "device",
    "runtime.compile.enabled": "compile",
    "runtime.compile.mode": "compile_mode",
    **{
        "scheduler." + key: "lr_scheduler." + key
        for key in SCHEMAS["resume"]["scheduler"]
    },
    **{
        "evaluation.hellaswag." + key: "hellaswag." + key
        for key in SCHEMAS["resume"]["evaluation"]["hellaswag"]
    },
}


def attribute(obj, path):
    for key in path.split("."):
        obj = getattr(obj, key)
    return obj


@pytest.mark.parametrize("task", ["train", "resume"])
def test_every_training_and_resume_field_has_runtime_binding(task):
    raw = yaml.safe_load(render_template(task))
    for path, spec in leaves(SCHEMAS[task]):
        value = spec.example if spec.example is not None else spec.default
        if spec.type is bool:
            value = True
        elif spec.choices:
            value = spec.choices[-1]
        elif spec.type is int:
            value = 137
        elif spec.type is float:
            value = 0.00012
        elif spec.type is str:
            value = "relocated/path"
        elif spec.type is list:
            value = [0.81, 0.93]
        if path == ("scheduler", "min_learning_rate"):
            value = 0.00001
        if path == ("data", "sampling", "strategy"):
            value = "epoch"
        if path == ("model", "embedding_dim"):
            value = 24
        if path == ("model", "heads"):
            value = 4
        parent = raw
        for key in path[:-1]:
            parent = parent.setdefault(key, {})
        parent[path[-1]] = value
    model, train, resume = training_configs(raw)
    bindings = TRAIN_BINDINGS if task == "train" else RESUME_BINDINGS
    obj = train if task == "train" else resume
    expected_paths = {".".join(p) for p, _ in leaves(SCHEMAS[task])}
    if task == "train":
        expected_paths -= {"model." + k for k in MODEL_BINDINGS}
        for key, dest in MODEL_BINDINGS.items():
            assert attribute(model, dest) == raw["model"][key]
    assert set(bindings) == expected_paths
    for source, dest in bindings.items():
        assert attribute(obj, dest) == at(raw, source.split(".")), source


@pytest.mark.parametrize("task", ["train", "resume"])
def test_compile_conditions_and_effective_resume_omission(task):
    raw = yaml.safe_load(render_template(task))
    raw["runtime"] = {"compile": {"enabled": False, "mode": "default"}}
    with pytest.raises(ValueError, match="requires enabled"):
        parse_payload(raw)
    raw["runtime"]["compile"] = {"mode": "reduce-overhead"}
    if task == "train":
        with pytest.raises(ValueError, match="requires enabled"):
            parse_payload(raw)
    else:
        _, _, resume = training_configs(raw)
        assert resume is not None
        assert resume.compile is None and resume.compile_mode == "reduce-overhead"


def test_scheduler_rate_relationship_and_required_benchmark_path():
    raw = yaml.safe_load(render_template("train"))
    raw["optimizer"] = {"learning_rate": 0.001}
    raw["scheduler"] = {"min_learning_rate": 0.002}
    with pytest.raises(ValueError, match="cannot exceed"):
        training_configs(raw)
    raw["scheduler"]["min_learning_rate"] = 0.001
    training_configs(raw)
    raw["evaluation"] = {"hellaswag": {"enabled": True}}
    with pytest.raises(ValueError, match="hellaswag.path"):
        training_configs(raw)


@pytest.mark.parametrize("task", ["resume", "tokenizer", "prepare"])
def test_resolved_metadata_is_only_for_saved_training(task):
    raw = yaml.safe_load(render_template(task))
    raw["resolved"] = {}
    with pytest.raises(ValueError, match="only supported"):
        parse_payload(raw)


@pytest.mark.parametrize("task", ["tokenizer", "prepare"])
def test_wrong_task_data_adapter(task, tmp_path):
    other = "prepare" if task == "tokenizer" else "tokenizer"
    path = tmp_path / "wrong.yaml"
    path.write_text(render_template(other), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected task"):
        preparation_options(path, task)


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"vocab_size": 0, "sampling_seed": 0},
        {"vocab_size": 32, "sampling_seed": -1},
        {"vocab_size": 32, "sampling_seed": 0, "extra": 1},
    ],
)
def test_saved_metadata_rejects_incomplete_or_invalid_fields(value):
    raw = yaml.safe_load(render_template("train"))
    raw["resolved"] = value
    with pytest.raises(ValueError):
        training_configs(raw)


@pytest.mark.parametrize(
    "key,saved_value,override",
    [
        ("prefetch_batches", 8, 0),
        ("preload", True, False),
        ("preload_workers", 4, 1),
        ("tokens_path", "old", "new"),
    ],
)
def test_resume_omission_and_explicit_zero_false_are_distinct(
    key, saved_value, override
):
    from decoderlab.config import ResumeConfig, TrainConfig
    from decoderlab.training.resume import apply_resume_overrides

    saved = TrainConfig(**{key: saved_value})
    resume = ResumeConfig(checkpoint_dir="ckpt", device=None, train_tokens=100)
    apply_resume_overrides(saved, resume)
    assert getattr(saved, key) == saved_value
    setattr(resume, key, override)
    apply_resume_overrides(saved, resume)
    assert getattr(saved, key) == override


@pytest.mark.parametrize("saved_enabled", [False, True])
@pytest.mark.parametrize("override", [None, False, True])
def test_resume_hellaswag_effective_precedence(saved_enabled, override):
    from decoderlab.config import (
        HellaSwagConfig,
        HellaSwagOverrides,
        ResumeConfig,
        TrainConfig,
    )
    from decoderlab.training.resume import apply_resume_overrides

    saved = TrainConfig(
        hellaswag=HellaSwagConfig(enabled=saved_enabled, path="he.jsonl")
    )
    resume = ResumeConfig(
        checkpoint_dir="ckpt",
        device=None,
        train_tokens=100,
        hellaswag=HellaSwagOverrides(enabled=override),
    )
    apply_resume_overrides(saved, resume)
    assert saved.hellaswag.enabled is (saved_enabled if override is None else override)


@pytest.mark.parametrize("task", ["tokenizer", "prepare"])
def test_training_adapter_rejects_data_tasks(task):
    with pytest.raises(ValueError, match="Training command expects"):
        training_configs(yaml.safe_load(render_template(task)))


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("GPTConfig", {"vocab_size": 0}),
        ("GPTConfig", {"block_size": 0}),
        ("GPTConfig", {"n_embd": 0}),
        ("GPTConfig", {"n_head": 0}),
        ("GPTConfig", {"n_layer": 0}),
        ("LRSchedulerConfig", {"type": "bad"}),
        ("LRSchedulerConfig", {"warmup_tokens": -1}),
        ("LRSchedulerConfig", {"min_learning_rate": -1}),
        ("SamplingConfig", {"strategy": "bad"}),
        ("SamplingConfig", {"shuffle": 1}),
        ("SamplingConfig", {"seed": -1}),
        ("HellaSwagConfig", {"enabled": 1}),
        ("HellaSwagConfig", {"batching": "bad"}),
        ("TrainConfig", {"prefetch_batches": -1}),
        ("TrainConfig", {"preload_workers": 0}),
        ("TrainConfig", {"preload": 1}),
        ("TrainConfig", {"seed": -1}),
        ("TrainConfig", {"gradient_accumulation_steps": 0}),
        ("TrainConfig", {"train_tokens": 0}),
        ("TrainConfig", {"eval_tokens": 0}),
        ("TrainConfig", {"eval_iters": 0}),
        ("TrainConfig", {"checkpoint_tokens": 0}),
        ("TrainConfig", {"val_fraction": 0}),
        ("TrainConfig", {"val_fraction": 1}),
        ("TrainConfig", {"throughput_warmup_tokens": -1}),
        ("TrainConfig", {"throughput_interval_tokens": 0}),
        ("TrainConfig", {"device": "gpu"}),
        ("TrainConfig", {"compile_mode": "bad"}),
        ("LRResumeConfig", {"learning_rate": 0}),
        ("LRResumeConfig", {"warmup_tokens": -1}),
        ("LRResumeConfig", {"min_learning_rate": -1}),
        ("ResumeConfig", {"prefetch_batches": -1}),
        ("ResumeConfig", {"preload_workers": 0}),
        ("ResumeConfig", {"preload": 1}),
        ("ResumeConfig", {"checkpoint_dir": ""}),
        ("ResumeConfig", {"train_tokens": 0}),
    ],
)
def test_runtime_config_validation_rules(name, kwargs):
    from decoderlab import config

    base = (
        {"vocab_size": 32}
        if name == "GPTConfig"
        else {"checkpoint_dir": "ckpt", "device": None, "train_tokens": 100}
        if name == "ResumeConfig"
        else {}
    )
    with pytest.raises((ValueError, TypeError)):
        getattr(config, name)(**(base | kwargs))


def test_legacy_grouped_config_loading_and_unknown_root(tmp_path):
    path = tmp_path / "legacy.yaml"
    raw = {
        "gpt": {"vocab_size": 32},
        "train": {
            "sampling": {"strategy": "random"},
            "hellaswag": {"enabled": False},
            "lr_scheduler": {"warmup_tokens": 0},
        },
        "resume": {
            "checkpoint_dir": "ckpt",
            "device": "cpu",
            "train_tokens": 100,
            "hellaswag": {"max_examples": 0},
            "lr_scheduler": {"reset": True},
        },
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    model, train, resume = load_config(path)
    assert model is not None and train is not None and resume is not None
    assert train.sampling.strategy == "random" and train.lr_scheduler.warmup_tokens == 0
    assert resume.hellaswag.max_examples == 0 and resume.lr_scheduler.reset is True
    path.write_text("typo: 1", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown legacy"):
        load_config(path)


def test_checkpoint_loader_requires_saved_training_metadata(tmp_path):
    path = tmp_path / "not-checkpoint.yaml"
    path.write_text(render_template("train"), encoding="utf-8")
    with pytest.raises(ValueError, match="resolved training metadata"):
        load_checkpoint_config(path)


def test_omitted_new_fields_preserve_legacy_checkpoint_policy(tmp_path):
    model = GPTConfig(vocab_size=32)
    config = TrainConfig()
    path = tmp_path / "config.yaml"
    save_config(model, config, path)
    payload = yaml.safe_load(path.read_text())
    for section, key in [
        ("optimizer", "gradient_clip_norm"),
        ("runtime", "precision"),
        ("evaluation", "precision"),
        ("monitoring", "status_interval_seconds"),
    ]:
        payload[section].pop(key)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    _, loaded = load_checkpoint_config(path)
    assert (
        loaded.gradient_clip_norm,
        loaded.precision,
        loaded.eval_precision,
        loaded.status_interval_seconds,
    ) == (1.0, "auto", "fp32", 5.0)


@pytest.mark.parametrize(
    "field,value,kind",
    [
        *[
            ("gradient_clip_norm", value, "train")
            for value in (-1, float("nan"), float("inf"), True, "5")
        ],
        ("gradient_clip_norm", -1, "resume"),
        ("status_interval_seconds", -1, "train"),
        ("status_interval_seconds", -1, "resume"),
        *[
            (field, "invalid", kind)
            for field in ("precision", "eval_precision")
            for kind in ("train", "resume")
        ],
    ],
)
def test_runtime_control_validation(field, value, kind):
    with pytest.raises(ValueError, match=field):
        if kind == "train":
            TrainConfig(**{field: value})
        else:
            ResumeConfig(
                checkpoint_dir="ckpt", device=None, train_tokens=10, **{field: value}
            )


@pytest.mark.parametrize("task", ["tokenizer", "prepare"])
def test_local_revision_rejected_and_fineweb_revision_adapted(task, tmp_path):
    from decoderlab.config_schema import parse_payload, preparation_options

    raw = yaml.safe_load(render_template(task))
    raw["source"] = {"type": "local", "path": "text.txt", "revision": "main"}
    with pytest.raises(ValueError, match="only to fineweb"):
        parse_payload(raw)
    raw["source"] = {"revision": "commit-sha"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert preparation_options(path, task)["revision"] == "commit-sha"


def test_yaml_conditions_and_checkpoint_roundtrip(tmp_path):
    payload = {
        "task": "train",
        "data": {"tokenizer_path": "t", "shards_dir": "s"},
        "training": {"total_tokens": 64},
        "checkpoint": {"directory": "r"},
        "evaluation": {"hellaswag": {"enabled": True}},
    }
    with pytest.raises(ValueError, match="hellaswag.path"):
        parse_payload(payload)
    payload["evaluation"]["hellaswag"].update(path="test.jsonl", max_examples=0)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(payload))
    _, training, _ = load_config(path)
    assert training is not None
    assert training.hellaswag.enabled and training.hellaswag.max_examples == 0
    training.hellaswag.enabled = False
    save_config(GPTConfig(vocab_size=5), training, path)
    _, saved = load_checkpoint_config(path)
    assert not saved.hellaswag.enabled and saved.hellaswag.path == "test.jsonl"
    resume = ResumeConfig(
        checkpoint_dir="r",
        device=None,
        train_tokens=128,
        hellaswag=HellaSwagOverrides(enabled=True),
    )
    apply_resume_overrides(saved, resume)
    assert saved.hellaswag.enabled and saved.hellaswag.max_examples == 0
    payload["evaluation"]["hellaswag"]["enabled"] = False
    with pytest.raises(ValueError, match="require enabled"):
        parse_payload(payload)


def test_preload_config_roundtrip_and_legacy_default():
    config = TrainConfig(preload=True, preload_workers=2)
    payload = resolved_training_payload(GPTConfig(vocab_size=10), config)
    assert required(training_configs(payload)[1]).preload_workers == 2
    assert required(training_configs(payload)[1]).preload is True
    del payload["data"]["preload"]
    assert required(training_configs(payload)[1]).preload is False
    resume = {
        "task": "resume",
        "resume": {"checkpoint_dir": "runs/test", "total_tokens": 128},
    }
    assert required(training_configs(resume)[2]).preload is None
    resume["data"] = {"preload": False}
    assert required(training_configs(resume)[2]).preload is False


def test_sampling_config_and_legacy_checkpoint_defaults(tmp_path):
    assert TrainConfig().sampling.strategy == "epoch"
    with pytest.raises(ValueError):
        SamplingConfig(strategy="unknown")
    config = tmp_path / "config.yaml"
    payload = {
        "gpt": {"vocab_size": 16},
        "train": {"sampling": {"strategy": "epoch", "shuffle": False, "seed": 7}},
    }
    config.write_text(yaml.safe_dump(payload))
    assert required(load_config(config)[1]).sampling == SamplingConfig(
        "epoch", False, 7
    )
    del payload["train"]["sampling"]
    config.write_text(yaml.safe_dump(payload))
    assert required(load_config(config)[1]).sampling.strategy == "epoch"
    assert load_checkpoint_config(config)[1].sampling.strategy == "random"


def test_config_checkpoint_resume_and_legacy_default(tmp_path):
    model = GPTConfig(19, 16, 12, 3, 1, 0.0)
    train = TrainConfig(
        hellaswag=HellaSwagConfig(
            enabled=True, path="local.jsonl", batch_size=16, batching="length_bucketed"
        )
    )
    path = tmp_path / "config.yaml"
    save_config(model, train, path)
    _, loaded = load_checkpoint_config(path)
    assert loaded.hellaswag.batching == "length_bucketed"
    apply_resume_overrides(
        loaded,
        ResumeConfig(
            checkpoint_dir="run",
            device=None,
            train_tokens=128,
            hellaswag=HellaSwagOverrides(batching="cross_example"),
        ),
    )
    assert loaded.hellaswag.batching == "cross_example"
    assert HellaSwagConfig().batching == "per_example"
    with pytest.raises(ValueError, match="batching"):
        HellaSwagConfig(batching="typo")


def test_config_roundtrip_defaults_and_overrides():
    payload = resolved_training_payload(
        GPTConfig(vocab_size=10), TrainConfig(prefetch_batches=8)
    )
    assert required(training_configs(payload)[1]).prefetch_batches == 8
    del payload["data"]["prefetch_batches"]
    assert required(training_configs(payload)[1]).prefetch_batches == 0
    resume = {
        "task": "resume",
        "resume": {"checkpoint_dir": "run", "total_tokens": 128},
        "data": {"prefetch_batches": 0},
    }
    assert required(training_configs(resume)[2]).prefetch_batches == 0
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            TrainConfig(prefetch_batches=cast(Any, invalid))
