"""Parser inventory plus independent CLI defaults, dispatch and rejection contracts."""

import argparse
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from decoderlab.config_schema import render_template

MODULES = {
    "train": "decoderlab.cli.train",
    "resume": "decoderlab.cli.resume",
    "demo": "decoderlab.cli.demo",
    "tokenizer": "decoderlab.cli.train_tokenizer",
    "prepare": "decoderlab.cli.prepare",
    "evaluate": "decoderlab.cli.evaluate",
    "generate": "decoderlab.cli.generate",
}
# Independent expected interface: adding/removing an option requires reviewing this contract.
OPTIONS = {
    "train": "config",
    "resume": "config",
    "demo": "output-dir",
    "tokenizer": "config config-file vocab-size output max-documents max-tokens input min-frequency revision",
    "prepare": "config config-file input tokenizer-path output-dir dataset-config split max-documents max-tokens target-tokens-per-shard validation-every dtype batch-size log-every revision",
    "evaluate": "checkpoint tokens-path device eval-iters batch-size hellaswag no-hellaswag hellaswag-only hellaswag-path hellaswag-max-examples hellaswag-batch-size hellaswag-batching precision",
    "generate": "checkpoint prompt tokens temperature top-k top-p min-p repetition-penalty repetition-window device eos-token-id no-kv-cache precision greedy frequency-penalty presence-penalty",
}
DEFAULTS = {
    "train": {},
    "resume": {},
    "demo": {"output_dir": Path("runs/demo")},
    "tokenizer": {
        "min_frequency": None,
        "revision": None,
        "config": None,
        "vocab_size": None,
        "output": None,
        "max_documents": None,
        "max_tokens": None,
        "input": None,
    },
    "prepare": {
        "revision": None,
        "config": None,
        "input": None,
        "tokenizer_path": None,
        "output_dir": None,
        "dataset_config": "sample-10BT",
        "split": "train",
        "max_documents": None,
        "max_tokens": None,
        "target_tokens_per_shard": 100000000,
        "validation_every": 100,
        "dtype": "uint16",
        "batch_size": 256,
        "log_every": 1000,
    },
    "evaluate": {
        "precision": None,
        "tokens_path": None,
        "device": "auto",
        "eval_iters": None,
        "batch_size": None,
        "hellaswag": None,
        "hellaswag_only": False,
        "hellaswag_path": None,
        "hellaswag_max_examples": None,
        "hellaswag_batch_size": None,
        "hellaswag_batching": None,
    },
    "generate": {
        "precision": "fp32",
        "greedy": False,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "prompt": "\n",
        "tokens": 300,
        "temperature": 1.0,
        "top_k": None,
        "top_p": None,
        "min_p": None,
        "repetition_penalty": 1.0,
        "repetition_window": None,
        "device": "auto",
        "eos_token_id": None,
        "no_kv_cache": False,
    },
}


class ParserCaptured(Exception):
    def __init__(self, parser):
        self.parser = parser


def parser_for(command):
    # Intercept only the parse boundary of the real main, before any operation.
    def capture(parser, *args, **kwargs):
        raise ParserCaptured(parser)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", capture)
        with pytest.raises(ParserCaptured) as result:
            importlib.import_module(MODULES[command]).main()
    return result.value.parser


PARSERS = {name: parser_for(name) for name in MODULES}
ACTIONS = [
    (name, action)
    for name, parser in PARSERS.items()
    for action in parser._actions
    if action.dest != "help"
]
ACTION_IDS = [name + "." + action.dest for name, action in ACTIONS]
INTEGER_OPTIONS = {
    "vocab_size",
    "max_documents",
    "max_tokens",
    "min_frequency",
    "target_tokens_per_shard",
    "validation_every",
    "batch_size",
    "log_every",
    "eval_iters",
    "hellaswag_max_examples",
    "hellaswag_batch_size",
    "tokens",
    "top_k",
    "repetition_window",
    "eos_token_id",
}
FLOAT_OPTIONS = {
    "temperature",
    "top_p",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
}
PATH_OPTIONS = {"input", "tokenizer_path", "output_dir"}
BOOLEAN_OPTIONS = {"hellaswag", "hellaswag_only", "no_kv_cache", "greedy"}
CHOICES = {
    ("prepare", "dtype"): ("uint16", "uint32"),
    ("evaluate", "device"): ("auto", "cpu", "cuda"),
    ("evaluate", "precision"): ("auto", "fp32", "fp16", "bf16"),
    ("generate", "precision"): ("auto", "fp32", "fp16", "bf16"),
    ("evaluate", "hellaswag_batching"): (
        "per_example",
        "cross_example",
        "length_bucketed",
    ),
}


def required_args(parser):
    return [
        part
        for action in parser._actions
        if action.required
        for part in (
            action.option_strings[0],
            "config.yaml" if action.dest == "config" else "checkpoint",
        )
    ]


@pytest.mark.parametrize("command", MODULES)
def test_exact_public_option_inventory_and_defaults(command):
    parser = PARSERS[command]
    flags = {
        f.removeprefix("--")
        for a in parser._actions
        if a.dest != "help"
        for f in a.option_strings
    }
    assert flags == set(OPTIONS[command].split())
    assert {a.dest for a in parser._actions if a.required} == (
        {"config"}
        if command in ("train", "resume")
        else {"checkpoint"}
        if command in ("evaluate", "generate")
        else set()
    )
    args = vars(parser.parse_args(required_args(parser)))
    for key, expected in DEFAULTS[command].items():
        assert args[key] == expected, key


@pytest.mark.parametrize("command,action", ACTIONS, ids=ACTION_IDS)
def test_every_option_alias_and_type(command, action):
    parser = PARSERS[command]
    base = required_args(parser)
    assert (action.nargs == 0) is (action.dest in BOOLEAN_OPTIONS)
    assert tuple(action.choices or ()) == CHOICES.get((command, action.dest), ())
    if action.dest in BOOLEAN_OPTIONS:
        for flag in action.option_strings:
            value = getattr(parser.parse_args([*base, flag]), action.dest)
            assert value is (
                action.dest == "no_kv_cache" or not flag.startswith("--no-")
            )
        return
    expected_type = (
        int
        if action.dest in INTEGER_OPTIONS
        else float
        if action.dest in FLOAT_OPTIONS
        else Path
        if action.dest in PATH_OPTIONS
        else str
    )
    values = CHOICES.get((command, action.dest)) or [
        "17"
        if expected_type is int
        else "0.75"
        if expected_type is float
        else "path with spaces"
    ]
    for flag in action.option_strings:
        for value in values:
            expected = expected_type(value)
            assert (
                getattr(parser.parse_args([*base, flag, str(value)]), action.dest)
                == expected
            )
        with pytest.raises(SystemExit) as result:
            parser.parse_args([*base, flag])
        assert result.value.code == 2
    if expected_type in (int, float) or (command, action.dest) in CHOICES:
        with pytest.raises(SystemExit) as result:
            parser.parse_args([*base, action.option_strings[0], "invalid"])
        assert result.value.code == 2
    if action.required:
        with pytest.raises(SystemExit) as result:
            parser.parse_args([])
        assert result.value.code == 2


@pytest.mark.parametrize("command", MODULES)
def test_unknown_option_is_an_error(command):
    parser = PARSERS[command]
    with pytest.raises(SystemExit) as result:
        parser.parse_args([*required_args(parser), "--unknown-option"])
    assert result.value.code == 2


def invoke(monkeypatch, command, args):
    monkeypatch.setattr(sys, "argv", [command, *map(str, args)])
    importlib.import_module(MODULES[command]).main()


@pytest.mark.parametrize("command", ["generate", "evaluate"])
def test_every_scoring_and_generation_argument_reaches_operation(
    command, monkeypatch, capsys
):
    module = importlib.import_module(MODULES[command])
    operation = Mock(
        return_value="generated" if command == "generate" else {"val": 2.0}
    )
    monkeypatch.setattr(
        module,
        "generate" if command == "generate" else "evaluate_checkpoint",
        operation,
    )
    if command == "generate":
        flags = [
            "--checkpoint",
            "ckpt",
            "--prompt",
            "Hello",
            "--tokens",
            "19",
            "--temperature",
            ".8",
            "--top-k",
            "5",
            "--top-p",
            ".9",
            "--min-p",
            ".1",
            "--repetition-penalty",
            "1.2",
            "--repetition-window",
            "7",
            "--device",
            "cpu",
            "--eos-token-id",
            "3",
            "--no-kv-cache",
        ]
        invoke(monkeypatch, command, flags)
        operation.assert_called_once_with(
            checkpoint_dir="ckpt",
            precision="fp32",
            sampling=True,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            prompt="Hello",
            max_new_tokens=19,
            temperature=0.8,
            top_k=5,
            top_p=0.9,
            min_p=0.1,
            repetition_penalty=1.2,
            repetition_window=7,
            device="cpu",
            eos_token_id=3,
            use_cache=False,
        )
        assert "generated" in capsys.readouterr().out
    else:
        flags = [
            "--checkpoint",
            "ckpt",
            "--tokens-path",
            "shards",
            "--device",
            "cpu",
            "--eval-iters",
            "3",
            "--batch-size",
            "2",
            "--hellaswag",
            "--hellaswag-only",
            "--hellaswag-path",
            "he.jsonl",
            "--hellaswag-max-examples",
            "0",
            "--hellaswag-batch-size",
            "7",
            "--hellaswag-batching",
            "length_bucketed",
        ]
        invoke(monkeypatch, command, flags)
        operation.assert_called_once_with(
            "ckpt",
            tokens_path="shards",
            precision=None,
            device="cpu",
            eval_iters=3,
            batch_size=2,
            hellaswag=True,
            hellaswag_path="he.jsonl",
            hellaswag_max_examples=0,
            hellaswag_batch_size=7,
            hellaswag_only=True,
            hellaswag_batching="length_bucketed",
        )


@pytest.mark.parametrize("command", ["train", "resume"])
def test_training_dispatch_and_task_rejection(command, monkeypatch):
    module = importlib.import_module(MODULES[command])
    model, config, resume = object(), object(), object()
    load = Mock(
        return_value=(model, config, None)
        if command == "train"
        else (None, None, resume)
    )
    operation = Mock()
    monkeypatch.setattr(module, "load_config", load)
    monkeypatch.setattr(module, "train", operation)
    invoke(monkeypatch, command, ["--config", "file with spaces.yaml"])
    load.assert_called_once_with("file with spaces.yaml")
    if command == "train":
        operation.assert_called_once_with(model, config, None)
        load.return_value = (None, None, resume)
        operation.reset_mock()
        invoke(monkeypatch, command, ["--config", "legacy.yaml"])
        operation.assert_called_once_with(None, None, resume)
    else:
        operation.assert_called_once_with(resume_config=resume)
        for invalid in (
            (model, None, resume),
            (None, config, resume),
            (None, None, None),
        ):
            load.return_value = invalid
            operation.reset_mock()
            with pytest.raises(SystemExit) as result:
                invoke(monkeypatch, command, ["--config", "wrong.yaml"])
            assert result.value.code == 2
            operation.assert_not_called()


@pytest.mark.parametrize("command", ["tokenizer", "prepare"])
@pytest.mark.parametrize("alias", ["--config", "--config-file"])
@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".settings"])
def test_data_yaml_aliases_dispatch_and_reject_mixed_flags(
    command, alias, suffix, monkeypatch, tmp_path
):
    module = importlib.import_module(MODULES[command])
    raw = yaml.safe_load(render_template(command))
    raw["source"] = {"type": "local", "path": "corpus.txt", "max_documents": 12}
    path = tmp_path / ("settings" + suffix)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    operation = Mock()
    monkeypatch.setattr(
        module,
        "train_tokenizer" if command == "tokenizer" else "prepare_data",
        operation,
    )
    invoke(monkeypatch, command, [alias, path])
    kwargs = operation.call_args.kwargs
    assert kwargs["input_path"] == "corpus.txt" and kwargs["max_documents"] == 12
    for flag in OPTIONS[command].split():
        if flag in ("config", "config-file"):
            continue
        action = PARSERS[command]._option_string_actions["--" + flag]
        value = (
            str(action.choices[0])
            if action.choices
            else "8"
            if action.type is int
            else "value"
        )
        operation.reset_mock()
        with pytest.raises(SystemExit) as result:
            invoke(monkeypatch, command, [alias, path, "--" + flag, value])
        assert result.value.code == 2
        operation.assert_not_called()


@pytest.mark.parametrize(
    "command,flags",
    [
        ("tokenizer", []),
        ("tokenizer", ["--output", "t.json"]),
        ("tokenizer", ["--vocab-size", "32"]),
        ("prepare", []),
        ("prepare", ["--tokenizer-path", "t.json"]),
        ("prepare", ["--output-dir", "out"]),
    ],
)
def test_data_commands_require_complete_inputs(command, flags, monkeypatch):
    with pytest.raises(SystemExit) as result:
        invoke(monkeypatch, command, flags)
    assert result.value.code == 2


@pytest.mark.parametrize("flag", ["--max-documents", "--max-tokens"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_tokenizer_rejects_nonpositive_limits(flag, value, monkeypatch):
    with pytest.raises(SystemExit) as result:
        invoke(
            monkeypatch,
            "tokenizer",
            ["--vocab-size", "32", "--output", "t.json", flag, value],
        )
    assert result.value.code == 2


@pytest.mark.parametrize(
    "field,minimum",
    [
        ("max_documents", 1),
        ("max_tokens", 1),
        ("target_tokens_per_shard", 1),
        ("validation_every", 2),
        ("batch_size", 1),
        ("log_every", 1),
    ],
)
def test_preparation_numeric_boundaries(field, minimum):
    from decoderlab.data.preparation.validation import validate_args

    args = PARSERS["prepare"].parse_args([])
    setattr(args, field, minimum)
    validate_args(args)
    setattr(args, field, minimum - 1)
    with pytest.raises(ValueError, match="--" + field.replace("_", "-")):
        validate_args(args)


def test_both_data_limit_conflicts(monkeypatch):
    from decoderlab.data.preparation.validation import validate_args

    with pytest.raises(SystemExit) as result:
        invoke(
            monkeypatch,
            "tokenizer",
            [
                "--vocab-size",
                "32",
                "--output",
                "t.json",
                "--max-documents",
                "2",
                "--max-tokens",
                "4",
            ],
        )
    assert result.value.code == 2
    args = PARSERS["prepare"].parse_args(["--max-documents", "2", "--max-tokens", "4"])
    with pytest.raises(ValueError, match="not both"):
        validate_args(args)


@pytest.mark.parametrize("alias", ["--config", "--config-file"])
@pytest.mark.parametrize("limit", ["--max-documents", "--max-tokens"])
def test_tokenizer_legacy_source_flags_dispatch(alias, limit, monkeypatch):
    module = importlib.import_module(MODULES["tokenizer"])
    operation = Mock()
    monkeypatch.setattr(module, "train_tokenizer", operation)
    invoke(
        monkeypatch,
        "tokenizer",
        [
            alias,
            "sample-100BT",
            "--vocab-size",
            "333",
            "--output",
            "t.json",
            limit,
            "123",
        ],
    )
    operation.assert_called_once_with(
        output_path="t.json",
        vocab_size=333,
        config="sample-100BT",
        max_documents=123 if limit == "--max-documents" else None,
        max_tokens=123 if limit == "--max-tokens" else None,
        input_path=None,
        revision=None,
        min_frequency=1,
    )


def test_preparation_all_flags_dispatch(monkeypatch):
    module = importlib.import_module(MODULES["prepare"])
    operation = Mock()
    monkeypatch.setattr(module, "prepare_data", operation)
    invoke(
        monkeypatch,
        "prepare",
        [
            "--input",
            "local.jsonl",
            "--tokenizer-path",
            "t.json",
            "--output-dir",
            "out",
            "--dataset-config",
            "sample-100BT",
            "--split",
            "train",
            "--max-tokens",
            "400",
            "--target-tokens-per-shard",
            "222",
            "--validation-every",
            "3",
            "--dtype",
            "uint32",
            "--batch-size",
            "7",
            "--log-every",
            "8",
        ],
    )
    operation.assert_called_once_with(
        input_path=Path("local.jsonl"),
        revision=None,
        tokenizer_path=Path("t.json"),
        output_dir=Path("out"),
        dataset_config="sample-100BT",
        split="train",
        max_documents=None,
        max_tokens=400,
        target_tokens_per_shard=222,
        validation_every=3,
        dtype="uint32",
        batch_size=7,
        log_every=8,
    )


@pytest.mark.parametrize("command", ["generate", "evaluate"])
def test_default_dispatch_and_disabled_benchmark(command, monkeypatch):
    module = importlib.import_module(MODULES[command])
    operation = Mock(return_value={} if command == "evaluate" else "text")
    monkeypatch.setattr(
        module,
        "generate" if command == "generate" else "evaluate_checkpoint",
        operation,
    )
    invoke(monkeypatch, command, ["--checkpoint", "ckpt"])
    expected = DEFAULTS[command].copy()
    if command == "generate":
        expected["sampling"] = not expected.pop("greedy")
        expected["max_new_tokens"] = expected.pop("tokens")
        expected["use_cache"] = not expected.pop("no_kv_cache")
        operation.assert_called_once_with(checkpoint_dir="ckpt", **expected)
    else:
        operation.assert_called_once_with("ckpt", **expected)
        operation.reset_mock()
        invoke(monkeypatch, command, ["--checkpoint", "ckpt", "--no-hellaswag"])
        assert operation.call_args.kwargs["hellaswag"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hellaswag_only": True, "hellaswag": False},
        {"eval_iters": 0},
        {"batch_size": 0},
    ],
)
def test_evaluation_conflicts_fail_before_checkpoint_loading(kwargs, monkeypatch):
    module = importlib.import_module("decoderlab.evaluation.service")
    load = Mock()
    monkeypatch.setattr(module, "load_best_model", load)
    with pytest.raises(ValueError, match="conflicts|positive"):
        module.evaluate_checkpoint("missing", **kwargs)
    load.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "invalid"},
        {"device": "cpu", "precision": "fp16"},
    ],
)
def test_evaluation_runtime_options_fail_before_checkpoint_loading(kwargs, monkeypatch):
    module = importlib.import_module("decoderlab.evaluation.service")
    load = Mock()
    monkeypatch.setattr(module, "load_best_model", load)
    with pytest.raises(ValueError):
        module.evaluate_checkpoint("missing", **kwargs)
    load.assert_not_called()


def test_evaluation_cuda_unavailable_fails_before_checkpoint_loading(monkeypatch):
    import torch

    module = importlib.import_module("decoderlab.evaluation.service")
    load = Mock()
    monkeypatch.setattr(module, "load_best_model", load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        module.evaluate_checkpoint("missing", device="cuda")
    load.assert_not_called()


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], None),
        (["--hellaswag"], True),
        (["--no-hellaswag"], False),
        (["--hellaswag", "--no-hellaswag"], False),
        (["--no-hellaswag", "--hellaswag"], True),
    ],
)
def test_benchmark_boolean_last_flag_precedence(flags, expected):
    args = PARSERS["evaluate"].parse_args(["--checkpoint", "ckpt", *flags])
    assert args.hellaswag is expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hellaswag": False, "hellaswag_path": "he.jsonl"},
        {"hellaswag": False, "hellaswag_batch_size": 7},
        {"hellaswag": False, "hellaswag_max_examples": 0},
        {"hellaswag": False, "hellaswag_batching": "cross_example"},
        {"hellaswag": True},
    ],
)
def test_evaluation_effective_benchmark_validation(kwargs, monkeypatch):
    from decoderlab.config import TrainConfig

    module = importlib.import_module("decoderlab.evaluation.service")
    monkeypatch.setattr(
        module, "load_best_model", lambda *args: (None, TrainConfig(), None, None)
    )
    with pytest.raises(ValueError, match="conflicts|require|path"):
        module.evaluate_checkpoint("ckpt", **kwargs)


@pytest.mark.parametrize("iterations", [None, 2])
@pytest.mark.parametrize("batch_size", [None, 3])
@pytest.mark.parametrize("saved_batch_size", [None, 2])
def test_evaluation_dataset_and_batch_overrides_reach_loss(
    monkeypatch, iterations, batch_size, saved_batch_size
):
    from decoderlab.config import GPTConfig, TrainConfig

    module = importlib.import_module("decoderlab.evaluation.service")
    config = TrainConfig(
        tokens_path="old", batch_size=5, eval_iters=7, eval_batch_size=saved_batch_size
    )
    tokenizer = Mock(vocab_size=32)
    model = Mock()
    factory = Mock(return_value=model)
    model.to.return_value = model
    datasets = Mock(return_value=("train-data", "val-data"))
    loss = Mock(return_value={"val": 2.0})
    monkeypatch.setattr(
        module,
        "load_best_model",
        lambda *args: (GPTConfig(vocab_size=32), config, tokenizer, {"model": {}}),
    )
    monkeypatch.setattr(module, "DecoderLab", factory)
    monkeypatch.setattr(module, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(module, "build_datasets", datasets)
    monkeypatch.setattr(module, "estimate_loss", loss)
    assert module.evaluate_checkpoint(
        "ckpt",
        tokens_path="relocated",
        batch_size=batch_size,
        eval_iters=iterations,
        device="cpu",
    ) == {"val": 2.0}
    assert config.tokens_path == "relocated"
    loss.assert_called_once_with(
        model,
        "train-data",
        "val-data",
        7 if iterations is None else iterations,
        batch_size
        if batch_size is not None
        else (saved_batch_size if saved_batch_size is not None else 5),
        "cpu",
    )


def test_tokenizer_cli_new_flags_dispatch(monkeypatch):
    import sys

    import decoderlab.cli.train_tokenizer as module

    operation = Mock()
    monkeypatch.setattr(module, "train_tokenizer", operation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tokenizer",
            "--output",
            "out.json",
            "--vocab-size",
            "320",
            "--min-frequency",
            "3",
            "--revision",
            "commit-sha",
        ],
    )
    module.main()
    assert operation.call_args.kwargs["min_frequency"] == 3
    assert operation.call_args.kwargs["revision"] == "commit-sha"


def test_generation_cli_new_flags_dispatch(monkeypatch):
    import sys

    import decoderlab.cli.generate as module

    operation = Mock(return_value="hello")
    monkeypatch.setattr(module, "generate", operation)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--checkpoint",
            "ckpt",
            "--greedy",
            "--frequency-penalty",
            ".3",
            "--presence-penalty",
            "-.2",
            "--precision",
            "fp32",
        ],
    )
    module.main()
    values = operation.call_args.kwargs
    assert values["sampling"] is False
    assert values["frequency_penalty"] == 0.3 and values["presence_penalty"] == -0.2
    assert values["precision"] == "fp32"


def test_hellaswag_only_cli_forwards_flag(monkeypatch, capsys):
    import sys

    import decoderlab.cli.evaluate as module

    calls = []

    def evaluate(*args, **kwargs):
        calls.append(kwargs)
        return {"hellaswag_accuracy": 0.5}

    monkeypatch.setattr(module, "evaluate_checkpoint", evaluate)
    monkeypatch.setattr(
        sys, "argv", ["decoderlab-evaluate", "--checkpoint", "run", "--hellaswag-only"]
    )
    module.main()
    assert calls[0]["hellaswag_only"] is True
    assert json.loads(capsys.readouterr().out) == {"hellaswag_accuracy": 0.5}


def test_cli_batching_option_is_forwarded(monkeypatch, capsys):
    import sys

    from decoderlab.cli import evaluate

    seen = []
    monkeypatch.setattr(
        evaluate, "evaluate_checkpoint", lambda *a, **kw: seen.append(kw) or {}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decoderlab-evaluate",
            "--checkpoint",
            "unused",
            "--hellaswag-only",
            "--hellaswag-batching",
            "length_bucketed",
        ],
    )
    evaluate.main()
    assert json.loads(capsys.readouterr().out) == {}
    assert seen[0]["hellaswag_batching"] == "length_bucketed"
