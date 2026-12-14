"""Pydantic-backed YAML validation, JSON Schema and user-facing templates."""

from __future__ import annotations

import json
import re
import textwrap
import types
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from .config import (
    GPTConfig,
    HellaSwagConfig,
    HellaSwagOverrides,
    LRResumeConfig,
    LRSchedulerConfig,
    ResumeConfig,
    SamplingConfig,
    TrainConfig,
    load_yaml_config,
)
from .config_models import (
    TASK_MODELS,
    PrepareFileConfig,
    ResumeFileConfig,
    TokenizerFileConfig,
    TrainFileConfig,
)

MISSING = object()


@dataclass(frozen=True)
class Option:
    """Template-rendering view of a Pydantic field."""

    type: type
    description: str
    default: Any = MISSING
    choices: tuple = ()
    minimum: int | float | None = None
    example: Any = None


def _unannotated(annotation: Any) -> Any:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _field_type(annotation: Any) -> Any:
    annotation = _unannotated(annotation)
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        options = [item for item in get_args(annotation) if item is not type(None)]
        if len(options) == 1:
            return _unannotated(options[0])
    return annotation


def _options(model: type[BaseModel], *, excluded: set[str] | None = None) -> dict:
    excluded = excluded or set()
    result = {}
    for name, info in model.model_fields.items():
        if name in excluded:
            continue
        annotation = _field_type(info.annotation)
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            result[name] = _options(annotation)
            continue

        origin = get_origin(annotation)
        choices = get_args(annotation) if origin is Literal else ()
        default = MISSING if info.is_required() else info.default
        minimum = next(
            (
                constraint.ge
                for constraint in info.metadata
                if getattr(constraint, "ge", None) is not None
            ),
            None,
        )
        examples = info.examples or []
        result[name] = Option(
            type=list if origin is list else annotation,
            description=info.description or "",
            default=default,
            choices=choices,
            minimum=minimum,
            example=examples[0] if examples else None,
        )
    return result


SCHEMAS = {
    "train": _options(TrainFileConfig, excluded={"task", "resolved"}),
    "resume": _options(ResumeFileConfig, excluded={"task"}),
    "tokenizer": _options(TokenizerFileConfig, excluded={"task"}),
    "prepare": _options(PrepareFileConfig, excluded={"task"}),
}

_CONFIG_ADAPTER = TypeAdapter(
    Annotated[
        Union[
            TrainFileConfig,
            ResumeFileConfig,
            TokenizerFileConfig,
            PrepareFileConfig,
        ],
        Field(discriminator="task"),
    ]
)


def _clean_json_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_clean_json_schema(item) for item in value]
    if not isinstance(value, dict):
        return value

    result = {key: _clean_json_schema(item) for key, item in value.items()}
    for source, target in (
        ("ge", "minimum"),
        ("gt", "exclusiveMinimum"),
        ("le", "maximum"),
        ("lt", "exclusiveMaximum"),
    ):
        if source in result:
            result[target] = result.pop(source)
    if result.get("default", MISSING) is None:
        result.pop("default", None)
    alternatives = result.get("anyOf")
    if isinstance(alternatives, list):
        alternatives = [
            item
            for item in alternatives
            if not (isinstance(item, dict) and item.get("type") == "null")
        ]
        if len(alternatives) == 1:
            result.pop("anyOf")
            for key, item in alternatives[0].items():
                result.setdefault(key, item)
        elif alternatives:
            result["anyOf"] = alternatives
    return result


def configuration_json_schema() -> dict[str, Any]:
    """Return the generated Draft 2020-12 schema for all supported YAML tasks."""
    schema = _CONFIG_ADAPTER.json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "DecoderLab configuration"
    return _clean_json_schema(schema)


def _validation_message(error: ValidationError) -> tuple[type[Exception], str]:
    issue = error.errors(include_url=False)[0]
    location = ".".join(str(part) for part in issue["loc"])
    error_type = issue["type"]
    context = issue.get("ctx", {})

    if error_type == "extra_forbidden":
        return ValueError, f"Unknown configuration field: {location}"
    if error_type == "missing":
        return ValueError, f"Missing required configuration: {location}"
    if error_type in {"model_type", "dict_type"}:
        return TypeError, f"{location or 'config'} must be a mapping"
    if error_type in {"int_type", "int_parsing"}:
        return ValueError, (
            f"{location} must be int; use a literal YAML value, no expressions"
        )
    if error_type in {"float_type", "float_parsing"}:
        return ValueError, (
            f"{location} must be float; use a literal YAML value, no expressions"
        )
    if error_type == "string_type":
        return ValueError, f"{location} must be str; use a literal YAML value"
    if error_type == "literal_error":
        expected = context.get("expected", "a supported value")
        return ValueError, f"{location} must be one of {expected}"
    if error_type == "greater_than_equal":
        return ValueError, f"{location} must be >= {context['ge']}"
    if error_type == "greater_than":
        return ValueError, f"{location} must be > {context['gt']}"
    if error_type == "less_than":
        return ValueError, f"{location} must be < {context['lt']}"
    if error_type in {"too_short", "too_long"}:
        return ValueError, f"{location} {issue['msg']}"
    if error_type in {"finite_number", "value_error"}:
        detail = context.get("error")
        if detail is not None:
            message = str(detail)
            if location and not message.startswith(location):
                message = f"{location} {message}"
            return ValueError, message

    return ValueError, issue["msg"]


def parse_payload(payload: Any) -> tuple[str, dict, dict | None]:
    if not isinstance(payload, dict):
        raise TypeError("config must be a mapping")
    task = payload.get("task")
    if not isinstance(task, str) or task not in TASK_MODELS:
        raise ValueError("task must be train, resume, tokenizer or prepare")
    if task != "train" and "resolved" in payload:
        raise ValueError(
            "resolved metadata is only supported for saved training configurations"
        )

    raw = dict(payload)
    evaluation = raw.get("evaluation")
    if task in {"train", "resume"} and isinstance(evaluation, dict):
        if "batches" in evaluation:
            if "iterations" in evaluation:
                raise ValueError(
                    "Use evaluation.iterations or legacy evaluation.batches, not both"
                )
            evaluation = dict(evaluation)
            evaluation["iterations"] = evaluation.pop("batches")
            raw["evaluation"] = evaluation

    model_type = TASK_MODELS[task]
    try:
        config = model_type.model_validate(raw)
    except ValidationError as error:
        exception_type, message = _validation_message(error)
        raise exception_type(message) from error

    resolved_model = config.resolved if isinstance(config, TrainFileConfig) else None
    result = config.model_dump(
        mode="python",
        exclude={"task", "resolved"}
        if isinstance(config, TrainFileConfig)
        else {"task"},
    )
    resolved = resolved_model.model_dump(mode="python") if resolved_model else None
    return task, result, resolved


def training_configs(payload):
    task, c, resolved = parse_payload(payload)
    if task == "resume":
        return (
            None,
            None,
            ResumeConfig(
                checkpoint_dir=c["resume"]["checkpoint_dir"],
                train_tokens=c["resume"]["total_tokens"],
                device=c["runtime"]["device"],
                compile=c["runtime"]["compile"]["enabled"],
                compile_mode=c["runtime"]["compile"]["mode"],
                tokens_path=c["data"]["shards_dir"],
                prefetch_batches=c["data"]["prefetch_batches"],
                preload=c["data"]["preload"],
                preload_workers=c["data"]["preload_workers"],
                lr_scheduler=LRResumeConfig(**c["scheduler"]),
                hellaswag=HellaSwagOverrides(**c["evaluation"]["hellaswag"]),
                gradient_clip_norm=c["optimizer"]["gradient_clip_norm"],
                status_interval_seconds=c["monitoring"]["status_interval_seconds"],
                precision=c["runtime"]["precision"],
                eval_precision=c["evaluation"]["precision"],
                eval_iters=c["evaluation"]["iterations"],
                eval_batch_size=c["evaluation"]["batch_size"],
            ),
        )
    if task != "train":
        raise ValueError("Training command expects task: train or task: resume")
    m = c["model"]
    model = GPTConfig(
        vocab_size=resolved["vocab_size"] if resolved else 1,
        block_size=m["block_size"],
        n_embd=m["embedding_dim"],
        n_head=m["heads"],
        n_layer=m["layers"],
        dropout=m["dropout"],
    )
    t = c["training"]
    seed = resolved["sampling_seed"] if resolved else t["seed"]
    train = TrainConfig(
        tokenizer_path=c["data"]["tokenizer_path"],
        tokens_path=c["data"]["shards_dir"],
        prefetch_batches=c["data"]["prefetch_batches"],
        preload=c["data"]["preload"],
        preload_workers=c["data"]["preload_workers"],
        out_dir=c["checkpoint"]["directory"],
        sampling=SamplingConfig(**c["data"]["sampling"], seed=seed),
        train_tokens=t["total_tokens"],
        batch_size=t["batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        seed=t["seed"],
        **c["optimizer"],
        lr_scheduler=LRSchedulerConfig(**c["scheduler"]),
        hellaswag=HellaSwagConfig(
            **(
                resolved["hellaswag"]
                if resolved and resolved["hellaswag"] is not None
                else c["evaluation"]["hellaswag"]
            )
        ),
        eval_tokens=c["evaluation"]["interval_tokens"],
        eval_iters=c["evaluation"]["iterations"],
        eval_batch_size=c["evaluation"]["batch_size"],
        checkpoint_tokens=c["checkpoint"]["interval_tokens"],
        precision=c["runtime"]["precision"],
        eval_precision=c["evaluation"]["precision"],
        status_interval_seconds=c["monitoring"]["status_interval_seconds"],
        device=c["runtime"]["device"],
        compile=c["runtime"]["compile"]["enabled"],
        compile_mode=resolved["compile_mode"]
        if resolved
        else c["runtime"]["compile"]["mode"],
        profile_performance=c["monitoring"]["profiling"],
        throughput_warmup_tokens=c["monitoring"]["warmup_tokens"],
        throughput_interval_tokens=c["monitoring"]["interval_tokens"],
    )
    return model, train, None


def preparation_options(path, expected_task):
    task, c, _ = parse_payload(load_yaml_config(path))
    if task != expected_task:
        raise ValueError(f"Expected task: {expected_task}, got {task}")
    source = c["source"]
    common = {
        "input_path": source["path"],
        "max_documents": source["max_documents"],
        "max_tokens": source["max_tokens"],
        "revision": source["revision"],
    }
    if task == "tokenizer":
        return dict(
            **common,
            output_path=c["output"]["tokenizer_path"],
            vocab_size=c["tokenizer"]["vocab_size"],
            min_frequency=c["tokenizer"]["min_frequency"],
            config=source["dataset_config"],
        )
    return dict(
        **common,
        tokenizer_path=c["data"]["tokenizer_path"],
        output_dir=c["output"]["directory"],
        dataset_config=source["dataset_config"],
        split=source["split"],
        **c["preparation"],
    )


def portable_device(device):
    """Keep rank-specific CUDA indices out of portable checkpoint settings."""
    if isinstance(device, str) and re.fullmatch(r"cuda:[0-9]+", device):
        return "cuda"
    return device


def resolved_training_payload(model, train):
    """Save grouped, effective settings, including inferred vocabulary metadata."""
    sampling = {"strategy": train.sampling.strategy}
    if train.sampling.strategy == "epoch":
        sampling["shuffle"] = train.sampling.shuffle
    compile_config = {"enabled": train.compile}
    if train.compile:
        compile_config["mode"] = train.compile_mode

    return {
        "task": "train",
        "data": {
            "tokenizer_path": train.tokenizer_path,
            "shards_dir": train.tokens_path,
            "prefetch_batches": train.prefetch_batches,
            "preload": train.preload,
            "preload_workers": train.preload_workers,
            "sampling": sampling,
        },
        "model": {
            "block_size": model.block_size,
            "embedding_dim": model.n_embd,
            "heads": model.n_head,
            "layers": model.n_layer,
            "dropout": model.dropout,
        },
        "training": {
            "total_tokens": train.train_tokens,
            "batch_size": train.batch_size,
            "gradient_accumulation_steps": train.gradient_accumulation_steps,
            "seed": train.seed,
        },
        "optimizer": {
            "learning_rate": train.learning_rate,
            "weight_decay": train.weight_decay,
            "gradient_clip_norm": train.gradient_clip_norm,
            "betas": list(train.betas),
        },
        "scheduler": {
            "type": train.lr_scheduler.type,
            "warmup_tokens": train.lr_scheduler.warmup_tokens,
            "min_learning_rate": train.lr_scheduler.min_learning_rate,
        },
        "evaluation": {
            "interval_tokens": train.eval_tokens,
            "iterations": train.eval_iters,
            "precision": train.eval_precision,
            **(
                {"batch_size": train.eval_batch_size}
                if train.eval_batch_size is not None
                else {}
            ),
            "hellaswag": (
                {
                    "enabled": True,
                    "path": train.hellaswag.path,
                    "interval_tokens": train.hellaswag.interval_tokens,
                    "max_examples": train.hellaswag.max_examples,
                    "batch_size": train.hellaswag.batch_size,
                    "batching": train.hellaswag.batching,
                }
                if train.hellaswag.enabled
                else {"enabled": False}
            ),
        },
        "checkpoint": {
            "directory": train.out_dir,
            "interval_tokens": train.checkpoint_tokens,
        },
        "runtime": {
            "device": portable_device(train.device),
            "compile": compile_config,
            "precision": train.precision,
        },
        "monitoring": {
            "profiling": train.profile_performance,
            "status_interval_seconds": train.status_interval_seconds,
            "warmup_tokens": train.throughput_warmup_tokens,
            "interval_tokens": train.throughput_interval_tokens,
        },
        "resolved": {
            "vocab_size": model.vocab_size,
            "sampling_seed": train.sampling.seed,
            "compile_mode": train.compile_mode,
            "hellaswag": asdict(train.hellaswag),
        },
    }


def render_template(task):
    """Generate commented templates from the Pydantic field metadata."""

    def literal(value):
        text = json.dumps(value)
        if type(value) is float and "e" in text and "." not in text.split("e")[0]:
            mantissa, exponent = text.split("e")
            text = mantissa + ".0e" + exponent
        return text

    def has_active(schema):
        return any(
            has_active(value) if isinstance(value, dict) else value.default is not None
            for value in schema.values()
        )

    def render(schema, depth=0, disabled=False, path=""):
        lines = []
        indent = "  " * depth
        for key, spec in schema.items():
            full_path = path + key
            if isinstance(spec, dict):
                inactive = disabled or not has_active(spec)
                lines.extend(
                    [
                        "",
                        indent + "##",
                        indent + "## " + key.replace("_", " ").title(),
                        indent + "##",
                    ]
                )
                lines.append(indent + ("# " if inactive else "") + key + ":")
                lines.extend(render(spec, depth + 1, inactive, full_path + "."))
                continue
            required = spec.default is MISSING
            label = (
                "REQUIRED; shown value is an example."
                if required
                else (
                    "OPTIONAL; omit to retain checkpoint value."
                    if task == "resume" and spec.default is None
                    else "OPTIONAL; default: no limit."
                    if spec.default is None and key.startswith("max_")
                    else "OPTIONAL; omitted by default."
                    if spec.default is None
                    else "OPTIONAL; default: " + json.dumps(spec.default) + "."
                )
            )
            description = spec.description
            if full_path == "source.max_tokens":
                description += (
                    " FineWeb source token_count budget, not learned BPE tokens."
                    if task == "tokenizer"
                    else " Actual encoded tokens across both outputs, including EOS; whole documents only."
                )
            lines.extend([indent + "##", indent + "## " + label])
            for line in textwrap.wrap(description, width=90 - len(indent)):
                lines.append(indent + "## " + line)
            if spec.choices:
                lines.append(
                    indent + "## Choices: " + " | ".join(str(v) for v in spec.choices)
                )
            if spec.minimum is not None:
                lines.append(indent + "## Minimum: " + str(spec.minimum))
            lines.append(indent + "##")
            inactive = (
                disabled
                or spec.default is None
                or full_path == "runtime.compile.mode"
                or (full_path.startswith("evaluation.hellaswag.") and key != "enabled")
            )
            value = spec.example if required or spec.default is None else spec.default
            lines.append(
                indent + ("# " if inactive else "") + key + ": " + literal(value)
            )
        return lines

    if task not in SCHEMAS:
        raise ValueError(f"Unknown configuration task: {task}")
    header = [
        "# yaml-language-server: $schema=../schemas/config.schema.json",
        "## DecoderLab " + task + " configuration",
        "## Documentation uses ## blocks. Single-# parameter lines are disabled examples.",
        "## Required values are examples: set them for your data/run.",
        "## Optional active values equal loader defaults; remove them to use those defaults.",
        "## Uncomment a disabled parent section AND its chosen parameter lines together.",
        "## ONLY WHEN fields must be removed/commented when their controlling value changes.",
        "## Omitted resume overrides retain saved settings; explicit null is rejected.",
        "## Paths are relative to the working directory, not this file.",
        "## Use literal values only. Expressions/interpolation are not supported.",
        "",
        "##",
        "## REQUIRED: command stage; this template is for " + task + ".",
        "## Choices: train | resume | tokenizer | prepare",
        "##",
        "task: " + task,
    ]
    return "\n".join(header + render(SCHEMAS[task])) + "\n"
