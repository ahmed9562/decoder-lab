"""Strict Pydantic models for user-authored YAML configuration files."""

from __future__ import annotations

import math
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)


def _number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("must be a number; use a literal YAML value, no expressions")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("must be finite")
    return result


def _nonempty(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    return value


def _not_null(value: Any) -> Any:
    if value is None:
        raise ValueError(
            "cannot be null; omit it to use the default or retain the saved value"
        )
    return value


Number = Annotated[float, BeforeValidator(_number)]
Dropout = Annotated[Number, Field(lt=1)]
Beta = Annotated[Number, Field(ge=0, lt=1)]
NonEmptyString = Annotated[str, AfterValidator(_nonempty)]
OptionalString = Annotated[str | None, BeforeValidator(_not_null)]
OptionalInteger = Annotated[int | None, BeforeValidator(_not_null)]
OptionalNumber = Annotated[Number | None, BeforeValidator(_not_null)]
OptionalBoolean = Annotated[bool | None, BeforeValidator(_not_null)]

Precision = Literal["auto", "fp32", "fp16", "bf16"]
Device = Literal["auto", "cpu", "cuda"]
CompileMode = Literal[
    "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"
]
HellaSwagBatching = Literal["per_example", "cross_example", "length_bucketed"]


def field(
    description: str,
    default: Any = ...,
    *,
    minimum: int | float | None = None,
    example: Any = ...,
) -> Any:
    kwargs: dict[str, Any] = {"description": description}
    if minimum is not None:
        kwargs["ge"] = minimum
    if example is not ...:
        kwargs["examples"] = [example]
    if default is None:
        kwargs["validate_default"] = False
    return Field(default, **kwargs)


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        validate_default=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_nulls(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        for name, item in value.items():
            field_info = cls.model_fields.get(name)
            if item is None and field_info is not None:
                annotation = field_info.annotation
                while get_origin(annotation) is Annotated:
                    annotation = get_args(annotation)[0]
                if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                    continue
                if get_origin(annotation) in (Union, types.UnionType):
                    nested = [
                        item for item in get_args(annotation) if item is not type(None)
                    ]
                    if (
                        len(nested) == 1
                        and isinstance(nested[0], type)
                        and issubclass(nested[0], BaseModel)
                    ):
                        continue
                raise ValueError(
                    f"{name} cannot be null; omit it to use the default or retain "
                    "the saved value"
                )
        return value


class SamplingFileConfig(ConfigModel):
    strategy: Literal["epoch", "random"] = field(
        "epoch visits every sequence before repeating; random samples windows with "
        "replacement. Both use training.seed.",
        "epoch",
    )
    shuffle: bool = field(
        "ONLY WHEN strategy is epoch. Shuffle the sequence order each epoch.", True
    )


class TrainDataFileConfig(ConfigModel):
    tokenizer_path: NonEmptyString = field(
        "Existing tokenizer JSON matching the prepared shards.",
        example="data/tokenizer.json",
    )
    shards_dir: NonEmptyString = field(
        "Existing prepared directory containing train/ and validation/; no "
        "preprocessing occurs during training.",
        example="data/fineweb",
    )
    prefetch_batches: int = field(
        "Background CPU queue capacity in microbatches per process. 0 disables; "
        "try 8 with preload false to bound RAM. Data prep timing measures consumer "
        "wait with this enabled.",
        0,
        minimum=0,
    )
    preload: bool = field(
        "Load both train and validation token shards fully into RAM at startup. "
        "False uses memory mapping and OS caching. Each distributed process loads "
        "its own copy; allow RAM for training and the OS too.",
        False,
    )
    preload_workers: int = field(
        "Concurrent shard reads when preload is true; capped at shard count. 1 "
        "reads serially (may suit HDDs); 4 can help SSDs. No effect with memory "
        "mapping.",
        4,
        minimum=1,
    )
    sampling: SamplingFileConfig = Field(default_factory=SamplingFileConfig)


class ModelFileConfig(ConfigModel):
    block_size: int = field(
        "Context length in tokens. Prepared split must be longer than this.",
        256,
        minimum=1,
    )
    embedding_dim: int = field(
        "Embedding width; must be divisible by heads.", 192, minimum=1
    )
    heads: int = field("Attention heads per layer.", 6, minimum=1)
    layers: int = field("Transformer block count.", 6, minimum=1)
    dropout: Dropout = field("Dropout probability in [0, 1).", 0.0, minimum=0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> ModelFileConfig:
        if self.embedding_dim % self.heads:
            raise ValueError(
                f"model.embedding_dim ({self.embedding_dim}) must be divisible "
                f"by model.heads ({self.heads})"
            )
        if self.dropout >= 1:
            raise ValueError("model.dropout must be in [0, 1)")
        return self


class TrainingFileConfig(ConfigModel):
    total_tokens: int = field(
        "Total token target; whole optimizer steps can round this upward. Literal "
        "integer, no expressions.",
        minimum=1,
        example=1638400,
    )
    batch_size: int = field("Sequences per microbatch per process.", 64, minimum=1)
    gradient_accumulation_steps: int = field(
        "Microbatches per optimizer update.", 1, minimum=1
    )
    seed: int = field(
        "Shared seed for model initialization, dropout and both sampling strategies; "
        "ranks use deterministic offsets for model RNG.",
        1337,
        minimum=0,
    )


class OptimizerFileConfig(ConfigModel):
    gradient_clip_norm: Number = field(
        "Global gradient norm limit; 0 disables clipping.", 1.0, minimum=0
    )
    learning_rate: Number = field(
        "AdamW base learning rate; positive.", 0.0003, minimum=1e-30
    )
    weight_decay: Number = field("AdamW weight decay.", 0.1, minimum=0)
    betas: Annotated[list[Beta], Field(min_length=2, max_length=2)] = field(
        "Two AdamW decay coefficients, each in [0, 1).", [0.9, 0.95]
    )

    @model_validator(mode="after")
    def validate_betas(self) -> OptimizerFileConfig:
        if len(self.betas) != 2 or any(not 0 <= value < 1 for value in self.betas):
            raise ValueError("optimizer.betas must contain two numbers in [0, 1)")
        return self


class SchedulerFileConfig(ConfigModel):
    type: Literal["cosine"] = field("Learning-rate schedule.", "cosine")
    warmup_tokens: int = field(
        "Warmup budget in tokens; 0 disables warmup.", 200_000_000, minimum=0
    )
    min_learning_rate: Number = field(
        "Minimum learning rate; cannot exceed the base rate.", 3e-5, minimum=0
    )


class HellaSwagFileConfig(ConfigModel):
    enabled: bool = field(
        "Enable separate zero-shot HellaSwag evaluation; best checkpoint still "
        "uses validation loss.",
        False,
    )
    path: OptionalString = field(
        "ONLY WHEN enabled; REQUIRED in that case. Local labeled validation JSONL; "
        "download separately, see docs/GUIDE.md.",
        None,
        example="data/hellaswag/hellaswag_val.jsonl",
    )
    interval_tokens: int = field(
        "ONLY WHEN enabled. Independent benchmark interval in training tokens; "
        "also runs at completion.",
        65536,
        minimum=1,
    )
    batching: HellaSwagBatching = field(
        "ONLY WHEN enabled. Candidate grouping; length_bucketed pools and sorts "
        "windows per rank. Batch size counts windows, not questions.",
        "per_example",
    )
    max_examples: int = field(
        "ONLY WHEN enabled. Evaluate the same first N examples each time; 0 means "
        "the complete file.",
        256,
        minimum=0,
    )
    batch_size: int = field(
        "ONLY WHEN enabled. Model scoring windows per forward pass; independent "
        "of training batch size.",
        4,
        minimum=1,
    )


class EvaluationFileConfig(ConfigModel):
    precision: Precision = field(
        "Loss and HellaSwag evaluation precision; independent of training precision.",
        "fp32",
    )
    interval_tokens: int = field(
        "Evaluate at this token interval and at completion.", 500, minimum=1
    )
    iterations: int = field(
        "Evaluation iterations per split per process; each processes one batch. "
        "Not necessarily a full dataset pass.",
        100,
        minimum=1,
    )
    batch_size: OptionalInteger = field(
        "Sequences per evaluation batch per process. Omit to use training.batch_size. "
        "Evaluated sequence slots per split equal batch_size times iterations.",
        None,
        minimum=1,
        example=4,
    )
    hellaswag: HellaSwagFileConfig = Field(default_factory=HellaSwagFileConfig)


class CheckpointFileConfig(ConfigModel):
    directory: NonEmptyString = field(
        "Output directory for latest/best checkpoints, resolved config and logs. "
        "Use a new directory for a new experiment.",
        example="runs/pretrain",
    )
    interval_tokens: int = field(
        "Full checkpoint interval in tokens; also saved at completion.", 500, minimum=1
    )


class CompileFileConfig(ConfigModel):
    enabled: bool = field("Enable optional PyTorch compilation.", False)
    mode: CompileMode = field(
        "ONLY WHEN enabled is true. PyTorch compilation mode.", "default"
    )


class RuntimeFileConfig(ConfigModel):
    precision: Precision = field(
        "Training precision. auto preserves CUDA fp16 / CPU fp32. Explicit fp16/bf16 "
        "require CUDA; bf16 also requires hardware support.",
        "auto",
    )
    device: Device = field(
        "auto uses CUDA when available, otherwise CPU. Precision is controlled "
        "separately by runtime.precision.",
        "auto",
    )
    compile: CompileFileConfig = Field(default_factory=CompileFileConfig)


class MonitoringFileConfig(ConfigModel):
    status_interval_seconds: Number = field(
        "Dashboard refresh interval in seconds; 0 refreshes every step.", 5.0, minimum=0
    )
    profiling: bool = field(
        "Enable detailed timing instrumentation; adds measurement overhead.", False
    )
    warmup_tokens: int = field(
        "Performance measurement warmup in tokens.", 50, minimum=0
    )
    interval_tokens: int = field(
        "Performance report interval in tokens.", 100, minimum=1
    )


class ResolvedFileConfig(ConfigModel):
    vocab_size: int = field("Resolved tokenizer vocabulary size.", minimum=1)
    sampling_seed: int = field("Resolved sampling seed.", minimum=0)
    compile_mode: CompileMode = field("Resolved compilation mode.", "default")
    device: OptionalString = field("Resolved execution device.", None)
    hellaswag: Annotated[dict[str, Any] | None, BeforeValidator(_not_null)] = field(
        "Resolved HellaSwag settings.", None
    )


class TrainFileConfig(ConfigModel):
    task: Literal["train"]
    data: TrainDataFileConfig
    model: ModelFileConfig = Field(default_factory=ModelFileConfig)
    training: TrainingFileConfig
    optimizer: OptimizerFileConfig = Field(default_factory=OptimizerFileConfig)
    scheduler: SchedulerFileConfig = Field(default_factory=SchedulerFileConfig)
    evaluation: EvaluationFileConfig = Field(default_factory=EvaluationFileConfig)
    checkpoint: CheckpointFileConfig
    runtime: RuntimeFileConfig = Field(default_factory=RuntimeFileConfig)
    monitoring: MonitoringFileConfig = Field(default_factory=MonitoringFileConfig)
    resolved: Annotated[ResolvedFileConfig | None, BeforeValidator(_not_null)] = Field(
        None, validate_default=False
    )

    @model_validator(mode="after")
    def validate_conditions(self) -> TrainFileConfig:
        if self.evaluation.hellaswag.enabled and not self.evaluation.hellaswag.path:
            raise ValueError(
                "Missing required configuration: evaluation.hellaswag.path"
            )
        if (
            not self.evaluation.hellaswag.enabled
            and self.evaluation.hellaswag.model_fields_set - {"enabled"}
        ):
            raise ValueError("evaluation.hellaswag options require enabled: true")
        if (
            self.data.sampling.strategy == "random"
            and "shuffle" in self.data.sampling.model_fields_set
        ):
            raise ValueError("data.sampling.shuffle applies only to epoch strategy")
        if (
            not self.runtime.compile.enabled
            and "mode" in self.runtime.compile.model_fields_set
        ):
            raise ValueError("runtime.compile.mode requires enabled: true")
        if self.scheduler.min_learning_rate > self.optimizer.learning_rate:
            raise ValueError(
                "scheduler.min_learning_rate cannot exceed optimizer.learning_rate"
            )
        return self


class ResumeTargetFileConfig(ConfigModel):
    checkpoint_dir: NonEmptyString = field(
        "Existing directory containing latest.pt, config.yaml and tokenizer.json.",
        example="runs/pretrain",
    )
    total_tokens: int = field(
        "Total target INCLUDING previously processed tokens; not additional tokens.",
        minimum=1,
        example=4915200,
    )


class ResumeDataFileConfig(ConfigModel):
    shards_dir: OptionalString = field(
        "Override relocated prepared data; omit to retain checkpoint path and dataset.",
        None,
        example="data/fineweb",
    )
    prefetch_batches: OptionalInteger = field(
        "Override CPU microbatch queue capacity; 0 disables, omitted retains "
        "checkpoint value.",
        None,
        minimum=0,
        example=8,
    )
    preload: OptionalBoolean = field(
        "Override RAM preloading; omit to retain checkpoint setting. Each process "
        "loads both splits into its own RAM.",
        None,
        example=True,
    )
    preload_workers: OptionalInteger = field(
        "Override concurrent RAM preload reads; omit to retain saved setting. Only "
        "used with preloading.",
        None,
        minimum=1,
        example=4,
    )


class ResumeOptimizerFileConfig(ConfigModel):
    gradient_clip_norm: OptionalNumber = field(
        "Override clipping threshold; 0 disables, omitted retains saved setting.",
        None,
        minimum=0,
        example=1.0,
    )


class ResumeMonitoringFileConfig(ConfigModel):
    status_interval_seconds: OptionalNumber = field(
        "Override dashboard interval; 0 refreshes every step, omitted retains saved setting.",
        None,
        minimum=0,
        example=5.0,
    )


class ResumeCompileFileConfig(ConfigModel):
    enabled: OptionalBoolean = field(
        "Override compilation; omitted means retain saved setting, including true.",
        None,
        example=False,
    )
    mode: Annotated[CompileMode | None, BeforeValidator(_not_null)] = field(
        "ONLY WHEN effective compilation is enabled. Omit to keep saved mode.",
        None,
        example="default",
    )


class ResumeRuntimeFileConfig(ConfigModel):
    precision: Annotated[Precision | None, BeforeValidator(_not_null)] = field(
        "Override training precision; omitted retains saved setting.",
        None,
        example="auto",
    )
    device: Annotated[Device | None, BeforeValidator(_not_null)] = field(
        "Override device; omit to retain checkpoint setting.",
        None,
        example="cpu",
    )
    compile: ResumeCompileFileConfig = Field(default_factory=ResumeCompileFileConfig)


class ResumeHellaSwagFileConfig(ConfigModel):
    enabled: OptionalBoolean = field(
        "Override HellaSwag enable/disable setting; omitted retains checkpoint value.",
        None,
        example=False,
    )
    path: OptionalString = field(
        "Override relocated labeled validation JSONL. Used when effective "
        "HellaSwag setting is enabled.",
        None,
        example="data/hellaswag/hellaswag_val.jsonl",
    )
    interval_tokens: OptionalInteger = field(
        "Override benchmark interval in tokens; used when effectively enabled.",
        None,
        minimum=1,
        example=65536,
    )
    batching: Annotated[HellaSwagBatching | None, BeforeValidator(_not_null)] = field(
        "Override candidate grouping; omitted retains checkpoint value.",
        None,
        example="length_bucketed",
    )
    max_examples: OptionalInteger = field(
        "Override example limit; 0 means full file. Used when effectively enabled.",
        None,
        minimum=0,
        example=256,
    )
    batch_size: OptionalInteger = field(
        "Override model scoring windows per batch; used when effectively enabled.",
        None,
        minimum=1,
        example=4,
    )


class ResumeEvaluationFileConfig(ConfigModel):
    precision: Annotated[Precision | None, BeforeValidator(_not_null)] = field(
        "Override loss/HellaSwag evaluation precision; omitted retains saved setting.",
        None,
        example="fp32",
    )
    iterations: OptionalInteger = field(
        "Override evaluation iterations per split per process; omit to retain saved value.",
        None,
        minimum=1,
        example=100,
    )
    batch_size: OptionalInteger = field(
        "Override loss evaluation batch size per process; omit to retain saved "
        "setting, including its training-batch fallback.",
        None,
        minimum=1,
        example=4,
    )
    hellaswag: ResumeHellaSwagFileConfig = Field(
        default_factory=ResumeHellaSwagFileConfig
    )


class ResumeSchedulerFileConfig(ConfigModel):
    reset: bool = field(
        "Restart schedule over remaining tokens when true; otherwise keep saved progress.",
        False,
    )
    learning_rate: OptionalNumber = field(
        "Override base rate; omit to retain saved value.",
        None,
        minimum=1e-30,
        example=0.0001,
    )
    warmup_tokens: OptionalInteger = field(
        "Override warmup; omitted with reset uses saved warmup, otherwise saved scheduler progress.",
        None,
        minimum=0,
        example=0,
    )
    min_learning_rate: OptionalNumber = field(
        "Override minimum rate; omit to retain saved value.",
        None,
        minimum=0,
        example=0.00001,
    )


class ResumeFileConfig(ConfigModel):
    task: Literal["resume"]
    resume: ResumeTargetFileConfig
    data: ResumeDataFileConfig = Field(default_factory=ResumeDataFileConfig)
    optimizer: ResumeOptimizerFileConfig = Field(
        default_factory=ResumeOptimizerFileConfig
    )
    monitoring: ResumeMonitoringFileConfig = Field(
        default_factory=ResumeMonitoringFileConfig
    )
    runtime: ResumeRuntimeFileConfig = Field(default_factory=ResumeRuntimeFileConfig)
    evaluation: ResumeEvaluationFileConfig = Field(
        default_factory=ResumeEvaluationFileConfig
    )
    scheduler: ResumeSchedulerFileConfig = Field(
        default_factory=ResumeSchedulerFileConfig
    )

    @model_validator(mode="after")
    def validate_conditions(self) -> ResumeFileConfig:
        if (
            self.evaluation.hellaswag.enabled is False
            and self.evaluation.hellaswag.model_fields_set - {"enabled"}
        ):
            raise ValueError("evaluation.hellaswag options require enabled: true")
        if (
            self.runtime.compile.enabled is False
            and self.runtime.compile.mode is not None
        ):
            raise ValueError("runtime.compile.mode requires enabled compilation")
        return self


class SourceFileConfig(ConfigModel):
    type: Literal["fineweb", "local"] = field(
        "Source type. Local files have one document per nonempty TXT line or JSONL text field.",
        "fineweb",
    )
    path: OptionalString = field(
        "ONLY WHEN type is local; REQUIRED in that case. Existing .txt or .jsonl file.",
        None,
        example="corpus.txt",
    )
    dataset_config: OptionalString = field(
        "ONLY WHEN type is fineweb. FineWeb-Edu dataset configuration.",
        "sample-10BT",
    )
    revision: OptionalString = field(
        "ONLY WHEN type is fineweb. Hub commit or revision; omit for the current Hub default.",
        None,
        example="main",
    )
    max_documents: OptionalInteger = field(
        "Maximum documents. Choose this or max_tokens, not both; omit for no limit.",
        None,
        minimum=1,
        example=10000,
    )
    max_tokens: OptionalInteger = field(
        "Token budget. Choose this or max_documents, not both; omit for no limit.",
        None,
        minimum=1,
        example=1000000,
    )


class PrepareSourceFileConfig(ConfigModel):
    type: Literal["fineweb", "local"] = field(
        "Source type. Local files have one document per nonempty TXT line or JSONL text field.",
        "fineweb",
    )
    path: OptionalString = field(
        "ONLY WHEN type is local; REQUIRED in that case. Existing .txt or .jsonl file.",
        None,
        example="corpus.txt",
    )
    dataset_config: OptionalString = field(
        "ONLY WHEN type is fineweb. FineWeb-Edu dataset configuration.",
        "sample-10BT",
    )
    revision: OptionalString = field(
        "ONLY WHEN type is fineweb. Hub commit or revision; omit for the current Hub default.",
        None,
        example="main",
    )
    split: OptionalString = field(
        "ONLY WHEN type is fineweb. Source dataset split, not the output validation split.",
        "train",
    )
    max_documents: OptionalInteger = field(
        "Maximum documents. Choose this or max_tokens, not both; omit for no limit.",
        None,
        minimum=1,
        example=10000,
    )
    max_tokens: OptionalInteger = field(
        "Token budget. Choose this or max_documents, not both; omit for no limit.",
        None,
        minimum=1,
        example=1000000,
    )


class TokenizerFileSettings(ConfigModel):
    min_frequency: int = field("Minimum BPE pair frequency for a merge.", 1, minimum=1)
    vocab_size: int = field(
        "Target fast BPE vocabulary including 7 reserved tokens; learned vocabulary may be smaller.",
        minimum=7,
        example=8192,
    )


class TokenizerOutputFileConfig(ConfigModel):
    tokenizer_path: NonEmptyString = field(
        "Output tokenizer JSON. Parent folders are created; existing file can be overwritten.",
        example="data/tokenizer.json",
    )


class TokenizerFileConfig(ConfigModel):
    task: Literal["tokenizer"]
    source: SourceFileConfig = Field(default_factory=SourceFileConfig)
    tokenizer: TokenizerFileSettings
    output: TokenizerOutputFileConfig

    @model_validator(mode="after")
    def validate_source(self) -> TokenizerFileConfig:
        _validate_source(self.source, self.source.model_fields_set, tokenizer=True)
        return self


class PreparationDataFileConfig(ConfigModel):
    tokenizer_path: NonEmptyString = field(
        "Existing trained fast BPE tokenizer JSON.", example="data/tokenizer.json"
    )


class PreparationOutputFileConfig(ConfigModel):
    directory: NonEmptyString = field(
        "New shard directory; must NOT already exist.", example="data/fineweb"
    )


class PreparationSettingsFileConfig(ConfigModel):
    validation_every: int = field(
        "Every Nth document goes to validation; remaining documents go to training. "
        "Both splits must be nonempty.",
        100,
        minimum=2,
    )
    target_tokens_per_shard: int = field(
        "Shard target; whole documents may exceed it.", 100_000_000, minimum=1
    )
    dtype: Literal["uint16", "uint32"] = field(
        "Unsigned binary token format; vocabulary must fit.", "uint16"
    )
    batch_size: int = field(
        "Documents per tokenization batch; independent of training batch size.",
        256,
        minimum=1,
    )
    log_every: int = field("Progress interval in documents.", 1000, minimum=1)


class PrepareFileConfig(ConfigModel):
    task: Literal["prepare"]
    source: PrepareSourceFileConfig = Field(default_factory=PrepareSourceFileConfig)
    data: PreparationDataFileConfig
    output: PreparationOutputFileConfig
    preparation: PreparationSettingsFileConfig = Field(
        default_factory=PreparationSettingsFileConfig
    )

    @model_validator(mode="after")
    def validate_source(self) -> PrepareFileConfig:
        _validate_source(self.source, self.source.model_fields_set, tokenizer=False)
        return self


def _validate_source(
    source: SourceFileConfig | PrepareSourceFileConfig,
    supplied: set[str],
    *,
    tokenizer: bool,
) -> None:
    if source.max_documents is not None and source.max_tokens is not None:
        raise ValueError("source: choose max_documents or max_tokens, not both")
    if source.type == "local":
        if source.path is None:
            raise ValueError(
                "Missing required configuration: source.path (source.type is local)"
            )
        for key in ("dataset_config", "split", "revision"):
            if key in supplied:
                raise ValueError(f"source.{key} applies only to fineweb")
        if tokenizer and source.max_tokens is not None:
            raise ValueError(
                "Local tokenizer training supports max_documents, not max_tokens"
            )
    elif "path" in supplied:
        raise ValueError("source.path applies only to local input")


TASK_MODELS = {
    "train": TrainFileConfig,
    "resume": ResumeFileConfig,
    "tokenizer": TokenizerFileConfig,
    "prepare": PrepareFileConfig,
}
