"""Configuration and serialization for DecoderLab models and training."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _validate_runtime_options(config, *, overrides=False):
    for name in ("precision", "eval_precision"):
        value = getattr(config, name)
        if overrides and value is None:
            continue
        if value not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError(f"{name} must be auto, fp32, fp16 or bf16")
    for name in ("gradient_clip_norm", "status_interval_seconds"):
        value = getattr(config, name)
        if overrides and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")


@dataclass
class LRSchedulerConfig:
    """Learning-rate scheduler configuration."""

    type: str = "cosine"
    warmup_tokens: int = 200_000_000
    min_learning_rate: float = 3.0e-5

    def __post_init__(self):
        if self.type != "cosine":
            raise ValueError(
                f"Unsupported LR scheduler: {self.type!r}. Currently supported: cosine."
            )

        if self.warmup_tokens < 0:
            raise ValueError("warmup_tokens must be >= 0")

        if self.min_learning_rate < 0:
            raise ValueError("min_learning_rate must be >= 0")


@dataclass
class GPTConfig:
    """Everything the model architecture itself needs to know."""

    vocab_size: int
    block_size: int = 256
    n_embd: int = 192
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.0

    def __post_init__(self):
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")

        if self.block_size < 1:
            raise ValueError("block_size must be >= 1")

        if self.n_embd < 1:
            raise ValueError("n_embd must be >= 1")

        if self.n_head < 1:
            raise ValueError("n_head must be >= 1")

        if self.n_layer < 1:
            raise ValueError("n_layer must be >= 1")

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class SamplingConfig:
    """Training sequence selection; shuffle applies only to epoch mode."""

    strategy: str = "epoch"
    shuffle: bool = True
    seed: int | None = None

    def __post_init__(self):
        if self.strategy not in {"epoch", "random"}:
            raise ValueError("sampling.strategy must be epoch or random")
        if not isinstance(self.shuffle, bool):
            raise TypeError("sampling.shuffle must be a boolean")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("sampling.seed must be a nonnegative integer")


@dataclass
class HellaSwagConfig:
    """Optional offline benchmark; zero max_examples selects the complete file."""

    enabled: bool = False
    path: str | None = None
    interval_tokens: int = 65536
    max_examples: int = 256
    batch_size: int = 4
    batching: str = "per_example"

    def __post_init__(self):
        if self.batching not in {"per_example", "cross_example", "length_bucketed"}:
            raise ValueError(
                "hellaswag.batching must be per_example, cross_example or length_bucketed"
            )
        if type(self.enabled) is not bool:
            raise ValueError("hellaswag.enabled must be a boolean")
        if self.enabled and (not isinstance(self.path, str) or not self.path.strip()):
            raise ValueError("evaluation.hellaswag.path is required when enabled")
        for key, minimum in (
            ("interval_tokens", 1),
            ("max_examples", 0),
            ("batch_size", 1),
        ):
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"hellaswag.{key} must be an integer >= {minimum}")


@dataclass
class HellaSwagOverrides:
    """Omitted resume overrides retain checkpoint settings."""

    enabled: bool | None = None
    path: str | None = None
    interval_tokens: int | None = None
    max_examples: int | None = None
    batch_size: int | None = None
    batching: str | None = None


@dataclass
class TrainConfig:
    """Configuration for one training session."""

    # ---------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------

    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    hellaswag: HellaSwagConfig = field(default_factory=HellaSwagConfig)

    tokenizer_path: str = "tokenizers/bpe_1024.json"
    prefetch_batches: int = 0
    preload: bool = False
    preload_workers: int = 4
    tokens_path: str = "data/tokens.bin"
    out_dir: str = "checkpoints"

    # ---------------------------------------------------------------
    # Optimization
    # ---------------------------------------------------------------
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    learning_rate: float = 3e-4
    gradient_clip_norm: float = 1.0
    status_interval_seconds: float = 5.0
    precision: str = "auto"
    eval_precision: str = "fp32"

    weight_decay: float = 1e-1
    betas: tuple[float, float] = (0.9, 0.95)

    # ---------------------------------------------------------------
    # Training session
    # ---------------------------------------------------------------

    train_tokens: int = 3000

    # ---------------------------------------------------------------
    # Batch / evaluation / checkpointing
    # ---------------------------------------------------------------

    batch_size: int = 64
    gradient_accumulation_steps: int = 1

    eval_tokens: int = 500
    eval_iters: int = 100
    eval_batch_size: int | None = None
    checkpoint_tokens: int = 500
    val_fraction: float = 0.1

    # ---------------------------------------------------------------
    # Performance instrumentation
    # ---------------------------------------------------------------
    profile_performance: bool = False
    throughput_warmup_tokens: int = 50
    throughput_interval_tokens: int = 100

    # ---------------------------------------------------------------
    # Reproducibility
    # ---------------------------------------------------------------

    seed: int = 1337

    # ---------------------------------------------------------------
    # Runtime
    # ---------------------------------------------------------------

    device: str = "auto"  # "auto" | "cuda" | "cpu"
    compile: bool = False
    compile_mode: str = "default"

    def __post_init__(self):
        _validate_runtime_options(self)
        if type(self.prefetch_batches) is not int or self.prefetch_batches < 0:
            raise ValueError("prefetch_batches must be a nonnegative integer")
        if type(self.preload_workers) is not int or self.preload_workers < 1:
            raise ValueError("preload_workers must be a positive integer")
        if type(self.preload) is not bool:
            raise TypeError("preload must be a boolean")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.sampling.seed is None:
            self.sampling.seed = self.seed
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")

        if self.train_tokens < 1:
            raise ValueError("train_tokens must be >= 1")

        if self.eval_tokens < 1:
            raise ValueError("eval_tokens must be >= 1")

        if self.eval_iters < 1:
            raise ValueError("eval_iters must be >= 1")
        if self.eval_batch_size is not None and (
            type(self.eval_batch_size) is not int or self.eval_batch_size < 1
        ):
            raise ValueError("eval_batch_size must be a positive integer or None")

        if self.checkpoint_tokens < 1:
            raise ValueError("checkpoint_tokens must be >= 1")

        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be > 0 and < 1")

        if self.throughput_warmup_tokens < 0:
            raise ValueError("throughput_warmup_tokens must be >= 0")

        if self.throughput_interval_tokens < 1:
            raise ValueError("throughput_interval_tokens must be >= 1")

        if type(self.device) is not str or self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError(
                f"Unknown device: {self.device!r}. Expected auto | cuda | cpu."
            )

        if self.compile_mode not in {
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        }:
            raise ValueError(
                f"Unknown compile mode: {self.compile_mode!r}. "
                "default | reduce-overhead | max-autotune | max-autotune-no-cudagraphs"
            )


@dataclass
class LRResumeConfig:
    reset: bool = False

    learning_rate: float | None = None

    warmup_tokens: int | None = None

    min_learning_rate: float | None = None

    def __post_init__(self):
        if self.learning_rate is not None and self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")

        if self.warmup_tokens is not None and self.warmup_tokens < 0:
            raise ValueError("warmup_tokens must be >= 0")

        if self.min_learning_rate is not None and self.min_learning_rate < 0:
            raise ValueError("min_learning_rate must be >= 0")


@dataclass
class ResumeConfig:
    checkpoint_dir: str
    device: str | None
    train_tokens: int

    lr_scheduler: LRResumeConfig = field(default_factory=LRResumeConfig)

    hellaswag: HellaSwagOverrides = field(default_factory=HellaSwagOverrides)
    compile: bool | None = None
    compile_mode: str | None = None
    tokens_path: str | None = None
    prefetch_batches: int | None = None
    preload: bool | None = None
    preload_workers: int | None = None
    gradient_clip_norm: float | None = None
    status_interval_seconds: float | None = None
    precision: str | None = None
    eval_precision: str | None = None
    eval_iters: int | None = None
    eval_batch_size: int | None = None

    def __post_init__(self):
        _validate_runtime_options(self, overrides=True)
        if self.device is not None and (
            type(self.device) is not str or self.device not in {"auto", "cuda", "cpu"}
        ):
            raise ValueError(
                f"Unknown device: {self.device!r}. Expected auto | cuda | cpu."
            )
        for name in ("eval_iters", "eval_batch_size"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.prefetch_batches is not None and (
            type(self.prefetch_batches) is not int or self.prefetch_batches < 0
        ):
            raise ValueError("prefetch_batches must be a nonnegative integer")
        if self.preload_workers is not None and (
            type(self.preload_workers) is not int or self.preload_workers < 1
        ):
            raise ValueError("preload_workers must be a positive integer")
        if self.preload is not None and type(self.preload) is not bool:
            raise TypeError("preload must be a boolean or None")
        if not self.checkpoint_dir:
            raise ValueError("checkpoint_dir must not be empty")

        if self.train_tokens < 1:
            raise ValueError("train_tokens must be >= 1")


def _load_train_config(data: dict) -> TrainConfig:
    data = dict(data)
    benchmark_data = data.pop("hellaswag", None)
    if benchmark_data is not None:
        data["hellaswag"] = HellaSwagConfig(**benchmark_data)
    sampling_data = data.pop("sampling", None)
    if sampling_data is not None:
        data["sampling"] = SamplingConfig(**sampling_data)
    scheduler_data = data.pop("lr_scheduler", None)

    if scheduler_data is not None:
        data["lr_scheduler"] = LRSchedulerConfig(**scheduler_data)

    return TrainConfig(**data)


def _load_resume_config(data: dict) -> ResumeConfig:
    data = dict(data)
    benchmark_data = data.pop("hellaswag", None)
    if benchmark_data is not None:
        data["hellaswag"] = HellaSwagOverrides(**benchmark_data)
    scheduler_data = data.pop("lr_scheduler", None)

    if scheduler_data is not None:
        data["lr_scheduler"] = LRResumeConfig(**scheduler_data)

    return ResumeConfig(**data)


def load_yaml_config(path: str | Path) -> dict:
    class UniqueKeyLoader(yaml.SafeLoader):
        """Reject duplicate keys instead of silently discarding an earlier value."""

    def unique_mapping(loader, node):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str):
                raise TypeError("Configuration keys must be strings")
            if key in mapping:
                raise ValueError(f"Duplicate configuration key: {key}")
            mapping[key] = loader.construct_object(value_node)
        return mapping

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping
    )
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.load(f, Loader=UniqueKeyLoader)

    if payload is None:
        raise ValueError(f"Configuration file is empty: {path}")

    if not isinstance(payload, dict):
        raise TypeError(f"Expected a YAML mapping in configuration file: {path}")

    return payload


def save_config(
    gpt_config: GPTConfig,
    train_config: TrainConfig,
    path: str | Path,
    *,
    resolved_device: str | None = None,
) -> None:
    from .config_schema import resolved_training_payload

    payload = resolved_training_payload(gpt_config, train_config)
    if resolved_device is not None:
        payload["resolved"]["device"] = resolved_device
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def load_config(
    path: str | Path,
) -> tuple[
    GPTConfig | None,
    TrainConfig | None,
    ResumeConfig | None,
]:
    payload = load_yaml_config(path)
    if "task" in payload:
        from .config_schema import training_configs

        return training_configs(payload)
    unknown = set(payload) - {"gpt", "train", "resume"}
    if unknown:
        raise ValueError(
            f"Unknown legacy configuration field: {min(unknown, key=str)}; grouped configs require task"
        )

    # --------------------------------------------------------
    # GPT
    # --------------------------------------------------------

    gpt_config = None

    if payload.get("gpt") is not None:
        gpt_config = GPTConfig(**payload["gpt"])

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    train_config = None

    if payload.get("train") is not None:
        train_config = _load_train_config(payload["train"])

    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    resume_config = None

    if payload.get("resume") is not None:
        resume_config = _load_resume_config(payload["resume"])

    return (
        gpt_config,
        train_config,
        resume_config,
    )


def load_checkpoint_config(
    path: str | Path,
) -> tuple[GPTConfig, TrainConfig]:
    payload = load_yaml_config(path)
    if "task" in payload:
        from .config_schema import portable_device, training_configs

        # Older resumed DDP runs saved cuda:LOCAL_RANK in the runtime setting.
        runtime = payload.get("runtime")
        if isinstance(runtime, dict) and "device" in runtime:
            runtime["device"] = portable_device(runtime["device"])
        model, training, resume = training_configs(payload)
        if (
            model is None
            or training is None
            or resume is not None
            or "resolved" not in payload
        ):
            raise ValueError("Checkpoint config requires resolved training metadata")
        return model, training

    gpt_config = GPTConfig(**payload["gpt"])
    train_data = dict(payload["train"])
    from .config_schema import portable_device

    if "device" in train_data:
        train_data["device"] = portable_device(train_data["device"])
    train_data.setdefault("sampling", {"strategy": "random"})
    train_config = _load_train_config(train_data)

    return gpt_config, train_config
