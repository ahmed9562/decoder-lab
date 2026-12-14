"""Explicit primary source ownership and assertion-reviewed interaction evidence."""

import ast
from pathlib import Path

from tests.categories import category_for

SOURCE_OWNERS = {
    "config_cli": (
        "__init__.py",
        "api.py",
        "cli/__init__.py",
        "cli/demo.py",
        "cli/evaluate.py",
        "cli/generate.py",
        "cli/prepare.py",
        "cli/prepare_hellaswag.py",
        "cli/resume.py",
        "cli/train.py",
        "cli/train_tokenizer.py",
        "config.py",
        "config_models.py",
        "config_schema.py",
    ),
    "data_tokenizer": (
        "data/__init__.py",
        "data/datasets.py",
        "data/loading.py",
        "data/prefetch.py",
        "data/preparation/__init__.py",
        "data/preparation/fineweb.py",
        "data/preparation/hellaswag.py",
        "data/preparation/local.py",
        "data/preparation/pipeline.py",
        "data/preparation/shards.py",
        "data/preparation/validation.py",
        "data/sampling.py",
        "tokenizer/__init__.py",
        "tokenizer/base.py",
        "tokenizer/char.py",
        "tokenizer/fast_bpe.py",
        "tokenizer/identity.py",
        "tokenizer/training.py",
    ),
    "model_generation": (
        "generation/__init__.py",
        "generation/config.py",
        "generation/processors.py",
        "generation/sampling.py",
        "generation/service.py",
        "generation/validation.py",
        "generation/warpers.py",
        "model.py",
    ),
    "training_checkpoint": (
        "checkpoints/__init__.py",
        "checkpoints/io.py",
        "checkpoints/loading.py",
        "checkpoints/saving.py",
        "observability/__init__.py",
        "observability/metrics.py",
        "runtime/__init__.py",
        "runtime/device.py",
        "runtime/distributed.py",
        "runtime/precision.py",
        "runtime/rng.py",
        "training/__init__.py",
        "training/checkpoint.py",
        "training/console.py",
        "training/context.py",
        "training/factory.py",
        "training/initialization.py",
        "training/logger.py",
        "training/loop.py",
        "training/lr_scheduler.py",
        "training/performance.py",
        "training/resume.py",
        "training/scheduling.py",
        "training/step.py",
        "training/train.py",
    ),
    "evaluation": (
        "evaluation/__init__.py",
        "evaluation/hellaswag.py",
        "evaluation/service.py",
        "evaluation/validation.py",
        "training/evaluation.py",
    ),
}


def runtime_sources(root):
    base = Path(root) / "src/decoderlab"
    sources = []
    for path in base.rglob("*.py"):
        if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"Unsafe runtime source: {path}")
        sources.append(path.relative_to(base).as_posix())
    if not sources:
        raise ValueError("No runtime Python source files found")
    return tuple(sorted(sources))


def validate_ownership(root, owners=None):
    owners = SOURCE_OWNERS if owners is None else owners
    if set(owners) != set(SOURCE_OWNERS):
        raise ValueError(
            "Ownership must define exactly the five responsibility categories"
        )
    assignments = {}
    for category, sources in owners.items():
        for source in sources:
            if (
                not isinstance(source, str)
                or "\\" in source
                or Path(source).is_absolute()
                or ".." in Path(source).parts
                or Path(source).as_posix() != source
                or not source.endswith(".py")
            ):
                raise ValueError(f"Invalid ownership path: {source!r}")
            if source in assignments:
                raise ValueError(f"Overlapping ownership: {source}")
            assignments[source] = category
    actual = set(runtime_sources(root))
    if actual - assignments.keys():
        raise ValueError(
            f"Unassigned runtime source files: {sorted(actual - assignments.keys())}"
        )
    if assignments.keys() - actual:
        raise ValueError(
            f"Ownership references missing files: {sorted(assignments.keys() - actual)}"
        )
    return assignments


# The contract describes assertions, not inferred imports/call-graph edges.
INTERACTIONS = (
    {
        "id": "config-training",
        "title": "Evaluation configuration → training and resume",
        "components": ("config.py", "training/factory.py", "training/evaluation.py"),
        "test": "tests/integration/training/test_evaluation_config.py::test_real_training_and_resume_use_and_save_separate_evaluation_batch",
        "contract": "A real train/resume cycle uses and persists the separate evaluation batch setting.",
    },
    {
        "id": "data-training",
        "title": "Prepared data → training → checkpoint → inference",
        "components": (
            "data/datasets.py",
            "training/train.py",
            "checkpoints/loading.py",
            "generation/service.py",
            "evaluation/service.py",
        ),
        "test": "tests/e2e/test_pipeline.py::test_full_pipeline_resume_and_generation",
        "contract": "Checks consumed tokens, saved optimizer/scheduler/RNG state, finite evaluation and generated prompt preservation across resume and loading modes.",
    },
    {
        "id": "exact-resume",
        "title": "Checkpoint, sampler and RNG → next optimizer update",
        "components": (
            "data/sampling.py",
            "checkpoints/loading.py",
            "runtime/rng.py",
            "training/step.py",
        ),
        "test": "tests/e2e/test_pipeline.py::test_resumed_training_update_matches_uninterrupted",
        "contract": "The resumed next loss and every model tensor exactly match uninterrupted training, with equal scheduler state.",
    },
    {
        "id": "prefetch-resume",
        "title": "Background prefetch → consumed sampler state → resume",
        "components": (
            "data/prefetch.py",
            "data/sampling.py",
            "training/factory.py",
            "training/step.py",
        ),
        "test": "tests/e2e/test_pipeline.py::test_prefetch_resume_matches_uninterrupted_model",
        "contract": "Queued prefetch does not break the model/state equivalence of resumed and uninterrupted training.",
    },
    {
        "id": "identity-loading",
        "title": "Tokenizer identity and shard contents → loader rejection",
        "components": (
            "tokenizer/identity.py",
            "data/datasets.py",
            "tokenizer/char.py",
        ),
        "test": "tests/resilience/test_data_integrity.py::test_same_size_tokenizer_or_shard_replacement_is_rejected",
        "contract": "Same-size tokenizer permutation and shard replacement both raise identity errors; valid content loads.",
    },
    {
        "id": "evaluation-model",
        "title": "HellaSwag batching and scored positions → model likelihoods",
        "components": ("evaluation/hellaswag.py", "model.py"),
        "test": "tests/numerical/test_hellaswag_optimized.py::test_scores_match_independent_sliding_full_logits",
        "contract": "Batched optimized scores match the independent full-logit sliding reference within tolerance, with identical predictions.",
    },
    {
        "id": "evaluation-isolation",
        "title": "Training → HellaSwag evaluation → training state",
        "components": (
            "training/loop.py",
            "training/evaluation.py",
            "evaluation/hellaswag.py",
            "runtime/rng.py",
        ),
        "test": "tests/e2e/test_pipeline.py::test_hellaswag_training_resume_and_toggle",
        "contract": "Enabling evaluation preserves training model tensors, sampler state and RNG; token cadence and resume toggles are asserted.",
    },
    {
        "id": "evaluation-observability",
        "title": "Evaluation and HellaSwag phases → profiler accounting",
        "components": ("observability/metrics.py", "training/performance.py"),
        "test": "tests/e2e/test_pipeline.py::test_profile_windows_include_benchmark_and_final_step_work",
        "contract": "Training profile windows include benchmark evaluation and final-step work. This verifies accounting integration, not GPU speed.",
    },
)


def validate_interactions(root, interactions=INTERACTIONS):
    owners = validate_ownership(root)
    evidence = []
    ids = set()
    for row in interactions:
        if row["id"] in ids:
            raise ValueError(f"Duplicate interaction id: {row['id']}")
        ids.add(row["id"])
        if len(set(row["components"])) < 2 or any(
            path not in owners for path in row["components"]
        ):
            raise ValueError(f"Invalid interaction components: {row['id']}")
        file, function = row["test"].split("::")
        path = Path(root) / file
        if not file.startswith("tests/") or ".." in Path(file).parts:
            raise ValueError("Unsafe test reference")
        source = path.read_text(encoding="utf-8")
        node = next(
            (
                node
                for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == function
            ),
            None,
        )
        if node is None or not function.startswith("test_"):
            raise ValueError(f"Missing referenced test: {row['test']}")
        if not any(isinstance(child, ast.Assert) for child in ast.walk(node)):
            raise ValueError(f"Referenced test has no assertions: {row['test']}")
        evidence.append(
            {
                **row,
                "test_category": category_for(
                    Path(file).relative_to("tests").with_suffix("").as_posix()
                ),
                "component_owners": {path: owners[path] for path in row["components"]},
                "source": ast.get_source_segment(source, node),
                "line": node.lineno,
            }
        )
    return evidence
