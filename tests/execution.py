"""Explicit execution policy, independent of test types and source ownership."""

from tests.categories import discover_modules

TEST_TYPES = {
    "Unit": "unit",
    "Integration": "integration",
    "End-to-end": "e2e",
    "CLI": "cli",
    "Numerical": "numerical",
    "Resilience": "resilience",
    "Packaging": "packaging",
    "Tooling": "tooling",
}

# Measured CPU cost and dependencies, not directory names, determine selection.
# Quick avoids fresh-process startup, full pipelines, Gloo and optional data I/O.
CORE_ONLY = (
    "cli/test_cli_contracts",
    "cli/test_config_schema",
    "e2e/test_pipeline",
    "integration/data/test_fineweb",
    "integration/data/test_parquet_source",
    "integration/training/test_evaluation_config",
    "integration/training/test_runtime_settings",
    "resilience/test_checkpoint_resume_correctness",
)
TOOLING = (
    "packaging/test_distribution_metadata",
    "tooling/test_cpu_runner",
    "tooling/test_console_output",
    "tooling/test_coverage_dashboard",
    "tooling/test_mutation_workflow",
    "tooling/test_mutation_wsl",
    "tooling/test_task_runner",
    "tooling/test_dev_tools",
    "tooling/reproduction/test_gpu_balance_study",
    "tooling/reproduction/test_kaggle_notebook",
    "tooling/reproduction/test_kaggle_staging",
    "tooling/reproduction/test_performance_study",
    "tooling/reproduction/test_reproduction",
    "tooling/reproduction/test_reproduction_analysis",
    "unit/test_nsight_analysis",
)
QUICK = (
    "cli/test_cli_options",
    "cli/test_config_options",
    "integration/data/test_data",
    "integration/data/test_prefetch",
    "integration/data/test_preload",
    "integration/data/test_sampling",
    "integration/training/test_evaluation_runtime",
    "integration/training/test_execution_paths",
    "integration/training/test_output_integration",
    "integration/training/test_training_runtime",
    "numerical/test_generation_head",
    "numerical/test_hellaswag",
    "numerical/test_hellaswag_optimized",
    "numerical/test_model",
    "resilience/test_data_integrity",
    "unit/test_chars_tokenizer",
    "unit/test_ddp_device",
    "unit/test_fast_bpe_special_tokens",
    "unit/test_generation_controls",
    "unit/test_observability",
    "unit/test_scheduler_boundaries",
    "unit/test_tokenizer_comparison",
    "unit/test_training_logger",
)
TIERS = {
    "quick": QUICK,
    "core": QUICK + CORE_ONLY,
    "tooling": TOOLING,
    "full": QUICK + CORE_ONLY + TOOLING,
}
TIER_DESCRIPTIONS = {
    "quick": "Fast CPU contracts and numerical checks; mandatory runtime dependencies only.",
    "core": "All CPU runtime behavior, pipelines and Gloo resume checks; optional data dependencies enable Parquet/FineWeb checks.",
    "tooling": "Packaging, notebooks, staging, report analysis and testing-tool workflows; GPU/network execution gates stay disabled.",
    "full": "Complete monolithic CPU suite, including runtime and tooling checks; detects cross-module interactions.",
}


def validate_tiers(root):
    actual = set(discover_modules(root))
    assigned = TIERS["core"] + TIERS["tooling"]
    if len(assigned) != len(set(assigned)) or set(assigned) != actual:
        raise ValueError(
            "Execution tiers must assign every test module exactly once to core or tooling"
        )
    if len(QUICK) != len(set(QUICK)) or not set(QUICK) <= set(TIERS["core"]):
        raise ValueError("Quick must be a unique subset of core")
    if set(TIERS["full"]) != actual or len(TIERS["full"]) != len(actual):
        raise ValueError("Full must contain every test module exactly once")
    return {name: tuple(sorted(modules)) for name, modules in TIERS.items()}
