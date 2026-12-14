"""One primary responsibility per test module; categories do not move imports."""

CATEGORIES = {
    "config_cli": (
        "cli/test_cli_contracts",
        "cli/test_cli_options",
        "cli/test_config_options",
        "cli/test_config_schema",
        "integration/training/test_evaluation_config",
    ),
    "data_tokenizer": (
        "unit/test_chars_tokenizer",
        "integration/data/test_data",
        "resilience/test_data_integrity",
        "unit/test_fast_bpe_special_tokens",
        "integration/data/test_fineweb",
        "integration/data/test_parquet_source",
        "integration/data/test_prefetch",
        "integration/data/test_preload",
        "integration/data/test_sampling",
        "unit/test_tokenizer_comparison",
    ),
    "model_generation": (
        "numerical/test_model",
        "unit/test_generation_controls",
        "numerical/test_generation_head",
    ),
    "training_checkpoint": (
        "unit/test_ddp_device",
        "resilience/test_checkpoint_resume_correctness",
        "integration/training/test_runtime_settings",
        "unit/test_scheduler_boundaries",
        "integration/training/test_training_runtime",
        "unit/test_observability",
        "integration/training/test_execution_paths",
        "unit/test_training_logger",
    ),
    "evaluation": (
        "numerical/test_hellaswag",
        "numerical/test_hellaswag_optimized",
        "integration/training/test_evaluation_runtime",
    ),
    "integration": (
        "e2e/test_pipeline",
        "integration/training/test_output_integration",
    ),
    "reproduction": (
        "tooling/reproduction/test_gpu_balance_study",
        "tooling/reproduction/test_kaggle_notebook",
        "tooling/reproduction/test_kaggle_staging",
        "unit/test_nsight_analysis",
        "tooling/reproduction/test_performance_study",
        "tooling/reproduction/test_reproduction",
        "tooling/reproduction/test_reproduction_analysis",
    ),
    "packaging": (
        "packaging/test_distribution_metadata",
        "tooling/test_cpu_runner",
        "tooling/test_console_output",
        "tooling/test_coverage_dashboard",
        "tooling/test_mutation_workflow",
        "tooling/test_mutation_wsl",
        "tooling/test_task_runner",
        "tooling/test_dev_tools",
    ),
}


def discover_modules(root):
    """Return canonical paths relative to tests, without the .py suffix."""
    from pathlib import Path

    base = Path(root) / "tests"
    return tuple(
        sorted(
            path.relative_to(base).with_suffix("").as_posix()
            for path in base.rglob("test_*.py")
        )
    )


def category_for(module):
    matches = [name for name, modules in CATEGORIES.items() if module in modules]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one test category for {module}: {matches}")
    return matches[0]
