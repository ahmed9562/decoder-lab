"""Run CPU regressions and one complete-runtime coverage measurement."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.testing import coverage_dashboard as dashboard  # noqa: E402
from tests.categories import CATEGORIES  # noqa: E402
from tests.execution import TIER_DESCRIPTIONS, TIERS, validate_tiers  # noqa: E402


def explicit_test_paths(arguments):
    base = (ROOT / "tests").resolve()
    return any(
        not arg.startswith("-")
        and (ROOT / arg.split("::", 1)[0]).resolve().is_relative_to(base)
        for arg in arguments
    )


def filtered_selection(arguments):
    flags = (
        "-k",
        "-m",
        "--deselect",
        "--ignore",
        "--ignore-glob",
        "--lf",
        "--last-failed",
        "--collect-only",
        "--collectonly",
        "--co",
        "--stepwise",
        "--stepwise-skip",
        "--stepwise-reset",
        "--sw",
        "--sw-skip",
        "--maxfail",
        "-x",
    )
    return explicit_test_paths(arguments) or any(
        arg == flag
        or arg.startswith(flag + "=")
        or (flag in ("-k", "-m") and arg.startswith(flag) and len(arg) > 2)
        for arg in arguments
        for flag in flags
    )


def run_dashboard_jobs(args, pytest_args):
    dashboard.validate_ownership(ROOT)
    command = [sys.executable, str(Path(__file__).resolve()), "--coverage"]
    if args.explicit_cpu_mode:
        command.append("--explicit-cpu-mode")
    print("Running global coverage", flush=True)
    result = subprocess.run([*command, *pytest_args], cwd=ROOT, check=False)
    reports, _ = dashboard.build_dashboard(ROOT)
    return int(result.returncode != 0 or not reports["global"]["available"])


def coverage_options():
    output = dashboard.report_directory(ROOT)
    dashboard.clear_report(output)
    return [
        f"--cov={ROOT / 'src/decoderlab'}",
        f"--cov-config={ROOT / 'pyproject.toml'}",
        "--cov-report=term-missing",
        f"--cov-report=html:{output}",
        f"--cov-report=json:{output / 'coverage.json'}",
        f"--cov-report=xml:{output / 'coverage.xml'}",
    ]


def main(*, plugins=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--explicit-cpu-mode", action="store_true")
    parser.add_argument(
        "--category",
        choices=sorted(CATEGORIES),
        help="Run a test category without generating coverage",
    )
    parser.add_argument("--tier", choices=tuple(TIERS))
    parser.add_argument("--list-tiers", action="store_true")
    parser.add_argument(
        "--plan", action="store_true", help="Print a tier plan without running tests"
    )
    parser.add_argument("--list-categories", action="store_true")
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Measure the complete runtime package with all tests",
    )
    workflows = parser.add_mutually_exclusive_group()
    workflows.add_argument(
        "--coverage-dashboard",
        action="store_true",
        help="Run all tests once and build the offline dashboard",
    )
    workflows.add_argument(
        "--render-coverage-dashboard",
        action="store_true",
        help="Render current global results without running tests",
    )
    args, pytest_args = parser.parse_known_args()
    retired = (
        "--coverage-categories",
        "--coverage-responsibilities",
        "--responsibility",
    )
    if any(arg.split("=", 1)[0] in retired for arg in pytest_args):
        parser.error(
            "Separate category/responsibility coverage is retired; use --coverage-dashboard, or --category for test selection only"
        )
    reporting = args.coverage_dashboard or args.render_coverage_dashboard
    has_cov_options = any(arg.startswith("--cov") for arg in pytest_args)
    if args.list_tiers or args.plan:
        if args.plan and (args.category or args.coverage or reporting or pytest_args):
            parser.error(
                "--plan accepts only a tier and CPU-mode selection, not execution selectors"
            )
        if args.plan and not args.tier:
            parser.error("--plan requires --tier")
        tiers = validate_tiers(ROOT)
        names = [args.tier] if args.plan else list(tiers)
        print(
            json.dumps(
                {
                    name: {
                        "description": TIER_DESCRIPTIONS[name],
                        "modules": [
                            "tests/" + module + ".py" for module in tiers[name]
                        ],
                        "cpu_only": True,
                    }
                    for name in names
                },
                indent=2,
            )
        )
        return 0
    if args.list_categories:
        for name, modules in CATEGORIES.items():
            print(f"{name}: {', '.join(modules)}")
        return 0
    if args.tier and (args.category or reporting or explicit_test_paths(pytest_args)):
        parser.error(
            "Choose a tier without category, dashboard or explicit path selectors"
        )
    if args.tier and args.tier != "full" and (args.coverage or has_cov_options):
        parser.error(
            "Partial tiers do not generate global coverage; use --tier full --coverage"
        )
    if args.tier and any(
        arg.startswith(("--junitxml", "--junit-xml")) for arg in pytest_args
    ):
        parser.error("Tier workflows manage their JUnit output")
    if reporting and (args.category or args.coverage):
        parser.error(
            "Choose a dashboard workflow without other coverage/category selectors"
        )
    if (args.coverage or reporting) and filtered_selection(pytest_args):
        parser.error(
            "Global coverage requires complete test selections; remove filtering/fail-fast options"
        )
    if args.category and has_cov_options:
        parser.error(
            "Categories select tests only; global coverage requires the complete suite"
        )
    if args.coverage and args.category:
        parser.error("Categories select tests only; use --coverage without --category")
    if (args.coverage or reporting) and has_cov_options:
        parser.error(
            "Use either the runner coverage options or pytest-cov options, not both"
        )
    if args.render_coverage_dashboard:
        if pytest_args:
            parser.error("The render-only workflow does not accept pytest options")
        dashboard.build_dashboard(ROOT)
        return 0
    if args.coverage_dashboard:
        return run_dashboard_jobs(args, pytest_args)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if args.explicit_cpu_mode:
        os.environ["DECODERLAB_DDP_CPU"] = "1"
    else:
        os.environ.pop("DECODERLAB_DDP_CPU", None)
    sys.path.insert(0, str(ROOT / "src"))
    from scripts.testing.windows_compatibility import apply_environment
    from tests.fixtures.native_imports.windows_driver import pin_from_environment

    apply_environment(ROOT, os.environ, "cpu")
    pin_from_environment()
    import pytest
    import torch

    def forbid_cuda():
        raise AssertionError("CPU regression attempted CUDA initialization")

    torch.cuda._lazy_init = forbid_cuda
    paths = (
        [str(ROOT / "tests" / f"{name}.py") for name in CATEGORIES[args.category]]
        if args.category
        else []
        if explicit_test_paths(pytest_args)
        else [str(ROOT / "tests")]
    )
    tier_output = None
    if args.tier:
        tiers = validate_tiers(ROOT)
        paths = [str(ROOT / "tests" / (name + ".py")) for name in tiers[args.tier]]
        tier_output = ROOT / "test-results" / args.tier
        tier_output.mkdir(parents=True, exist_ok=True)
        for name in ("junit.xml", "run.json"):
            (tier_output / name).unlink(missing_ok=True)
    state = dashboard.begin_report(ROOT) if args.coverage else None
    if state is not None:
        os.environ["COVERAGE_FILE"] = str(dashboard.data_file(ROOT))
        pytest_args = [
            *pytest_args,
            f"--junitxml={dashboard.report_directory(ROOT) / 'junit.xml'}",
            *coverage_options(),
        ]
    elif tier_output is not None:
        pytest_args = [*pytest_args, f"--junitxml={tier_output / 'junit.xml'}"]
    pytest_args = [
        str((ROOT / arg.split("::", 1)[0]).resolve())
        + ("::" + arg.split("::", 1)[1] if "::" in arg else "")
        if explicit_test_paths([arg])
        else arg
        for arg in pytest_args
    ]
    result = (
        pytest.main([*paths, *pytest_args], plugins=plugins)
        if plugins is not None
        else pytest.main([*paths, *pytest_args])
    )
    if state is not None:
        dashboard.finish_report(ROOT, state, result, filtered_selection(pytest_args))
    if tier_output is not None:
        junit = (
            dashboard.report_directory(ROOT) / "junit.xml"
            if state is not None
            else tier_output / "junit.xml"
        )
        if junit.is_file():
            if junit != tier_output / "junit.xml":
                shutil.copyfile(junit, tier_output / "junit.xml")
            record = {
                "tier": args.tier,
                "exit_code": int(result),
                "filtered": filtered_selection(pytest_args),
                "modules": list(tiers[args.tier]),
                "environment": dashboard.views.environment(),
                **dashboard.views.execution_summary(junit),
            }
            (tier_output / "run.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
    if torch.cuda.is_initialized():
        raise AssertionError("CUDA was initialized in a CPU-only regression run")
    print("CPU guard: CUDA remained uninitialized")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
