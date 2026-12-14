"""Global-measurement views: source directories, test types and execution evidence."""

import importlib.metadata
import json
import math
import platform
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from html import escape
from pathlib import Path


def environment():
    packages = {}
    for name in ("torch", "pytest", "coverage", "tokenizers", "datasets", "pyarrow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def execution_summary(path):
    tree = ET.parse(path).getroot()
    suites = [tree] if tree.tag == "testsuite" else list(tree.findall("testsuite"))
    return {
        "duration_seconds": sum(float(s.get("time", "0")) for s in suites),
        "cases": sum(1 for _ in tree.iter("testcase")),
    }


def source_groups(report, normalize, measure):
    """Partition file counts from one validated global report; never average rates."""
    files = {normalize(name): row for name, row in report["files"].items()}
    groups = defaultdict(dict)
    for name, row in files.items():
        groups[name.split("/")[0] if "/" in name else "(package root)"][name] = row
    result = []
    for name, rows in sorted(groups.items()):
        totals = {
            key: sum(row["summary"][key] for row in rows.values())
            for key in (
                "covered_lines",
                "num_statements",
                "covered_branches",
                "num_branches",
                "excluded_lines",
                "missing_lines",
                "missing_branches",
            )
        }
        grouped = {
            "meta": report["meta"],
            "files": {"src/decoderlab/" + n: r for n, r in rows.items()},
            "totals": totals,
        }
        result.append({"name": name, "metrics": measure(grouped, rows), "files": rows})
    return result


def test_types(outcomes):
    groups = {}
    for selector, cases in outcomes.items():
        path = Path(selector.split("::", 1)[0])
        if path.parts[0] != "tests" or ".." in path.parts or len(path.parts) < 3:
            raise ValueError(f"Invalid typed test path: {selector}")
        kind = path.parts[1]
        if kind not in {
            "unit",
            "integration",
            "e2e",
            "cli",
            "numerical",
            "resilience",
            "packaging",
            "tooling",
        }:
            raise ValueError(f"Unknown test type: {kind}")
        row = groups.setdefault(
            kind,
            {
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "total": 0,
                "case_seconds": 0.0,
                "modules": set(),
            },
        )
        row["modules"].add(path.as_posix())
        for case in cases:
            row[case["status"]] += 1
            row["total"] += 1
            duration = case.get("duration_seconds", 0)
            if (
                not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration < 0
            ):
                raise ValueError("Invalid testcase duration")
            row["case_seconds"] += duration
    return {
        name: {**row, "modules": sorted(row["modules"])}
        for name, row in sorted(groups.items())
    }


def write_views(
    root, global_report, normalize, measure, page, *, output=None, run=None
):
    output = output or root / "test-results/coverage"
    output.mkdir(parents=True, exist_ok=True)
    grouped = []
    typed = {}
    supplied_run = run is not None
    run = dict(run or {})
    if global_report["available"]:
        native = output / Path(global_report["path"]).parent
        raw = json.loads((native / "coverage.json").read_text(encoding="utf-8"))
        grouped = source_groups(raw, normalize, measure)
        if not supplied_run:
            run = json.loads((native / "run.json").read_text(encoding="utf-8"))
            run["execution"] = execution_summary(native / "junit.xml")
    if global_report["available"] or global_report.get("execution_available"):
        typed = test_types(global_report["outcomes"])
    note = "<p>Unavailable until a current complete global run is generated. Stale or filtered results are not displayed.</p>"
    description = "recorded selection" if supplied_run else "complete global run"
    tests = f"<h1>Tests by verification type</h1><p>These are unique cases from the {description}, grouped by the primary test directory. They are test outcomes, not coverage percentages. Expand a type for its files and timing details.</p>"
    tests += '<div class="table-wrap"><table><thead><tr><th>Type</th><th>Cases</th><th>Passed / failed / skipped</th></tr></thead><tbody>'
    for name, row in typed.items():
        tests += (
            f"<tr><td><details><summary>{escape(name)} ({len(row['modules'])} files)</summary><ul>"
            + "".join(f"<li><code>{escape(m)}</code></li>" for m in row["modules"])
            + f"</ul><p>Case time: {row['case_seconds']:.2f} seconds (sum of testcase times, excluding collection overhead).</p></details></td><td>{row['total']}</td><td>{row['passed']} / {row['failed']} / {row['skipped']}</td></tr>"
        )
    tests += "</tbody></table></div>" + (note if not typed else "")
    attention = (
        [
            (selector, case)
            for selector, cases in global_report.get("outcomes", {}).items()
            for case in cases
            if case["status"] != "passed"
        ]
        if global_report["available"] or global_report.get("execution_available")
        else []
    )
    if attention:
        tests += '<h2 id="attention">Failures and skips</h2>'
        for selector, case in attention:
            tests += (
                "<details><summary>"
                + escape(
                    case["status"]
                    + " — "
                    + selector.split("::")[0]
                    + "::"
                    + case["name"]
                )
                + "</summary><pre>"
                + escape(case.get("message") or "See JUnit export for details.")
                + "</pre></details>"
            )
    (output / "tests-by-type.html").write_text(
        page("Tests", '<main class="matrix">' + tests + "</main>"), encoding="utf-8"
    )
    previous = output / "global-coverage.html"
    if previous.is_file():
        previous.write_text(
            page(
                "Global coverage",
                '<main class="matrix"><p>Global coverage now uses the <a href="all/index.html">native coverage.py report</a>.</p></main>',
            ),
            encoding="utf-8",
        )
    legacy = output / "source-coverage.html"
    if legacy.is_file():
        legacy.write_text(
            page(
                "Global coverage",
                '<main class="matrix"><p>Directory grouping is now part of <a href="all/index.html">Global coverage</a>.</p></main>',
            ),
            encoding="utf-8",
        )
    return {
        "source_groups": [
            {"name": g["name"], "metrics": g["metrics"]} for g in grouped
        ],
        "test_types": typed,
        "execution": run.get("execution"),
        "environment": run.get("environment"),
    }
