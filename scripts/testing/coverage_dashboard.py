"""Offline coverage reports with explicit denominators and test-result traceability."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from html import escape, unescape

from scripts.testing import coverage_views as views
from scripts.testing.coverage_native import add_directory_sections
from scripts.testing.coverage_registry import (
    SOURCE_OWNERS,
    runtime_sources,
    validate_interactions,
    validate_ownership,
)
from tests.categories import CATEGORIES, category_for, discover_modules


def report_directory(root):
    return Path(root) / "test-results/coverage/all"


def data_file(root):
    path = Path(root) / "test-results/coverage/data/.coverage.all"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def clear_report(output):
    """Remove generated flat report assets before measuring a fresh report."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Coverage output must not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_file() and (
            path.suffix in {".html", ".css", ".js", ".png"}
            or path.name
            in {"run.json", "coverage.json", "coverage.xml", "junit.xml", "status.json"}
        ):
            path.unlink()


def fingerprints(root, modules):
    root = Path(root)
    paths = [root / "src/decoderlab" / name for name in runtime_sources(root)]
    paths += [root / "tests" / f"{name}.py" for name in modules]
    paths += [
        root / "tests" / name
        for name in (
            "__init__.py",
            "categories.py",
            "conftest.py",
            "helpers.py",
            "execution.py",
        )
    ]
    paths += sorted((root / "tests/fixtures").rglob("*.py"))
    paths += sorted((root / "tests").rglob("__init__.py"))
    paths += sorted(
        path
        for path in (root / ".github").rglob("*")
        if path.suffix in {".yml", ".yaml", ".txt"}
    )
    paths.append(root / "pyproject.toml")
    paths.append(root / "scripts/console_output.py")
    paths += [
        root / "scripts/testing" / name
        for name in (
            "coverage_registry.py",
            "coverage_views.py",
            "coverage_native.py",
            "coverage_dashboard.py",
            "run_cpu_regression.py",
            "run_tests.py",
            "test_results.py",
            "test_journal.py",
            "windows_compatibility.py",
        )
    ]
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
        if path.is_file()
    }


def snapshot(root):
    validate_ownership(root)
    modules = discover_modules(root)
    for module in modules:
        if not (Path(root) / "tests" / f"{module}.py").is_file():
            raise ValueError(f"Missing test module: {module}")
    return {
        "ownership": SOURCE_OWNERS,
        "fingerprints": fingerprints(root, modules),
    }


def begin_report(root):
    output = report_directory(root)
    clear_report(output)
    return snapshot(root)


def finish_report(root, state, exit_code, filtered=False):
    output = report_directory(root)
    if not (output / "coverage.json").exists() or not (output / "junit.xml").exists():
        return
    current = snapshot(root)
    if state != current:
        raise ValueError("Source or tests changed during coverage measurement; rerun")
    extend_coverage_tables(output)
    add_directory_sections(output)
    state = {
        **state,
        "environment": views.environment(),
        "exit_code": int(exit_code),
        "filtered": filtered,
        "artifacts": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("coverage.json", "junit.xml")
        },
    }
    (output / "run.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )


def extend_coverage_tables(output):
    """Add branch gaps to coverage.py's native file/function/class indexes.

    Values come from the matching JSON regions, not rounded percentages.
    Native source links, sorting, filtering and numeric footer sums are retained.
    """
    output = Path(output)
    report = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
    files = {source_name(name): row for name, row in report["files"].items()}
    cells_pattern = re.compile(r"<t[dh]\b[^>]*>.*?</t[dh]>", re.S)
    note = (
        '<p id="branch-gap-key">Branch missing includes all untaken exits, including '
        "unexecuted decisions. Excluded branches: N/Q (not quantified by coverage.py).</p>"
        "<style>#index{overflow-x:auto}#index td.branch-excluded{padding:.25em .5em!important;font-style:italic}#branch-gap-key{max-width:85em;padding:0 1em;line-height:1.5}</style>"
    )
    for filename, region in (
        ("index.html", None),
        ("function_index.html", "functions"),
        ("class_index.html", "classes"),
    ):
        path = output / filename
        if not path.exists():
            continue
        html = path.read_text(encoding="utf-8")
        if 'id="missing_branches"' in html or '<table class="index"' not in html:
            continue
        header = re.search(r'<tr\b[^>]*>\s*<th id="file".*?</tr>', html, re.S)
        if header is None:
            raise ValueError(f"Unsupported coverage table header: {path}")
        headers = list(cells_pattern.finditer(header.group()))
        partial = next(
            (i for i, cell in enumerate(headers) if 'id="partial"' in cell.group()),
            None,
        )
        if partial is None:
            raise ValueError(f"Missing branch column in coverage table: {path}")

        def extend_row(
            match, headers=headers, path=path, region=region, partial=partial
        ):
            row = match.group()
            cells = list(cells_pattern.finditer(row))
            if not cells or cells[0].group().startswith("<th"):
                return row
            if len(cells) != len(headers):
                raise ValueError(f"Coverage row/header mismatch: {path}")
            if 'class="total"' in row:
                summary = report["totals"]
            else:
                label = unescape(re.sub(r"<[^>]+>", "", cells[0].group()))
                detail = files[source_name(label.strip())]
                if region:
                    name = re.search(
                        r"<data\b[^>]*>(.*?)</data>", cells[1].group(), re.S
                    )
                    if name is None:
                        raise ValueError(f"Missing coverage region name: {path}")
                    # data-value is a sorting key (it strips leading underscores).
                    # Display text preserves the exact qualified JSON name.
                    key = (
                        ""
                        if "no-noun" in name[1]
                        else unescape(re.sub(r"<[^>]+>", "", name[1]))
                    )
                    detail = detail[region][key]
                summary = detail["summary"]
            missing = summary["missing_branches"]
            # Native coverage.py skips .spacer cells when summing filtered rows.
            # Reuse that nonnumeric hook so N/Q can never become 0 or NaN.
            extra = (
                f'<td data-branch-missing="true">{missing}</td>'
                '<td class="spacer branch-excluded" title="Excluded branch exits '
                'are not quantified by coverage.py">N/Q</td>'
            )
            end = cells[partial].end()
            return row[:end] + extra + row[end:]

        html = re.sub(r"<tr\b[^>]*>.*?</tr>", extend_row, html, flags=re.S)
        extra_headers = (
            '<th id="missing_branches" aria-sort="none" '
            'data-default-sort-order="descending">missing<span class="arrows"></span></th>'
            '<th id="excluded_branches" title="Not quantified by coverage.py">excluded</th>'
        )
        html = re.sub(
            r'(<th id="partial".*?</th>)',
            lambda m, extra=extra_headers: m[1] + extra,
            html,
            count=1,
            flags=re.S,
        )
        html = re.sub(
            r'colspan="(\d+)"(>Branches</th>)',
            lambda m: f'colspan="{int(m[1]) + 2}"{m[2]}',
            html,
        )
        html = html.replace('<table class="index"', note + '<table class="index"', 1)
        path.write_text(html, encoding="utf-8")


def source_name(name):
    name = name.replace("\\", "/")
    if "src/decoderlab/" not in name:
        raise ValueError(f"Unexpected coverage source path: {name}")
    return name.rsplit("src/decoderlab/", 1)[1]


def metrics(report, expected):
    if not report.get("meta", {}).get("branch_coverage"):
        raise ValueError("Branch measurement is required")
    actual = [source_name(name) for name in report["files"]]
    if len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError("Coverage denominator does not match assigned source files")
    keys = (
        "covered_lines",
        "num_statements",
        "covered_branches",
        "num_branches",
        "excluded_lines",
        "missing_lines",
        "missing_branches",
    )
    totals = {
        key: sum(row["summary"][key] for row in report["files"].values())
        for key in keys
    }
    if any(totals[key] != report["totals"][key] for key in keys):
        raise ValueError("Coverage totals disagree with file counts")
    for row in [
        report["totals"],
        *[item["summary"] for item in report["files"].values()],
    ]:
        if any(type(row[key]) is not int or row[key] < 0 for key in keys):
            raise ValueError("Invalid coverage counts")
        if (
            row["covered_lines"] > row["num_statements"]
            or row["covered_branches"] > row["num_branches"]
        ):
            raise ValueError("Covered count exceeds denominator")
        if (
            row["missing_lines"] != row["num_statements"] - row["covered_lines"]
            or row["missing_branches"] != row["num_branches"] - row["covered_branches"]
        ):
            raise ValueError("Missing counts disagree with denominator")

    def percentage(covered, total):
        return 100 * covered / total if total else None

    return {
        **totals,
        # Excluded exits are removed before coverage.py builds its denominator.
        # Its JSON does not expose a count: null must not be interpreted as zero.
        "excluded_branches": None,
        "files": len(actual),
        "statement_percent": percentage(
            totals["covered_lines"], totals["num_statements"]
        ),
        "branch_percent": percentage(
            totals["covered_branches"], totals["num_branches"]
        ),
        "combined_percent": percentage(
            totals["covered_lines"] + totals["covered_branches"],
            totals["num_statements"] + totals["num_branches"],
        ),
    }


def outcomes(path):
    result = {}
    for case in ET.parse(path).iter("testcase"):
        classname = case.get("classname", "")
        parts = classname.removeprefix("tests.").split(".")
        end = next(
            (index + 1 for index, part in enumerate(parts) if part.startswith("test_")),
            len(parts),
        )
        module = "/".join(parts[:end])
        name = case.get("name", "")
        family = f"tests/{module}.py::{name.split('[', 1)[0]}"
        status = (
            "failed"
            if case.find("failure") is not None or case.find("error") is not None
            else "skipped"
            if case.find("skipped") is not None
            else "passed"
        )
        detail = next(
            (
                node
                for tag in ("failure", "error", "skipped")
                if (node := case.find(tag)) is not None
            ),
            None,
        )
        record = {
            "name": name,
            "status": status,
            "duration_seconds": float(case.get("time", "0")),
        }
        if detail is not None:
            record["message"] = detail.get("message") or detail.text or ""
        result.setdefault(family, []).append(record)
    return result


def load_report(root):
    output = report_directory(root)
    result = {
        "available": False,
        "reason": "Not generated",
        "path": output.relative_to(Path(root) / "test-results/coverage").as_posix()
        + "/index.html",
    }
    required = ("run.json", "coverage.json", "junit.xml", "index.html")
    if not all((output / name).is_file() for name in required):
        return result
    state = json.loads((output / "run.json").read_text(encoding="utf-8"))
    current = json.loads(json.dumps(snapshot(root)))
    if any(state.get(key) != value for key, value in current.items()):
        return {**result, "reason": "Stale: runtime, ownership or test inputs changed"}
    if state.get("filtered"):
        return {
            **result,
            "reason": "Filtered/incomplete selection: rerun the complete reporting workflow",
        }
    if set(state.get("artifacts", {})) != {"coverage.json", "junit.xml"} or any(
        hashlib.sha256((output / name).read_bytes()).hexdigest() != checksum
        for name, checksum in state.get("artifacts", {}).items()
    ):
        return {**result, "reason": "Report artifacts changed since measurement"}
    expected = runtime_sources(root)
    report = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
    return {
        **result,
        "available": True,
        "reason": "Measured",
        "metrics": metrics(report, expected),
        "exit_code": state["exit_code"],
        "outcomes": outcomes(output / "junit.xml"),
    }


STYLE = """
:root{color-scheme:light;--ink:#20343b;--muted:#52656d;--teal:#23786c;--paper:#f3f6f5;--line:#d7e1df;--amber:#9a520a}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.55 system-ui,sans-serif}
h1,h2,h3{line-height:1.2}h1{font-size:1.9rem;margin:.5rem 0}a{color:var(--teal)}code,pre{font:13px/1.5 ui-monospace,monospace}
code{overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f3f6f5;padding:1rem}header{padding:1.5rem 2rem;border-bottom:1px solid var(--line);background:white}
.shell{display:grid;grid-template-columns:245px minmax(0,1fr);min-height:85vh}nav{padding:1rem;background:white;border-right:1px solid var(--line)}
nav a{display:block;padding:.7rem;border-radius:6px;margin:.2rem 0;text-decoration:none}nav a[aria-current=page]{background:#dfefeb;font-weight:650}
nav a[aria-disabled=true]{color:var(--muted);opacity:.65}.content{min-width:0;padding:1.5rem}iframe{width:100%;height:85vh;border:1px solid var(--line);background:white;border-radius:8px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1rem}.card{background:white;border:1px solid var(--line);border-radius:8px;padding:1rem}.value{display:block;font-size:1.8rem;font-weight:650}
.muted{color:var(--muted)}.notice{border-left:4px solid var(--teal);padding:.8rem 1rem;background:white;margin:1rem 0}.warning{color:var(--amber)}
.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;background:white}th,td{text-align:left;padding:.8rem;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:.85rem;color:var(--muted)}
.matrix{max-width:1450px;margin:auto;padding:1.5rem}.tag{display:inline-block;background:#e6eeec;border-radius:4px;padding:.1rem .4rem;font-size:.8rem;margin:.1rem}details{margin:.6rem 0}summary{cursor:pointer}small{display:block}
[hidden]{display:none!important}@media(max-width:850px){.shell{grid-template-columns:1fr}nav{display:flex;flex-wrap:wrap;border-right:0;border-bottom:1px solid var(--line)}nav a{font-size:.85rem;padding:.45rem}.content,header{padding:1rem}iframe{height:80vh}}
"""


def page(title, body, script=""):
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><style>{STYLE}</style></head><body>{body}{script}</body></html>'


def trace_rows(root, global_report):
    rows = validate_interactions(root)
    results = (
        global_report.get("outcomes", {})
        if global_report["available"] or global_report.get("execution_available")
        else {}
    )
    for row in rows:
        cases = results.get(row["test"], [])
        statuses = {case["status"] for case in cases}
        row["cases"] = cases
        row["status"] = (
            "failed"
            if "failed" in statuses
            else "skipped / not fully verified"
            if "skipped" in statuses
            else "passed referenced CPU checks"
            if statuses == {"passed"}
            else "not verified in a current global run"
        )
    return rows


def percent(value):
    return "N/A" if value is None else f"{value:.2f}%"


def test_inventory(global_report):
    """Reconcile recorded global cases without adding repeated report executions."""
    if not global_report["available"] and not global_report.get("execution_available"):
        return None
    categories = {
        name: {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
        }
        for name in CATEGORIES
    }
    for selector, cases in global_report["outcomes"].items():
        module = (
            Path(selector.split("::", 1)[0])
            .relative_to("tests")
            .with_suffix("")
            .as_posix()
        )
        row = categories[category_for(module)]
        for case in cases:
            row["total"] += 1
            row[case["status"]] += 1
    totals = {
        key: sum(row[key] for row in categories.values())
        for key in next(iter(categories.values()))
    }
    assert totals["total"] == totals["passed"] + totals["failed"] + totals["skipped"]
    return {"categories": categories, "totals": totals}


def build_dashboard(root, *, managed=None, output=None):
    root = Path(root).resolve()
    validate_ownership(root)
    output = Path(output) if output is not None else root / "test-results/coverage"
    reports = {
        "global": managed["report"] if managed is not None else load_report(root)
    }
    for report in reports.values():
        if report["available"]:
            extend_coverage_tables(output / Path(report["path"]).parent)
    if reports["global"]["available"]:
        add_directory_sections(output / Path(reports["global"]["path"]).parent)
    current_snapshot = True
    if managed is not None:
        saved = managed["record"].get("fingerprints", {})
        current_snapshot = bool(saved) and all(
            (root / name).is_file()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == value
            for name, value in saved.items()
        )
    rows = trace_rows(
        root, reports["global"] if current_snapshot else {"available": False}
    )
    inventory = test_inventory(reports["global"])
    extra = views.write_views(
        root,
        reports["global"],
        source_name,
        metrics,
        page,
        output=output,
        run=managed["run"] if managed is not None else None,
    )
    output.mkdir(parents=True, exist_ok=True)
    matrix = "<h1>Interactions</h1><p>Curated assertion-based traceability, not measured line/branch coverage. Results come from the current global CPU run.</p>"
    if managed is not None:
        matrix = matrix.replace(
            "current global CPU run",
            "recorded CPU/GPU selection; absent checks remain unverified",
        )
    matrix += '<div class="table-wrap"><table><thead><tr><th>Interaction</th><th>Contract</th><th>Test</th><th>Result</th></tr></thead><tbody>'
    for row in rows:
        components = "".join(
            f'<small><code>{escape(name)}</code> <span class="tag">{escape(owner)}</span></small>'
            for name, owner in row["component_owners"].items()
        )
        source = f"<details><summary>Inspect existing assertions (line {row['line']})</summary><pre>{escape(row['source'])}</pre></details>"
        status_label = {
            "passed referenced CPU checks": "Passed",
            "failed": "Failed",
            "skipped / not fully verified": "Skipped",
            "not verified in a current global run": "Not verified",
        }[row["status"]]
        matrix += f"<tr><td><strong>{escape(row['title'])}</strong><details><summary>Components</summary>{components}</details></td><td>{escape(row['contract'])}</td><td><code>{escape(row['test'])}</code>{source}</td><td>{status_label}<small>{len(row['cases'])} reported cases</small></td></tr>"
    matrix += "</tbody></table></div>"
    (output / "integration-matrix.html").write_text(
        page("Integration matrix", f'<main class="matrix">{matrix}</main>'),
        encoding="utf-8",
    )
    nav = '<a href="#home" data-id="home" aria-current="page">Overview</a>'
    global_report = reports["global"]
    if global_report["available"]:
        path = escape(global_report["path"])
        nav += f'<a href="{path}" target="coverage-report" data-id="global" data-path="{path}">Global Coverage</a>'
    else:
        nav += '<a href="#home" data-id="global" aria-disabled="true">Global Coverage / unavailable</a>'
    nav += '<a href="tests-by-type.html" target="coverage-report" data-id="types" data-path="tests-by-type.html">Tests</a><a href="integration-matrix.html" target="coverage-report" data-id="matrix" data-path="integration-matrix.html">Interactions</a>'
    if managed is not None:
        for phase in managed["phase_reports"]:
            name = phase["compute"]
            views.write_views(
                root,
                phase["report"],
                source_name,
                metrics,
                page,
                output=output / name,
                run=phase["run"],
            )
            nav += f'<a href="{name}/tests-by-type.html" target="coverage-report" data-id="{name}" data-path="{name}/tests-by-type.html">{name.upper()} results</a>'
    global_metrics = global_report.get("metrics", {})
    cards = "".join(
        f'<div class="card"><span class="value">{percent(global_metrics.get(key))}</span>{label}</div>'
        for label, key in [
            ("Statements", "statement_percent"),
            ("Branches", "branch_percent"),
        ]
    )
    stats = inventory["totals"] if inventory else {}
    execution = extra["execution"] or {}
    environment = extra["environment"]
    evidence = (
        '<h2>Global test run</h2><div class="cards">'
        + "".join(
            '<div class="card"><span class="value">'
            + (
                f'<a href="tests-by-type.html#attention" target="coverage-report" data-view="types">{stats[key]}</a>'
                if key in ("failed", "skipped") and stats.get(key, 0)
                else str(stats.get(key, "N/A"))
            )
            + f"</span>{label}</div>"
            for label, key in [
                ("Passed", "passed"),
                ("Failed", "failed"),
                ("Skipped", "skipped"),
            ]
        )
        + "</div>"
    )
    evidence += (
        "<p>Suite wall time: "
        + (
            f"{execution['duration_seconds']:.2f} seconds"
            if execution
            else "not recorded"
        )
        + ".</p>"
    )
    if environment:
        evidence += (
            "<details><summary>Recorded environment: Python "
            + escape(environment["python"])
            + "</summary><p>"
            + escape(environment["platform"])
            + "</p><ul>"
            + "".join(
                "<li>" + escape(name) + ": " + escape(version) + "</li>"
                for name, version in environment["packages"].items()
            )
            + "</ul></details>"
        )
    else:
        evidence += '<p class="muted">Environment not recorded for this report.</p>'
    exports = ""
    if global_report["available"]:
        prefix = Path(global_report["path"]).parent.as_posix()
        exports = (
            '<p class="muted">Export: '
            + " · ".join(
                f'<a href="{prefix}/{name}">{label}</a>'
                for name, label in [
                    ("junit.xml", "JUnit"),
                    ("coverage.json", "Coverage JSON"),
                    ("coverage.xml", "Coverage XML"),
                ]
                if (output / prefix / name).is_file()
            )
            + "</p>"
        )
    about = "<details><summary>About this report</summary><p>One complete CPU run measures every Python file in src/decoderlab. Statement coverage counts executed statements; branch coverage counts taken exits. No percentages are averaged. CPU coverage does not verify CUDA execution.</p><p>Native details show missing statements and missing branch exits, including wholly unexecuted decisions. Excluded source lines are outside the statement denominator. Excluded branches: not quantified by coverage.py (N/Q), never assumed zero. Source ownership validates architectural assignments and supports interaction traceability; it does not define additional coverage measurements.</p></details>"
    unavailable = (
        ""
        if global_report["available"]
        else '<p class="warning">' + escape(global_report["reason"]) + "</p>"
    )
    if global_report["available"] and global_report["exit_code"] != 0:
        unavailable = f'<p class="warning">Test command failed (exit {global_report["exit_code"]}).</p>'
    overview = f'<section id="overview">{unavailable}{evidence}<h2>Coverage</h2><div class="cards">{cards}</div>{exports}{about}</section>'
    if managed is not None:
        record = managed["record"]
        tone = "notice" if record["status"] in {"passed", "running"} else "warning"
        notices = f'<p class="{tone}">{escape(str(record["selection"]))} · {escape(record["compute"])} · {escape(record["status"])}</p>'
        if record.get("error"):
            notices += '<p class="warning">' + escape(record["error"]) + "</p>"
        if not current_snapshot:
            notices += '<p class="warning">Historical snapshot: checkout inputs have changed. Recorded outcomes remain available; current-source interactions are not verified by this run.</p>'
        for phase in record["phases"]:
            if phase.get("diagnostic"):
                notices += (
                    '<p class="warning">'
                    + escape(phase["diagnostic"]["message"])
                    + "</p>"
                )
            name = phase["compute"]
            notices += f'<p>{name.upper()}: {escape(phase["status"])} (process exit {phase["exit_code"]}); <a href="{name}/pytest.log">log</a> · <a href="{name}/run.json">phase metadata</a></p>'
            if (output / name / "environment.json").exists():
                notices += f'<p class="muted"><a href="{name}/environment.json">{name.upper()} environment</a></p>'
            for filename, label in (
                ("junit.xml", "JUnit"),
                ("events.jsonl", "Per-test journal"),
                ("collection.json", "Collected tests"),
            ):
                if (output / name / filename).exists():
                    notices += (
                        f'<a href="{name}/{filename}">{name.upper()} {label}</a> '
                    )
            if phase.get("case_evidence", "").startswith("partial"):
                notices += '<p class="warning">Partial per-test journal only: this phase did not complete. Missing outcomes are unverified, not passes.</p>'
            elif phase.get("exit_code") and not phase.get("cases"):
                notices += '<p class="warning">No testcase outcomes were preserved for this failed phase. Its missing results are unverified, not zero failures.</p>'
            if phase.get("unreported_cases"):
                notices += f'<p class="warning">{phase["unreported_cases"]} collected cases have no completed outcome.</p>'
        overview = overview.replace(
            '<section id="overview">', '<section id="overview">' + notices
        )
        overview = overview.replace("Global test run", "Recorded test results")
        overview = overview.replace(
            "One complete CPU run measures every Python file in src/decoderlab.",
            escape(record["coverage_scope"])
            + ". Coverage measures every Python file in src/decoderlab using compatible phase-data union; unique test outcomes retain CPU/GPU provenance.",
        )
        overview = overview.replace(
            "CPU coverage does not verify CUDA execution.",
            "CPU results do not verify CUDA execution; see the separately recorded GPU phase.",
        )
    script = """<script>
const overview=document.getElementById('overview'),frame=document.getElementById('report-frame');
const links=[...document.querySelectorAll('nav a[data-id]')];
function show(state){const [id,anchor]=state.split(':');const link=links.find(a=>a.dataset.id===id&&!a.hasAttribute('aria-disabled'))||links[0];
const home=link.dataset.id==='home';overview.hidden=!home;frame.hidden=home;
if(!home)frame.src=link.dataset.path+(anchor?'#'+anchor:'');
links.forEach(a=>a===link?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
document.getElementById('report-title').textContent=home?'Coverage dashboard':link.textContent;}
links.forEach(a=>a.addEventListener('click',event=>{event.preventDefault();if(!a.hasAttribute('aria-disabled')){location.hash=a.dataset.id;show(a.dataset.id);}}));
document.querySelectorAll('[data-view]').forEach(a=>a.addEventListener('click',event=>{event.preventDefault();const state=a.dataset.view+':attention';location.hash=state;show(state);}));
addEventListener('hashchange',()=>show(location.hash.slice(1)));show(location.hash.slice(1)||'home');
</script>"""
    body = f'<header><p class="muted">Decoder Lab / CPU verification</p><h1 id="report-title">Coverage dashboard</h1></header><div class="shell"><nav aria-label="Coverage reports">{nav}</nav><main class="content">{overview}<iframe id="report-frame" name="coverage-report" title="Detailed coverage or interaction report" hidden></iframe><noscript>Enable JavaScript for in-page switching, or follow report links in a new tab.</noscript></main></div>'
    if managed is not None:
        body = body.replace(
            "Decoder Lab / CPU verification", "Decoder Lab / CPU and GPU verification"
        )
    (output / "index.html").write_text(
        page("Decoder Lab coverage dashboard", body, script), encoding="utf-8"
    )
    public = {
        key: {k: v for k, v in report.items() if k != "outcomes"}
        for key, report in reports.items()
    }
    (output / "dashboard.json").write_text(
        json.dumps(
            {
                **extra,
                "reports": public,
                "test_inventory": inventory,
                "interactions": [
                    {k: v for k, v in row.items() if k != "source"} for row in rows
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Coverage dashboard:", output / "index.html")
    return reports, rows
