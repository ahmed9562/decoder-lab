"""Denominator, freshness, traceability and offline report regression tests."""

import copy
import json
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

from scripts.testing import coverage_dashboard as dashboard
from scripts.testing import coverage_registry as registry
from tests.tooling.test_cpu_runner import runner

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path):
    for source in registry.runtime_sources(ROOT):
        path = tmp_path / "src/decoderlab" / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value = 1\n", encoding="utf-8")
    for module in (
        "e2e/test_pipeline",
        "integration/training/test_evaluation_config",
        "resilience/test_checkpoint_resume_correctness",
        "resilience/test_data_integrity",
        "numerical/test_hellaswag_optimized",
    ):
        target = tmp_path / "tests" / f"{module}.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "tests" / f"{module}.py", target)
    return tmp_path


@pytest.mark.parametrize(
    "problem", ["unassigned", "overlap", "duplicate", "missing", "unsafe"]
)
def test_ownership_detects_invalid_assignments(project, problem):
    owners = copy.deepcopy(registry.SOURCE_OWNERS)
    if problem == "unassigned":
        (project / "src/decoderlab/new_runtime.py").write_text("x = 1\n")
    elif problem == "overlap":
        owners["evaluation"] += (owners["config_cli"][0],)
    elif problem == "duplicate":
        owners["evaluation"] += (owners["evaluation"][0],)
    elif problem == "missing":
        owners["evaluation"] += ("deleted.py",)
    else:
        owners["evaluation"] += ("../outside.py",)
    with pytest.raises(ValueError):
        registry.validate_ownership(project, owners)


def test_actual_ownership_and_interactions_are_complete():
    assignments = registry.validate_ownership(ROOT)
    assert len(assignments) == len(registry.runtime_sources(ROOT))
    assert registry.validate_interactions(ROOT)


def make_report(names):
    files = {}
    for index, name in enumerate(names):
        row = {
            "num_statements": 9 if index == 0 else 1,
            "covered_lines": 1,
            "num_branches": 2,
            "covered_branches": 0 if index == 0 else 2,
            "excluded_lines": 3 if index == 0 else 0,
            "missing_lines": 8 if index == 0 else 0,
            "missing_branches": 2 if index == 0 else 0,
        }
        files["src/decoderlab/" + name] = {"summary": row}
    totals = {
        key: sum(row["summary"][key] for row in files.values())
        for key in next(iter(files.values()))["summary"]
    }
    return {"meta": {"branch_coverage": True}, "files": files, "totals": totals}


def test_metrics_use_counts_not_mean_percentages_and_reject_wrong_denominator():
    report = make_report(["model.py", "generate.py"])
    result = dashboard.metrics(report, ["model.py", "generate.py"])
    assert result["statement_percent"] == 20.0
    assert result["branch_percent"] == 50.0
    assert result["combined_percent"] == pytest.approx(100 * 4 / 14)
    assert result["missing_lines"] == 8
    assert result["missing_branches"] == 2
    assert result["excluded_lines"] == 3
    assert result["excluded_branches"] is None
    with pytest.raises(ValueError, match="denominator"):
        dashboard.metrics(report, ["model.py"])
    report["totals"]["covered_lines"] += 1
    with pytest.raises(ValueError, match="totals"):
        dashboard.metrics(report, ["model.py", "generate.py"])
    report["totals"]["covered_lines"] -= 1
    report["totals"]["missing_branches"] += 1
    report["files"]["src/decoderlab/model.py"]["summary"]["missing_branches"] += 1
    with pytest.raises(ValueError, match="Missing counts"):
        dashboard.metrics(report, ["model.py", "generate.py"])
    for row in [
        report["totals"],
        *[item["summary"] for item in report["files"].values()],
    ]:
        for key in row:
            row[key] = 0
    empty = dashboard.metrics(report, ["model.py", "generate.py"])
    assert all(
        empty[name] is None
        for name in ("statement_percent", "branch_percent", "combined_percent")
    )


def test_real_coverage_retains_missing_statement_and_branch_details(tmp_path):
    source = tmp_path / "src/decoderlab/model.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "def choose(flag):\n    if flag:\n        return 1\n    return 2\nchoose(True)\n"
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import typing_only_dependency\n"
        "def _unvisited(flag):\n    if flag:\n        return 3\n    return 4\n"
        "class Sample:\n    def choose(self, flag):\n        if flag:\n            return 5\n        return 6\n"
        "Sample().choose(True)\n"
    )
    # A nested collector can interfere with the outer pytest-cov collector,
    # particularly with sys.monitoring. Keep this synthetic measurement isolated.
    script = """
import coverage, os, runpy, sys
from pathlib import Path
source, config = map(Path, sys.argv[1:])
os.environ.pop('COVERAGE_FILE', None)
measured = coverage.Coverage(config_file=str(config), source=[str(source.parent)])
measured.start()
runpy.run_path(str(source))
measured.stop()
measured.save()
measured.json_report()
measured.html_report()
measured.xml_report()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(source), str(ROOT / "pyproject.toml")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    output = tmp_path / "test-results/coverage/all"
    assert (tmp_path / "test-results/coverage/data/.coverage.all").is_file()
    assert not list(tmp_path.glob(".coverage*"))
    assert not (tmp_path / "htmlcov").exists()
    assert (output / "coverage.xml").is_file()
    report = json.loads((output / "coverage.json").read_text())
    result = dashboard.metrics(report, ["model.py"])
    assert result["covered_lines"] == 11 and result["num_statements"] == 16
    assert result["covered_branches"] == 2 and result["num_branches"] == 6
    assert result["missing_branches"] == 4
    assert result["excluded_branches"] is None
    detail = next(iter(report["files"].values()))
    assert detail["missing_lines"] == [4, 10, 11, 12, 17]
    assert [2, 4] in detail["missing_branches"]
    assert {7, 8}.issubset(detail["excluded_lines"])
    assert result["excluded_lines"] == len(detail["excluded_lines"])
    assert list(output.glob("*model_py.html"))
    # Enrich the actual generated HTML, not a hand-crafted approximation.
    (output / "coverage.json").write_text(json.dumps(report), encoding="utf-8")
    originals = {
        name: (output / name).read_text(encoding="utf-8")
        for name in ("index.html", "function_index.html", "class_index.html")
    }
    dashboard.extend_coverage_tables(output)
    from scripts.testing.coverage_native import add_directory_sections

    assets = {
        p.name: p.read_bytes() for p in output.iterdir() if p.suffix in {".js", ".css"}
    }
    add_directory_sections(output)
    native = (output / "index.html").read_text(encoding="utf-8")
    assert 'id="decoderlab-directory-sections"' in native
    assert 'class="index" data-sortable' in native
    assert 'id="filter"' in native and 'id="hide100"' in native
    assert (
        'href="function_index.html"' in native and 'href="class_index.html"' in native
    )
    assert "const files = [...body.rows]" in native
    assert "originalSort(th)" in native and "observer.disconnect()" in native
    assert "coverage.display_covered" in native
    assert "classList.contains('hidden')" in native
    assert "group directories" in native
    assert assets == {
        p.name: p.read_bytes() for p in output.iterdir() if p.suffix in {".js", ".css"}
    }
    add_directory_sections(output)
    assert (output / "index.html").read_text(encoding="utf-8") == native
    assert (
        "decoderlab-directory-sections"
        not in (output / "function_index.html").read_text()
    )
    assert (
        "decoderlab-directory-sections" not in (output / "class_index.html").read_text()
    )
    for name in originals:
        text = (output / name).read_text(encoding="utf-8")
        table = CoverageTable()
        table.feed(text)
        headers = next(
            row
            for row in table.rows
            if any(cell[1].get("id") == "file" for cell in row)
        )
        positions = {
            cell[1]["id"]: i for i, cell in enumerate(headers) if "id" in cell[1]
        }
        missing, excluded = (
            positions["missing_branches"],
            positions["excluded_branches"],
        )
        rows = [row for row in table.rows if row and row[0][0] == "td"]
        assert all(len(row) == len(headers) for row in rows)
        assert all(row[excluded][2] == "N/Q" for row in rows)
        assert all("spacer" in row[excluded][1]["class"] for row in rows)
        assert rows[-1][missing][2] == "4"  # Project total, not a sum of percentages.
        if name == "function_index.html":
            unvisited = next(
                row for row in rows if row[positions["region"]][2] == "_unvisited"
            )
            assert unvisited[missing][2] == "2"
            assert unvisited[positions["partial"]][2] == "0"
        if name == "class_index.html":
            sample = next(
                row for row in rows if row[positions["region"]][2] == "Sample"
            )
            assert sample[missing][2] == "1"
        assert re.findall(r'<a\b[^>]*href="([^"]+)"', text) == re.findall(
            r'<a\b[^>]*href="([^"]+)"', originals[name]
        )
        dashboard.extend_coverage_tables(output)
        assert (output / name).read_text(encoding="utf-8") == text


class CoverageTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = (tag, dict(attrs))
            self.text = []

    def handle_data(self, data):
        if self.cell:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell:
            self.row.append((*self.cell, "".join(self.text).strip()))
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)


def stage_report(root, junit=None):
    # Synthetic report fixture; actual coverage generation is exercised above
    # and by the guarded full reporting workflow.
    output = dashboard.report_directory(root)
    output.mkdir(parents=True, exist_ok=True)
    names = registry.runtime_sources(root)
    (output / "coverage.json").write_text(json.dumps(make_report(names)))
    (output / "index.html").write_text("<!doctype html><title>Fixture coverage</title>")
    (output / "junit.xml").write_text(
        junit
        or '<testsuites><testsuite><testcase classname="tests.e2e.test_pipeline" name="test_full_pipeline_resume_and_generation[epoch]"/></testsuite></testsuites>'
    )
    state = dashboard.snapshot(root)
    dashboard.finish_report(root, state, 0)
    return output


class Navigation(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.frames = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs))
        if tag == "iframe":
            self.frames.append(dict(attrs))


def test_dashboard_links_all_local_reports_and_separates_traceability(project):
    stage_report(project)
    reports, rows = dashboard.build_dashboard(project)
    assert all(report["available"] for report in reports.values())
    html = (project / "test-results/coverage/index.html").read_text(encoding="utf-8")
    parser = Navigation()
    parser.feed(html)
    destinations = [link["data-path"] for link in parser.links if "data-path" in link]
    assert set(destinations) == {
        "all/index.html",
        "integration-matrix.html",
        "tests-by-type.html",
    }
    assert all(
        (project / "test-results/coverage" / path).is_file() for path in destinations
    )
    assert all(not path.startswith(("http:", "https:", "/")) for path in destinations)
    assert parser.frames[0]["name"] == "coverage-report"
    assert "frame.src=link.dataset.path" in html and "hashchange" in html
    assert "No percentages are averaged" in html
    assert "missing branch exits" in html
    assert "Excluded branches: not quantified" in html
    assert "Excluded source lines" in html
    assert "Advanced:" not in html
    assert "execution-tiers.html" not in html
    assert "Global combined" not in html
    assert "About this report" in html
    assert set(reports) == {"global"}
    assert not any(
        broken in html for broken in ("\u00c2\u00b7", "\u00e2\u20ac\u2122", "\ufffd")
    )
    assert "source-coverage.html" not in html
    assert 'data-path="all/index.html"' in html
    assert 'data-path="global-coverage.html"' not in html
    assert "Complete test inventory" not in html
    export = json.loads((project / "test-results/coverage/dashboard.json").read_text())
    assert set(export["test_inventory"]["categories"]) == set(dashboard.CATEGORIES)
    assert export["test_inventory"]["categories"]["integration"]["total"] == 1
    matrix = (project / "test-results/coverage/integration-matrix.html").read_text(
        encoding="utf-8"
    )
    assert "not measured line/branch coverage" in matrix
    assert "Inspect existing assertions" in matrix
    assert sum(row["status"] == "passed referenced CPU checks" for row in rows) == 1
    assert all(
        row["status"] != "passed referenced CPU checks"
        for row in rows
        if row["id"] != "data-training"
    )
    assert "https://" not in html and "<script src=" not in html


@pytest.mark.parametrize(
    "junit,status",
    [
        (
            '<testcase classname="tests.e2e.test_pipeline" name="test_full_pipeline_resume_and_generation[a]"><failure/></testcase>',
            "failed",
        ),
        (
            '<testcase classname="tests.e2e.test_pipeline" name="test_full_pipeline_resume_and_generation[a]"><skipped/></testcase>',
            "skipped / not fully verified",
        ),
        (
            '<testcase classname="tests.numerical.test_model" name="test_forward_shapes"/>',
            "not verified in a current global run",
        ),
    ],
)
def test_matrix_requires_referenced_assertion_test_outcomes(project, junit, status):
    stage_report(
        project, junit=f"<testsuites><testsuite>{junit}</testsuite></testsuites>"
    )
    rows = dashboard.trace_rows(project, dashboard.load_report(project))
    row = next(row for row in rows if row["id"] == "data-training")
    assert row["status"] == status


def test_stale_missing_and_filtered_reports_never_show_current_metrics(project):
    assert dashboard.test_inventory({"available": False}) is None
    counted = dashboard.test_inventory(
        {
            "available": True,
            "outcomes": {
                "tests/cli/test_cli_options.py::test_option": [
                    {"status": "passed"},
                    {"status": "skipped"},
                ],
                "tests/e2e/test_pipeline.py::test_cycle": [{"status": "failed"}],
                "tests/tooling/reproduction/test_reproduction.py::test_plan": [
                    {"status": "passed"}
                ],
                "tests/tooling/test_cpu_runner.py::test_runner": [{"status": "passed"}],
            },
        }
    )
    assert counted is not None
    assert counted["totals"] == {
        "total": 5,
        "passed": 3,
        "failed": 1,
        "skipped": 1,
    }
    assert not dashboard.load_report(project)["available"]
    output = stage_report(project)
    assert dashboard.load_report(project)["available"]
    failing_xml = '<testsuites><testsuite><testcase classname="tests.cli.test_cli_options" name="test_failure"><failure message="&lt;bad&gt;">failure details</failure></testcase><testcase classname="tests.e2e.test_pipeline" name="test_skip"><skipped message="optional dependency absent"/></testcase></testsuite></testsuites>'
    stage_report(project, junit=failing_xml)
    dashboard.build_dashboard(project)
    home = (project / "test-results/coverage/index.html").read_text(encoding="utf-8")
    details = (project / "test-results/coverage/tests-by-type.html").read_text(
        encoding="utf-8"
    )
    assert 'href="tests-by-type.html#attention"' in home
    assert 'id="attention"' in details and "optional dependency absent" in details
    assert "&lt;bad&gt;" in details and "<bad>" not in details
    assert len(dashboard.outcomes(project / "test-results/coverage/all/junit.xml")) == 2
    output = stage_report(project)
    data = output / "coverage.json"
    data.write_text(data.read_text() + "\n")
    assert "artifacts changed" in dashboard.load_report(project)["reason"]
    stage_report(project)
    path = project / "src/decoderlab/model.py"
    path.write_text(path.read_text() + "changed = True\n")
    assert "Stale" in dashboard.load_report(project)["reason"]
    stage_report(project)
    state = json.loads((output / "run.json").read_text())
    state["filtered"] = True
    (output / "run.json").write_text(json.dumps(state))
    assert "Filtered" in dashboard.load_report(project)["reason"]
    (output / "obsolete_source.html").write_text("stale source page")
    (output / "style_old.css").write_text("stale style")
    (output / "keep.txt").write_text("unrelated file")
    other = project / "test-results/quick"
    other.mkdir(parents=True, exist_ok=True)
    (other / "junit.xml").write_text("independent test result")
    dashboard.begin_report(project)
    assert not (output / "coverage.json").exists()
    assert not (output / "obsolete_source.html").exists()
    assert not (output / "style_old.css").exists()
    assert (output / "keep.txt").read_text() == "unrelated file"
    assert (other / "junit.xml").read_text() == "independent test result"
    assert not dashboard.load_report(project)["available"]


def test_traceability_rejects_missing_or_assertion_free_references(project):
    row = registry.INTERACTIONS[0]
    path = project / row["test"].split("::")[0]
    path.write_text("import decoderlab\n")
    with pytest.raises(ValueError, match="Missing referenced test"):
        registry.validate_interactions(project)
    path.write_text(
        "def " + row["test"].split("::")[1] + "():\n    import decoderlab\n"
    )
    with pytest.raises(ValueError, match="no assertions"):
        registry.validate_interactions(project)


def test_dashboard_workflow_selects_only_global_run(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    module = runner()
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append(command) or subprocess.CompletedProcess(command, 0)
        ),
    )
    monkeypatch.setattr(
        module.dashboard,
        "build_dashboard",
        lambda root: (
            {"global": {"available": True}},
            [],
        ),
    )
    assert (
        module.run_dashboard_jobs(
            SimpleNamespace(coverage_dashboard=True, explicit_cpu_mode=True), ["-q"]
        )
        == 0
    )
    assert len(calls) == 1 and "--coverage" in calls[0]
    assert all("--explicit-cpu-mode" in command for command in calls)
    assert module.filtered_selection(["-k", "one_test"])
    assert not module.filtered_selection(["-q", "-W", "error"])
    assert module.filtered_selection(["tests/numerical"])
    calls.clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append(command) or subprocess.CompletedProcess(command, 1)
        ),
    )
    assert (
        module.run_dashboard_jobs(
            SimpleNamespace(coverage_dashboard=True, explicit_cpu_mode=True), ["-q"]
        )
        == 1
    )
    assert len(calls) == 1


def test_source_views_reconcile_counts_and_keep_file_branch_details(project):
    from scripts.testing import coverage_views as views

    raw = make_report(["model.py", "data/datasets.py"])
    groups = views.source_groups(raw, dashboard.source_name, dashboard.metrics)
    assert [g["name"] for g in groups] == ["(package root)", "data"]
    assert sum(g["metrics"]["covered_lines"] for g in groups) == 2
    assert sum(g["metrics"]["num_statements"] for g in groups) == 10
    assert groups[0]["metrics"]["statement_percent"] == pytest.approx(100 / 9)
    assert groups[1]["metrics"]["statement_percent"] == 100
    assert (
        dashboard.metrics(raw, ["model.py", "data/datasets.py"])["statement_percent"]
        == 20
    )
    broken = copy.deepcopy(raw)
    broken["files"]["src/decoderlab/model.py"]["summary"]["missing_branches"] = 0
    with pytest.raises(ValueError, match="Missing counts disagree"):
        views.source_groups(broken, dashboard.source_name, dashboard.metrics)
    output = stage_report(project)
    path = output / "coverage.json"
    report = json.loads(path.read_text())
    first = next(iter(report["files"].values()))
    first.update(missing_lines=[42], missing_branches=[[42, -1]], excluded_lines=[43])
    path.write_text(json.dumps(report))
    dashboard.finish_report(project, dashboard.snapshot(project), 0)
    dashboard.build_dashboard(project)
    # Global JSON remains the authoritative source for native branch details.
    retained = json.loads(path.read_text())
    first_retained = next(iter(retained["files"].values()))
    assert first_retained["missing_branches"] == [[42, -1]]
    assert first_retained["missing_lines"] == [42]
    assert first_retained["excluded_lines"] == [43]
    assert 'data-path="all/index.html"' in (
        project / "test-results/coverage/index.html"
    ).read_text(encoding="utf-8")
    types = views.test_types(
        {
            "tests/e2e/test_pipeline.py::test_cycle": [
                {"status": "passed", "duration_seconds": 1.25}
            ]
        }
    )
    assert types["e2e"]["total"] == 1 and types["e2e"]["case_seconds"] == 1.25
    with pytest.raises(ValueError, match="duration"):
        views.test_types(
            {
                "tests/e2e/test_pipeline.py::test_cycle": [
                    {"status": "passed", "duration_seconds": float("nan")}
                ]
            }
        )
    with pytest.raises(ValueError, match="typed test path"):
        views.test_types({"tests/../test.py::test_cycle": []})
