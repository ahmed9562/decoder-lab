"""Regression coverage for CPU-only, non-destructive evidence analysis."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reproduction.analysis.analyze_reproduction import (
    analyze,
    compare,
    paired_changes,
    summarize,
)
from reproduction.analysis.reproduction_records import Evidence, checks, collect, number


def run_dir(tmp_path, status="completed", passed=True):
    raw = tmp_path / "raw"
    raw.mkdir()
    manifest = {
        "plan": {"jobs": [{"id": "correctness", "category": "correctness"}]},
        "jobs": [{"id": "correctness", "status": status}],
    }
    (raw / "manifest.json").write_text(json.dumps(manifest))
    (raw / "correctness").mkdir()
    (raw / "correctness/report.json").write_text(
        json.dumps({"status": "completed", "passed": passed})
    )
    return raw


def test_analysis_preserves_raw_and_exports(tmp_path):
    raw = run_dir(tmp_path)
    before = {p: p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    out = tmp_path / "analysis"
    r = analyze(raw, out, "generation_head")
    assert r["assessment"]["failed_checks"] == 0
    assert r["jobs"][0]["checks"] == "passed"
    assert {p: p.read_bytes() for p in before} == before
    assert {p.name for p in out.iterdir()} == {
        "report.md",
        "report.html",
        "analysis.json",
        "metrics.csv",
    }
    with zipfile.ZipFile(out.with_suffix(".zip")) as archive:
        assert "report.html" in archive.namelist()
    with pytest.raises(FileExistsError):
        analyze(raw, out, "generation_head")
    with pytest.raises(ValueError):
        analyze(raw, raw / "analysis", "generation_head")


@pytest.mark.parametrize(
    "status,passed", [("failed", True), ("completed", False), ("missing", True)]
)
def test_failed_gate_is_explicit(tmp_path, status, passed):
    raw = run_dir(tmp_path, status, passed)
    r = analyze(raw, tmp_path / "analysis", "generation_head")
    assert r["measurements"] == []
    assert any("gate" in issue for issue in r["issues"])


@pytest.mark.parametrize(
    "member",
    ["../manifest.json", "/manifest.json", "a\\manifest.json", "C:/manifest.json"],
)
def test_reject_unsafe_archive(tmp_path, member):
    p = tmp_path / "raw.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(member.replace("\\", "/"), "{}")
    if "\\" in member:
        p.write_bytes(
            p.read_bytes().replace(member.replace("\\", "/").encode(), member.encode())
        )
    with pytest.raises(ValueError, match="Unsafe"):
        Evidence(p)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "12"])
def test_invalid_numeric(value):
    with pytest.raises(ValueError):
        number(value)


def test_nonfinite_json(tmp_path):
    raw = run_dir(tmp_path)
    (raw / "manifest.json").write_text('{"bad":NaN}')
    with pytest.raises(ValueError, match="Nonfinite"):
        Evidence(raw)


def test_no_false_boolean_inference():
    assert checks({"cuda_initialized": False, "passed": True}) == [
        {"path": "passed", "passed": True}
    ]


def test_settings_mismatch_withholds_delta():
    observed = [
        {
            "case": "x",
            "metric": "speed",
            "unit": "tokens/s",
            "median": 20,
            "protocol": {"batch": 8},
        }
    ]
    reference = [{**observed[0], "median": 10, "protocol": {"batch": 16}}]
    r = compare(observed, reference)[0]
    assert (
        not r["eligible"] and r["delta"] is None and r["differing_fields"] == ["batch"]
    )
    reference[0]["protocol"] = {"batch": 8}
    assert compare(observed, reference)[0]["percent_change"] == 100
    reference[0]["protocol"] = {"batch": None}
    assert compare(observed, reference)[0]["unknown_fields"] == ["batch"]


def test_protocols_not_pooled():
    row = {
        "case": "x",
        "metric": "speed",
        "unit": "tokens/s",
        "value": 10,
        "protocol": {"batch": 8},
    }
    assert len(summarize([row, {**row, "protocol": {"batch": 16}}])) == 2


def test_pairing_requires_input_identity_and_repeat():
    base = {
        "case": "T32/cache-0/baseline",
        "metric": "tokens_per_second",
        "repeat": 1,
        "pairing": {"input": "a"},
        "value": 10,
    }
    opt = {**base, "case": "T32/cache-0/optimized", "value": 20}
    assert paired_changes([base, opt])[0]["speedup"] == 2
    assert paired_changes([base, {**opt, "pairing": {"input": "b"}}]) == []
    assert paired_changes([base, {**opt, "repeat": 2}]) == []


def test_duplicate_plan_rejected(tmp_path):
    raw = run_dir(tmp_path)
    p = raw / "manifest.json"
    m = json.loads(p.read_text())
    m["plan"]["jobs"] *= 2
    p.write_text(json.dumps(m))
    view = Evidence(raw)
    with pytest.raises(ValueError, match="duplicate"):
        collect(view, "generation_head")
    view.close()


def test_missing_rank_excludes_measurement(tmp_path):
    raw = run_dir(tmp_path)
    (raw / "manifest.json").write_text(
        json.dumps(
            {
                "plan": {"jobs": [{"id": "r1", "ranks": 2, "implementation": "ours"}]},
                "jobs": [{"id": "r1", "status": "completed"}],
            }
        )
    )
    r = analyze(raw, tmp_path / "analysis", "native_architecture")
    assert not r["measurements"] and r["assessment"]["invalid_jobs"] == 1


def test_html_escapes_input(tmp_path):
    raw = run_dir(tmp_path, "<script>alert(1)</script>")
    analyze(raw, tmp_path / "analysis", "generation_head")
    text = (tmp_path / "analysis/report.html").read_text(encoding="utf-8")
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_failed_gate_withholds_otherwise_valid_benchmark(tmp_path):
    raw = run_dir(tmp_path, passed=False)
    p = raw / "manifest.json"
    m = json.loads(p.read_text())
    job = {
        "id": "r1",
        "category": "benchmark",
        "prompt_length": 32,
        "use_cache": False,
        "new_tokens": 2,
        "warmup": 1,
        "timed_trials": 1,
        "implementation": "baseline",
        "repeat": 1,
    }
    m["plan"]["jobs"].append(job)
    m["jobs"].append({"id": "r1", "status": "completed"})
    p.write_text(json.dumps(m))
    (raw / "r1").mkdir()
    report = {
        "status": "completed",
        "prompt_sha256": "abc",
        "artifacts": {},
        "trials": [
            {
                "generated_ids": [1, 2],
                "tokens_per_second": 10,
                "peak_allocated_bytes": 1024,
                "peak_reserved_bytes": 2048,
            }
        ],
    }
    (raw / "r1/report.json").write_text(json.dumps(report))
    result = analyze(raw, tmp_path / "analysis", "generation_head")
    assert result["jobs"][1]["issues"] == []
    assert result["measurements"] == []
    assert "gate failed" in (tmp_path / "analysis/report.md").read_text(
        encoding="utf-8"
    )


def test_all_notebooks_offer_analysis():
    for path in (Path(__file__).resolve().parents[3] / "notebooks").glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        sources = [
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        ]
        assert any(
            "reproduction/analysis/analyze_reproduction.py" in text for text in sources
        ), path.name


def test_import_does_not_load_torch():
    import subprocess

    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;sys.path.insert(0,sys.argv[1]);from reproduction.analysis import analyze_reproduction;assert 'torch' not in sys.modules",
            str(root),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "name",
    [
        p.name
        for p in (Path(__file__).resolve().parents[3] / "notebooks").glob("*.ipynb")
    ],
)
def test_analysis_dry_cell_needs_no_notebook_display_library(
    name, tmp_path, monkeypatch
):
    import builtins
    import subprocess

    root = Path(__file__).resolve().parents[3]
    notebook = json.loads((root / "notebooks" / name).read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][-1]["source"])
    original = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name.startswith("IPython"):
            raise AssertionError("Dry analysis must not require IPython")
        return original(name, *args, **kwargs)

    def unexpected(*args, **kwargs):
        raise AssertionError("Dry analysis launched a process")

    monkeypatch.setattr(builtins, "__import__", import_module)
    monkeypatch.setattr(subprocess, "run", unexpected)
    scope = {
        "REPO": root,
        "OUTPUT": tmp_path / "missing",
        "QUALITY_OUTPUT": tmp_path / "quality",
        "DIAGNOSTIC_OUTPUT": tmp_path / "diagnostics",
    }
    exec(compile(source, "analysis-dry", "exec"), scope)  # noqa: S102 - Execute trusted notebook cell with imports/process creation guarded.
    assert not list(tmp_path.iterdir())
