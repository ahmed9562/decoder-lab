"""Offline CPU/GPU execution evidence; unique test totals and native coverage union."""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


@contextmanager
def project_directory(root):
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


def fingerprint(root):
    paths = [root / "pyproject.toml"]
    paths += [
        p
        for folder in ("src", "tests", "scripts", "reproduction")
        for p in (root / folder).rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    paths += [
        p
        for p in (root / "configs").rglob("*")
        if p.is_file() and p.suffix in {".yaml", ".json"}
    ]
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
        if p.is_file()
    }


def cases(path):
    if not path.exists():
        return []
    result = []
    for node in ET.parse(path).findall(".//testcase"):
        status = next(
            (
                name
                for tag, name in (
                    ("error", "error"),
                    ("failure", "failed"),
                    ("skipped", "skipped"),
                )
                if node.find(tag) is not None
            ),
            "passed",
        )
        detail = next(
            (
                node.find(tag)
                for tag in ("error", "failure", "skipped")
                if node.find(tag) is not None
            ),
            None,
        )
        result.append(
            {
                "id": node.get("classname", "") + "::" + node.get("name", ""),
                "status": status,
                "seconds": float(node.get("time", "0")),
                "detail": ""
                if detail is None
                else detail.get("message", "") + (detail.text or ""),
            }
        )
    return result


def unique_cases(phases):
    grouped = {}
    for phase in phases:
        for case in phase.get("cases", []):
            if phase["compute"] in grouped.get(case["id"], {}):
                raise ValueError("Duplicate test identity in phase: " + case["id"])
            grouped.setdefault(case["id"], {})[phase["compute"]] = case
    priority = {"error": 0, "failed": 1, "passed": 2, "skipped": 3}
    return [
        {
            "id": name,
            "phases": entries,
            "status": min(
                (r["status"] for r in entries.values()), key=priority.__getitem__
            ),
        }
        for name, entries in sorted(grouped.items())
    ]


def combine_coverage(root, work, phases):
    import coverage

    from scripts.testing.coverage_dashboard import extend_coverage_tables
    from scripts.testing.coverage_native import add_directory_sections

    phases = [p for p in phases if p.get("status") != "not applicable"]
    files = [work / phase["compute"] / "coverage/data/.coverage" for phase in phases]
    if not files or not all(p.is_file() for p in files):
        return {
            "available": False,
            "reason": "A requested phase has no coverage database",
        }
    environments = [
        json.loads(
            (work / phase["compute"] / "environment.json").read_text(encoding="utf-8")
        )
        for phase in phases
    ]
    compatible = [
        {k: e[k] for k in ("python", "platform", "packages")} for e in environments
    ]
    for entry in compatible:
        entry["packages"] = dict(entry["packages"])
        if "torch" in entry["packages"]:
            # CPU/CUDA wheel tags may differ intentionally; base versions and
            # other measured dependencies still have to match.
            entry["packages"]["torch"] = entry["packages"]["torch"].split("+", 1)[0]
    if any(e != compatible[0] for e in compatible):
        raise ValueError("Phase environments differ; refusing to combine coverage")
    output = work / "coverage"
    (output / "data").mkdir(parents=True, exist_ok=True)
    with project_directory(root):
        cov = coverage.Coverage(
            data_file=str(output / "data/.coverage"),
            config_file=str(root / "pyproject.toml"),
        )
        cov.combine(data_paths=[str(p) for p in files], strict=True, keep=True)
        cov.save()
        cov.html_report(directory=str(output), ignore_errors=False)
        cov.json_report(outfile=str(output / "coverage.json"))
        cov.xml_report(outfile=str(output / "coverage.xml"))
        extend_coverage_tables(output)
        add_directory_sections(output)
    payload = json.loads((output / "coverage.json").read_text(encoding="utf-8"))
    totals = payload["totals"]
    statements, branches = totals["num_statements"], totals["num_branches"]
    return {
        "available": True,
        "totals": totals,
        "statement_percent": 100 * totals["covered_lines"] / statements
        if statements
        else 100,
        "branch_percent": 100 * totals["covered_branches"] / branches
        if branches
        else 100,
        "combined_percent": 100
        * (totals["covered_lines"] + totals["covered_branches"])
        / (statements + branches)
        if statements + branches
        else 100,
    }


def as_outcomes(rows):
    result = {}
    for row in rows:
        classname, name = row["id"].rsplit("::", 1)
        parts = classname.removeprefix("tests.").split(".")
        end = next(
            (i + 1 for i, p in enumerate(parts) if p.startswith("test_")), len(parts)
        )
        family = "tests/" + "/".join(parts[:end]) + ".py::" + name.split("[", 1)[0]
        result.setdefault(family, []).append(
            {
                "name": name,
                "status": "failed" if row["status"] == "error" else row["status"],
                "duration_seconds": row.get("seconds", 0),
                "message": row.get("detail", ""),
            }
        )
    return result


def render(work, record):
    from scripts.testing import coverage_dashboard as dashboard

    rows = unique_cases(record["phases"])
    record["unique_counts"] = dict(Counter(r["status"] for r in rows))
    write(work / "run.json", record)
    combined = []
    phase_reports = []
    environment = None
    wall = 0
    for phase in record["phases"]:
        env_path = work / phase["compute"] / "environment.json"
        env = (
            json.loads(env_path.read_text(encoding="utf-8"))
            if env_path.exists()
            else None
        )
        if env and {"python", "platform", "packages"} <= env.keys():
            environment = environment or env
        wall += phase.get("wall_seconds", 0)
        phase_reports.append(
            {
                "compute": phase["compute"],
                "report": {
                    "available": False,
                    "execution_available": True,
                    "outcomes": as_outcomes(phase["cases"]),
                },
                "run": {
                    "execution": {"duration_seconds": phase.get("wall_seconds", 0)},
                    "environment": env,
                },
            }
        )
    for row in rows:
        actual = next(
            (c for c in row["phases"].values() if c["status"] == row["status"]),
            next(iter(row["phases"].values())),
        )
        combined.append({**actual, "id": row["id"], "status": row["status"]})
    coverage = record.get("coverage", {})
    report = {
        "available": coverage.get("available", False),
        "execution_available": True,
        "reason": coverage.get("reason", "Coverage not requested or unavailable"),
        "path": "coverage/index.html",
        "metrics": coverage,
        "exit_code": record.get("exit_code", 0),
        "outcomes": as_outcomes(combined),
    }
    managed = {
        "record": record,
        "report": report,
        "run": {"execution": {"duration_seconds": wall}, "environment": environment},
        "phase_reports": phase_reports,
    }
    dashboard.build_dashboard(
        Path(__file__).resolve().parents[2], managed=managed, output=work
    )
    return record
