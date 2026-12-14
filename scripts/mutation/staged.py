"""CPU-parallel / GPU-serial campaigns with independent native mutmut state."""

import hashlib
import html
import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from scripts.mutation import mutation_report
from scripts.mutation import mutation_testing as runner
from scripts.mutation.campaigns import write_json

KILLED = {1, 37}
NO_TESTS = {5, 33}
DEFINITIVE = {0, *KILLED, *NO_TESTS}


def read(path, default=None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def fingerprints(root, support):
    return {
        p.relative_to(root).as_posix(): runner.digest(p)
        for p in runner.snapshot_files(root, support, audit_support=True)
    }


def setup(root, work, workers=4, gpu_device=0, consistency_sample=16, *, config=None):
    """Freeze a pristine base, then make three independently guarded snapshots."""
    root, work = Path(root).resolve(), runner.work_path(root, work)
    if workers < 1 or consistency_sample < 1 or gpu_device < 0:
        raise ValueError(
            "Positive workers/sample and a nonnegative GPU device are required"
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [value.strip() for value in visible.split(",")] if visible is not None else None
    )
    if devices is not None and (
        gpu_device >= len(devices) or devices[gpu_device] in {"", "-1"}
    ):
        raise ValueError("Requested GPU is hidden by CUDA_VISIBLE_DEVICES")
    selector = devices[gpu_device] if devices is not None else str(gpu_device)
    config = config if config is not None else read(root / "configs/mutation.json")
    runner.validate_config(root, config)
    support = config.get("support_files", [])
    identity = runner.environment()
    originals = {
        p.relative_to(root).as_posix(): runner.digest(p)
        for p in runner.snapshot_files(root, support)
    }
    work.mkdir()
    snapshot = work / "snapshot"
    for name in originals:
        source = root / name
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError("Snapshot must contain regular project-local files")
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    current = {
        p.relative_to(root).as_posix(): runner.digest(p)
        for p in runner.snapshot_files(root, support)
    }
    if fingerprints(snapshot, support) != originals or current != originals:
        raise ValueError("Source/tests changed during snapshot creation")
    phases = {}
    for name, count, compute, selection in (
        ("cpu", workers, "cpu", "cpu"),
        ("cpu-one", 1, "cpu", "cpu"),
        ("gpu", 1, "gpu", "gpu"),
    ):
        # Short legacy-compatible managed paths also avoid Windows MAX_PATH.
        phase = snapshot / (".mutation-" + name)
        runner.setup(
            snapshot,
            phase,
            count,
            compute=compute,
            config=config,
            test_selection=selection,
            gpu_device=selector if compute == "gpu" else None,
        )
        phases[name] = {
            "path": phase.relative_to(work).as_posix(),
            "plan_sha256": runner.digest(phase / "plan.json"),
        }
    plan = {
        "kind": "staged",
        "schema": 1,
        "tool": "mutmut==3.10.0",
        "config": config,
        "environment": identity,
        "source_fingerprints": originals,
        "workers": workers,
        "consistency_sample": consistency_sample,
        "gpu_device": selector,
        "requested_gpu_device": gpu_device,
        "phases": phases,
    }
    write_json(work / "plan.json", plan)
    (work / "plan.sha256").write_text(
        runner.digest(work / "plan.json"), encoding="ascii"
    )
    return plan


def verify(work, plan, check_environment=False):
    if plan.get("revalidation_pending"):
        raise ValueError("Revalidation staging is incomplete")
    provenance = work / "REVALIDATION.json"
    if provenance.exists() != ("revalidation_sha256" in plan) or (
        provenance.exists() and runner.digest(provenance) != plan["revalidation_sha256"]
    ):
        raise ValueError("Revalidation provenance changed")
    if (
        fingerprints(work / "snapshot", plan["config"].get("support_files", []))
        != plan["source_fingerprints"]
    ):
        raise ValueError("Pristine staged snapshot changed")
    for name, spec in plan["phases"].items():
        path = work / spec["path"]
        if not path.resolve().is_relative_to(work.resolve()) or path.is_symlink():
            raise ValueError("Phase workspace escaped its campaign")
        if runner.digest(path / "plan.json") != spec["plan_sha256"]:
            raise ValueError(f"Frozen {name} plan changed")
        child = runner.verify(path, check_environment=check_environment)
        if child["source_fingerprints"] != plan["source_fingerprints"]:
            raise ValueError("Phase snapshot identity differs")
    return plan


def phase(work, plan, name):
    path = work / plan["phases"][name]["path"]
    return path, runner.verify(path, check_environment=True)


def outcomes(path, plan):
    return {row["key"]: row for row in mutation_report.inventory(path, plan)}


def identity(path, plan):
    rows = outcomes(path, plan)
    diffs = read(path / "diffs.json", {})
    if set(rows) != set(diffs) or not rows:
        raise ValueError("Native inventory/diff export is missing or incomplete")
    return {
        key: {"source": row["source"], "diff": diffs[key]} for key, row in rows.items()
    }


def generate(path, plan):
    with (path / "generation.log").open("a", encoding="utf-8") as log:
        for args in (("generate", str(plan["workers"])), ("export",)):
            code = runner.execute_native(runner.native_command(path, *args), path, log)
            if code:
                raise ValueError(
                    f"Native generation/export failed ({code}); see {path / 'generation.log'}"
                )
    return identity(path, plan)


def baseline(path, plan, *, output=None):
    """A clean source baseline is required independently of mutant outcomes."""
    attempt = Path(tempfile.mkdtemp(prefix="baseline-", dir=output or path))
    command = [
        sys.executable,
        "-m",
        "pytest",
        *plan["config"]["tests"],
        "-m",
        "gpu"
        if plan["compute"] == "gpu"
        else "gpu or not gpu"
        if plan["compute"] == "cpu+gpu"
        else "not gpu",
        "-q",
        "-p",
        "no:cacheprovider",
        "--junitxml=" + str(attempt / "junit.xml"),
    ]
    if plan["compute"] in {"gpu", "cpu+gpu"}:
        command.append("--run-gpu")
    env = runner.execution_environment(path)
    env["DECODERLAB_MUTATION_PREFLIGHT"] = "1"
    with (attempt / "pytest.log").open("w", encoding="utf-8") as log:
        code = runner.execute_native(command, path, log, env=env)
    junit = attempt / "junit.xml"
    cases = ET.parse(junit).findall(".//testcase") if junit.exists() else []
    passed = sum(
        not any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
        for case in cases
    )
    failed = sum(
        any(case.find(tag) is not None for tag in ("failure", "error"))
        for case in cases
    )
    gate = code or (2 if not passed or failed else 0)
    write_json(
        attempt / "result.json",
        {
            "exit": code,
            "gate_exit": gate,
            "command": command,
            "passed": passed,
            "failed": failed,
            "collected": len(cases),
        },
    )
    if gate:
        raise ValueError(
            f"Unmutated {plan['compute']} baseline failed ({gate}); see {attempt}"
        )


def compare_controls(one, many, selected):
    differences = [
        key
        for key in selected
        if one[key]["exit"] != many[key]["exit"] or one[key]["exit"] not in DEFINITIVE
    ]
    if differences or not any(one[key]["exit"] in {0, *KILLED} for key in selected):
        raise ValueError(
            "CPU one/multiple-worker controls disagree or are inconclusive: "
            + repr(differences)
        )


def candidates(rows):
    return sorted(key for key, row in rows.items() if row["exit"] not in KILLED)


def combined(cpu, gpu):
    """Interpretation only. Native codes and phase caches are never rewritten."""
    if cpu in KILLED:
        return "detected (CPU native)"
    if cpu is None:
        return "not checked"
    if cpu not in DEFINITIVE or (gpu is not None and gpu not in DEFINITIVE):
        return "unresolved"
    if gpu is None:
        return "not checked"
    if gpu in KILLED:
        return "detected (GPU native)"
    return "no tests" if cpu in NO_TESTS and gpu in NO_TESTS else "survived"


def report(work, plan):
    from collections import Counter

    data = {}
    for name in ("cpu", "gpu", "cpu-one"):
        path = work / plan["phases"][name]["path"]
        child = runner.verify(path)
        mutation_report.render(path, child)
        data[name] = outcomes(path, child)
    rows = []
    document = read(work / "REVALIDATION.json")
    for key, cpu in sorted(data["cpu"].items()):
        if document is not None and key not in document["targets"]:
            continue
        gpu = data["gpu"].get(key)
        rows.append(
            {
                "key": key,
                "source": cpu["source"],
                "cpu": cpu,
                "gpu": gpu,
                "combined": combined(cpu["exit"], gpu["exit"] if gpu else None),
            }
        )
    result = {
        "plan": plan,
        "classification": "Native phase verdicts, not independently confirmed kills",
        "execution": read(work / "execution.json", {}),
        "counts": dict(Counter(r["combined"] for r in rows)),
        "controls": read(work / "controls.json", {}),
        "rows": rows,
    }
    if document is not None:
        from scripts.mutation.staged_revalidation import transitions

        result["revalidation"] = {
            **document,
            "transitions": transitions(work, plan, document, rows),
        }
        result["complete"] = all(
            row["transition"] in {"SURVIVED → KILLED", "SURVIVED → SURVIVED"}
            for row in result["revalidation"]["transitions"]
        )
    output = work / "report"
    output.mkdir(exist_ok=True)
    write_json(output / "results.json", result)
    links = " | ".join(
        f'<a href="../{spec["path"]}/report/index.html">{html.escape(name)} native report</a>'
        for name, spec in plan["phases"].items()
    )
    body = "".join(
        f"<tr><td>{html.escape(r['key'])}</td><td>{html.escape(str(r['cpu']['status']))}</td><td>{html.escape(str(r['gpu']['status'] if r['gpu'] else 'not checked'))}</td><td>{html.escape(r['combined'])}</td></tr>"
        for r in rows
    )
    revalidation_html = ""
    if document is not None:
        transition_rows = "".join(
            f"<tr><td>{html.escape(row['key'])}</td><td>{html.escape(row['transition'])}</td></tr>"
            for row in result["revalidation"]["transitions"]
        )
        revalidation_html = (
            "<h2>Survivor revalidation</h2><p>Only previous combined survivors are scored. A separate CPU worker-control sample is excluded from survivor totals. Parent evidence is unchanged; phase caches are fresh.</p><p>Parent: "
            + html.escape(document["parent"])
            + "</p><table><tr><th>Mutant</th><th>Transition</th></tr>"
            + transition_rows
            + "</table>"
        )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Staged mutation results</title>'
        "<style>body{font:15px system-ui;max-width:1400px;margin:2em auto;padding:1em}table{border-collapse:collapse;width:100%}td,th{padding:.5em;border-bottom:1px solid #ccc;text-align:left}td:first-child{overflow-wrap:anywhere}</style>"
        "<h1>Staged mutation results</h1><p>CPU parallel, then GPU serial. Native results remain authoritative. "
        "Timeouts, crashes and tool errors are unresolved, never credited as kills. Detection means a native test rejection; "
        "Native detections have not been independently confirmed. CPU controls check a sample, not the whole inventory. "
        "The GPU native report retains the full generated inventory: CPU detections are intentionally not executed there.</p>"
        + links
        + revalidation_html
        + '<p><a href="results.json">Full results and provenance</a></p><pre>'
        + html.escape(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in {"rows", "plan", "revalidation"}
                },
                indent=2,
            )
        )
        + "</pre><table><tr><th>Mutant</th><th>CPU native</th><th>GPU native</th><th>Combined interpretation</th></tr>"
        + body
        + "</table>",
        encoding="utf-8",
    )
    return result


def completed(work, plan):
    execution = read(work / "execution.json", {})
    if execution.get("state") != "finished" or execution.get("exit") != 0:
        return False
    document = read(work / "REVALIDATION.json")
    if document is not None and not document["targets"]:
        return True
    canonical = read(work / "inventory.json", {})
    if not canonical:
        return False
    cpu, cp = phase(work, plan, "cpu")
    gpu, gp = phase(work, plan, "gpu")
    if identity(cpu, cp) != canonical:
        raise ValueError("Native mutation identity changed in a completed campaign")
    cr, gr = outcomes(cpu, cp), outcomes(gpu, gp)
    targets = set(document["targets"]) if document is not None else set(canonical)
    if not targets <= cr.keys() or any(cr[key]["exit"] is None for key in targets):
        return False
    gpu_targets = [key for key in targets if cr[key]["exit"] not in KILLED]
    if any(key not in gr or gr[key]["exit"] is None for key in gpu_targets):
        return False
    if document is None or gpu_targets:
        if identity(gpu, gp) != canonical:
            raise ValueError("Native GPU identity changed in a completed campaign")
        if read(gpu / "execution.json", {}).get("native_exit") != 0:
            return False
    if plan["workers"] > 1:
        controls = read(work / "controls.json", {})
        if controls.get("state") != "passed" or not controls.get("sample"):
            return False
        one, op = phase(work, plan, "cpu-one")
        compare_controls(outcomes(one, op), cr, controls["sample"])
    return read(cpu / "execution.json", {}).get("native_exit") == 0


def run(work, plan, selected_phase="all"):
    """Resume finished work; only unresolved CPU candidates enter the GPU cache."""
    if (work / "REVALIDATION.json").exists():
        raise ValueError("A staged revalidation child cannot execute a full campaign")
    if completed(work, plan):
        print(
            f"Campaign already completed. Report: {work / 'report/index.html'}",
            flush=True,
        )
        return 0
    code = 2
    write_json(work / "execution.json", {"state": "running", "phase": selected_phase})
    try:
        cpu, cpu_plan = phase(work, plan, "cpu")
        if selected_phase in {"all", "cpu"}:
            with runner.locked(cpu):
                baseline(cpu, cpu_plan)
                canonical = generate(cpu, cpu_plan)
                frozen = read(work / "inventory.json")
                if frozen is not None and frozen != canonical:
                    raise ValueError("Native mutation identity changed")
                write_json(work / "inventory.json", canonical)
                if not (work / "controls.json").exists() and plan["workers"] > 1:
                    one, one_plan = phase(work, plan, "cpu-one")
                    with runner.locked(one):
                        if generate(one, one_plan) != canonical:
                            raise ValueError("Control mutation IDs/source/diffs differ")
                        baseline(one, one_plan)
                        selected = sorted(
                            canonical,
                            key=lambda key: hashlib.sha256(key.encode()).hexdigest(),
                        )[: plan["consistency_sample"]]
                        for path, child in ((one, one_plan), (cpu, cpu_plan)):
                            code = runner.run(path, child, selected)
                            if code:
                                return code
                        compare_controls(
                            outcomes(one, one_plan), outcomes(cpu, cpu_plan), selected
                        )
                        write_json(
                            work / "controls.json",
                            {
                                "state": "passed",
                                "sample": selected,
                                "workers": [1, plan["workers"]],
                            },
                        )
                code = runner.run(cpu, cpu_plan)
                if code:
                    return code
        cpu_rows = outcomes(cpu, cpu_plan)
        execution = read(cpu / "execution.json", {})
        if (
            not cpu_rows
            or any(r["exit"] is None for r in cpu_rows.values())
            or execution.get("native_exit") != 0
        ):
            raise ValueError("CPU phase is incomplete; run --phase cpu first")
        if selected_phase == "cpu":
            code = 0
            return code
        gpu, gpu_plan = phase(work, plan, "gpu")
        with runner.locked(gpu):
            baseline(gpu, gpu_plan)
            canonical = read(work / "inventory.json")
            if (
                not canonical
                or generate(gpu, gpu_plan) != canonical
                or identity(cpu, cpu_plan) != canonical
            ):
                raise ValueError("CPU/GPU mutation IDs/source/diffs differ")
            targets = candidates(cpu_rows)
            print(
                f"CPU inventory: {len(cpu_rows)} | GPU candidates: {len(targets)} | GPU workers: 1 (spawn)",
                flush=True,
            )
            write_json(work / "gpu-candidates.json", targets)
            existing = outcomes(gpu, gpu_plan)
            pending = [key for key in targets if existing[key]["exit"] is None]
            code = runner.run(gpu, gpu_plan, pending)
            if code == 0 and any(
                outcomes(gpu, gpu_plan)[key]["exit"] is None for key in targets
            ):
                code = 2
        return code
    except KeyboardInterrupt:
        code = 130
        return code
    except Exception:
        code = 2
        raise
    finally:
        write_json(
            work / "execution.json",
            {
                "state": "interrupted"
                if code == 130
                else "cpu finished"
                if code == 0 and selected_phase == "cpu"
                else "finished"
                if code == 0
                else "failed",
                "exit": code,
                "phase": selected_phase,
            },
        )
        report(work, plan)
