"""CPU-only plan/formula/report tests. No GPU subprocess is launched here."""

import copy
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def module():
    spec = importlib.util.spec_from_file_location(
        "performance_study", ROOT / "reproduction/performance/performance_study.py"
    )
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_plan_has_paired_strong_and_weak_scaling(tmp_path):
    m = module()
    jobs = m.build_plan(ROOT, "a", "d", "h", "r", tmp_path)
    assert len(jobs) == 48
    for block in range(1, 6):
        rows = {j["condition"]: j for j in jobs if j["block"] == block}
        assert len(rows) == 8
        for name, ranks, accum in [
            ("compiled", 2, 4),
            ("single-strong", 1, 8),
            ("single-weak", 1, 4),
        ]:
            job = rows[name]
            cmd = job["command"]
            assert job["ranks"] == ranks and cmd[
                cmd.index("--accumulation") + 1
            ] == str(accum)
        assert 8 * 8 * 1 == 8 * 4 * 2
    assert jobs == m.build_plan(ROOT, "a", "d", "h", "r", tmp_path)
    assert len({j["name"] for j in jobs}) == 48
    assert all("--run-gpu" in j["command"] for j in jobs)
    names = [j["name"] for j in jobs]
    assert (
        names.index("nsys-eager")
        < names.index("ncu-eager")
        < names.index("r01-compiled")
    )


def test_capture_commands_are_bounded_and_not_benchmarks(tmp_path):
    jobs = module().build_plan(
        ROOT, "a", "d", "h", "r", tmp_path, groups=["nsys", "ncu", "torch_trace"]
    )
    assert len(jobs) == 6 and all(j["kind"] == "capture" for j in jobs)
    ncu = next(j for j in jobs if j["tool"] == "ncu")
    assert (
        "--launch-count" in ncu["command"]
        and "__SELECT_FROM_SYSTEMS__" in ncu["command"]
    )
    assert next(j for j in jobs if j["tool"] == "nsys")["command"][0] == "nsys"
    with pytest.raises(ValueError):
        module().build_plan(ROOT, "a", "d", "h", "r", tmp_path, groups=[])


def report(rank, seconds):
    return {
        "passed": True,
        "rank": rank,
        "world_size": 2,
        "tokens": 1000,
        "measured_attempts": 10,
        "window_start_tokens": 100,
        "window_end_tokens": 1100,
        "dataset_identity": {"train": "x"},
        "global_sequences_per_attempt": 64,
        "optimizer_updates_measured": 10,
        "skipped_updates_measured": 0,
        "measured_seconds": seconds,
        "sampler_start": {"world_size": 2, "position": 4},
        "sampler_end": {"world_size": 2, "position": 8},
        "input_checkpoint_sha256": "a",
        "input_tokenizer_sha256": "b",
        "precision": "fp16",
        "optimizer_configuration": {"lr": 1},
        "settings": {"microbatch": 8, "accumulation": 4, "seed": 1337},
        "source_step_sha256": "c",
        "peak_allocated_bytes": 100,
        "peak_reserved_bytes": 200,
    }


def test_rank_reduction_uses_slowest_and_rejects_mismatch():
    m = module()
    a, b = report(0, 2), report(1, 4)
    reduced = m.reduce_ranks([a, b])
    assert reduced["tokens_per_second"] == 250
    b["tokens"] = 2000
    with pytest.raises(ValueError, match="Rank disagreement"):
        m.reduce_ranks([a, b])
    with pytest.raises(ValueError):
        m.reduce_ranks([a, a])


def test_scaling_formulas_and_invalid_pairs():
    m = module()
    base = m.reduce_ranks([report(0, 5), report(1, 5)])
    strong = copy.deepcopy(base)
    strong.update(ranks=1, seconds=8, tokens_per_second=125, accumulation=8)
    weak = copy.deepcopy(base)
    weak.update(
        ranks=1, seconds=4, tokens=500, tokens_per_second=125, global_sequences=32
    )
    rows = [
        {
            "name": name,
            "block": 1,
            "condition": name,
            "kind": "benchmark",
            "status": "completed",
            "aggregate": data,
        }
        for name, data in [
            ("compiled", base),
            ("single-strong", strong),
            ("single-weak", weak),
        ]
    ]
    pairs = m.paired_statistics(rows)["pairs"]
    s = next(p for p in pairs if p["comparison"] == "single-strong")
    w = next(p for p in pairs if p["comparison"] == "single-weak")
    assert s["speedup"] == pytest.approx(1.6) and s["efficiency"] == pytest.approx(0.8)
    assert w["throughput_speedup"] == pytest.approx(1.6) and w[
        "efficiency"
    ] == pytest.approx(0.8)
    rows[1]["aggregate"]["skipped"] = 1
    assert not next(
        p
        for p in m.paired_statistics(rows)["pairs"]
        if p["comparison"] == "single-strong"
    )["comparable"]
    rows[2]["aggregate"]["tokens"] = 600
    assert not next(
        p
        for p in m.paired_statistics(rows)["pairs"]
        if p["comparison"] == "single-weak"
    )["comparable"]


def test_failed_jobs_and_captures_never_make_scaling_results():
    rows = [
        {
            "block": 1,
            "condition": "compiled",
            "kind": "capture",
            "status": "completed",
            "aggregate": {},
        },
        {
            "block": 1,
            "condition": "single-strong",
            "kind": "benchmark",
            "status": "failed",
            "aggregate": {},
        },
    ]
    assert module().paired_statistics(rows)["pairs"] == []


def test_execution_gate_before_any_subprocess(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(
        m.subprocess, "Popen", lambda *a, **k: pytest.fail("Unexpected process")
    )
    with pytest.raises(PermissionError, match="GPU execution required"):
        m.run_study([], ROOT, "a", "d", "h", "r", tmp_path)
    assert not list(tmp_path.iterdir())


def test_hotspot_selection_uses_duration_not_collective(tmp_path):
    path = tmp_path / "kernels.csv"
    path.write_text(
        'Preparing report\n"Time (%)","Total Time (ns)","Name"\n90,900,"ncclKernel"\n8,80,"void gemm<float>()"\n2,20,"other"\n'
    )
    choice = module().choose_hotspot(path)
    assert choice["name"] == "void gemm<float>()" and choice["regex"].startswith(
        "regex:"
    )
    path.write_text("No report")
    with pytest.raises(ValueError):
        module().choose_hotspot(path)


def test_archive_keeps_profiles_and_excludes_caches_weights(tmp_path):
    out = tmp_path / "study"
    out.mkdir()
    for name in (
        "study_manifest.json",
        "test/capture.nsys-rep",
        "test/compiler_cache/temp.json",
        "test/weights.pt",
        "study-summary.png",
    ):
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    archive = module().archive_study(out)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {
            "study_manifest.json",
            "test/capture.nsys-rep",
            "study-summary.png",
            "archive_exclusions.json",
        }
    with pytest.raises(FileExistsError):
        module().archive_study(out)


def test_new_probe_requires_explicit_gpu_flag(tmp_path):
    target = tmp_path / "not-created"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "reproduction/shared/performance_probe.py"),
            "--artifacts",
            "missing",
            "--output",
            str(target),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2 and "GPU execution required" in proc.stderr
    assert not target.exists()


def test_probe_optimizer_counter_requires_uniform_initialized_state():
    spec = importlib.util.spec_from_file_location(
        "probe", ROOT / "reproduction/shared/performance_probe.py"
    )
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    from types import SimpleNamespace

    assert (
        probe.optimizer_count(SimpleNamespace(state={1: {"step": 3}, 2: {"step": 3}}))
        == 3
    )
    with pytest.raises(ValueError):
        probe.optimizer_count(SimpleNamespace(state={}))
    with pytest.raises(ValueError):
        probe.optimizer_count(SimpleNamespace(state={1: {"step": 3}, 2: {"step": 4}}))


@pytest.mark.parametrize("shuffle", [False, True])
def test_strong_scaling_sampler_consumes_same_global_sequences(shuffle):
    import numpy as np

    from decoderlab.data.sampling import EpochDataset

    shards = [np.arange(301, dtype=np.uint16)]
    single = EpochDataset(shards, 4, shuffle=shuffle, seed=1337)
    ranks = [
        EpochDataset(shards, 4, shuffle=shuffle, seed=1337, rank=i, world_size=2)
        for i in (0, 1)
    ]
    for _ in range(4):  # Includes end-of-epoch wrapping.
        one = [i for _ in range(8) for i in single._next_indices(8)]
        two = [i for _ in range(4) for rank in ranks for i in rank._next_indices(8)]
        assert sorted(one) == sorted(two)
        assert all(
            (r.epoch, r.position) == (single.epoch, single.position) for r in ranks
        )


def test_study_notebook_dry_run(tmp_path, monkeypatch):
    import ast

    nb = json.loads(
        (ROOT / "notebooks/kaggle_performance_study.ipynb").read_text(encoding="utf-8")
    )
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    namespace = {}
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("Dry run launched a process")
    )
    for cell in cells:
        source = "".join(cell["source"])
        tree = ast.parse(source)
        exec(source, namespace)  # noqa: S102 - Execute trusted repository notebook cells in the dry-run test.
        assigned = {
            t.id
            for n in tree.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        if {"REPO", "OUTPUT"} <= assigned:
            namespace.update(REPO=ROOT, OUTPUT=tmp_path / "no-output")
    assert len(namespace["PLAN"]) == 46 and namespace["MANIFEST"] is None
    assert all(job["tool"] != "ncu" for job in namespace["PLAN"])
    assert not list(tmp_path.iterdir())
