"""GPU balance planning and gates run without CUDA or subprocess execution."""

import importlib.util
from pathlib import Path


def module():
    path = (
        Path(__file__).resolve().parents[3]
        / "reproduction/gpu_balance/gpu_balance_study.py"
    )
    spec = importlib.util.spec_from_file_location("gpu_balance_study", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_resident_probe_hooks_the_canonical_constructor(monkeypatch, capsys):
    """Verify dispatch and batch replay on CPU, not GPU performance."""
    import runpy
    import sys
    from types import SimpleNamespace

    import pytest
    import torch

    from decoderlab.config import GPTConfig, TrainConfig
    from decoderlab.runtime.distributed import DistributedContext
    from decoderlab.training import initialization

    cuda_initialized_before = torch.cuda.is_initialized()

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU resident-probe check attempted CUDA initialization")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    path = (
        Path(__file__).resolve().parents[3]
        / "reproduction/gpu_balance/gpu_balance_worker.py"
    )
    spec = importlib.util.spec_from_file_location("balance_worker", path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    pairs = [(torch.full((2, 4), n), torch.full((2, 4), n + 1)) for n in (1, 3)]
    batches = iter(pairs)
    base = SimpleNamespace(
        get_batch_on_cpu=lambda size: next(batches), marker="dataset"
    )
    context = SimpleNamespace(
        train_ds=base, train_config=SimpleNamespace(batch_size=2), device="cpu"
    )
    monkeypatch.setattr(
        initialization, "create_fresh_context", lambda *a, **kw: context
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setenv("DECODERLAB_RESIDENT_BATCHES", "2")
    monkeypatch.setattr(sys, "argv", [str(path), "--run-gpu"])

    def run_probe(filename, run_name):
        assert Path(filename).name == "performance_probe.py"
        assert run_name == "__main__"
        from decoderlab.training.initialization import create_fresh_context

        result = create_fresh_context(
            GPTConfig(vocab_size=16), TrainConfig(), DistributedContext(False, 0, 0, 1)
        )
        assert result is context
        assert context.train_ds.marker == "dataset"
        for expected in (*pairs, pairs[0]):
            actual = result.train_ds.get_batch_on_cpu(2)
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        with pytest.raises(ValueError, match="fixed microbatch"):
            result.train_ds.get_batch_on_cpu(3)

    monkeypatch.setattr(runpy, "run_path", run_probe)
    worker.main()
    assert "RESIDENT_DIAGNOSTIC" in capsys.readouterr().out
    assert torch.cuda.is_initialized() == cuda_initialized_before


def records(ratios):
    result = []
    for block, ratio in enumerate(ratios, 1):
        for c, p in [("gpu0", 100), ("gpu1", 100 * ratio)]:
            a: dict[str, float] = dict.fromkeys(
                (
                    "dataset_identity_sha256",
                    "input_checkpoint_sha256",
                    "input_tokenizer_sha256",
                    "precision",
                    "optimizer_configuration",
                    "attempts",
                    "applied",
                    "skipped",
                    "microbatch",
                    "accumulation",
                    "seed",
                    "source_step_sha256",
                    "tokens",
                    "sampler_start",
                    "sampler_end",
                ),
                1,
            )
            a["tokens_per_second"] = p
            result.append(
                {
                    "block": block,
                    "phase": "baseline",
                    "condition": c,
                    "status": "completed",
                    "aggregate": a,
                }
            )
    return result


def test_plan_balanced_devices_and_rank_swap():
    m = module()
    jobs = m.plan()
    assert jobs == m.plan() and len(jobs) == 20
    for block in range(1, 4):
        by = {j["condition"]: j for j in jobs if j["block"] == block}
        assert by["gpu0"]["visible"] == [0] and by["gpu1"]["visible"] == [1]
        assert by["ddp"]["visible"] == [0, 1] and by["ddp-swapped"]["visible"] == [1, 0]
        assert by["resident0"]["resident"] and by["resident1"]["resident"]


def test_gate_consistent_gap_in_either_direction():
    m = module()
    assert m.imbalance(records([1.15, 1.16, 1.14]))["trigger"]
    assert m.imbalance(records([0.85, 0.86, 0.84]))["trigger"]
    assert not m.imbalance(records([1.01, 1.02, 0.99]))["trigger"]


def test_gate_rejects_incomplete_or_mismatched_pairs():
    m = module()
    rows = records([1.15, 1.16])
    assert m.imbalance(rows)["inconclusive"]
    rows = records([1.15, 1.16, 1.14])
    rows[-1]["aggregate"]["tokens"] = 2
    assert m.imbalance(rows)["inconclusive"]


def test_dry_run_has_no_file_or_gpu_dependencies(tmp_path):
    m = module()
    target = tmp_path / "output"
    result = m.run("missing", "missing", "missing", target)
    assert result["classification"] == "TODO" and len(result["jobs"]) == 20
    assert not target.exists()


def test_balance_notebook_complete_dry_run_never_launches_a_process(
    tmp_path, monkeypatch
):
    import ast
    import json
    import subprocess

    import pytest

    root = Path(__file__).resolve().parents[3]
    notebook = json.loads(
        (root / "notebooks/kaggle_gpu_balance.ipynb").read_text(encoding="utf-8")
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *args, **kwargs: pytest.fail("Dry run launched a process"),
    )
    namespace = {}
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for cell in cells:
        source = "".join(cell["source"])
        tree = ast.parse(source)
        exec(source, namespace)  # noqa: S102 - Trusted repository notebook dry-run verification.
        assigned = {
            t.id
            for n in tree.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        if {"REPO", "OUTPUT"} <= assigned:
            namespace.update(REPO=root, BUNDLE=None, OUTPUT=tmp_path / "not-created")
    assert namespace["MANIFEST"] is None
    assert len(namespace["PLAN"]) == 20
    assert not list(tmp_path.iterdir())
