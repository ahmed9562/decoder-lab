"""CPU-only checks of notebook plans/report collection; never launch selected GPU commands."""

import ast
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def helper():
    spec = importlib.util.spec_from_file_location(
        "kaggle_experiments", ROOT / "reproduction/correctness/kaggle_experiments.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_plan_covers_all_experiments_and_repetitions(tmp_path):
    module = helper()
    jobs = module.build_plan(ROOT, "artifacts", "data", "hella", "harness", tmp_path)
    assert len(jobs) == 17
    assert {j["group"] for j in jobs} == {f"G{i}" for i in range(1, 10)}
    assert len({j["name"] for j in jobs}) == len(jobs)
    for job in jobs:
        assert "--run-gpu" in job["command"]
        assert job["status"] == module.TODO
        assert job["timeout_seconds"] > 0
    for job in jobs:
        if job["ranks"] == 2:
            assert "--nproc_per_node=2" in job["command"]
    for group in ("G6", "G8"):
        assert sum(j["group"] == group for j in jobs) == 4
    b8 = next(j["command"] for j in jobs if j["group"] == "G6")
    b4 = next(j["command"] for j in jobs if j["group"] == "G9")

    def batch(command):
        return (
            int(command[command.index("--microbatch") + 1])
            * int(command[command.index("--accumulation") + 1])
            * 2
        )

    assert batch(b8) == batch(b4) == 64


def test_planning_selection_and_execution_gate_do_not_launch(tmp_path, monkeypatch):
    module = helper()
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **k: pytest.fail("Unexpected subprocess")
    )
    jobs = module.build_plan(ROOT, "a", "d", "h", "r", tmp_path, selected=["G1"])
    assert len(jobs) == 1
    with pytest.raises(PermissionError, match="GPU execution required"):
        module.run_plan(jobs, ROOT, "a", "d", "h", "r", tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        module.build_plan(ROOT, "a", "d", "h", "r", tmp_path, selected=[])
    with pytest.raises(ValueError):
        module.build_plan(ROOT, "a", "d", "h", "r", tmp_path, selected=["G10"])


def test_protected_input_paths(tmp_path):
    module = helper()
    protected = tmp_path / "artifacts"
    for output in (protected, protected / "sub", tmp_path):
        with pytest.raises(ValueError):
            module._separate(output, [protected])
    module._separate(tmp_path / "results", [protected])


def test_report_reduction_uses_slowest_rank(tmp_path):
    module = helper()
    for rank, seconds in enumerate((2, 4)):
        (tmp_path / f"rank-{rank}.json").write_text(
            json.dumps(
                {
                    "passed": True,
                    "tokens": 100,
                    "measurements": [
                        {"name": "measured_training_window", "seconds": seconds}
                    ],
                }
            )
        )
    result = module.inspect_reports(tmp_path, 2)
    assert result["verified"]
    assert result["global_tokens_per_second"] == 25
    (tmp_path / "rank-1.json").unlink()
    assert not module.inspect_reports(tmp_path, 2)["verified"]


def test_failed_harness_report_is_not_success(tmp_path):
    module = helper()
    (tmp_path / "parity.json").write_text(
        json.dumps({"short_comparable_passed": False})
    )
    assert not module.inspect_reports(tmp_path, 1)["verified"]
    (tmp_path / "parity.json").unlink()
    (tmp_path / "rank-0.json").write_text("{}")
    assert not module.inspect_reports(tmp_path, 1)["verified"]


def test_archive_excludes_weights_corpus_and_caches(tmp_path):
    module = helper()
    output = tmp_path / "results"
    for name in (
        "rank-0.json",
        "logs/test.log",
        "checkpoint/metadata.json",
        ".artifacts/t.json",
        "dataset_cache/file.json",
        "data/token.bin",
        "best.pt",
        "tokenizer.json",
    ):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    archive = module.archive_reports(output)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {"rank-0.json", "logs/test.log"}
    with pytest.raises(FileExistsError):
        module.archive_reports(output)


def test_notebook_python_cells_compile_and_default_to_dry_run():
    notebook = json.loads(
        (ROOT / "notebooks/kaggle_correctness_checks.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        compile("".join(cell["source"]), "notebook", "exec")
    assert any("RUN_GPU = False" in "".join(c["source"]) for c in cells)


def test_notebook_complete_dry_run_creates_no_output(tmp_path, monkeypatch):
    notebook = json.loads(
        (ROOT / "notebooks/kaggle_correctness_checks.ipynb").read_text(encoding="utf-8")
    )
    monkeypatch.setattr(
        "subprocess.Popen", lambda *a, **k: pytest.fail("Dry run launched a subprocess")
    )
    namespace = {}
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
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
            namespace.update(REPO=ROOT, OUTPUT=tmp_path / "not-created")
    assert len(namespace["PLAN"]) == 17
    assert namespace["MANIFEST"] is None
    assert not list(tmp_path.iterdir())
