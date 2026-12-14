"""Frozen workspace, CPU safeguards and authoritative mutation reporting."""

import io
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.mutation import campaigns, mutation_report, mutation_testing, revalidation

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("slow", [False, True])
def test_native_stop_reaps_leader_and_cleans_remaining_worker_group(monkeypatch, slow):
    from types import SimpleNamespace

    signals = Mock()
    monkeypatch.setattr(
        mutation_testing, "os", SimpleNamespace(name="posix", killpg=signals)
    )
    # Windows does not expose SIGKILL, but these tests verify Linux group semantics.
    monkeypatch.setattr(mutation_testing.signal, "SIGKILL", 9, raising=False)
    waits = [subprocess.TimeoutExpired("native", 5), 0, 0] if slow else [0, 0]
    process = Mock(pid=123, wait=Mock(side_effect=waits))
    mutation_testing.stop(process)
    sent = [call.args for call in signals.call_args_list]
    assert sent[0] == (123, mutation_testing.signal.SIGINT)
    assert sent[-1] == (123, 9)
    if slow:
        assert sent[1] == (123, mutation_testing.signal.SIGTERM)
    assert process.wait.call_count == len(waits)


def test_targeted_progress_separates_controls_survivors_and_native_inventory(
    tmp_path, monkeypatch, capsys
):
    rows = [
        {"key": "target", "exit": None, "status": "not checked"},
        {"key": "outside", "exit": None, "status": "not checked"},
    ]
    monkeypatch.setattr(mutation_report, "inventory", lambda *args: rows)
    update = mutation_report.targeted_progress(
        tmp_path, {}, ["target"], "Controls | CPU"
    )
    update()
    first = capsys.readouterr().out
    assert "Controls | CPU | 0/1 checked" in first
    assert "2 total | 2 not checked" in first
    rows[0].update(exit=1, status="detected")
    update("1/2 🎉 1 🙁 0\n", force=True)
    output = capsys.readouterr().out
    assert "1/1 checked" in output and '"detected": 1' in output
    assert "2 total | 1 not checked" in output
    assert "🎉" not in output
    survivors = mutation_report.targeted_progress(
        tmp_path, {}, ["target"], "Targeted survivors | GPU"
    )
    survivors("important diagnostic\n", force=True)
    output = capsys.readouterr().out
    assert "Targeted survivors | GPU | 1/1 checked" in output
    assert "important diagnostic" in output


def test_native_staging_preserves_old_bytecode_outside_copy_folders(tmp_path):
    work = tmp_path / "work"
    cache = work / "tests/integration/training/__pycache__"
    cache.mkdir(parents=True)
    (cache / "test_runtime.pyc").write_bytes(b"old bytecode")
    source = cache.parent / "test_runtime.py"
    source.write_text("value = 1\n")
    native = work / "mutants/src/model.py.meta"
    native.parent.mkdir(parents=True)
    native.write_text('{"exit_code_by_key": {"m": 0}}')
    mutation_testing.archive_bytecode(work)
    assert not cache.exists()
    saved = list((work / ".bytecode").rglob("*.pyc"))
    assert len(saved) == 1 and saved[0].read_bytes() == b"old bytecode"
    manifest = next((work / ".bytecode").rglob("paths.json"))
    assert json.loads(manifest.read_text()) == {
        "0": "tests/integration/training/__pycache__"
    }
    assert source.read_text() == "value = 1\n"
    assert native.read_text() == '{"exit_code_by_key": {"m": 0}}'
    mutation_testing.archive_bytecode(work)
    assert list((work / ".bytecode").rglob("*.pyc")) == saved


@pytest.mark.parametrize("compute", ["cpu", "gpu", "cpu+gpu"])
@pytest.mark.parametrize("setting", ["explicit", "saved"])
def test_native_environment_applies_phase_compatibility_without_gpu_pin(
    tmp_path, monkeypatch, compute, setting
):
    from scripts.testing import windows_compatibility as compatibility

    monkeypatch.delenv("DECODERLAB_TEST_PIN_LOG_DIR", raising=False)
    monkeypatch.setattr(mutation_testing, "verify", lambda _: {"compute": compute})
    if setting == "explicit":
        monkeypatch.setenv(compatibility.PIN, "explicit-driver.dll")
    else:
        monkeypatch.delenv(compatibility.PIN, raising=False)
        monkeypatch.setattr(compatibility.sys, "platform", "win32")
        driver = {"dll_path": "explicit-driver.dll", "driver_version": "test"}
        monkeypatch.setattr(
            compatibility, "read_settings", lambda _: {"enabled": True, **driver}
        )
        monkeypatch.setattr(compatibility, "discover_driver", lambda: driver)
    # Explicit CPU overrides are honored on every platform; GPU clears them.
    env = mutation_testing.execution_environment(tmp_path)
    assert env["PYTHONFAULTHANDLER"] == "1"
    if compute == "cpu":
        assert env[compatibility.PIN] == "explicit-driver.dll"
        assert env["DECODERLAB_TEST_PIN_LOG_DIR"] == str(tmp_path / "compatibility")
        assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    else:
        assert compatibility.PIN not in env


@pytest.mark.parametrize("scoped", [False, True])
def test_native_output_survives_legacy_console_and_keeps_unicode_log(
    tmp_path, monkeypatch, scoped
):
    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", console)
    log = io.StringIO()
    env = {"PYTHONIOENCODING": "cp1252"}
    assert (
        mutation_testing.execute_native(
            [
                getattr(sys, "_base_executable", sys.executable),
                "-S",
                "-c",
                "import sys; assert sys.dont_write_bytecode; print(chr(0x280b)); print(chr(0x1f389),file=sys.stderr); sys.exit(7)",
            ],
            tmp_path,
            log,
            env=env,
            progress=(lambda line: print("scoped output")) if scoped else None,
        )
        == 7
    )
    assert "⠋" in log.getvalue() and "🎉" in log.getvalue()
    if scoped:
        assert b"scoped output" in raw.getvalue()
    else:
        assert b"\\u280b" in raw.getvalue() and b"\\U0001f389" in raw.getvalue()
    assert env == {"PYTHONIOENCODING": "cp1252"}


def test_output_failure_stops_native_process_before_releasing_campaign(
    monkeypatch, tmp_path
):
    process = Mock(stdout=io.StringIO("native status\n"))
    monkeypatch.setattr(
        mutation_testing.subprocess, "Popen", Mock(return_value=process)
    )
    stop = Mock()
    monkeypatch.setattr(mutation_testing, "stop", stop)
    log = Mock()
    log.write.side_effect = OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        mutation_testing.execute_native(["unused"], tmp_path, log, env={})
    stop.assert_called_once_with(process)
    assert process.stdout.closed


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(mutation_testing, "execution_supported", lambda: True)
    root = tmp_path / "project"
    for folder in ("src/decoderlab", "tests", "scripts/mutation", "configs"):
        (root / folder).mkdir(parents=True)
    (root / "src/decoderlab/__init__.py").write_text(
        'MARKER = "frozen"\n', encoding="utf-8"
    )
    (root / "src/decoderlab/core.py").write_text(
        "def add_one(value):\n    return value + 1\n", encoding="utf-8"
    )
    (root / "tests/conftest.py").write_text(
        "from pathlib import Path\nimport torch\n", encoding="utf-8"
    )
    (root / "tests/test_core.py").write_text(
        "from decoderlab.core import add_one\ndef test_add_one():\n    assert add_one(2) == 3\n",
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n', encoding="utf-8"
    )
    (root / "configs/train.yaml").write_text("seed: 5\n", encoding="utf-8")
    for name in (
        "mutation_testing.py",
        "mutation_native.py",
        "mutation_report.py",
        "campaigns.py",
        "revalidation.py",
        "preflight.py",
        "staged.py",
        "staged_revalidation.py",
    ):
        shutil.copyfile(
            ROOT / "scripts/mutation" / name, root / "scripts/mutation" / name
        )
    config = {"scope": {"numerical": ["core.py"]}, "tests": ["tests/test_core.py"]}
    (root / "configs/mutation.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(mutation_testing, "ROOT", root)
    monkeypatch.setattr(
        mutation_testing, "environment", lambda: {"python": "test", "packages": []}
    )
    return root


def test_staged_snapshot_profiles_and_environment_isolation(project, monkeypatch):
    import tomllib

    from scripts.mutation import staged

    schema = project / "schemas/config.schema.json"
    schema.parent.mkdir()
    schema.write_text('{"type": "object"}', encoding="utf-8")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    work = campaigns.fresh(project, "staged")
    plan = staged.setup(project, work, workers=4, gpu_device=1, consistency_sample=3)
    assert mutation_testing.verify(work, check_environment=True) == plan
    assert plan["gpu_device"] == "5"
    paths = []
    for name in ("cpu", "cpu-one", "gpu"):
        path, child = staged.phase(work, plan, name)
        paths.append(path)
        args = tomllib.loads((path / "pyproject.toml").read_text())["tool"]["mutmut"][
            "pytest_add_cli_args"
        ]
        assert (path / "schemas/config.schema.json").read_bytes() == schema.read_bytes()
        assert "schemas/config.schema.json" in child["source_fingerprints"]
        assert (
            "schemas"
            in tomllib.loads((path / "pyproject.toml").read_text())["tool"]["mutmut"][
                "also_copy"
            ]
        )
        env = mutation_testing.execution_environment(path)
        assert child["source_fingerprints"] == plan["source_fingerprints"]
        if name == "gpu":
            assert args[args.index("-m") + 1] == "gpu" and "--run-gpu" in args
            assert child["workers"] == 1 and child["isolation"] == "spawn"
            assert (
                env["CUDA_VISIBLE_DEVICES"] == "5" and "DECODERLAB_DDP_CPU" not in env
            )
        else:
            assert args[args.index("-m") + 1] == "not gpu" and "--run-gpu" not in args
            assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert len(set(paths)) == 3
    frozen_schema = paths[1] / "schemas/config.schema.json"
    frozen_schema.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen workspace changed"):
        mutation_testing.verify(work)
    frozen_schema.write_bytes(schema.read_bytes())
    (paths[0] / "src/decoderlab/core.py").write_text("changed")
    with pytest.raises(ValueError, match="Frozen workspace changed"):
        mutation_testing.verify(work)
    assert "value + 1" in (paths[2] / "src/decoderlab/core.py").read_text()


@pytest.mark.parametrize(
    "cpu,gpu,expected",
    [
        (1, None, "detected (CPU native)"),
        (0, 1, "detected (GPU native)"),
        (33, 1, "detected (GPU native)"),
        (0, 0, "survived"),
        (33, 33, "no tests"),
        (0, 33, "survived"),
        (36, 1, "unresolved"),
        (0, -9, "unresolved"),
        (3, 0, "unresolved"),
        (0, None, "not checked"),
        (None, 1, "not checked"),
    ],
)
def test_staged_combination_never_credits_abnormal_exits(cpu, gpu, expected):
    from scripts.mutation import staged

    assert staged.combined(cpu, gpu) == expected


def test_staged_controls_and_candidates_require_native_evidence():
    from scripts.mutation import staged

    rows = {str(code): {"exit": code} for code in (0, 1, 33, 36, 3, 37)}
    assert staged.candidates(rows) == ["0", "3", "33", "36"]
    staged.compare_controls(rows, rows, ["0", "1", "33"])
    for other in ({"0": {"exit": 1}}, {"0": {"exit": 36}}):
        with pytest.raises(ValueError, match="controls"):
            staged.compare_controls({"0": {"exit": 0}}, other, ["0"])
    with pytest.raises(ValueError, match="inconclusive"):
        staged.compare_controls(rows, rows, ["33"])


def test_staged_pipeline_routes_candidates_and_preserves_resume(project, monkeypatch):
    from scripts.mutation import staged

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    work = campaigns.fresh(project, "pipeline")
    plan = staged.setup(project, work, workers=4)
    codes = {"killed": 1, "survivor": 0, "untested": 33}
    identities = {
        key: {"source": "src/decoderlab/core.py", "diff": key} for key in codes
    }
    rows = {
        name: {
            key: {
                "key": key,
                "source": "src/decoderlab/core.py",
                "status": "not checked",
                "exit": None,
            }
            for key in codes
        }
        for name in (".mutation-cpu", ".mutation-cpu-one", ".mutation-gpu")
    }
    calls = []
    monkeypatch.setattr(
        staged, "baseline", lambda p, _: calls.append((p.name, "baseline"))
    )
    monkeypatch.setattr(staged, "generate", lambda *_: identities)
    monkeypatch.setattr(staged, "identity", lambda *_: identities)
    monkeypatch.setattr(staged, "outcomes", lambda p, _: rows[p.name])

    def execute(path, child, targets=None):
        calls.append((path.name, targets))
        for key in targets if targets is not None else codes:
            code = 1 if child["compute"] == "gpu" else codes[key]
            rows[path.name][key].update(
                exit=code, status=mutation_report.STATUSES[code]
            )
        campaigns.write_json(
            path / "execution.json", {"state": "finished", "native_exit": 0}
        )
        return 0

    monkeypatch.setattr(mutation_testing, "run", execute)
    assert staged.run(work, plan) == 0
    assert (".mutation-gpu", ["survivor", "untested"]) in calls
    assert (".mutation-cpu-one", "baseline") in calls
    result = staged.read(work / "report/results.json")
    assert result["counts"] == {"detected (CPU native)": 1, "detected (GPU native)": 2}
    assert "CPU native" in (work / "report/index.html").read_text(encoding="utf-8")
    calls.clear()
    assert staged.run(work, plan, "gpu") == 0
    assert calls == []  # Completed evidence is a no-op, including the baselines.
    for path in work.rglob(".lock"):
        with mutation_testing.locked(path.parent):
            pass  # Files persist, but no phase may retain ownership after return.


def test_staged_gpu_requires_completed_cpu_and_baseline_failure_blocks_native(
    project, monkeypatch
):
    from scripts.mutation import staged

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    work = campaigns.fresh(project, "gates")
    plan = staged.setup(project, work, workers=1)
    with pytest.raises(ValueError, match="CPU phase is incomplete"):
        staged.run(work, plan, "gpu")
    native = Mock()
    monkeypatch.setattr(mutation_testing, "run", native)

    def fail(*_):
        raise ValueError("Unmutated baseline failed")

    monkeypatch.setattr(staged, "baseline", fail)
    with pytest.raises(ValueError, match="baseline failed"):
        staged.run(work, plan)
    native.assert_not_called()
    assert staged.read(work / "execution.json")["state"] == "failed"


@pytest.mark.parametrize(
    "junit,code", [(None, 0), ("<skipped/>", 0), ("<failure/>", 0), ("", 1), ("", 0)]
)
def test_staged_baseline_requires_actual_passed_tests(
    project, monkeypatch, junit, code
):
    from scripts.mutation import staged

    work = project / ".mutation-baseline"
    plan = mutation_testing.setup(project, work, workers=1)

    def execute(command, cwd, log, *, env):
        assert env["CUDA_VISIBLE_DEVICES"] == "-1"
        assert env["DECODERLAB_MUTATION_PREFLIGHT"] == "1"
        if junit is not None:
            path = Path(
                next(a.split("=", 1)[1] for a in command if a.startswith("--junitxml="))
            )
            path.write_text(
                '<testsuite><testcase name="contract">'
                + junit
                + "</testcase></testsuite>"
            )
        return code

    monkeypatch.setattr(mutation_testing, "execute_native", execute)
    if junit == "" and code == 0:
        staged.baseline(work, plan)
    else:
        with pytest.raises(ValueError, match="baseline failed"):
            staged.baseline(work, plan)


@pytest.mark.parametrize("outcome", ["passed", "failed", "skipped", "missing_result"])
def test_gpu_compiler_preflight_is_separate_and_gates_native_mutations(
    project, monkeypatch, outcome
):
    import tomllib

    from scripts.mutation import preflight

    config = json.loads((project / "configs/mutation.json").read_text())
    node = "tests/test_core.py::test_add_one"
    config["gpu_compile_preflight"] = [node]
    work = project / ".mutation-preflight"
    plan = mutation_testing.setup(
        project, work, workers=1, compute="cpu+gpu", config=config
    )
    args = tomllib.loads((work / "pyproject.toml").read_text())["tool"]["mutmut"][
        "pytest_add_cli_args"
    ]
    assert "--run-gpu" in args and "--deselect=" + node in args
    assert plan["test_policy"]["preflight_tests"] == [node]
    calls = []

    def execute(command, cwd, log, *, env=None):
        calls.append(command)
        assert env is not None
        assert command[1:3] == ["-m", "pytest"] and node in command
        assert cwd == work and env["DECODERLAB_MUTATION_PREFLIGHT"] == "1"
        path = Path(
            next(a.split("=", 1)[1] for a in command if a.startswith("--junitxml="))
        )
        if outcome != "missing_result":
            contents = (
                '<testcase name="test_add_one">'
                + ("<skipped/>" if outcome == "skipped" else "")
                + "</testcase>"
            )
            path.write_text("<testsuite>" + contents + "</testsuite>")
        return 1 if outcome == "failed" else 0

    monkeypatch.setattr(mutation_testing, "execute_native", execute)
    if outcome in {"failed", "missing_result"}:
        assert mutation_testing.run(work, plan) == (1 if outcome == "failed" else 2)
        execution = json.loads((work / "execution.json").read_text())
        assert (
            execution["native_exit"] is None
            and execution["state"] == "preflight failed"
        )
        assert not (work / "mutants").exists()
    else:
        assert preflight.run(work, plan) == 0
    assert len(calls) == 1
    report = mutation_report.render(work, plan)
    assert report["counts"] == {} and not report["complete"]
    record = report["preflight_results"][0]
    assert record["compiled_graph_mutation_coverage"] is False
    assert record["status"] == ("failed" if outcome == "missing_result" else outcome)
    assert "not mutation coverage" in (work / "report/index.html").read_text()


def test_compiler_policy_rejects_unselected_tests_and_preserves_cpu_selection(project):
    from scripts.mutation.preflight import policy

    config = json.loads((project / "configs/mutation.json").read_text())
    config["gpu_compile_preflight"] = ["tests/not-selected.py::test_compile"]
    with pytest.raises(ValueError, match="selected test modules"):
        policy(config, "cpu+gpu")
    config["gpu_compile_preflight"] = ["tests/test_core.py::test_add_one"]
    assert policy(config, "cpu")["mutmut_deselect"] == []


def test_gpu_profile_is_frozen_and_cpu_defaults_remain_safe(project, monkeypatch):
    import tomllib

    cpu = project / ".mutation-cpu"
    mutation_testing.setup(project, cpu)
    assert mutation_testing.execution_environment(cpu)["CUDA_VISIBLE_DEVICES"] == "-1"
    assert "forbid_cuda" in (cpu / "tests/conftest.py").read_text()
    for workers, isolation in ((2, None), (1, "forkserver")):
        with pytest.raises(ValueError, match="one worker and spawn"):
            mutation_testing.setup(
                project,
                project / ".mutation-bad",
                workers,
                isolation,
                compute="cpu+gpu",
            )
        assert not (project / ".mutation-bad").exists()
    gpu = project / ".mutation-gpu"
    plan = mutation_testing.setup(project, gpu, workers=1, compute="cpu+gpu")
    assert plan["compute"] == "cpu+gpu" and plan["isolation"] == "spawn"
    assert "forbid_cuda" not in (gpu / "tests/conftest.py").read_text()
    assert "origin.is_relative_to" in (gpu / "tests/conftest.py").read_text()
    settings = tomllib.loads((gpu / "pyproject.toml").read_text())["tool"]["mutmut"]
    assert "--run-gpu" in settings["pytest_add_cli_args"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert "CUDA_VISIBLE_DEVICES" not in mutation_testing.execution_environment(gpu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("DECODERLAB_MUTATION_PREFLIGHT", "1")
    env = mutation_testing.execution_environment(gpu)
    assert "DECODERLAB_MUTATION_PREFLIGHT" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and "DECODERLAB_DDP_CPU" not in env
    assert env["PYTHONPATH"] == "" and env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert mutation_testing.verify(gpu, True) == plan
    plan["compute"] = "cpu"
    (gpu / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Frozen plan changed"):
        mutation_testing.execution_environment(gpu)


@pytest.mark.parametrize("tamper", ["change", "missing", "extra"])
def test_support_dependencies_are_frozen_copied_and_verified(project, tamper):
    import importlib.util

    import tomllib

    helper = "reproduction/shared/reference_policy.py"
    source = project / helper
    source.parent.mkdir(parents=True)
    source.write_text("def policy(value):\n    return value + 7\n")
    (source.parent / "unneeded.py").write_text(
        "raise AssertionError('not a dependency')"
    )
    config = json.loads((project / "configs/mutation.json").read_text())
    config["support_files"] = [helper]
    work = project / ".mutation-support"
    plan = mutation_testing.setup(project, work, config=config)
    assert plan["frozen_fingerprints"][helper] == mutation_testing.digest(source)
    assert (
        "reproduction"
        in tomllib.loads((work / "pyproject.toml").read_text())["tool"]["mutmut"][
            "also_copy"
        ]
    )
    assert not (work / "reproduction/shared/unneeded.py").exists()
    source.write_text("def policy(value):\n    return value - 50\n")
    spec = importlib.util.spec_from_file_location("frozen_reference", work / helper)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.policy(2) == 9
    assert mutation_testing.verify(work) == plan
    if tamper == "change":
        (work / helper).write_text("changed")
    elif tamper == "missing":
        (work / helper).unlink()
    else:
        (work / "reproduction/shared/extra.py").write_text("untracked")
    with pytest.raises((ValueError, FileNotFoundError)):
        mutation_testing.verify(work)


def test_frozen_workspace_resume_and_fresh_state_are_independent(project):
    work = project / ".mutation"
    plan = mutation_testing.setup(project, work)
    assert mutation_testing.verify(work, True) == plan
    native = work / "mutants/cache.meta"
    native.parent.mkdir()
    native.write_text("native cache retained", encoding="utf-8")
    (project / "src/decoderlab/core.py").write_text(
        "# changed checkout\n", encoding="utf-8"
    )
    assert mutation_testing.verify(work, True) == plan
    assert "value + 1" in (work / "src/decoderlab/core.py").read_text()
    other = project / ".mutation-next"
    fresh = mutation_testing.setup(project, other)
    assert fresh["source_fingerprints"] != plan["source_fingerprints"]
    assert not (other / "mutants").exists()
    assert native.read_text() == "native cache retained"
    with pytest.raises(FileExistsError):
        mutation_testing.setup(project, work)
    (work / "configs/train.yaml").write_text("seed: 6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen workspace changed"):
        mutation_testing.verify(work)


@pytest.mark.parametrize("legacy", [b"", b"8888"])
def test_process_termination_releases_campaign_lock(tmp_path, legacy):
    work = tmp_path / "campaign"
    work.mkdir()
    lock = work / ".lock"
    lock.write_bytes(legacy)
    cache = work / "native-cache"
    cache.write_text("completed native outcomes")
    ready = work / "ready"
    code = (
        "import sys,time; from pathlib import Path; "
        "from scripts.mutation.mutation_testing import locked; "
        "work=Path(sys.argv[1]); "
        "guard=locked(work); guard.__enter__(); "
        "(work/'ready').write_text('ready'); time.sleep(60)"
    )
    # Kill the actual lock owner, not Windows' venv forwarding launcher.
    child = subprocess.Popen(
        [getattr(sys, "_base_executable", sys.executable), "-S", "-c", code, str(work)],
        cwd=ROOT,
    )
    try:
        import time

        deadline = time.monotonic() + 15
        while (
            not ready.exists() and child.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert ready.exists(), "Lock holder did not start"
        with pytest.raises(FileExistsError, match="locked by another process"):
            with mutation_testing.locked(work):
                pytest.fail("Concurrent writer acquired the campaign")
        child.kill()
        child.wait(timeout=10)
        assert lock.exists()
        with mutation_testing.locked(work):
            assert cache.read_text() == "completed native outcomes"
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)


def test_environment_changes_and_concurrent_execution_are_rejected(
    project, monkeypatch
):
    work = project / ".mutation"
    mutation_testing.setup(project, work)
    with mutation_testing.locked(work):
        with pytest.raises(FileExistsError):
            with mutation_testing.locked(work):
                pytest.fail("Second writer acquired the same workspace")
    assert (work / ".lock").is_file()
    with mutation_testing.locked(work):
        pass  # A retained file must not block resume after releasing ownership.
    monkeypatch.setattr(mutation_testing, "environment", lambda: {"python": "changed"})
    with pytest.raises(ValueError, match="dependencies changed"):
        mutation_testing.verify(work, True)
    assert mutation_testing.verify(work)["tool"] == "mutmut==3.10.0"
    plan_path = work / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["workers"] = 99
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen plan changed"):
        mutation_testing.verify(work)


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "escape",
        "alias",
        "config",
        "empty",
        "support_escape",
        "support_duplicate",
        "support_missing",
        "support_type",
    ],
)
def test_scope_rejects_overlap_escaping_and_noncritical_modules(project, bad):
    config = {"scope": {"a": ["core.py"]}, "tests": ["tests/test_core.py"]}
    if bad == "duplicate":
        config["scope"]["b"] = ["core.py"]
    elif bad == "escape":
        config["scope"]["a"] = ["../../tests/test_core.py"]
    elif bad == "alias":
        config["scope"]["a"] = ["../decoderlab/core.py"]
    elif bad == "config":
        (project / "src/decoderlab/config.py").write_text("", encoding="utf-8")
        config["scope"]["a"] = ["config.py"]
    elif bad.startswith("support_"):
        (project / "reference.py").write_text("value = 1")
        config["support_files"] = {
            "support_escape": ["../reference.py"],
            "support_duplicate": ["reference.py", "reference.py"],
            "support_missing": ["absent.py"],
            "support_type": "reference.py",
        }[bad]
    else:
        config["tests"] = []
    with pytest.raises(ValueError):
        mutation_testing.validate_config(project, config)
    with pytest.raises(ValueError, match="direct child"):
        mutation_testing.work_path(project, project / "src/.mutation")


def test_public_scope_is_valid_and_mutmut_stays_optional(monkeypatch):
    config = json.loads((ROOT / "configs/mutation.json").read_text())
    assert mutation_testing.validate_config(ROOT, config)
    monkeypatch.setattr(mutation_testing.metadata, "version", lambda _: "wrong")
    with pytest.raises(ValueError, match="3.10.0"):
        mutation_testing.environment()


def test_cpu_environment_and_frozen_import_guard_execute_in_fresh_process(
    project, monkeypatch
):
    work = project / ".mutation"
    mutation_testing.setup(project, work)
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    env = mutation_testing.cpu_environment(work)
    assert env["CUDA_VISIBLE_DEVICES"] == "-1" and env["DECODERLAB_DDP_CPU"] == "1"
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert str(ROOT / "src") not in env["PYTHONPATH"]
    assert env["PYTHONPATH"] == ""
    code = """import runpy, torch
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / "src"))
import decoderlab
from types import SimpleNamespace
assert decoderlab.MARKER == "frozen"
guard = runpy.run_path("tests/conftest.py")["pytest_configure"]
guard(None)
try:
    torch.cuda._lazy_init()
except AssertionError as error:
    assert "Mutation testing attempted CUDA" in str(error)
else:
    raise AssertionError("CUDA guard did not run")
assert not torch.cuda.is_initialized()
sys.modules["decoderlab"] = SimpleNamespace(__file__=sys.argv[1])
try:
    guard(None)
except AssertionError:
    pass
else:
    raise AssertionError("Foreign package origin accepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "src/decoderlab/__init__.py")],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("native_code", [0, 7])
@pytest.mark.parametrize("legacy_layout", [False, True])
def test_run_preserves_native_exit_logs_and_uses_frozen_entry(
    project, monkeypatch, native_code, legacy_layout
):
    entry = "scripts/mutation/mutation_native.py"
    if legacy_layout:
        old_entry = "scripts/mutation_native.py"
        (project / entry).rename(project / old_entry)
        entry = old_entry
    work = project / ".mutation"
    plan = mutation_testing.setup(project, work)
    process = Mock(stdout=io.StringIO("native progress\n"))
    process.wait.return_value = native_code
    launch = Mock(return_value=process)
    monkeypatch.setattr(mutation_testing.subprocess, "Popen", launch)
    export = Mock()
    monkeypatch.setattr(mutation_testing, "export", export)
    assert mutation_testing.run(work, plan) == native_code
    assert launch.call_args.args[0][:2] == [
        sys.executable,
        str(work / entry),
    ]
    assert launch.call_args.kwargs["cwd"] == work
    execution = json.loads((work / "execution.json").read_text())
    assert execution["native_exit"] == native_code
    assert execution["state"] == ("finished" if native_code == 0 else "failed")
    assert (work / "run.log").read_text() == "native progress\n"
    export.assert_called_once_with(work, plan)


def test_report_distinguishes_native_outcomes_and_escapes_diffs(project):
    work = project / ".mutation"
    plan = mutation_testing.setup(project, work)
    path = work / "mutants/src/decoderlab/core.py.meta"
    path.parent.mkdir(parents=True)
    codes = {
        f"decoderlab.core.x_add_one__mutmut_{i}": code
        for i, code in enumerate([0, 1, 33, -24, None, 3])
    }
    path.write_text(json.dumps({"exit_code_by_key": codes}), encoding="utf-8")
    key = next(iter(codes))
    (work / "diffs.json").write_text(
        json.dumps({key: "<script>unsafe()</script>"}), encoding="utf-8"
    )
    (work / "execution.json").write_text(
        json.dumps({"state": "finished", "native_exit": 0}), encoding="utf-8"
    )
    result = mutation_report.render(work, plan)
    assert result["counts"] == {
        "survived": 1,
        "detected": 1,
        "no tests": 1,
        "timeout": 1,
        "not checked": 1,
        "tool error": 1,
    }
    assert not result["complete"]
    assert len(result["records"]) == 6 and result["records"][0]["exit"] == 0
    page = (work / "report/index.html").read_text(encoding="utf-8")
    assert (
        "&lt;script&gt;unsafe()&lt;/script&gt;" in page
        and "<script>unsafe()" not in page
    )
    assert (
        'href="results.json"' in page
        and 'id="status"' in page
        and 'id="search"' in page
    )
    assert (
        json.loads((work / "report/results.json").read_text())["counts"]
        == result["counts"]
    )
    path.write_text(json.dumps({"exit_code_by_key": {key: 1}}), encoding="utf-8")
    assert mutation_report.render(work, plan)["complete"]
    foreign = path.with_name("foreign.py.meta")
    foreign.write_text(json.dumps({"exit_code_by_key": {key: 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside declared scope"):
        mutation_report.inventory(work, plan)


def test_workspace_tasks_call_the_shipped_commands():
    from scripts.task_runner import task_definitions

    mutation = task_definitions()["Mutation"]
    actions = {
        "New campaign": "new",
        "Select campaign": "select",
        "Status": "status",
        "Run or resume": "run",
        "Inspect survivors": "inspect",
        "Export report": "report",
    }
    for label, action in actions.items():
        leaf = mutation[label]["2 workers"] if action == "new" else mutation[label]
        expected = [sys.executable, "scripts/mutation/mutation_testing.py", action]
        if action == "new":
            expected += ["--workers", "2"]
        assert leaf == [expected]
    assert mutation["Advanced"]["Prepare survivor revalidation"] == [
        [
            sys.executable,
            "scripts/mutation/mutation_testing.py",
            "revalidate",
            "--prepare-only",
        ]
    ]


def test_managed_campaign_creation_selection_and_legacy_override(project):
    assert mutation_testing.main(["new", "--name", "first", "--workers", "1"]) == 0
    first = campaigns.selected(project)
    assert first == project / "test-results/mutation/campaigns/first"
    assert mutation_testing.verify(first)["workers"] == 1
    assert mutation_testing.main(["new", "--name", "second"]) == 0
    second = campaigns.selected(project)
    assert second != first and not (second / "mutants").exists()
    assert mutation_testing.main(["select", "first"]) == 0
    assert campaigns.selected(project) == first
    assert {row["name"] for row in campaigns.inventory(project)} == {"first", "second"}
    assert mutation_testing.main(["status"]) == 0
    assert (
        mutation_testing.main(["--work", str(project / ".mutation-old"), "setup"]) == 0
    )
    assert campaigns.selected(project) == project / ".mutation-old"
    with pytest.raises(FileExistsError):
        mutation_testing.main(["new", "--name", "first"])
    assert campaigns.selected(project) == project / ".mutation-old"
    for unsafe in ("../escape", "/absolute", "with spaces", ".."):
        with pytest.raises(ValueError):
            campaigns.fresh(project, unsafe)


def test_concurrent_campaigns_keep_snapshots_and_caches_isolated(project):
    from concurrent.futures import ThreadPoolExecutor

    def create(name):
        work = campaigns.fresh(project, name)
        plan = mutation_testing.setup(project, work)
        campaigns.select(project, work)
        (work / "mutants").mkdir()
        (work / "mutants/native-marker").write_text(name)
        return work, plan

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(create, ["one", "two"]))
    assert campaigns.selected(project) in {work for work, _ in results}
    assert not list(campaigns.store(project).glob("*.tmp"))
    for work, plan in results:
        assert mutation_testing.verify(work, True) == plan
        assert (work / "mutants/native-marker").read_text() == work.name


def test_setup_rejects_source_changes_during_copy(project, monkeypatch):
    original = mutation_testing.shutil.copyfile

    def copy_and_edit(source, target):
        result = original(source, target)
        if source == project / "src/decoderlab/core.py":
            source.write_text("changed = True\n")
        return result

    monkeypatch.setattr(mutation_testing.shutil, "copyfile", copy_and_edit)
    work = campaigns.fresh(project, "changed-during-copy")
    with pytest.raises(ValueError, match="changed during campaign setup"):
        mutation_testing.setup(project, work)
    assert not (work / "plan.json").exists()


def completed_parent(project, survivors=1):
    parent = project / ".mutation"
    plan = mutation_testing.setup(project, parent)
    records = {
        f"decoderlab.core.x_add_one__mutmut_{i}": 0 for i in range(1, survivors + 1)
    }
    records["decoderlab.core.x_add_one__mutmut_999"] = 1
    path = parent / "mutants/src/decoderlab/core.py.meta"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"exit_code_by_key": records}))
    (parent / "diffs.json").write_text(
        json.dumps({key: "diff:" + key for key in records})
    )
    (parent / "execution.json").write_text(
        json.dumps({"state": "finished", "native_exit": 0})
    )
    mutation_report.render(parent, plan)
    return parent


@pytest.mark.parametrize(
    "problem",
    ["source", "unfinished", "incomplete", "environment", "active", "missing-test"],
)
def test_revalidation_rejects_incompatible_inputs_before_creating_child(
    project, monkeypatch, problem, request
):
    parent = completed_parent(project)
    if problem == "source":
        (project / "src/decoderlab/core.py").write_text("changed = True\n")
    elif problem == "unfinished":
        (parent / "execution.json").write_text('{"state":"running"}')
    elif problem == "incomplete":
        (parent / "mutants/src/decoderlab/core.py.meta").write_text(
            '{"exit_code_by_key":{"unknown":null}}'
        )
    elif problem == "environment":
        monkeypatch.setattr(
            mutation_testing, "environment", lambda: {"python": "changed"}
        )
    elif problem == "active":
        stack = ExitStack()
        request.addfinalizer(stack.close)
        stack.enter_context(mutation_testing.locked(parent))
    else:
        (project / "tests/test_core.py").unlink()
    child = campaigns.fresh(project, "child")
    with pytest.raises(ValueError):
        revalidation.setup(project, parent, child)
    assert not child.exists()


@pytest.mark.parametrize("native_code", [0, 7])
def test_survivor_child_runs_only_targets_resumes_and_preserves_parent(
    project, monkeypatch, native_code
):
    parent = completed_parent(project, survivors=101)
    before = revalidation.tree_digest(parent)
    (project / "tests/test_core.py").write_text(
        "from decoderlab.core import add_one\ndef test_add_one():\n    assert add_one(-1) == 0\n"
    )
    (project / "tests/new_helper.py").write_text("EXPECTED = 3\n")
    child = campaigns.fresh(project, "child")
    plan = revalidation.setup(project, parent, child)
    assert not (child / "mutants").exists()
    assert revalidation.tree_digest(parent) == before
    document = mutation_report.read(child / "REVALIDATION.json")
    assert not document["cache_reused"] and len(document["targets"]) == 101
    assert document["changed_tests"] == ["tests/new_helper.py", "tests/test_core.py"]
    assert (
        plan["source_fingerprints"]["tests/test_core.py"]
        != mutation_testing.verify(parent)["source_fingerprints"]["tests/test_core.py"]
    )
    with pytest.raises(ValueError, match="full campaign"):
        mutation_testing.run(child, plan)
    commands = []
    outcomes = dict.fromkeys(document["targets"])

    def native(command, work, log, *, progress=None):
        assert progress is not None
        commands.append(command)
        targets = command[3 : command.index("--max-children")]
        assert targets and set(targets) <= set(document["targets"])
        outcomes.update(dict.fromkeys(targets, 1))
        path = work / "mutants/src/decoderlab/core.py.meta"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"exit_code_by_key": outcomes}))
        (work / "diffs.json").write_text(
            json.dumps(
                {key: target["diff"] for key, target in document["targets"].items()}
            )
        )
        return native_code

    monkeypatch.setattr(mutation_testing, "execute_native", native)
    monkeypatch.setattr(mutation_testing, "export", mutation_report.render)
    assert revalidation.run(child, plan) == native_code
    assert len(commands) == (2 if native_code == 0 else 1)
    result = mutation_report.read(child / "report/results.json")
    assert result["complete"] is (native_code == 0)
    assert result["revalidation"]["parent_id"] == mutation_testing.digest(
        parent / "plan.json"
    )
    assert result["execution"]["native_exit"] == native_code
    if native_code == 0:
        assert {row["transition"] for row in result["revalidation"]["transitions"]} == {
            "SURVIVED → KILLED"
        }
        assert revalidation.run(child, plan) == 0
        assert len(commands) == 2
    assert revalidation.tree_digest(parent) == before
    (child / "REVALIDATION.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        mutation_testing.verify(child)


@pytest.mark.parametrize(
    "code,diff,expected",
    [
        (1, "same", "SURVIVED → KILLED"),
        (0, "same", "SURVIVED → SURVIVED"),
        (36, "same", "NOT_REVALIDATED"),
        (None, "same", "NOT_REVALIDATED"),
        (1, "different", "STALE"),
        ("missing", "same", "STALE"),
    ],
)
def test_revalidation_transitions_preserve_native_meaning(code, diff, expected):
    document = {"targets": {"key": {"diff": "same"}}}
    rows = revalidation.transitions(
        document,
        [] if code == "missing" else [{"key": "key", "exit": code}],
        {"key": diff},
    )
    assert rows == [
        {
            "key": "key",
            "transition": expected,
            "native_exit": None if code == "missing" else code,
        }
    ]


@pytest.mark.parametrize("case", ["empty", "missing-diff", "parent-changed"])
def test_revalidation_never_falls_back_to_full_run(project, monkeypatch, case):
    parent = completed_parent(project, survivors=0 if case == "empty" else 1)
    if case == "missing-diff":
        (parent / "diffs.json").write_text("{}")
    child = campaigns.fresh(project, "child")
    plan = revalidation.setup(project, parent, child)
    execute = Mock(side_effect=AssertionError("Unexpected native mutation run"))
    monkeypatch.setattr(mutation_testing, "execute_native", execute)
    monkeypatch.setattr(mutation_testing, "export", mutation_report.render)
    if case == "parent-changed":
        (parent / "run.log").write_text("Parent changed after child staging")
        with pytest.raises(ValueError, match="Parent campaign changed"):
            revalidation.run(child, plan)
    else:
        assert revalidation.run(child, plan) == (0 if case == "empty" else 1)
        result = mutation_report.read(child / "report/results.json")
        assert result["complete"] is (case == "empty")
        assert result["execution"]["native_exit"] == 0
        if case == "missing-diff":
            assert result["revalidation"]["transitions"][0]["transition"] == "STALE"
    execute.assert_not_called()


def test_failed_child_staging_cannot_be_selected_or_run_as_full_campaign(
    project, monkeypatch
):
    parent = completed_parent(project)
    child = campaigns.fresh(project, "interrupted-child")
    original = mutation_testing.setup

    def stage_then_change_parent(*args, **kwargs):
        plan = original(*args, **kwargs)
        (parent / "run.log").write_text("Concurrent parent change")
        return plan

    monkeypatch.setattr(mutation_testing, "setup", stage_then_change_parent)
    with pytest.raises(ValueError, match="Inputs changed"):
        revalidation.setup(project, parent, child)
    with pytest.raises(ValueError, match="staging is incomplete"):
        campaigns.select(project, child)
    status = next(
        row for row in campaigns.inventory(project) if row["name"] == child.name
    )
    assert status["kind"] == "revalidation" and status["state"] == "setup incomplete"
    plan = mutation_report.read(child / "plan.json")
    with pytest.raises(ValueError, match="staging is incomplete"):
        mutation_testing.run(child, plan)


def completed_staged_parent(project, monkeypatch, *, empty=False):
    from scripts.mutation import staged

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    parent = campaigns.fresh(project, "staged-parent")
    plan = staged.setup(project, parent, workers=2, consistency_sample=1)
    keys = [f"decoderlab.core.x_add_one__mutmut_{i}" for i in range(1, 6)]
    codes = {
        "cpu": [1, 1, 1, 1, 1] if empty else [0, 1, 0, 33, 36],
        "gpu": [None] * 5 if empty else [0, None, 1, 33, 0],
    }
    for name in ("cpu", "cpu-one", "gpu"):
        path, _ = staged.phase(parent, plan, name)
        meta = path / "mutants/src/decoderlab/core.py.meta"
        meta.parent.mkdir(parents=True)
        meta.write_text(
            json.dumps(
                {
                    "exit_code_by_key": dict(
                        zip(keys, codes["gpu" if name == "gpu" else "cpu"], strict=True)
                    )
                }
            )
        )
        campaigns.write_json(path / "diffs.json", {key: "diff:" + key for key in keys})
        campaigns.write_json(
            path / "execution.json", {"state": "finished", "native_exit": 0}
        )
    cpu, cp = staged.phase(parent, plan, "cpu")
    campaigns.write_json(parent / "inventory.json", staged.identity(cpu, cp))
    campaigns.write_json(
        parent / "controls.json", {"state": "passed", "sample": [keys[1]]}
    )
    campaigns.write_json(parent / "execution.json", {"state": "finished", "exit": 0})
    assert staged.completed(parent, plan)
    return parent, plan, keys


@pytest.mark.parametrize("problem", ["source", "unfinished", "incomplete", "active"])
def test_staged_revalidation_rejects_bad_parent_without_creating_child(
    project, monkeypatch, problem
):
    from scripts.mutation import staged, staged_revalidation

    parent, plan, keys = completed_staged_parent(project, monkeypatch)
    child = campaigns.fresh(project, "child")
    if problem == "source":
        (project / "src/decoderlab/core.py").write_text("changed = True\n")
    elif problem == "unfinished":
        campaigns.write_json(parent / "execution.json", {"state": "running"})
    elif problem == "incomplete":
        path, _ = staged.phase(parent, plan, "cpu")
        meta = path / "mutants/src/decoderlab/core.py.meta"
        value = json.loads(meta.read_text())
        value["exit_code_by_key"][keys[0]] = None
        meta.write_text(json.dumps(value))
    if problem == "active":
        with mutation_testing.locked(parent), pytest.raises(FileExistsError):
            staged_revalidation.setup(project, parent, child)
    else:
        with pytest.raises(ValueError):
            staged_revalidation.setup(project, parent, child)
    assert not child.exists()


@pytest.mark.parametrize(
    "cpu_exit,gpu_exit,stale,expected,exit_code",
    [
        (0, 1, False, "SURVIVED → KILLED", 0),
        (0, 0, False, "SURVIVED → SURVIVED", 0),
        (33, 0, False, "SURVIVED → SURVIVED", 0),
        (1, None, False, "SURVIVED → KILLED", 0),
        (0, 36, False, "NOT_REVALIDATED", 1),
        (0, 0, True, "STALE", 1),
    ],
)
def test_staged_survivor_child_targets_transitions_and_parent_immutability(
    project, monkeypatch, cpu_exit, gpu_exit, stale, expected, exit_code
):
    from scripts.mutation import staged, staged_revalidation

    parent, parent_plan, keys = completed_staged_parent(project, monkeypatch)
    before = revalidation.tree_digest(parent)
    original = staged.read(parent / "inventory.json")
    (project / "tests/test_core.py").write_text(
        "def test_stronger():\n    assert 1 + 1 == 2\n"
    )
    child = campaigns.fresh(project, "staged-child")
    plan = staged_revalidation.setup(project, parent, child)
    document = staged.read(child / "REVALIDATION.json")
    assert set(document["targets"]) == {keys[0]}
    assert document["cache_reused"] is False
    assert document["changed_tests"] == ["tests/test_core.py"]
    assert not list(child.rglob("*.meta"))
    assert plan["environment"] == parent_plan["environment"]
    with pytest.raises(ValueError, match="full campaign"):
        staged.run(child, plan)
    calls = []

    def baseline(path, spec):
        calls.append((spec["compute"], "baseline"))

    def generate(path, spec):
        metadata = path / "mutants/src/decoderlab/core.py.meta"
        if not metadata.exists():
            metadata.parent.mkdir(parents=True, exist_ok=True)
            metadata.write_text(
                json.dumps({"exit_code_by_key": dict.fromkeys(original)})
            )
        diffs = {key: row["diff"] for key, row in original.items()}
        if stale:
            diffs[keys[0]] = "different mutation"
        campaigns.write_json(path / "diffs.json", diffs)
        return staged.identity(path, spec)

    def native(path, spec, targets=None):
        assert targets is not None and set(targets) <= {keys[0], keys[1]}
        calls.append((spec["compute"], tuple(targets)))
        metadata = path / "mutants/src/decoderlab/core.py.meta"
        value = json.loads(metadata.read_text())
        for key in targets:
            value["exit_code_by_key"][key] = (
                gpu_exit
                if spec["compute"] == "gpu"
                else (cpu_exit if key == keys[0] else 1)
            )
        metadata.write_text(json.dumps(value))
        campaigns.write_json(
            path / "execution.json", {"state": "finished", "native_exit": 0}
        )
        return 0

    monkeypatch.setattr(staged, "baseline", baseline)
    monkeypatch.setattr(staged, "generate", generate)
    monkeypatch.setattr(mutation_testing, "run", native)
    assert staged_revalidation.run(child, plan) == exit_code
    result = staged.read(child / "report/results.json")
    assert result["revalidation"]["transitions"][0]["transition"] == expected
    assert result["complete"] is (exit_code == 0)
    assert revalidation.tree_digest(parent) == before
    if cpu_exit == 1 or stale:
        assert not any(compute == "gpu" for compute, _ in calls)
    if exit_code == 0:
        calls.clear()
        assert staged_revalidation.run(child, plan) == 0
        assert calls == []
    (child / "REVALIDATION.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        mutation_testing.verify(child)


def test_empty_staged_revalidation_never_runs_mutations_or_baselines(
    project, monkeypatch
):
    from scripts.mutation import staged, staged_revalidation

    parent, _, _ = completed_staged_parent(project, monkeypatch, empty=True)
    child = campaigns.fresh(project, "empty-child")
    plan = staged_revalidation.setup(project, parent, child)
    baseline = Mock(side_effect=AssertionError("No workload for zero targets"))
    monkeypatch.setattr(staged, "baseline", baseline)
    assert staged_revalidation.run(child, plan) == 0
    assert staged.completed(child, plan)
    assert (
        staged.read(child / "report/results.json")["revalidation"]["transitions"] == []
    )
    baseline.assert_not_called()


def test_completed_campaign_is_noop_only_with_complete_native_evidence(
    project, monkeypatch
):
    parent = completed_parent(project)
    plan = mutation_testing.verify(parent)
    before = revalidation.tree_digest(parent)
    preflight = Mock(
        side_effect=AssertionError("Completed campaigns do not rerun baselines")
    )
    from scripts.mutation import preflight as preflight_module

    monkeypatch.setattr(preflight_module, "run", preflight)
    assert mutation_testing.run(parent, plan) == 0
    assert revalidation.tree_digest(parent) == before
    path = parent / "mutants/src/decoderlab/core.py.meta"
    value = json.loads(path.read_text())
    value["exit_code_by_key"][next(iter(value["exit_code_by_key"]))] = None
    path.write_text(json.dumps(value))
    assert not mutation_testing.completed(parent, plan)


def test_explicit_baseline_checks_write_outside_frozen_parent(project, monkeypatch):
    from scripts.mutation import staged

    parent, plan, _ = completed_staged_parent(project, monkeypatch)
    before = revalidation.tree_digest(parent)
    phases = []

    def baseline(path, spec, *, output):
        assert not output.is_relative_to(parent)
        phases.append(spec["compute"])
        (output / (spec["compute"] + ".log")).write_text("baseline checked")

    monkeypatch.setattr(staged, "baseline", baseline)
    assert mutation_testing.check_baselines(parent, plan) == 0
    assert phases == ["cpu", "gpu"]
    assert revalidation.tree_digest(parent) == before
    latest = json.loads(
        (campaigns.store(project) / "baseline-checks/latest.json").read_text()
    )
    assert json.loads((Path(latest["path"]) / "result.json").read_text())["exit"] == 0


@pytest.mark.parametrize("phase", ["cpu", "gpu"])
def test_staged_browser_routes_exact_phase_and_locks_parent(
    project, monkeypatch, phase
):
    from scripts.mutation import staged

    parent, plan, _ = completed_staged_parent(project, monkeypatch)
    path, _ = staged.phase(parent, plan, phase)
    monkeypatch.setattr(
        mutation_testing, "execution_environment", lambda work: {"FROZEN": str(work)}
    )

    def browser(command, **kwargs):
        assert kwargs["cwd"] == path
        assert kwargs["env"] == {"FROZEN": str(path)}
        assert command == mutation_testing.native_command(path, "browse")
        with pytest.raises(FileExistsError):
            with mutation_testing.locked(parent):
                pass
        with pytest.raises(FileExistsError):
            with mutation_testing.locked(path):
                pass
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(mutation_testing.subprocess, "run", browser)
    assert (
        mutation_testing.main(["--work", str(parent), "inspect", "--phase", phase]) == 0
    )


def test_saved_staged_report_can_be_opened_without_touching_running_cache(
    project, monkeypatch
):
    from scripts.mutation import staged

    parent, plan, _ = completed_staged_parent(project, monkeypatch)
    staged.report(parent, plan)
    campaigns.write_json(parent / "execution.json", {"state": "running"})
    before = revalidation.tree_digest(parent)
    monkeypatch.setenv("DECODERLAB_MUTATION_EXPORT_ONLY", "1")
    with mutation_testing.locked(parent):
        assert (
            mutation_testing.main(
                ["--work", str(parent), "inspect", "--phase", "report"]
            )
            == 0
        )
        with pytest.raises(FileExistsError):
            mutation_testing.main(["--work", str(parent), "inspect", "--phase", "cpu"])
    assert revalidation.tree_digest(parent) == before
