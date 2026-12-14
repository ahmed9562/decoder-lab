"""Category selection is exhaustive and coverage outputs remain independent."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.categories import CATEGORIES, category_for, discover_modules

ROOT = Path(__file__).resolve().parents[2]


def test_windows_compatibility_settings_lifecycle_and_driver_changes(
    tmp_path, monkeypatch, capsys
):
    from scripts.testing import windows_compatibility as compatibility

    monkeypatch.setattr(compatibility, "ROOT", tmp_path)
    monkeypatch.setattr(compatibility.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    dll = (
        tmp_path / "Windows/System32/DriverStore/FileRepository/active/nvdxgdmal64.dll"
    )
    dll.parent.mkdir(parents=True)
    dll.touch()
    rows = [
        {
            "files": [
                str(dll.parent / "nvldumdx.dll")
                + ","
                + str(dll.parent / "nvldumdx.dll")
            ],
            "version": "1",
        }
    ]
    monkeypatch.setattr(compatibility, "_display_drivers", lambda: rows)
    assert compatibility.main(["status"]) == 0
    assert not (tmp_path / compatibility.SETTING).exists()
    monkeypatch.setattr(compatibility.sys, "platform", "linux")
    assert compatibility.main(["enable"]) == 1
    assert not (tmp_path / compatibility.SETTING).exists()
    monkeypatch.setattr(compatibility.sys, "platform", "win32")
    other = dll.parent.parent / "other/nvdxgdmal64.dll"
    other.parent.mkdir()
    other.touch()
    rows.append({"files": str(other.parent / "nvldumdx.dll"), "version": "2"})
    assert compatibility.main(["enable"]) == 1
    assert not (tmp_path / compatibility.SETTING).exists()
    rows.pop()
    assert compatibility.main(["enable"]) == 0
    saved = (tmp_path / compatibility.SETTING).read_bytes()
    assert compatibility.read_settings(tmp_path)["dll_path"] == str(dll.resolve())
    env = {}
    compatibility.apply_environment(tmp_path, env, "cpu")
    assert env[compatibility.PIN] == str(dll.resolve())
    compatibility.apply_environment(tmp_path, env, "gpu")
    assert compatibility.PIN not in env
    monkeypatch.setattr(compatibility.sys, "platform", "linux")
    compatibility.apply_environment(tmp_path, env, "cpu")
    assert compatibility.PIN not in env
    monkeypatch.setattr(compatibility.sys, "platform", "win32")
    override = {compatibility.PIN: "explicit override"}
    compatibility.apply_environment(tmp_path, override, "cpu")
    assert override[compatibility.PIN] == "explicit override"
    rows[0]["version"] = "2"
    assert compatibility.main(["status"]) == 1
    assert "driver changed" in capsys.readouterr().err
    assert (tmp_path / compatibility.SETTING).read_bytes() == saved
    rows.clear()
    assert compatibility.main(["enable"]) == 1
    assert (tmp_path / compatibility.SETTING).read_bytes() == saved
    assert compatibility.main(["disable"]) == 0
    env = {}
    compatibility.apply_environment(tmp_path, env, "cpu")
    assert compatibility.PIN not in env
    assert not list((tmp_path / ".vscode").glob("*.tmp"))
    (tmp_path / compatibility.SETTING).write_text('{"enabled": 1}')
    assert compatibility.main(["status"]) == 1


@pytest.mark.parametrize(
    "code,log,detected",
    [
        (0, "all passed", False),
        (1, "AssertionError", False),
        (0, "Windows fatal exception: access violation", True),
        (3221225477, "", True),
        (-1073741819, "", True),
    ],
)
def test_native_fault_detection_is_independent_of_pytest_assertions(
    code, log, detected
):
    from scripts.testing.windows_compatibility import native_fault

    result = native_fault(code, log, "cpu")
    assert bool(result) is detected
    if result:
        assert "does not confirm an NVIDIA cause" in result["message"]
        assert "Windows compatibility > Enable" in result["message"]


def test_native_fault_with_passed_assertions_fails_run_and_preserves_evidence(
    tmp_path, monkeypatch
):
    from scripts.testing import run_tests, test_results

    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_tests, "selection", lambda *_: ["tests/cli/test_cli_contracts.py"]
    )
    calls = []

    def execute(command, env, log):
        calls.append(command)
        log.write_text("1 passed\nWindows fatal exception: access violation\n")
        (log.parent / "junit.xml").write_text(
            '<testsuite><testcase classname="tests.cli.test_cli_contracts" name="sample"/></testsuite>'
        )
        return 0

    monkeypatch.setattr(run_tests, "execute", execute)
    assert run_tests.main(["--tier", "full", "--compute", "cpu"]) == 1
    base = tmp_path / "test-results/tests"
    work = base / "runs" / json.loads((base / "latest.json").read_text())["id"]
    record = json.loads((work / "run.json").read_text())
    assert record["status"] == "native fault detected"
    assert record["unique_counts"] == {"passed": 1}
    assert record["phases"][0]["exit_code"] == 0
    assert record["phases"][0]["effective_exit"] == 1
    assert (work / "cpu/diagnostic.json").exists()
    assert "Native fault detected" in (work / "index.html").read_text(encoding="utf-8")
    assert len(calls) == 1
    assert test_results.cases(work / "cpu/junit.xml")[0]["status"] == "passed"


def test_windows_driver_pin_is_explicit_validated_and_logged(tmp_path, monkeypatch):
    from tests.fixtures.native_imports import windows_driver

    calls = []
    monkeypatch.setattr(
        windows_driver,
        "_pin_windows",
        lambda path: (
            calls.append(path)
            or {
                "path": str(path),
                "base": "0x1234",
                "pinned": True,
            }
        ),
    )
    monkeypatch.delenv("DECODERLAB_TEST_PIN_NVIDIA_DLL", raising=False)
    assert windows_driver.pin_from_environment() is None and not calls
    monkeypatch.setenv("DECODERLAB_TEST_PIN_NVIDIA_DLL", "nvdxgdmal64.dll")
    monkeypatch.setattr(windows_driver.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="Windows-only"):
        windows_driver.pin_from_environment()
    monkeypatch.setattr(windows_driver.sys, "platform", "win32")
    with pytest.raises(ValueError, match="absolute"):
        windows_driver.pin_from_environment()
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    path = tmp_path / "System32/DriverStore/FileRepository/active/nvdxgdmal64.dll"
    monkeypatch.setenv("DECODERLAB_TEST_PIN_NVIDIA_DLL", str(path))
    with pytest.raises(FileNotFoundError):
        windows_driver.pin_from_environment()
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setenv("DECODERLAB_TEST_PIN_LOG_DIR", str(tmp_path / "logs"))
    result = windows_driver.pin_from_environment()
    assert result is not None
    assert calls == [path.resolve()] and result["pinned"] is True
    assert json.loads(next((tmp_path / "logs").glob("*.jsonl")).read_text()) == result
    monkeypatch.setenv("DECODERLAB_TEST_PIN_NVIDIA_DLL", str(tmp_path / "wrong.dll"))
    with pytest.raises(ValueError, match="DriverStore"):
        windows_driver.pin_from_environment()
    assert calls == [path.resolve()]


@pytest.mark.parametrize("cpu_only", [True, False])
def test_subprocess_visibility_policy_overrides_only_cpu_runs(cpu_only):
    from tests.fixtures.native_imports.sitecustomize import subprocess_launcher

    supplied = {"CUDA_VISIBLE_DEVICES": "2", "PYTHONPATH": "custom-path"}
    received = []
    launch = subprocess_launcher(
        lambda *args, **kwargs: received.append(kwargs["env"]), cpu_only=cpu_only
    )
    launch([sys.executable, "-c", "pass"], env=supplied)
    assert supplied == {"CUDA_VISIBLE_DEVICES": "2", "PYTHONPATH": "custom-path"}
    assert received[0]["CUDA_VISIBLE_DEVICES"] == ("-1" if cpu_only else "2")
    assert received[0]["DECODERLAB_TEST_CPU_ONLY"] == ("1" if cpu_only else "0")


def test_cpu_visibility_survives_nested_child_environment_override():
    import os
    import subprocess

    from tests.fixtures.native_imports.sitecustomize import subprocess_launcher

    code = (
        "import os,subprocess,sys; "
        "assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'; "
        "env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'); "
        "env.pop('PYTHONPATH',None); env.pop('DECODERLAB_TEST_CPU_ONLY',None); "
        "subprocess.run([sys.executable,'-c',"
        "\"import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'\"],"
        "env=env,check=True)"
    )
    launch = subprocess_launcher(subprocess.Popen, cpu_only=True)
    process = launch(
        [sys.executable, "-c", code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, stderr = process.communicate(timeout=60)
    assert process.returncode == 0, stdout + stderr


@pytest.mark.parametrize("compute", ["cpu", "gpu", "cpu+gpu"])
def test_managed_test_plans_keep_type_and_suite_independent(
    monkeypatch, capsys, compute
):
    from scripts.testing import run_tests

    monkeypatch.setattr(
        run_tests, "run_phase", lambda *_: pytest.fail("Plan executed tests")
    )
    for selection in (["--type", "Numerical"], ["--tier", "quick"]):
        assert run_tests.main([*selection, "--compute", compute, "--plan"]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["compute"] == compute and plan["modules"]
        assert plan["phases"] == (["cpu", "gpu"] if compute == "cpu+gpu" else [compute])
        assert (
            run_tests.main([*selection, "--compute", compute, "--plan", "--human"]) == 0
        )
        assert json.loads(capsys.readouterr().out) == plan
        if "--type" in selection:
            assert all(p.startswith("tests/numerical/") for p in plan["modules"])


@pytest.mark.parametrize(
    "case,code", [("passed", 0), ("failed", 1), ("native", 1), ("interrupted", 130)]
)
def test_human_test_run_preserves_raw_evidence_and_truthful_status(
    tmp_path, monkeypatch, capsys, case, code
):
    from scripts.testing import run_tests

    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_tests, "selection", lambda *_: ["tests/cli/test_cli_contracts.py"]
    )

    def execute(command, env, log, *, activity, verbose):
        assert activity is not None and not verbose
        text = "internal debug trace\n" + (
            "Windows fatal exception: access violation\n" if case == "native" else ""
        )
        log.write_text(text)
        failure = '<failure message="actual failure"/>' if case == "failed" else ""
        (log.parent / "junit.xml").write_text(
            '<testsuite><testcase classname="tests.cli.test_cli_contracts" name="sample">'
            + failure
            + "</testcase></testsuite>"
        )
        return 0 if case == "native" else code

    monkeypatch.setattr(run_tests, "execute", execute)
    assert run_tests.main(["--tier", "full", "--compute", "cpu", "--human"]) == code
    visible = capsys.readouterr()
    assert not visible.out
    assert "internal debug trace" not in visible.err
    base = tmp_path / "test-results/tests"
    work = base / "runs" / json.loads((base / "latest.json").read_text())["id"]
    record = json.loads((work / "run.json").read_text())
    assert record["exit_code"] == code
    assert "internal debug trace" in (work / "cpu/pytest.log").read_text()
    assert (work / "reporting.log").exists()
    if case == "native":
        assert record["phases"][0]["exit_code"] == 0
        assert "FAIL" in visible.err and "native fault detected" in visible.err
    if case == "failed":
        assert "sample: actual failure" in visible.err


def test_human_report_generation_failure_preserves_failed_run_metadata(
    tmp_path, monkeypatch
):
    from scripts.testing import run_tests, test_results

    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_tests, "selection", lambda *_: ["tests/cli/test_cli_contracts.py"]
    )
    monkeypatch.setattr(
        run_tests,
        "run_phase",
        lambda *a, **k: {
            "compute": "cpu",
            "status": "passed",
            "effective_exit": 0,
            "exit_code": 0,
            "cases": [],
            "counts": {},
        },
    )

    def broken(*args, **kwargs):
        raise RuntimeError("report could not be generated")

    monkeypatch.setattr(test_results, "render", broken)
    with pytest.raises(RuntimeError, match="report could not be generated"):
        run_tests.main(["--tier", "full", "--human"])
    record = json.loads(
        next((tmp_path / "test-results/tests/runs").glob("*/run.json")).read_text()
    )
    assert record["status"] == "failed" and record["exit_code"] == 1
    assert record["report_error"] == "report could not be generated"
    assert record["phases"][0]["exit_code"] == 0


@pytest.mark.parametrize("outcome", ["passed", "failed", "empty", "source_changed"])
def test_managed_phases_save_evidence_and_deduplicate_gpu_cases(
    tmp_path, monkeypatch, outcome
):
    from scripts.testing import run_tests, test_results

    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    monkeypatch.setattr(
        run_tests, "selection", lambda *_: ["tests/cli/test_example.py"]
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("DECODERLAB_DDP_CPU", "1")
    monkeypatch.setenv("DECODERLAB_TEST_CPU_ONLY", "1")
    source = tmp_path / "src/decoderlab/__init__.py"
    source.parent.mkdir(parents=True)
    source.write_text("x=1\n")
    calls = []

    def execute(command, env, log):
        phase = command[command.index("--worker") + 1]
        calls.append(phase)
        assert env["CUDA_VISIBLE_DEVICES"] == ("-1" if phase == "cpu" else "2")
        assert ("DECODERLAB_DDP_CPU" in env) is (phase == "cpu")
        assert env["DECODERLAB_TEST_CPU_ONLY"] == ("1" if phase == "cpu" else "0")
        assert env["PYTHONIOENCODING"] == "utf-8"
        scratch = Path(
            next(a.split("=", 1)[1] for a in command if a.startswith("--basetemp="))
        )
        assert scratch.name.startswith("decoderlab-" + phase + "-")
        assert not scratch.is_relative_to(log.parent)
        log.write_text("phase output")
        test_results.write(
            log.parent / "environment.json",
            {"python": "fixture", "platform": "fixture", "packages": {}},
        )
        if phase == "cpu":
            cases = '<testcase classname="tests.cli.test_cli_contracts" name="ordinary"/><testcase classname="tests.cli.test_cli_contracts" name="cuda"><skipped/></testcase>'
        elif outcome == "empty":
            cases = ""
        else:
            cases = (
                '<testcase classname="tests.cli.test_cli_contracts" name="cuda">'
                + ('<failure message="&lt;unsafe&gt;"/>' if outcome == "failed" else "")
                + "</testcase>"
            )
        (log.parent / "junit.xml").write_text("<testsuite>" + cases + "</testsuite>")
        if outcome == "source_changed":
            source.write_text("changed during execution\n")
        return (
            5
            if phase == "gpu" and outcome == "empty"
            else 1
            if phase == "gpu" and outcome == "failed"
            else 0
        )

    monkeypatch.setattr(run_tests, "execute", execute)
    if outcome == "source_changed":
        # Change only after the first fingerprint; the second phase remains isolated.
        n = 0
        original = test_results.fingerprint

        def fingerprint(root):
            nonlocal n
            n += 1
            return {"revision": str(n)}

        monkeypatch.setattr(test_results, "fingerprint", fingerprint)
        with pytest.raises(ValueError, match="changed during execution"):
            run_tests.main(["--type", "CLI", "--compute", "cpu+gpu"])
        monkeypatch.setattr(test_results, "fingerprint", original)
    else:
        assert (
            run_tests.main(["--type", "CLI", "--compute", "cpu+gpu"])
            == {"passed": 0, "failed": 1, "empty": 5}[outcome]
        )
    assert calls == ["cpu", "gpu"]
    base = tmp_path / "test-results/tests"
    pointer = json.loads((base / "latest.json").read_text())
    work = base / "runs" / pointer["id"]
    result = json.loads((work / "run.json").read_text())
    assert (base / "index.html").exists() and (work / "index.html").exists()
    assert result["unique_counts"]["passed"] == (
        2 if outcome in {"passed", "source_changed"} else 1
    )
    if outcome == "failed":
        assert result["unique_counts"]["failed"] == 1
        assert "&lt;unsafe&gt;" in (work / "tests-by-type.html").read_text(
            encoding="utf-8"
        )
    if outcome == "empty":
        assert (
            result["status"] == "incomplete"
            and result["phases"][1]["status"] == "empty selection"
        )
    assert run_tests.main(["--render-latest"]) == 0


def test_gpu_worker_routes_only_opt_in_tests_without_executing_cuda(
    tmp_path, monkeypatch
):
    import torch

    from scripts.testing import run_tests

    before = torch.cuda.is_initialized()
    calls = []
    monkeypatch.setattr(pytest, "main", lambda args, **kwargs: calls.append(args) or 5)
    assert run_tests.worker("gpu", ["tests/cli", "-q"], tmp_path) == 5
    assert calls == [["tests/cli", "-q", "-m", "gpu", "--run-gpu"]]
    assert torch.cuda.is_initialized() == before
    assert json.loads((tmp_path / "environment.json").read_text())["compute"] == "gpu"


def test_managed_empty_module_selection_never_runs_the_whole_suite(
    tmp_path, monkeypatch
):
    from scripts.testing import run_tests

    monkeypatch.setattr(
        run_tests, "execute", lambda *_: pytest.fail("Empty selection executed pytest")
    )
    record = run_tests.run_phase(tmp_path, "gpu", [], False)
    assert record["status"] == "empty selection" and record["effective_exit"] == 5
    assert record["exit_code"] is None
    assert (tmp_path / "gpu/junit.xml").exists()


@pytest.mark.parametrize(
    "errors,deselected,expected", [(0, 3, 0), (1, 3, 5), (0, 0, 5)]
)
def test_gpu_phase_without_marked_tests_requires_clean_collection_evidence(
    tmp_path, monkeypatch, errors, deselected, expected
):
    from scripts.testing import run_tests, test_results

    def execute(command, env, log):
        assert env["DECODERLAB_TEST_CPU_ONLY"] == "0"
        assert "DECODERLAB_DDP_CPU" not in env
        log.write_text("no GPU tests selected")
        (log.parent / "junit.xml").write_text("<testsuites/>")
        test_results.write(
            log.parent / "selection.json",
            {
                "selected": 0,
                "deselected": deselected,
                "collection_errors": errors,
            },
        )
        return 5

    monkeypatch.setattr(run_tests, "execute", execute)
    record = run_tests.run_phase(tmp_path, "gpu", ["tests/tooling"], False)
    assert record["exit_code"] == 5
    assert record["effective_exit"] == expected
    assert record["status"] == (
        "not applicable" if expected == 0 else "empty selection"
    )


def test_native_crash_keeps_completed_journal_failures(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.testing import run_tests
    from scripts.testing.test_journal import TestJournal, read

    def execute(command, env, log):
        log.write_text("native process failure")
        journal = TestJournal(log.parent)
        journal.pytest_collection_finish(
            SimpleNamespace(
                items=[
                    SimpleNamespace(nodeid="tests/cli/test_cli_contracts.py::first"),
                    SimpleNamespace(nodeid="tests/cli/test_cli_contracts.py::second"),
                ]
            )
        )
        journal.pytest_runtest_logreport(
            SimpleNamespace(
                nodeid="tests/cli/test_cli_contracts.py::first",
                when="call",
                outcome="failed",
                duration=0.1,
                failed=True,
                skipped=False,
                longrepr="original assertion failure",
            )
        )
        journal.close()
        assert read(log.parent)[0]["detail"] == "original assertion failure"
        return 3221225477

    monkeypatch.setattr(run_tests, "execute", execute)
    record = run_tests.run_phase(
        tmp_path, "cpu", ["tests/cli/test_cli_contracts.py"], False
    )
    assert (
        record["status"] == "native fault detected"
        and record["exit_code"] == 3221225477
    )
    assert record["counts"] == {"failed": 1}
    assert record["unreported_cases"] == 1
    assert record["case_evidence"].startswith("partial journal")


def test_cpu_interpreter_override_does_not_replace_gpu_interpreter(
    tmp_path, monkeypatch
):
    from scripts.testing import run_tests

    calls = []

    def execute(command, env, log):
        calls.append(command[0])
        log.write_text("output")
        (log.parent / "junit.xml").write_text(
            '<testsuite><testcase classname="tests.cli.test_cli_contracts" name="sample"/></testsuite>'
        )
        return 0

    monkeypatch.setattr(run_tests, "execute", execute)
    cpu = tmp_path / "cpu-python"
    cpu.touch()
    run_tests.run_phase(tmp_path, "cpu", ["tests/cli"], False, python=cpu)
    run_tests.run_phase(tmp_path, "gpu", ["tests/cli"], False)
    assert calls == [str(cpu), sys.executable]


def test_managed_log_preserves_unicode_with_a_legacy_console(tmp_path, monkeypatch):
    import io
    import os

    from scripts.testing import run_tests

    class Console(io.StringIO):
        @property
        def encoding(self):
            return "ascii"

        def write(self, text):
            text.encode("ascii")
            return super().write(text)

    console = Console()
    monkeypatch.setattr(sys, "stdout", console)
    log = tmp_path / "unicode.log"
    assert (
        run_tests.execute(
            [sys.executable, "-c", "print('Ё →')"],
            {**os.environ, "PYTHONIOENCODING": "utf-8"},
            log,
        )
        == 0
    )
    assert log.read_text(encoding="utf-8") == "Ё →\n"
    assert "\\u0401" in console.getvalue() and "\\u2192" in console.getvalue()


def test_cpu_gpu_coverage_combines_arcs_not_percentages(tmp_path, monkeypatch):
    import coverage

    from scripts.testing import test_results

    previous_directory = Path.cwd()
    source = tmp_path / "src/decoderlab/choose.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "def choose(flag):\n    if flag:\n        return 1\n    return 2\n"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.coverage.run]\nbranch=true\nsource=["src/decoderlab"]\n'
    )
    work = tmp_path / "report"
    paths = []
    for phase, branch in (("cpu", 3), ("gpu", 4)):
        data = work / phase / "coverage/data/.coverage"
        data.parent.mkdir(parents=True)
        database = coverage.CoverageData(basename=str(data))
        database.add_arcs(
            {str(source): [(-1, 1), (1, -1), (-1, 2), (2, branch), (branch, -1)]}
        )
        database.write()
        paths.append(data)
        test_results.write(
            work / phase / "environment.json",
            {"python": "same", "platform": "same", "packages": {}},
        )
    result = test_results.combine_coverage(
        tmp_path,
        work,
        [
            {"compute": "cpu"},
            {"compute": "gpu"},
            {"compute": "absent", "status": "not applicable"},
        ],
    )
    assert (
        result["statement_percent"]
        == result["branch_percent"]
        == result["combined_percent"]
        == 100
    )
    assert result["totals"]["num_branches"] == 2
    assert all(p.exists() for p in paths)
    assert Path.cwd() == previous_directory
    assert "missing" in (work / "coverage/index.html").read_text()
    test_results.write(
        work / "gpu/environment.json",
        {"python": "different", "platform": "same", "packages": {}},
    )
    with pytest.raises(ValueError, match="environments differ"):
        test_results.combine_coverage(
            tmp_path, work, [{"compute": "cpu"}, {"compute": "gpu"}]
        )


def test_environment_check_executes_real_cpu_math_without_cuda_queries(
    monkeypatch, capsys
):
    import torch

    from scripts import check_environment

    cuda_initialized_before = torch.cuda.is_initialized()

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU environment check queried CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "get_device_name", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    assert check_environment.main(["--device", "cpu"]) == 0
    output = capsys.readouterr()
    assert sys.executable in output.out and torch.__version__ in output.out
    assert "PASS: cpu tensor computation succeeded." in output.out
    assert not output.err
    assert torch.cuda.is_initialized() == cuda_initialized_before
    from scripts.task_runner import task_definitions

    for device in ("cpu", "cuda"):
        assert task_definitions()["Environment"]["Verify"][device.upper()] == [
            [sys.executable, "scripts/check_environment.py", "--device", device]
        ]


@pytest.mark.parametrize(
    "case",
    [
        "cpu_build",
        "unavailable",
        "allocation_error",
        "wrong_device",
        "wrong_result",
        "success",
    ],
)
def test_environment_check_cuda_contract_without_gpu_execution(
    case, monkeypatch, capsys
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from scripts import check_environment

    class TensorStub:
        device = SimpleNamespace(type="cpu" if case == "wrong_device" else "cuda")

        def __matmul__(self, other):
            return self

        def sum(self):
            return SimpleNamespace(item=lambda: 0.0 if case == "wrong_result" else 8.0)

    available = Mock(return_value=case != "unavailable")
    allocate = Mock(return_value=TensorStub())
    if case == "allocation_error":
        allocate.side_effect = RuntimeError("unsupported GPU kernel")
    torch = SimpleNamespace(
        __version__="test-build",
        version=SimpleNamespace(cuda=None if case == "cpu_build" else "test-cuda"),
        cuda=SimpleNamespace(
            is_available=available, get_device_name=Mock(return_value="mock GPU")
        ),
        ones=allocate,
        float32="float32",
    )
    monkeypatch.setattr(check_environment, "import_module", lambda _: torch)
    assert check_environment.main(["--device", "cuda"]) == (
        0 if case == "success" else 1
    )
    output = capsys.readouterr()
    if case == "success":
        assert "PASS: cuda tensor computation succeeded." in output.out
        assert "GPU: mock GPU" in output.out and not output.err
    else:
        assert "FAIL (cuda):" in output.err and "PASS:" not in output.out
    if case == "cpu_build":
        available.assert_not_called()
    if case in ("cpu_build", "unavailable"):
        allocate.assert_not_called()
    else:
        allocate.assert_called_once_with((2, 2), dtype="float32", device="cuda")


def test_environment_check_import_errors_and_explicit_device_selection(
    monkeypatch, capsys
):
    from unittest.mock import Mock

    from scripts import check_environment

    load = Mock(side_effect=ModuleNotFoundError("torch is missing"))
    monkeypatch.setattr(check_environment, "import_module", load)
    for arguments in ([], ["--device", "auto"]):
        with pytest.raises(SystemExit) as error:
            check_environment.main(arguments)
        assert error.value.code == 2
    load.assert_not_called()
    assert check_environment.main(["--device", "cpu"]) == 1
    assert "torch is missing" in capsys.readouterr().err


def runner():
    spec = importlib.util.spec_from_file_location(
        "cpu_runner", ROOT / "scripts/testing/run_cpu_regression.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_categories_partition_all_test_modules():
    declared = [module for modules in CATEGORIES.values() for module in modules]
    actual = set(discover_modules(ROOT))
    assert len(declared) == len(set(declared))
    assert set(declared) == actual
    assert {category_for(module) for module in actual} == set(CATEGORIES)
    with pytest.raises(ValueError, match="exactly one"):
        category_for("test_unclassified")


def test_real_gpu_checks_require_explicit_opt_in(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from tests import conftest

    config = Mock()
    config.getoption.return_value = False
    availability = Mock(side_effect=AssertionError("CPU gate queried CUDA"))
    monkeypatch.setattr(torch.cuda, "is_available", availability)
    conftest.pytest_sessionstart(SimpleNamespace(config=config))
    item = Mock(path=ROOT / "tests/numerical/test_model.py")
    item.get_closest_marker.return_value = object()
    conftest.pytest_collection_modifyitems(config, [item])
    assert any(call.args[0].name == "skip" for call in item.add_marker.call_args_list)
    availability.assert_not_called()

    config.getoption.return_value = True
    availability.side_effect = None
    availability.return_value = False
    with pytest.raises(pytest.UsageError, match="requires a CUDA-enabled"):
        conftest.pytest_sessionstart(SimpleNamespace(config=config))
    availability.return_value = True
    conftest.pytest_sessionstart(SimpleNamespace(config=config))
    item.reset_mock()
    conftest.pytest_collection_modifyitems(config, [item])
    assert all(call.args[0].name != "skip" for call in item.add_marker.call_args_list)


def test_global_coverage_uses_runtime_source_and_confines_outputs(
    tmp_path, monkeypatch
):
    module = runner()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    options = module.coverage_options()
    output = tmp_path / "test-results/coverage/all"
    assert f"--cov={tmp_path / 'src/decoderlab'}" in options
    assert f"--cov-config={tmp_path / 'pyproject.toml'}" in options
    assert f"--cov-report=html:{output}" in options
    assert f"--cov-report=json:{output / 'coverage.json'}" in options
    assert f"--cov-report=xml:{output / 'coverage.xml'}" in options
    assert (
        module.dashboard.data_file(tmp_path)
        == tmp_path / "test-results/coverage/data/.coverage.all"
    )
    assert not list(tmp_path.glob(".coverage*"))


def test_category_selection_and_explicit_paths_keep_their_test_modules(
    tmp_path, monkeypatch
):
    module = runner()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["runner", "--category", "evaluation", "-q"])
    calls = []
    monkeypatch.setattr(pytest, "main", lambda args: calls.append(args) or 0)
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", torch.cuda._lazy_init)
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_NVML_BASED_CUDA_CHECK",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "DECODERLAB_DDP_CPU",
        "COVERAGE_FILE",
    ):
        monkeypatch.setenv(key, "original")
    assert module.main() == 0
    expected = [
        str(tmp_path / "tests" / f"{name}.py") for name in CATEGORIES["evaluation"]
    ]
    assert calls[0] == expected + ["-q"]
    assert not (tmp_path / "test-results/coverage").exists()
    monkeypatch.setattr(sys, "argv", ["runner", "-q", "tests/numerical"])
    assert module.main() == 0
    assert calls[-1] == ["-q", str((tmp_path / "tests/numerical").resolve())]
    assert module.filtered_selection(
        ["tests/numerical/test_model.py::test_forward_shapes"]
    )


def test_tier_selection_planning_and_reports_preserve_full_suite(
    tmp_path, monkeypatch, capsys
):
    import os

    from tests.execution import validate_tiers

    tiers = validate_tiers(ROOT)
    assert set(tiers) == {"quick", "core", "tooling", "full"}
    assert set(tiers["quick"]) < set(tiers["core"])
    assert not set(tiers["core"]) & set(tiers["tooling"])
    assert set(tiers["core"]) | set(tiers["tooling"]) == set(discover_modules(ROOT))
    assert "unit/test_nsight_analysis" in tiers["tooling"]
    assert "numerical/test_model" in tiers["quick"]
    monkeypatch.setattr(
        "tests.execution.discover_modules", lambda root: ("unit/unassigned",)
    )
    with pytest.raises(ValueError, match="every test module"):
        validate_tiers(ROOT)
    monkeypatch.setattr("tests.execution.discover_modules", discover_modules)
    module = runner()
    monkeypatch.setattr(sys, "argv", ["runner", "--tier", "quick", "--plan"])
    assert module.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert set(plan["quick"]["modules"]) == {
        "tests/" + m + ".py" for m in tiers["quick"]
    }
    for args in (
        ["--tier", "release"],
        ["--tier", "quick", "--coverage"],
        ["--coverage-categories"],
        ["--coverage-responsibilities"],
        ["--responsibility", "evaluation"],
        ["--category", "evaluation", "--coverage"],
        ["--category", "evaluation", "--cov"],
        ["--coverage", "-k", "one"],
        ["--tier", "full", "--category", "evaluation"],
        ["--plan"],
        ["--tier", "quick", "--plan", "--category", "evaluation"],
        ["--tier", "quick", "tests/numerical"],
    ):
        monkeypatch.setattr(sys, "argv", ["runner", *args])
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 2
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "validate_tiers", lambda root: tiers)
    import torch

    monkeypatch.setattr(torch.cuda, "_lazy_init", torch.cuda._lazy_init)
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_NVML_BASED_CUDA_CHECK",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "DECODERLAB_DDP_CPU",
        "COVERAGE_FILE",
    ):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    calls = []

    def run(args):
        calls.append(args)
        xml = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
        Path(xml).write_text(
            '<testsuites><testsuite time="2.5"><testcase classname="tests.numerical.test_model" name="test_forward_shapes" time="1.5"/></testsuite></testsuites>'
        )
        return 1

    monkeypatch.setattr(pytest, "main", run)
    for tier in ("quick", "tooling"):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["runner", "--tier", tier, "-q"])
        assert module.main() == 1
        assert set(calls[0][: len(tiers[tier])]) == {
            str(tmp_path / "tests" / (m + ".py")) for m in tiers[tier]
        }
        record = json.loads((tmp_path / f"test-results/{tier}/run.json").read_text())
        assert record["exit_code"] == 1 and record["cases"] == 1
        assert record["tier"] == tier
        assert record["duration_seconds"] == 2.5 and not record["filtered"]
        assert record["environment"]["python"]
    assert not (tmp_path / "test-results/release").exists()
    assert not (tmp_path / "test-results/coverage").exists()


def test_ci_gates_tiers_and_keeps_full_suite_monolithic():
    import shlex

    import yaml

    from tests.execution import TIERS

    workflow = yaml.safe_load((ROOT / ".github/workflows/cpu-tests.yml").read_text())
    setup = yaml.safe_load((ROOT / ".github/actions/setup-cpu/action.yml").read_text())
    assert set(workflow["on"]) == {"pull_request", "push", "workflow_dispatch"}
    assert workflow["on"]["push"] == {"branches": ["main"], "tags": ["v*"]}
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert set(jobs) == set(TIERS) | {"compatibility", "packages"}
    assert "needs" not in jobs["quick"]
    assert jobs["core"]["needs"] == jobs["tooling"]["needs"] == "quick"
    assert set(jobs["full"]["needs"]) == {
        "core",
        "tooling",
        "compatibility",
        "packages",
    }
    assert jobs["full"]["if"] == "github.event_name != 'pull_request'"
    assert all("if" not in jobs[tier] for tier in ("quick", "core", "tooling"))
    for tier in TIERS:
        job = jobs[tier]
        assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] > 0
        assert job["steps"][0]["uses"] == "actions/checkout@v6"
        assert job["steps"][0]["with"]["persist-credentials"] is False
        assert job["steps"][1]["uses"] == "./.github/actions/setup-cpu"
        args = shlex.split(job["steps"][2]["run"].splitlines()[-1].split(" 2>&1")[0])
        assert args[:2] == ["python", "scripts/testing/run_cpu_regression.py"]
        if tier == "full":
            assert "--coverage-dashboard" in args and "--tier" not in args
        else:
            assert args[args.index("--tier") + 1] == tier
        assert "--explicit-cpu-mode" in args and "error" == args[args.index("-W") + 1]
        assert not job.get("continue-on-error", False)
        assert all(not step.get("continue-on-error", False) for step in job["steps"])
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        assert workflow["env"][key] == "1"
    assert workflow["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    assert setup["runs"]["using"] == "composite"
    steps = setup["runs"]["steps"]
    assert steps[0]["with"]["python-version"] == "${{ inputs.python-version }}"
    assert setup["inputs"]["python-version"]["default"] == "3.12"
    assert "https://download.pytorch.org/whl/cpu" in steps[1]["run"]
    assert "torch.version.cuda is None" in steps[-1]["run"]
    assert all(step["shell"] == "bash" for step in steps if "run" in step)
    assert jobs["core"]["steps"][1]["with"]["extras"] == "dev,data-prep"
    assert jobs["full"]["steps"][1]["with"]["extras"] == "dev,data-prep,ui"

    for job in jobs.values():
        upload = job["steps"][-1]
        assert upload["uses"] == "actions/upload-artifact@v4"
        assert upload["if"] == "always()"
        assert upload["with"]["retention-days"] == 14
    assert "--coverage-dashboard" in jobs["full"]["steps"][2]["run"]
    assert "test-results/coverage/" in jobs["full"]["steps"][-1]["with"]["path"]
    compatibility = jobs["compatibility"]
    assert compatibility["strategy"]["fail-fast"] is False
    rows = compatibility["strategy"]["matrix"]["include"]
    assert {(r["os"], r["python"]) for r in rows} == {
        ("ubuntu-latest", "3.10"),
        ("windows-latest", "3.12"),
    }
    minimum = next(r for r in rows if r["python"] == "3.10")
    assert minimum["torch"] == "torch==2.4.0"
    constraints = (ROOT / minimum["constraints"]).read_text()
    assert "numpy==1.26.0" in constraints and "pyyaml==6.0" in constraints
    assert "--tier core" in compatibility["steps"][2]["run"]
    packages = jobs["packages"]["steps"][2]["run"]
    assert "build_release.py" in packages
    assert packages.count("scripts/packaging/smoke_installed.py --artifact") == 2
    assert ".whl" in packages and ".tar.gz" in packages


def test_rebuild_distinguishes_latest_tests_from_latest_coverage(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from scripts.testing import run_tests

    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    render = Mock()
    monkeypatch.setattr(run_tests.reports, "render", render)
    base = tmp_path / "test-results/tests"
    old = base / "runs/coverage-run"
    new = base / "runs/tests-run"
    for path, coverage in ((old, {"available": True}), (new, {})):
        path.mkdir(parents=True)
        (path / "run.json").write_text(json.dumps({"coverage": coverage, "phases": []}))
    (base / "latest.json").write_text('{"id":"tests-run"}')
    (base / "latest-coverage.json").write_text('{"id":"coverage-run"}')
    run_tests.publish_entry(old, base)
    coverage_home = tmp_path / "test-results/coverage/index.html"
    before = coverage_home.read_bytes()
    run_tests.publish_entry(new, base)
    assert coverage_home.read_bytes() == before
    assert "tests-run" in (base / "index.html").read_text()
    assert run_tests.main(["--render-latest-coverage"]) == 0
    assert render.call_args.args[0] == old
    assert json.loads((base / "latest.json").read_text())["id"] == "tests-run"
    assert "tests-run" in (base / "index.html").read_text()
    assert run_tests.main(["--render-latest"]) == 0
    assert render.call_args.args[0] == new
    assert coverage_home.read_bytes() == before
    (base / "latest-coverage.json").unlink()
    (old / "run.json").write_text('{"coverage":{}}')
    with pytest.raises(ValueError, match="No saved coverage"):
        run_tests.main(["--render-latest-coverage"])
