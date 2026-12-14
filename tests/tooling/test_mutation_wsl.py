"""Linux campaign storage, Windows transport and preserved report exports (CPU only)."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.mutation import campaigns, environments, mutation_testing, wsl


@pytest.mark.parametrize("escalate", [0, 1, 2])
def test_linux_interruption_reaps_controller_with_bounded_group_cleanup(
    monkeypatch, tmp_path, capsys, escalate
):
    monkeypatch.setattr(wsl.sys, "platform", "linux")
    waits = [KeyboardInterrupt()]
    waits += [subprocess.TimeoutExpired("controller", 1)] * escalate
    waits += [130]
    process = Mock(pid=123, wait=Mock(side_effect=waits))
    launch = Mock(return_value=process)
    monkeypatch.setattr(wsl.subprocess, "Popen", launch)
    signals = Mock()
    monkeypatch.setattr(wsl.os, "killpg", signals, raising=False)
    assert wsl.interruptible_command(["controller"], cwd=tmp_path) == 130
    assert launch.call_args.kwargs["start_new_session"] is True
    assert signals.call_args_list[0].args == (123, wsl.signal.SIGINT)
    assert signals.call_count == 1 + escalate
    assert "interrupted" in capsys.readouterr().out


def test_windows_interrupt_requests_linux_cleanup_before_reaping(monkeypatch, tmp_path):
    monkeypatch.setattr(wsl.sys, "platform", "win32")
    process = Mock(
        wait=Mock(side_effect=[KeyboardInterrupt(), KeyboardInterrupt(), 130])
    )
    monkeypatch.setattr(wsl.subprocess, "Popen", Mock(return_value=process))
    request = Mock()
    assert (
        wsl.interruptible_command(["wsl.exe"], cwd=tmp_path, request_cancel=request)
        == 130
    )
    request.assert_called_once()
    process.terminate.assert_not_called()
    process.kill.assert_not_called()
    assert process.wait.call_count == 3


def test_linux_cancel_marker_and_signal_exit_are_interrupted(monkeypatch, tmp_path):
    monkeypatch.setattr(wsl.sys, "platform", "linux")
    cancel = tmp_path / "cancel"
    cancel.write_text("interrupt", encoding="utf-8")
    process = Mock(pid=123, wait=Mock(return_value=130))
    monkeypatch.setattr(wsl.subprocess, "Popen", Mock(return_value=process))
    kill = Mock()
    monkeypatch.setattr(wsl.os, "killpg", kill, raising=False)
    assert (
        wsl.interruptible_command(["controller"], cwd=tmp_path, cancel_file=cancel)
        == 130
    )
    kill.assert_called_once_with(123, wsl.signal.SIGINT)
    process.wait.return_value = -wsl.signal.SIGINT
    assert wsl.interruptible_command(["controller"], cwd=tmp_path) == 130
    process.wait.return_value = 7
    assert wsl.interruptible_command(["controller"], cwd=tmp_path) == 7


def test_transport_cancellation_request_survives_until_linux_acknowledges(
    host, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value="/mnt/c/project\n")
    )

    def interrupt(command, **kwargs):
        assert "--cancel-file" in command
        kwargs["request_cancel"]()
        return 130

    monkeypatch.setattr(wsl, "interruptible_command", interrupt)
    assert wsl.transport(host, "run", [], distribution="Ubuntu") == 130
    requests = list((host / "test-results/mutation/control").glob("*.cancel"))
    assert len(requests) == 1
    monkeypatch.setattr(wsl.sys, "platform", "linux")
    action = Mock(return_value=130)
    monkeypatch.setattr(wsl, "linux_action", action)
    assert (
        wsl.main(
            [
                "--host",
                str(host),
                "--workspace",
                str(tmp_path / "linux"),
                "--cancel-file",
                str(requests[0]),
                "run",
            ]
        )
        == 130
    )
    assert action.call_args.kwargs["cancel_file"] == requests[0]
    assert not requests[0].exists()


@pytest.mark.parametrize(
    "outcome",
    [
        "installed",
        "auth_failed",
        "interrupted",
        "apt_failed",
        "unsupported",
        "root",
        "ready",
    ],
)
def test_system_prerequisites_keep_auth_interactive_and_package_logs_complete(
    host, monkeypatch, capsys, outcome
):
    state = {"ready": outcome == "ready"}
    monkeypatch.setattr(
        wsl.importlib.util, "find_spec", lambda _: object() if state["ready"] else None
    )
    monkeypatch.setattr(
        wsl.platform,
        "freedesktop_os_release",
        lambda: {"ID": "fedora" if outcome == "unsupported" else "ubuntu"},
    )
    monkeypatch.setattr(wsl.shutil, "which", lambda n: "/usr/bin/" + n)
    monkeypatch.setattr(
        wsl.os, "geteuid", lambda: 0 if outcome == "root" else 1000, raising=False
    )
    authenticate = Mock(
        return_value=subprocess.CompletedProcess(
            [], 1 if outcome == "auth_failed" else 0
        )
    )
    if outcome == "interrupted":
        authenticate.side_effect = KeyboardInterrupt()
    monkeypatch.setattr(wsl.subprocess, "run", authenticate)
    from scripts import console_output

    calls = []

    def install(command, env, log, **kwargs):
        assert kwargs["preserve_terminal"] is True
        calls.append(command)
        log.write_text("complete apt diagnostics\n", encoding="utf-8")
        if "install" in command:
            state["ready"] = True
        return 100 if outcome == "apt_failed" else 0

    monkeypatch.setattr(console_output, "stream_command", install)
    if outcome == "unsupported":
        with pytest.raises(ValueError, match="supports Ubuntu/Debian"):
            wsl.system_prerequisites(host)
    else:
        expected = (
            1
            if outcome == "auth_failed"
            else 130
            if outcome == "interrupted"
            else 100
            if outcome == "apt_failed"
            else 0
        )
        assert wsl.system_prerequisites(host) == expected
    text = capsys.readouterr().err
    assert "Linux Python:" in text and wsl.sys.executable in text
    if outcome in {"ready", "unsupported", "auth_failed", "interrupted"}:
        assert not calls
    if outcome in {"installed", "root"}:
        assert len(calls) == 2
        package = (
            f"python{wsl.sys.version_info.major}.{wsl.sys.version_info.minor}-venv"
        )
        assert calls[-1][-1] == package
        assert ("-n" in calls[-1]) == (outcome != "root")
    for call in authenticate.call_args_list:
        assert call.args[0] == ["/usr/bin/sudo", "-v"]
        assert call.kwargs == {
            "check": False
        }  # inherited terminal; no credential pipe/capture
    if outcome in {"installed", "apt_failed", "root"}:
        directory = next((host / "test-results/tasks").iterdir())
        assert "complete apt diagnostics" in (directory / "output.log").read_text()
        result = wsl.read(directory / "result.json")
        assert result is not None and result["authentication_logged"] is False


def test_linux_python_override_reexecutes_requested_interpreter_without_fallback(
    host, monkeypatch
):
    monkeypatch.setattr(wsl.sys, "platform", "linux")
    target = str(host / "custom-python")
    monkeypatch.setattr(wsl.shutil, "which", lambda _: target)
    monkeypatch.setattr(
        wsl.subprocess,
        "check_output",
        Mock(return_value=json.dumps({"platform": "linux", "version": [3, 14, 0]})),
    )
    launch = Mock(return_value=subprocess.CompletedProcess([], 7))
    monkeypatch.setattr(wsl.subprocess, "run", launch)
    assert wsl.main(["--host", str(host), "--python", target, "env-setup"]) == 7
    assert launch.call_args.args[0][0] == target
    assert "--python" in launch.call_args.args[0]
    monkeypatch.setattr(wsl.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="Install it first"):
        wsl.main(["--host", str(host), "--python", target, "env-setup"])
    assert launch.call_count == 1


def test_windows_setup_override_is_forwarded_and_persisted_but_resume_does_not_override(
    host, monkeypatch
):
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value="/mnt/c/project\n")
    )
    launch = Mock(return_value=0)
    monkeypatch.setattr(wsl, "interruptible_command", launch)
    assert (
        wsl.transport(
            host,
            "env-setup",
            [],
            distribution="Ubuntu",
            linux_python="/usr/bin/python3.14",
        )
        == 0
    )
    command = launch.call_args.args[0]
    assert command[command.index("--python") + 1] == "/usr/bin/python3.14"
    value = wsl.read(host / ".vscode/mutation-wsl.json")
    assert value is not None and value["python"] == "/usr/bin/python3.14"
    assert wsl.transport(host, "run", []) == 0
    assert "--python" not in launch.call_args.args[0]
    with pytest.raises(SystemExit) as failure:
        wsl.main(["--python", "/usr/bin/python3.14", "run"])
    assert failure.value.code == 2


def test_failed_prerequisites_stop_before_linux_environment_creation(
    host, tmp_path, monkeypatch
):
    check = Mock(return_value=1)
    monkeypatch.setattr(wsl, "system_prerequisites", check)
    create = Mock(
        side_effect=AssertionError("Must not create after prerequisite failure")
    )
    monkeypatch.setattr(wsl, "ensure_environment", create)
    workspace = tmp_path / "linux"
    assert wsl.linux_action(host, workspace, "env-setup", [], "cpu") == 1
    assert not workspace.exists()
    create.assert_not_called()


@pytest.mark.parametrize(
    "probe",
    [
        "",
        '{"platform":"win32","version":[3,14,0]}',
        '{"platform":"linux","version":[3,9,0]}',
    ],
)
def test_invalid_or_non_linux_interpreter_cannot_report_success(monkeypatch, probe):
    monkeypatch.setattr(wsl.subprocess, "check_output", Mock(return_value=probe))
    with pytest.raises(ValueError, match="usable Linux Python 3.10"):
        wsl.validate_interpreter("not-python")


@pytest.fixture
def host(tmp_path):
    root = tmp_path / "host"
    for folder in ("src/decoderlab", "tests", "scripts", "configs"):
        (root / folder).mkdir(parents=True)
    (root / "src/decoderlab/__init__.py").write_text("VERSION = 1\n")
    (root / "tests/test_one.py").write_text("def test_one(): assert True\n")
    (root / "pyproject.toml").write_text('[project]\nname="example"\nversion="1"\n')
    return root


def test_source_snapshots_are_reused_without_overwriting_earlier_versions(
    host, tmp_path
):
    workspace = tmp_path / "linux"
    schema = host / "schemas/config.schema.json"
    schema.parent.mkdir()
    schema.write_text('{"type": "object"}', encoding="utf-8")
    first = wsl.freeze_source(host, workspace)
    assert (first / "schemas/config.schema.json").read_bytes() == schema.read_bytes()
    assert wsl.freeze_source(host, workspace) == first
    (host / "tests/test_one.py").write_text("def test_one(): assert 1 == 1\n")
    second = wsl.freeze_source(host, workspace)
    assert first != second
    assert (first / "tests/test_one.py").read_text() == "def test_one(): assert True\n"
    assert wsl.environment_key(first, "cpu") == wsl.environment_key(second, "cpu")
    assert wsl.environment_key(first, "cuda") != wsl.environment_key(first, "cpu")
    (second / "pyproject.toml").write_text("changed dependencies")
    assert wsl.environment_key(first, "cpu") != wsl.environment_key(second, "cpu")
    with pytest.raises(ValueError, match="snapshot changed"):
        wsl.freeze_source(host, workspace)


def test_shared_environment_reuse_verifies_packages_without_installing(
    host, tmp_path, monkeypatch
):
    source = wsl.freeze_source(host, tmp_path / "linux")
    key = wsl.environment_key(source, "cpu")
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    value = {"python": str(python), "packages": "mutmut==3.10.0\n", "profile": "cpu"}
    wsl.write(tmp_path / "linux/environments" / (key + ".json"), value)
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value=value["packages"])
    )
    install = Mock(side_effect=AssertionError("Unexpected dependency installation"))
    monkeypatch.setattr(wsl.subprocess, "run", install)
    assert wsl.ensure_environment(source, tmp_path / "linux", "cpu") == value
    install.assert_not_called()
    monkeypatch.setattr(wsl.subprocess, "check_output", Mock(return_value="changed"))
    with pytest.raises(ValueError, match="dependencies changed"):
        wsl.verify_environment(value)


def test_dependency_locks_invalidate_environment_without_capturing_runtime_locks(
    host, tmp_path
):
    workspace = tmp_path / "linux"
    lock = host / "uv.lock"
    lock.write_text("dependencies-one", encoding="utf-8")
    first = wsl.freeze_source(host, workspace)
    key = wsl.environment_key(first, "cpu")
    (host / ".lock").write_text("runtime lock", encoding="utf-8")
    assert wsl.freeze_source(host, workspace) == first
    lock.write_text("dependencies-two", encoding="utf-8")
    second = wsl.freeze_source(host, workspace)
    assert wsl.environment_key(second, "cpu") != key
    assert (first / "uv.lock").read_text(encoding="utf-8") == "dependencies-one"


def test_external_store_keeps_campaigns_isolated_and_legacy_files_untouched(
    host, tmp_path, monkeypatch
):
    store = tmp_path / "linux/mutation"
    monkeypatch.setenv("DECODERLAB_MUTATION_STORE", str(store))
    monkeypatch.setattr(mutation_testing, "verify", lambda _: {})
    legacy = host / "test-results/mutation/campaigns/old/plan.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("historical")
    first = campaigns.fresh(host, "one")
    first.mkdir()
    (first / "plan.json").write_text("{}")
    campaigns.select(host, first)
    assert campaigns.selected(host) == first
    assert campaigns.resolve(host, "one") == first
    assert campaigns.fresh(host, "two").parent == first.parent
    assert legacy.read_text() == "historical"
    with pytest.raises(ValueError, match="managed campaign"):
        campaigns.validate_path(host, tmp_path / "elsewhere")
    monkeypatch.setenv("DECODERLAB_MUTATION_STORE", "relative")
    with pytest.raises(ValueError, match="absolute"):
        campaigns.store(host)


def test_environment_setup_uses_separate_build_source_and_profile_index(
    host, tmp_path, monkeypatch
):
    workspace = tmp_path / "linux"
    source = wsl.freeze_source(host, workspace)
    before = (source / "snapshot.json").read_bytes()

    def create(path):
        (path / "bin").mkdir(parents=True)
        (path / "bin/python").touch()

    monkeypatch.setattr(wsl.venv, "EnvBuilder", Mock(return_value=Mock(create=create)))
    install = Mock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(wsl.subprocess, "run", install)
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value="torch==2.6.0+cpu\n")
    )
    environment = wsl.ensure_environment(source, workspace, "cpu")
    assert install.call_count == 2
    assert (
        install.call_args_list[0].args[0][-1] == "https://download.pytorch.org/whl/cpu"
    )
    package = install.call_args_list[1].args[0][-1]
    assert package.endswith("[dev,data-prep,mutation]")
    assert not package.startswith(str(source))
    assert (source / "snapshot.json").read_bytes() == before
    assert wsl.ensure_environment(source, workspace, "cpu") == environment
    assert install.call_count == 2
    original_directory = Path(environment["python"]).parent.parent
    original_files = {
        p.relative_to(original_directory): p.read_bytes()
        for p in original_directory.rglob("*")
        if p.is_file()
    }
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value="torch==2.7.0+cpu\n")
    )
    replacement = wsl.ensure_environment(source, workspace, "cpu")
    assert replacement["python"] != environment["python"]
    assert install.call_count == 4
    assert {
        p.relative_to(original_directory): p.read_bytes()
        for p in original_directory.rglob("*")
        if p.is_file()
    } == original_files


def test_new_campaign_provenance_does_not_follow_concurrent_selection(
    host, tmp_path, monkeypatch
):
    workspace = tmp_path / "linux"
    source = wsl.freeze_source(host, workspace)
    environment = {
        "python": "/linux/env/bin/python",
        "source": str(source),
        "profile": "cpu",
    }
    wsl.write(workspace / "environment.json", environment)
    monkeypatch.setattr(wsl, "verify_environment", Mock())
    ensure = Mock(return_value=environment)
    monkeypatch.setattr(wsl, "ensure_environment", ensure)
    wsl.write(
        workspace / "mutation/selected.json",
        {"workspace": str(workspace / "mutation/campaigns/other")},
    )
    launch = Mock(return_value=0)
    monkeypatch.setattr(wsl, "interruptible_command", launch)
    assert wsl.linux_action(host, workspace, "new", ["--name", "mine"], "cpu") == 0
    provenance = wsl.read(workspace / "campaign-environments/mine.json")
    assert provenance is not None and provenance["source"] == str(source)
    assert not (workspace / "campaign-environments/other.json").exists()
    ensure.assert_called_once_with(source, workspace, "cpu")


@pytest.mark.parametrize("compute,profile", [("cpu", "cpu"), ("staged", "cuda")])
def test_new_campaign_auto_ensures_current_environment_before_freezing(
    host, tmp_path, monkeypatch, compute, profile
):
    workspace = tmp_path / "linux"
    saved = {"python": "/old/bin/python", "profile": "cpu"}
    wsl.write(workspace / "environment.json", saved)
    current = {"python": "/compatible/bin/python", "profile": profile}

    def ensure(source, root, requested):
        assert requested == profile
        # Creation holds the same lock as deletion through provenance publication.
        with pytest.raises(FileExistsError):
            with mutation_testing.locked(root):
                pass
        return current

    launch = Mock(return_value=0)
    monkeypatch.setattr(wsl, "ensure_environment", ensure)
    monkeypatch.setattr(wsl, "interruptible_command", launch)
    assert (
        wsl.linux_action(
            host, workspace, "new", ["--name", "fresh", "--compute", compute], "cpu"
        )
        == 0
    )
    assert launch.call_args.args[0][0] == current["python"]
    provenance = wsl.read(workspace / "campaign-environments/fresh.json")
    assert provenance is not None and provenance["python"] == current["python"]


def managed_environment(workspace, name):
    directory = workspace / "environments" / name
    (directory / "bin").mkdir(parents=True)
    (directory / "bin/python").write_bytes(b"fixture")
    record = {
        "python": str(directory / "bin/python"),
        "profile": "cpu",
        "python_version": "test",
    }
    wsl.write(directory.parent / (name + ".json"), record)
    return directory, record


def test_new_campaign_cannot_replace_existing_environment_binding(
    host, tmp_path, monkeypatch
):
    workspace = tmp_path / "linux"
    campaign = workspace / "mutation/campaigns/existing"
    wsl.write(campaign / "plan.json", {"frozen": True})
    record = workspace / "campaign-environments/existing.json"
    wsl.write(record, {"python": "original environment"})
    before = record.read_bytes()
    ensure = Mock(
        side_effect=AssertionError("No installation for an existing campaign")
    )
    launch = Mock(side_effect=AssertionError("No execution for an existing campaign"))
    monkeypatch.setattr(wsl, "ensure_environment", ensure)
    monkeypatch.setattr(wsl, "interruptible_command", launch)
    with pytest.raises(FileExistsError, match="already exists"):
        wsl.linux_action(host, workspace, "new", ["--name", "existing"], "cpu")
    assert record.read_bytes() == before
    ensure.assert_not_called()
    launch.assert_not_called()


def test_environment_status_preview_cleanup_protects_active_completed_and_selected(
    tmp_path,
):
    workspace = tmp_path / "linux"
    active, active_env = managed_environment(workspace, "active")
    finished, finished_env = managed_environment(workspace, "finished")
    selected, selected_env = managed_environment(workspace, "selected")
    unused, _ = managed_environment(workspace, "unused")
    for name, env, state in (
        ("running", active_env, "running"),
        ("completed", finished_env, "finished"),
    ):
        wsl.write(workspace / "campaign-environments" / (name + ".json"), env)
        wsl.write(
            workspace / "mutation/campaigns" / name / "execution.json", {"state": state}
        )
    wsl.write(workspace / "environment.json", selected_env)
    rows = environments.inventory(workspace)
    assert rows["total_bytes"] == 4 * len(b"fixture")
    assert next(row for row in rows["environments"] if row["name"] == "active")[
        "campaigns"
    ] == [{"campaign": "running", "state": "running"}]
    before = (workspace / "mutation/campaigns/running/execution.json").read_bytes()
    with mutation_testing.locked(workspace / "mutation/campaigns/running"):
        preview = environments.cleanup(workspace)
        assert [row["name"] for row in preview["candidates"]] == ["unused"]
        assert unused.exists()  # Preview is non-destructive.
        result = environments.cleanup(workspace, preview["token"])
    assert result["removed"] == ["unused"] and not unused.exists()
    assert not (workspace / "environments/unused.json").exists()
    assert all(path.exists() for path in (active, finished, selected))
    assert (
        workspace / "mutation/campaigns/running/execution.json"
    ).read_bytes() == before


@pytest.mark.parametrize(
    "change", ["reference", "unknown_campaign", "changed_files", "corrupt_provenance"]
)
def test_environment_cleanup_revalidates_saved_preview_and_fails_closed(
    tmp_path, change
):
    workspace = tmp_path / "linux"
    directory, record = managed_environment(workspace, "unused")
    preview = environments.cleanup(workspace)
    if change == "reference":
        wsl.write(workspace / "campaign-environments/new.json", record)
    elif change == "unknown_campaign":
        (workspace / "mutation/campaigns/unknown").mkdir(parents=True)
    elif change == "changed_files":
        (directory / "changed").write_bytes(b"new contents")
    else:
        path = workspace / "campaign-environments/broken.json"
        path.parent.mkdir(parents=True)
        path.write_text("invalid JSON", encoding="utf-8")
    result = environments.cleanup(workspace, preview["token"])
    assert result["removed"] == [] and directory.exists()
    with pytest.raises(ValueError, match="token"):
        environments.cleanup(workspace, "../escape")


def test_environment_cleanup_refuses_while_creation_owns_workspace_lock(host, tmp_path):
    workspace = tmp_path / "linux"
    managed_environment(workspace, "unused")
    with mutation_testing.locked(workspace):
        with pytest.raises(FileExistsError):
            wsl.linux_action(host, workspace, "env-cleanup", [], "cpu")
    assert (workspace / "environments/unused").exists()


def test_report_export_preserves_staged_links_and_never_overwrites(host, tmp_path):
    workspace = tmp_path / "linux"
    campaign = workspace / "mutation/campaigns/example"
    (campaign / "report").mkdir(parents=True)
    (campaign / "report/index.html").write_text(
        '<a href="../snapshot/.mutation-cpu/report/index.html">CPU</a>'
    )
    phase = campaign / "snapshot/.mutation-cpu/report"
    phase.mkdir(parents=True)
    (phase / "index.html").write_text("CPU report")
    wsl.write(
        campaign / "plan.json", {"phases": {"cpu": {"path": "snapshot/.mutation-cpu"}}}
    )
    first = wsl.export_reports(workspace, host, campaign)
    assert (
        first / "snapshot/.mutation-cpu/report/index.html"
    ).read_text() == "CPU report"
    assert not (first / "snapshot/.mutation-cpu/src").exists()
    second = wsl.export_reports(workspace, host, campaign)
    assert first == second and (first / "report/index.html").is_file()
    metadata = wsl.read(first / "EXPORT.json")
    assert metadata is not None and metadata["status"] == "partial"
    assert (
        wsl.export_reports(
            workspace, host, campaign, controller=tmp_path / "new-controller"
        )
        == first
    )
    assert len(list(first.parent.glob("export-*"))) == 1
    (phase / "index.html").write_text("Updated CPU results", encoding="utf-8")
    third = wsl.export_reports(workspace, host, campaign)
    assert third != first
    assert (
        first / "snapshot/.mutation-cpu/report/index.html"
    ).read_text() == "CPU report"
    wsl.write(campaign / "execution.json", {"state": "finished", "exit": 0})
    fourth = wsl.export_reports(workspace, host, campaign)
    assert fourth != third
    metadata = wsl.read(fourth / "EXPORT.json")
    assert metadata is not None and metadata["status"] == "complete"
    pointer = wsl.read(host / "test-results/mutation/reports/latest.json")
    assert pointer is not None
    assert (host / pointer["index"]).is_file()
    assert pointer["status"] == "complete"
    assert wsl.read(first.parent / "latest.json") == pointer
    saved_pointer = (first.parent / "latest.json").read_bytes()
    (fourth / "report/index.html").write_text("corrupted export", encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent"):
        wsl.export_reports(workspace, host, campaign)
    assert (first.parent / "latest.json").read_bytes() == saved_pointer


def test_report_export_detects_source_change_without_publishing(
    host, tmp_path, monkeypatch
):
    workspace = tmp_path / "linux"
    campaign = workspace / "mutation/campaigns/example"
    report = campaign / "report"
    report.mkdir(parents=True)
    (report / "index.html").write_text("before", encoding="utf-8")
    copy = wsl.shutil.copytree

    def changing_copy(source, destination, **kwargs):
        result = copy(source, destination, **kwargs)
        (report / "index.html").write_text("after", encoding="utf-8")
        return result

    monkeypatch.setattr(wsl.shutil, "copytree", changing_copy)
    with pytest.raises(ValueError, match="changed during export"):
        wsl.export_reports(workspace, host, campaign)
    assert not list((host / "test-results/mutation/reports").rglob("export-*"))
    assert not (host / "test-results/mutation/reports/latest.json").exists()


def test_missing_ensurepip_fails_before_creating_partial_environment(
    host, tmp_path, monkeypatch
):
    workspace = tmp_path / "linux"
    source = wsl.freeze_source(host, workspace)
    monkeypatch.setattr(wsl.importlib.util, "find_spec", lambda _: None)
    create = Mock(
        side_effect=AssertionError("Must fail before creating an environment")
    )
    monkeypatch.setattr(wsl.venv, "EnvBuilder", create)
    with pytest.raises(ValueError, match=r"sudo apt-get.*python\d+\.\d+-venv"):
        wsl.ensure_environment(source, workspace, "cpu")
    create.assert_not_called()
    assert not (workspace / "environments").exists()


def test_windows_transport_uses_argument_lists_and_preserves_exit(host, monkeypatch):
    mapped = "/mnt/c/path with spaces/project"
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(return_value=mapped + "\n")
    )
    run = Mock(return_value=7)
    monkeypatch.setattr(wsl, "interruptible_command", run)
    assert wsl.transport(host, "select", ["campaign-one"], distribution="Ubuntu") == 7
    command = run.call_args.args[0]
    assert command[:4] == ["wsl.exe", "--distribution", "Ubuntu", "--exec"]
    assert mapped + "/scripts/mutation/wsl.py" in command
    assert command[-2:] == ["select", "campaign-one"]
    assert "shell" not in run.call_args.kwargs
    monkeypatch.setattr(
        wsl.subprocess, "check_output", Mock(side_effect=FileNotFoundError())
    )
    with pytest.raises(ValueError, match="wsl --install"):
        wsl.transport(host, "env-setup", [])


def test_native_windows_execution_rejects_before_touching_campaigns(monkeypatch):
    monkeypatch.setattr(mutation_testing, "execution_supported", lambda: False)
    for action in ("new", "setup", "run", "revalidate", "inspect"):
        with pytest.raises(ValueError, match="requires Linux or WSL2"):
            mutation_testing.main([action])


@pytest.mark.parametrize(
    "system,kernel,allowed",
    [
        ("win32", "Windows", False),
        ("darwin", "Darwin", False),
        ("linux", "6.8.0-generic", True),
        ("linux", "6.6-microsoft-standard-WSL2", True),
        ("linux", "4.4.0-Microsoft", False),
    ],
)
def test_execution_support_is_linux_or_wsl2_only(monkeypatch, system, kernel, allowed):
    monkeypatch.setattr(mutation_testing.sys, "platform", system)
    monkeypatch.setattr(mutation_testing.platform, "release", lambda: kernel)
    assert mutation_testing.execution_supported() is allowed


def test_default_wsl_distribution_is_remembered_after_setup(host, monkeypatch):
    probe = Mock(side_effect=["Ubuntu\n", "/mnt/c/project\n"])
    monkeypatch.setattr(wsl.subprocess, "check_output", probe)
    run = Mock(return_value=0)
    monkeypatch.setattr(wsl, "interruptible_command", run)
    assert wsl.transport(host, "env-setup", ["--profile", "cpu"]) == 0
    setting = wsl.read(host / ".vscode/mutation-wsl.json")
    assert setting is not None and setting["distribution"] == "Ubuntu"
    assert run.call_args.args[0][:4] == [
        "wsl.exe",
        "--distribution",
        "Ubuntu",
        "--exec",
    ]


@pytest.mark.parametrize("exit_code", [9, 130])
def test_linux_resume_uses_recorded_environment_and_frozen_workload_with_new_controller(
    host, tmp_path, monkeypatch, exit_code
):
    workspace = tmp_path / "linux"
    source = tmp_path / "old-source"
    campaign = workspace / "mutation/campaigns/example"
    campaign.mkdir(parents=True)
    if exit_code == 130:
        (campaign / "report").mkdir()
        (campaign / "report/index.html").write_text(
            "partial outcomes", encoding="utf-8"
        )
        wsl.write(campaign / "execution.json", {"state": "interrupted", "exit": 130})
        wsl.write(campaign / "native-evidence.json", {"mutant": 1})
    before = {
        p.relative_to(campaign): p.read_bytes()
        for p in campaign.rglob("*")
        if p.is_file()
    }
    wsl.write(workspace / "mutation/selected.json", {"workspace": str(campaign)})
    value = {"python": "/linux/env/bin/python", "source": str(source), "profile": "cpu"}
    wsl.write(workspace / "campaign-environments/example.json", value)
    monkeypatch.setattr(wsl, "verify_environment", Mock())
    monkeypatch.setenv("DECODERLAB_TEST_PIN_NVIDIA_DLL", "Windows-only.dll")
    monkeypatch.setenv("DECODERLAB_TEST_CPU_ONLY", "1")
    monkeypatch.setattr(
        wsl,
        "freeze_source",
        Mock(return_value=tmp_path / "new-controller"),
    )
    launch = Mock(return_value=exit_code)
    monkeypatch.setattr(wsl, "interruptible_command", launch)
    assert wsl.linux_action(host, workspace, "run", [], "cpu") == exit_code
    assert launch.call_args.args[0][0] == value["python"]
    assert (
        str(tmp_path / "new-controller/scripts/mutation/mutation_testing.py")
        in launch.call_args.args[0]
    )
    assert launch.call_args.kwargs["env"]["PYTHONPATH"] == ""
    assert "DECODERLAB_TEST_PIN_NVIDIA_DLL" not in launch.call_args.kwargs["env"]
    assert "DECODERLAB_TEST_CPU_ONLY" not in launch.call_args.kwargs["env"]
    command = launch.call_args.args[0]
    assert command[command.index("--work") + 1] == str(campaign)
    assert wsl.read(workspace / "campaign-environments/example.json") == value
    assert {
        p.relative_to(campaign): p.read_bytes()
        for p in campaign.rglob("*")
        if p.is_file()
    } == before
    if exit_code == 130:
        pointer = wsl.read(host / "test-results/mutation/reports/latest.json")
        assert (
            pointer
            and (host / pointer["index"]).read_text(encoding="utf-8")
            == "partial outcomes"
        )
        provenance = wsl.read(
            (host / pointer["index"]).parents[1] / "WSL_PROVENANCE.json"
        )
        assert provenance is not None
        assert provenance["execution"] == {"state": "interrupted", "exit": 130}
    wsl.freeze_source.assert_called_once_with(host, workspace)
    assert launch.call_args.kwargs["env"]["DECODERLAB_MUTATION_STORE"] == str(
        workspace / "mutation"
    )


def test_wsl1_and_windows_filesystem_campaign_storage_are_rejected(
    host, tmp_path, monkeypatch
):
    monkeypatch.setattr(wsl.platform, "release", lambda: "Microsoft WSL1")
    with pytest.raises(ValueError, match="WSL2"):
        wsl.linux_action(
            host, tmp_path / "linux", "status", [], "cpu", require_wsl=True
        )
    with pytest.raises(ValueError, match="outside the host"):
        wsl.linux_action(host, host / "campaigns", "status", [], "cpu")


@pytest.mark.parametrize("permanent", [False, True])
def test_record_replacement_retries_sharing_violation_without_deleting_old_data(
    tmp_path, monkeypatch, permanent
):
    target = tmp_path / "record.json"
    target.write_text('{"old": true}')
    original = Path.replace
    attempts = []

    def replace(path, destination):
        attempts.append(path)
        if permanent or len(attempts) < 3:
            assert target.read_text() == '{"old": true}'
            raise PermissionError("sharing violation")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(campaigns.time, "sleep", lambda _: None)
    if permanent:
        with pytest.raises(PermissionError):
            campaigns.write_json(target, {"new": True})
        assert target.read_text() == '{"old": true}' and len(attempts) == 6
    else:
        campaigns.write_json(target, {"new": True})
        assert json.loads(target.read_text()) == {"new": True} and len(attempts) == 3
    assert not list(tmp_path.glob("*.tmp"))
