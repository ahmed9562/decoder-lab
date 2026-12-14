"""Archive normalization preserves member bytes without exposing local file times."""

import gzip
import hashlib
import importlib.util
import io
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest


def test_git_boundary_includes_public_data_and_preserves_frozen_bytes(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is required to exercise checkout ignore/filter behavior")
    root = Path(__file__).resolve().parents[2]
    for name in (".gitignore", ".gitattributes"):
        shutil.copyfile(root / name, tmp_path / name)
    public = {
        "src/decoderlab/data/loading.py",
        "tests/integration/data/test_data.py",
        "docs/data/losses.csv",
        "reproduction/generation_head/baseline_model.txt",
        ".vscode/settings.json",
        ".vscode/extensions.json",
    }
    private = {
        "data/raw.txt",
        "runs/log.txt",
        "venv/pyvenv.cfg",
        "node_modules/local.js",
        "test-results/run.json",
        ".vscode/task-python.json",
        ".vscode/test-compatibility.json",
        ".env",
        "checkpoint.pt",
    }
    for name in public | private:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first\r\nsecond\r\n")
    subprocess.run(
        [git, "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    files = set(
        subprocess.check_output(
            [git, "ls-files", "--others", "--exclude-standard", "-z"], cwd=tmp_path
        )
        .decode()
        .split("\0")
    ) - {""}
    assert files == public | {".gitignore", ".gitattributes"}
    for name in public:
        data = (tmp_path / name).read_bytes()
        expected = hashlib.sha1(
            b"blob " + str(len(data)).encode() + b"\0" + data
        ).hexdigest()
        actual = subprocess.check_output(
            [git, "-c", "core.autocrlf=true", "hash-object", "--path=" + name, name],
            cwd=tmp_path,
            text=True,
        ).strip()
        assert actual == expected, name
    assert not subprocess.check_output([git, "ls-files", "--stage"], cwd=tmp_path)


def module():
    path = Path(__file__).resolve().parents[2] / "scripts/packaging/build_release.py"
    spec = importlib.util.spec_from_file_location("release_builder", path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.mark.parametrize("suffix", ["zip", "whl"])
def test_zip_members_fixed_times_and_unchanged_bytes(tmp_path, suffix):
    builder = module()
    source, target = tmp_path / f"input.{suffix}", tmp_path / f"output.{suffix}"
    with zipfile.ZipFile(source, "w") as archive:
        archive.comment = b"private build metadata"
        info = zipfile.ZipInfo("package/file.txt", (1999, 1, 1, 0, 0, 0))
        info.comment = b"private member metadata"
        archive.writestr(info, b"unchanged content")
    builder.normalize_archive(source, target)
    with zipfile.ZipFile(target) as archive:
        member = archive.getinfo("package/file.txt")
        assert member.date_time == builder.ZIP_TIME
        assert archive.comment == member.comment == member.extra == b""
        assert archive.read(member) == b"unchanged content"
    with pytest.raises(FileExistsError):
        builder.normalize_archive(source, target)
    target.write_bytes(b"old artifact")
    builder.normalize_archive(source, target, overwrite=True)
    saved = target.read_bytes()
    assert saved != b"old artifact"
    source.write_bytes(b"invalid archive")
    with pytest.raises(zipfile.BadZipFile):
        builder.normalize_archive(source, target, overwrite=True)
    assert target.read_bytes() == saved


def test_tar_gzip_headers_and_payload(tmp_path):
    builder = module()
    source, target = tmp_path / "input.tar.gz", tmp_path / "output.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        info = tarfile.TarInfo("package/file.txt")
        info.mtime = 123456789
        info.pax_headers = {"atime": "123456789", "ctime": "123456789"}
        info.uname = "private user"
        info.size = len(b"unchanged content")
        archive.addfile(info, io.BytesIO(b"unchanged content"))
    builder.normalize_archive(source, target)
    header = target.read_bytes()[:10]
    assert header[3] == 0 and int.from_bytes(header[4:8], "little") == 0
    with tarfile.open(target) as archive:
        info = archive.getmember("package/file.txt")
        assert info.mtime == builder.ARCHIVE_EPOCH
        assert info.uname == info.gname == "" and info.pax_headers == {}
        stream = archive.extractfile(info)
        assert stream is not None and stream.read() == b"unchanged content"
    with gzip.open(target) as stream:
        assert stream.read(1)


def test_clean_source_excludes_stale_builds_but_retains_evidence(tmp_path):
    builder = module()
    root = tmp_path / "project"
    for path in (
        "src/current_package/module.py",
        "build/lib/old_package/module.py",
        "src/old_package.egg-info/SOURCES.txt",
        "docs/data/evidence.csv",
        "data/private.bin",
        "test-results/quick/run.json",
        "test-results/mutation/selected.json",
        "test-results/mutation/campaigns/private/mutants/generated.py",
        ".mutation/mutants/src/generated.py",
        "mutants/src/generated.py",
        ".github/workflows/ci.yml",
        ".vscode/settings.json",
        ".vscode/extensions.json",
        ".vscode/task-python.json",
        ".vscode/test-compatibility.json",
        ".vscode/private/notes.json",
        ".git/config",
        "debug-python/pyvenv.cfg",
        "debug-python/Lib/site-packages/private.py",
        "venv312/pyvenv.cfg",
        "venv312/Scripts/python.exe",
        "arbitrary-conda/conda-meta/history",
    ):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("content", encoding="utf-8")
    clean = tmp_path / "clean"
    builder.copy_build_source(root, clean, tmp_path / "output")
    assert (clean / "src/current_package/module.py").exists()
    assert (clean / "docs/data/evidence.csv").exists()
    assert not (clean / "build").exists()
    assert not (clean / "data").exists()
    assert not (clean / "test-results").exists()
    assert not (clean / ".mutation").exists()
    assert not (clean / "mutants").exists()
    assert (clean / ".github/workflows/ci.yml").read_text() == "content"
    assert not (clean / ".git").exists()
    assert not (clean / "src/old_package.egg-info").exists()
    assert not (clean / "debug-python").exists()
    assert not (clean / "venv312").exists()
    assert not (clean / "arbitrary-conda").exists()
    assert (clean / ".vscode/settings.json").read_text() == "content"
    assert (clean / ".vscode/extensions.json").read_text() == "content"
    assert not (clean / ".vscode/task-python.json").exists()
    assert not (clean / ".vscode/test-compatibility.json").exists()
    assert not (clean / ".vscode/private").exists()


def test_installed_distribution_probe_uses_real_cpu_pipeline(tmp_path, monkeypatch):
    import sys

    import torch

    import decoderlab

    path = Path(__file__).resolve().parents[2] / "scripts/packaging/smoke_installed.py"
    spec = importlib.util.spec_from_file_location("installed_smoke", path)
    assert spec is not None and spec.loader is not None
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    # Exercise the actual pipeline here; CI separately verifies clean installation.
    monkeypatch.setattr(
        sys, "prefix", str(Path(decoderlab.__file__).resolve().parents[2])
    )
    monkeypatch.setattr(sys, "base_prefix", "distinct-base")
    # This unit test simulates the CPU-only installation contract. CI verifies
    # actual wheel metadata independently; local CUDA wheels can run this CPU path.
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    if hasattr(torch, "accelerator") and hasattr(
        torch.accelerator, "current_accelerator"
    ):
        monkeypatch.setattr(
            torch.accelerator, "current_accelerator", lambda **kwargs: None
        )
    monkeypatch.setattr(torch.cuda, "_lazy_init", torch.cuda._lazy_init)
    calls = []
    monkeypatch.setattr(
        smoke.subprocess, "run", lambda command, **kw: calls.append(command)
    )
    result = smoke.probe(tmp_path)
    assert result["status"] == "passed" and result["resumed_tokens"] == 64
    assert len(calls) == 7 and all(c[-1] == "--help" for c in calls)
