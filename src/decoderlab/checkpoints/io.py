"""Atomic single-file commits and content-addressed checkpoint sidecars."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, writer):
    """Writer receives a closed same-directory temporary path. Commit via replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix="." + path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        with temporary.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_artifacts(out, model_config, train_config, tokenizer, device):
    """Immutable sidecars exist before the checkpoint's atomic commit.

    Root sidecars are convenience copies. Loaders use the embedded references,
    so interrupted root-sidecar updates cannot mix configurations and weights.
    """
    from decoderlab.config import save_config

    out = Path(out)
    directory = out / ".artifacts"
    directory.mkdir(parents=True, exist_ok=True)
    refs = {}
    for kind, suffix, writer in (
        (
            "config",
            ".yaml",
            lambda p: save_config(
                model_config, train_config, p, resolved_device=str(device)
            ),
        ),
        ("tokenizer", ".json", tokenizer.save),
    ):
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=directory) as staging:
            path = Path(staging) / (kind + suffix)
            writer(path)
            digest = sha256_file(path)
            final = directory / (digest + suffix)
            if not final.exists():
                content = path.read_bytes()
                atomic_write(final, lambda p, content=content: p.write_bytes(content))
            if sha256_file(final) != digest:
                raise ValueError("Corrupt content-addressed checkpoint sidecar")
            refs[kind] = {"path": final.relative_to(out).as_posix(), "sha256": digest}
    return refs


def artifact_paths(directory, checkpoint):
    directory = Path(directory).resolve()
    refs = checkpoint.get("artifact_files")
    if refs is None:
        return directory / "config.yaml", directory / "tokenizer.json"
    paths = {}
    for kind in ("config", "tokenizer"):
        reference = refs[kind]
        path = (directory / reference["path"]).resolve()
        if not path.is_relative_to(directory / ".artifacts"):
            raise ValueError("Checkpoint sidecar path escapes .artifacts")
        if sha256_file(path) != reference["sha256"]:
            raise ValueError(f"Checkpoint {kind} identity mismatch")
        paths[kind] = path
    return paths["config"], paths["tokenizer"]


def refresh_root_artifacts(directory, refs):
    directory = Path(directory)
    for kind, name in (("config", "config.yaml"), ("tokenizer", "tokenizer.json")):
        content = (directory / refs[kind]["path"]).read_bytes()
        atomic_write(
            directory / name, lambda p, content=content: p.write_bytes(content)
        )
