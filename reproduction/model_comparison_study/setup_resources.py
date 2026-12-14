"""Notebook-only explicit online setup; never invoked by CPU tests."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from protocol import HARNESS_COMMIT, MODELS, PINNED_REVISIONS


def write(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup(resources):
    resources = Path(resources).resolve()
    resources.mkdir(parents=True, exist_ok=True)
    harness = resources / "lm-evaluation-harness"

    def run(args):
        print("SETUP:", args, flush=True)
        subprocess.run(args, check=True, timeout=1800)

    if not harness.exists():
        run(["git", "init", str(harness)])
        run(
            [
                "git",
                "-C",
                str(harness),
                "remote",
                "add",
                "origin",
                "https://github.com/EleutherAI/lm-evaluation-harness.git",
            ]
        )
    current = subprocess.run(
        ["git", "-C", str(harness), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if current.returncode or current.stdout.strip() != HARNESS_COMMIT:
        dirty = subprocess.run(
            ["git", "-C", str(harness), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        if dirty.stdout.strip():
            raise ValueError(
                "Harness checkout is dirty; use a fresh resources directory"
            )
        run(
            [
                "git",
                "-C",
                str(harness),
                "fetch",
                "--depth",
                "1",
                "origin",
                HARNESS_COMMIT,
            ]
        )
        run(["git", "-C", str(harness), "checkout", "--detach", HARNESS_COMMIT])
    torch_version = importlib.metadata.version("torch")
    constraints = resources / "torch-constraint.txt"
    constraints.write_text("torch==" + torch_version + "\n", encoding="utf-8")
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-c",
            str(constraints),
            "-e",
            str(harness) + "[hf]",
            "transformers==4.57.1",
            "datasets==4.4.1",
        ]
    )
    assert importlib.metadata.version("torch") == torch_version, "Setup replaced torch"
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    lock_path = resources / "resources.json"
    lock: dict[str, Any] = (
        json.loads(lock_path.read_text(encoding="utf-8"))
        if lock_path.exists()
        else {"models": {}, "dataset": {}}
    )
    lock.update(
        harness_commit=HARNESS_COMMIT,
        harness=str(harness),
        torch_preserved=torch_version,
        errors=[],
    )
    write(lock_path, lock)
    for name, hub in MODELS:
        if hub is None:
            continue
        print("Resolving/downloading", name, hub, flush=True)
        try:
            old = lock["models"].get(name, {})
            pinned = PINNED_REVISIONS.get(name)
            if pinned and old.get("revision") not in (None, pinned):
                raise ValueError(
                    "Existing model lock differs; use a fresh resources directory"
                )
            revision = pinned or old.get("revision")
            info = api.model_info(hub, revision=revision, files_metadata=False)
            revision = info.sha
            names = [
                f.rfilename for f in (info.siblings or []) if "/" not in f.rfilename
            ]
            safe = [n for n in names if n.endswith(".safetensors")]
            weights = safe or [
                n for n in names if n.startswith("pytorch_model") and n.endswith(".bin")
            ]
            if not weights:
                raise ValueError("No supported root safetensors/PyTorch weights")
            allowed = weights + [
                n
                for n in names
                if n.endswith((".json", ".txt", ".model", ".tiktoken"))
                or n.startswith(("README", "LICENSE"))
            ]
            # Persist resolved identity before download so retries do not move main.
            lock["models"][name] = {
                "hub": hub,
                "revision": revision,
                "status": "downloading",
            }
            write(lock_path, lock)
            path = Path(
                snapshot_download(hub, revision=revision, allow_patterns=allowed)
            )
            lock["models"][name].update(
                path=str(path),
                status="ready",
                use_safetensors=bool(safe),
                files={n: sha(path / n) for n in allowed},
            )
        except Exception as exc:  # noqa: BLE001 - Preserve failed resources and continue independent downloads.
            lock["models"].setdefault(name, {"hub": hub}).update(
                status="failed", error=f"{type(exc).__name__}: {exc}"
            )
            lock["errors"].append({"model": name, "error": str(exc)})
        write(lock_path, lock)
    try:
        revision = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
        if lock["dataset"].get("revision") not in (None, revision):
            raise ValueError("Existing dataset lock differs from audited revision")
        lock["dataset"] = {
            "hub": "Rowan/hellaswag",
            "revision": revision,
            "status": "downloading",
        }
        write(lock_path, lock)
        dataset = load_dataset("Rowan/hellaswag", revision=revision, split="validation")
        if len(dataset) != 10042:
            raise ValueError("Expected exactly 10042 validation questions")
        path = resources / "hellaswag_val.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for row_value in dataset:
                row = cast(dict[str, Any], row_value)
                if (
                    str(row["label"]) not in {"0", "1", "2", "3"}
                    or len(row["endings"]) != 4
                ):
                    raise ValueError("Dataset is not labeled four-choice validation")
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        cast(dict[str, Any], lock["dataset"]).update(
            status="ready", path=str(path), sha256=sha(path), examples=len(dataset)
        )
    except Exception as exc:  # noqa: BLE001 - Preserve failed resources and continue independent downloads.
        lock["dataset"].update(status="failed", error=str(exc))
        lock["errors"].append({"dataset": str(exc)})
    lock["versions"] = {
        n: importlib.metadata.version(n)
        for n in (
            "torch",
            "transformers",
            "datasets",
            "tokenizers",
            "lm_eval",
            "accelerate",
            "huggingface_hub",
        )
    }
    lock["status"] = "ready" if not lock["errors"] else "incomplete"
    write(lock_path, lock)
    print(json.dumps(lock, indent=2), flush=True)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resources", type=Path, required=True)
    args = parser.parse_args()
    if not args.download:
        parser.error("Explicit --download is required")
    setup(args.resources)
