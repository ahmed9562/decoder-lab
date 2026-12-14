"""Local campaign storage and selection, independent of native mutation state."""

import json
import os
import re
import time
import uuid
from pathlib import Path


def store(root):
    root = Path(root).resolve()
    configured = os.environ.get("DECODERLAB_MUTATION_STORE")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError("DECODERLAB_MUTATION_STORE must be absolute")
        reject_links(Path(path.anchor), path)
    else:
        path = root / "test-results/mutation"
        reject_links(root, path)
    return path


def validate_path(root, work):
    root, work = Path(root).resolve(), Path(os.path.abspath(work))
    legacy = work.parent == root and work.name.startswith(".mutation")
    managed = work.parent == store(root) / "campaigns"
    if not legacy and not managed:
        raise ValueError(
            "Workspace must be a managed campaign or a legacy .mutation-prefixed direct child"
        )
    reject_links(store(root) if managed else root, work)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", work.name):
        raise ValueError("Invalid campaign name")
    return work


def reject_links(root, path):
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ValueError("Mutation workspace paths must not contain links")


def fresh(root, name=None):
    name = name or "campaign-" + uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name):
        raise ValueError(
            "Use a campaign name containing letters, digits, dots, underscores or hyphens"
        )
    work = validate_path(root, store(root) / "campaigns" / name)
    work.parent.mkdir(parents=True, exist_ok=True)
    if work.exists():
        raise FileExistsError("Campaign already exists: " + str(work))
    return work


def select(root, work):
    from scripts.mutation.mutation_testing import verify

    work = validate_path(root, work)
    verify(work)
    write_json(
        store(root) / "selected.json",
        {
            "workspace": work.relative_to(Path(root).resolve()).as_posix()
            if work.is_relative_to(Path(root).resolve())
            else str(work)
        },
    )
    return work


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("record-" + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        # Windows readers/parallel replacements can briefly hold the destination.
        # Never delete the old record to work around sharing violations.
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def selected(root):
    path = store(root) / "selected.json"
    if path.exists():
        name = json.loads(path.read_text(encoding="utf-8"))["workspace"]
        return validate_path(root, Path(root) / name)
    # Preserve the original public CLI and CI workflow without moving snapshots.
    return validate_path(root, Path(root) / ".mutation")


def resolve(root, name):
    candidate = Path(root) / name
    if not (candidate / "plan.json").is_file():
        candidate = store(root) / "campaigns" / name
    return validate_path(root, candidate)


def inventory(root):
    paths = [path for path in (store(root) / "campaigns").glob("*") if path.is_dir()]
    paths += [path for path in Path(root).glob(".mutation*") if path.is_dir()]
    rows = []
    for path in sorted(paths):
        work = validate_path(root, path)
        execution = work / "execution.json"
        plan = (
            json.loads((work / "plan.json").read_text())
            if (work / "plan.json").is_file()
            else {}
        )
        pending = not (work / "plan.sha256").is_file() or plan.get(
            "revalidation_pending", False
        )
        state = (
            json.loads(execution.read_text())
            if execution.exists()
            else {
                "state": "not run"
                if (work / "plan.sha256").is_file()
                else "setup incomplete"
            }
        )
        if pending:
            state = {"state": "setup incomplete"}
        rows.append(
            {
                "name": work.name,
                "engine": plan.get("kind", "full"),
                "workspace": work.relative_to(root).as_posix()
                if work.is_relative_to(root)
                else str(work),
                "kind": "revalidation"
                if (work / "REVALIDATION.json").exists()
                or plan.get("revalidation_pending")
                else plan.get("kind", "full"),
                **state,
            }
        )
    return rows
