"""Read-only environment inventory and explicitly reviewed unused-environment cleanup."""

import json
import re
import shutil
import uuid
from pathlib import Path

from scripts.mutation.campaigns import reject_links, write_json


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def environment_directory(record):
    # Resolve the environment directory, not bin/python (which may be a system symlink).
    python = Path(record["python"])
    if not python.is_absolute():
        raise ValueError("Environment interpreter must be an absolute path")
    return python.parent.parent.resolve()


def size_bytes(directory):
    total = 0
    seen = set()
    for path in directory.rglob("*"):
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity not in seen:
                seen.add(identity)
                total += stat.st_size
    return total


def inventory(workspace):
    workspace = Path(workspace).resolve()
    root = workspace / "environments"
    reject_links(workspace, root)
    references, blockers, indexed, metadata = {}, [], {}, {}
    for path in sorted((workspace / "campaign-environments").glob("*.json")):
        try:
            reject_links(workspace, path)
            record = read(path)
            directory = environment_directory(record)
            metadata[directory] = record
            campaign = workspace / "mutation/campaigns" / path.stem
            state = read(campaign / "execution.json", {}).get("state", "not run")
            references.setdefault(directory, []).append(
                {"campaign": path.stem, "state": state}
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            blockers.append(
                f"Unreadable campaign environment record {path.name}: {error}"
            )
    for campaign in sorted((workspace / "mutation/campaigns").glob("*")):
        if (
            campaign.is_dir()
            and not (
                workspace / "campaign-environments" / (campaign.name + ".json")
            ).is_file()
        ):
            blockers.append("Campaign has no environment provenance: " + campaign.name)
    for path in sorted(root.glob("*.json")):
        try:
            reject_links(workspace, path)
            record = read(path)
            indexed.setdefault(environment_directory(record), []).append(
                (path.name, record)
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            blockers.append(f"Unreadable environment index {path.name}: {error}")
    current = None
    try:
        selected = read(workspace / "environment.json")
        current = environment_directory(selected) if selected else None
        if current is not None:
            metadata[current] = selected
    except (OSError, ValueError, KeyError, TypeError) as error:
        blockers.append("Unreadable selected environment: " + str(error))
    rows = []
    for directory in sorted(root.iterdir() if root.exists() else []):
        if directory.is_symlink():
            blockers.append("Linked environment entry: " + directory.name)
            continue
        if not directory.is_dir():
            continue
        directory = directory.resolve()
        records = indexed.get(directory, [])
        refs = references.get(directory, [])
        details = records[0][1] if records else metadata.get(directory, {})
        managed = bool(records) or bool(
            re.fullmatch(r"[0-9a-f]{20}-[0-9a-f]{8}", directory.name)
        )
        rows.append(
            {
                "name": directory.name,
                "size_bytes": size_bytes(directory),
                "campaigns": refs,
                "selected": directory == current,
                "managed": managed,
                "indexes": [name for name, _ in records],
                "profile": details.get("profile", "incomplete"),
                "python_version": details.get("python_version", "unknown"),
                "cleanup_eligible": managed and not refs and directory != current,
            }
        )
    if blockers:
        for row in rows:
            row["cleanup_eligible"] = False
    return {
        "workspace": str(workspace),
        "environments": rows,
        "blockers": blockers,
        "total_bytes": sum(row["size_bytes"] for row in rows),
    }


def cleanup(workspace, token=None):
    """Caller holds the workspace lock through reference validation and deletion."""
    workspace = Path(workspace).resolve()
    plan_root = workspace / "maintenance/environment-cleanup"
    reject_links(workspace, plan_root)
    current = inventory(workspace)
    if token is None:
        token = uuid.uuid4().hex
        plan = {
            "schema": 1,
            "workspace": str(workspace),
            "token": token,
            "candidates": [
                row for row in current["environments"] if row["cleanup_eligible"]
            ],
        }
        write_json(plan_root / (token + ".json"), plan)
        return {
            **current,
            "cleanup": "preview",
            "token": token,
            "candidates": plan["candidates"],
            "reclaimable_bytes": sum(row["size_bytes"] for row in plan["candidates"]),
        }
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("Use the token returned by an environment cleanup preview")
    plan_path = plan_root / (token + ".json")
    reject_links(workspace, plan_path)
    plan = read(plan_path)
    if (
        not plan
        or plan.get("schema") != 1
        or plan.get("workspace") != str(workspace)
        or plan.get("token") != token
    ):
        raise ValueError(
            "Cleanup preview is missing or belongs to a different workspace"
        )
    eligible = {
        row["name"]: row for row in current["environments"] if row["cleanup_eligible"]
    }
    removed, skipped = [], []
    root = (workspace / "environments").resolve()
    for candidate in plan["candidates"]:
        name = candidate["name"]
        if name not in eligible or eligible[name] != candidate:
            skipped.append(name)
            continue
        directory = root / name
        reject_links(workspace, directory)
        if directory.resolve().parent != root or not directory.resolve().is_relative_to(
            root
        ):
            raise ValueError("Unsafe environment cleanup target")
        # All paths are direct, validated children of the managed Linux environment store.
        shutil.rmtree(directory)
        for index_name in eligible[name]["indexes"]:
            index = root / index_name
            reject_links(workspace, index)
            index.unlink()
        removed.append(name)
    return {
        "workspace": str(workspace),
        "cleanup": "completed",
        "token": token,
        "removed": removed,
        "skipped": skipped,
        "blockers": current["blockers"],
    }
