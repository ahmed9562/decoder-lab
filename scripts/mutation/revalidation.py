"""Survivor-only children with fresh native state and explicit provenance."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

from scripts.mutation import mutation_report, mutation_testing


def tree_digest(root):
    entries = {}
    for path in Path(root).rglob("*"):
        if (
            {"__pycache__", ".pytest_cache"}.intersection(path.parts)
            or path.suffix == ".pyc"
            or path.name == ".lock"
        ):
            continue
        if path.is_symlink():
            raise ValueError("Campaign links are not supported")
        if path.is_file():
            entries[path.relative_to(root).as_posix()] = mutation_testing.digest(path)
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def source(root):
    return {
        path.relative_to(root).as_posix(): mutation_testing.digest(path)
        for path in (Path(root) / "src/decoderlab").rglob("*.py")
        if "__pycache__" not in path.parts
    }


def setup(root, parent, child):
    parent, child = Path(parent).resolve(), Path(child).resolve()
    if child.is_relative_to(parent) or parent.is_relative_to(child):
        raise ValueError("Child and parent workspaces must be separate")
    with ExitStack() as stack:
        try:
            stack.enter_context(mutation_testing.locked(parent))
        except FileExistsError as error:
            raise ValueError("Parent campaign is active") from error
        return _setup_locked(root, parent, child)


def _setup_locked(root, parent, child):
    plan = mutation_testing.verify(parent, check_environment=True)
    execution = mutation_report.read(parent / "execution.json", {})
    if execution.get("state") != "finished" or execution.get("native_exit") != 0:
        raise ValueError("Revalidation requires a successfully completed parent")
    records = mutation_report.inventory(parent, plan)
    parent_child = mutation_report.read(parent / "REVALIDATION.json")
    if parent_child is not None:
        records = [row for row in records if row["key"] in parent_child["targets"]]
    if not records or any(row["exit"] is None for row in records):
        raise ValueError("Parent has no complete native outcomes")
    expected = {
        name: value
        for name, value in plan["source_fingerprints"].items()
        if name.startswith("src/decoderlab/") and name.endswith(".py")
    }
    if source(root) != expected or source(parent) != expected:
        raise ValueError("Production source fingerprint differs from the parent")
    before = tree_digest(parent)
    diffs = mutation_report.read(parent / "diffs.json", {})
    targets = {
        row["key"]: {"source": row["source"], "diff": diffs.get(row["key"])}
        for row in records
        if row["exit"] == 0
    }
    # Reuse the internal workflow's safe fallback: do not copy native verdicts
    # or statistics whose test-change invalidation has not been established.
    child_plan = mutation_testing.setup(
        root,
        child,
        plan["workers"],
        plan["isolation"],
        config=plan["config"],
        revalidation_pending=True,
        compute=plan.get("compute", "cpu"),
        test_selection=plan.get("test_selection", "all"),
        gpu_device=plan.get("gpu_device"),
    )
    if child_plan["environment"] != plan["environment"]:
        raise ValueError("Environment changed while staging the child")
    document = {
        "kind": "survivor-revalidation",
        "parent": str(parent),
        "parent_id": mutation_testing.digest(parent / "plan.json"),
        "parent_digest": before,
        "source": expected,
        "updated_tests": {
            name: value
            for name, value in child_plan["source_fingerprints"].items()
            if name.startswith("tests/")
        },
        "changed_tests": sorted(
            name
            for name in set(plan["source_fingerprints"])
            | set(child_plan["source_fingerprints"])
            if name.startswith("tests/")
            and plan["source_fingerprints"].get(name)
            != child_plan["source_fingerprints"].get(name)
        ),
        "cache_reused": False,
        "cache_reason": "Fresh native state; changed helpers and test associations are recomputed. No cached verdict is accepted.",
        "targets": targets,
    }
    path = child / "REVALIDATION.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if before != tree_digest(parent) or source(root) != expected:
        raise ValueError("Inputs changed while staging; do not execute this child")
    child_plan.pop("revalidation_pending")
    child_plan["revalidation_sha256"] = mutation_testing.digest(path)
    (child / "plan.json").write_text(
        json.dumps(child_plan, indent=2) + "\n", encoding="utf-8"
    )
    (child / "plan.sha256").write_text(
        mutation_testing.digest(child / "plan.json"), encoding="ascii"
    )
    return child_plan


def transitions(document, records, diffs):
    current = {row["key"]: row for row in records}
    rows = []
    for key, target in document["targets"].items():
        row = current.get(key)
        transition = "NOT_REVALIDATED"
        if (
            target["diff"] is None
            or (row is None and bool(diffs))
            or (row is not None and diffs.get(key) != target["diff"])
        ):
            transition = "STALE"
        elif row is not None and row["exit"] in (0, 1):
            transition = (
                "SURVIVED → KILLED" if row["exit"] == 1 else "SURVIVED → SURVIVED"
            )
        rows.append(
            {
                "key": key,
                "transition": transition,
                "native_exit": row["exit"] if row else None,
            }
        )
    return rows


def run(work, plan):
    document = mutation_report.read(work / "REVALIDATION.json")
    if tree_digest(document["parent"]) != document["parent_digest"]:
        raise ValueError("Parent campaign changed since child creation")
    pending = {row["key"]: row["exit"] for row in mutation_report.inventory(work, plan)}
    targets = [
        key
        for key, target in document["targets"].items()
        if target["diff"] is not None and pending.get(key) is None
    ]
    print(
        f"Survivor-only revalidation: {len(targets)} pending | parent: {document['parent']}",
        flush=True,
    )
    code = mutation_testing.run(
        work, {**plan, "_progress_scope": "Targeted survivors"}, targets=targets
    )
    if tree_digest(document["parent"]) != document["parent_digest"]:
        raise ValueError("Parent campaign changed during child execution")
    result = mutation_report.read(work / "report/results.json")
    return code if code else 0 if result["complete"] else 1
