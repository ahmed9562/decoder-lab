"""Targeted CPU-parallel/GPU-serial children; parent evidence remains immutable."""

from pathlib import Path

from scripts.mutation import mutation_testing as runner
from scripts.mutation import revalidation, staged
from scripts.mutation.campaigns import write_json


def setup(root, parent, child):
    root, parent, child = (
        Path(root).resolve(),
        Path(parent).resolve(),
        Path(child).resolve(),
    )
    if child.is_relative_to(parent) or parent.is_relative_to(child):
        raise ValueError("Child and parent workspaces must be separate")
    with runner.locked(parent):
        plan = runner.verify(parent, check_environment=True)
        if plan.get("kind") != "staged" or not staged.completed(parent, plan):
            raise ValueError(
                "Revalidation requires a successfully completed staged parent with complete phase evidence"
            )
        expected = {
            name: checksum
            for name, checksum in plan["source_fingerprints"].items()
            if name.startswith("src/decoderlab/") and name.endswith(".py")
        }
        if (
            revalidation.source(root) != expected
            or revalidation.source(parent / "snapshot") != expected
        ):
            raise ValueError("Production source fingerprint differs from the parent")
        before = revalidation.tree_digest(parent)
        cpu, cp = staged.phase(parent, plan, "cpu")
        gpu, gp = staged.phase(parent, plan, "gpu")
        cr, gr = staged.outcomes(cpu, cp), staged.outcomes(gpu, gp)
        canonical = staged.read(parent / "inventory.json", {})
        previous = staged.read(parent / "REVALIDATION.json")
        scope = previous["targets"] if previous is not None else canonical
        targets = {
            key: canonical[key]
            for key in scope
            if staged.combined(cr[key]["exit"], gr.get(key, {}).get("exit"))
            == "survived"
        }
        new = staged.setup(
            root,
            child,
            plan["workers"],
            plan.get("requested_gpu_device", 0),
            plan["consistency_sample"],
            config=plan["config"],
        )
        new["revalidation_pending"] = True
        write_json(child / "plan.json", new)
        (child / "plan.sha256").write_text(
            runner.digest(child / "plan.json"), encoding="ascii"
        )
        if new["environment"] != plan["environment"]:
            raise ValueError("Environment changed while staging the child")
        document = {
            "kind": "staged-survivor-revalidation",
            "parent": str(parent),
            "parent_id": runner.digest(parent / "plan.json"),
            "parent_digest": before,
            "source": expected,
            "targets": targets,
            "control_keys": {
                key: canonical[key]
                for key in staged.read(parent / "controls.json", {}).get("sample", [])
            },
            "cache_reused": False,
            "cache_reason": "Fresh native caches. Only previous combined survivors are scored; a separate CPU control sample checks worker consistency.",
            "changed_tests": sorted(
                name
                for name in set(plan["source_fingerprints"])
                | set(new["source_fingerprints"])
                if name.startswith("tests/")
                and plan["source_fingerprints"].get(name)
                != new["source_fingerprints"].get(name)
            ),
            "updated_tests": {
                name: checksum
                for name, checksum in new["source_fingerprints"].items()
                if name.startswith("tests/")
            },
        }
        write_json(child / "REVALIDATION.json", document)
        if (
            revalidation.tree_digest(parent) != before
            or revalidation.source(root) != expected
        ):
            raise ValueError("Inputs changed while staging the child")
        new.pop("revalidation_pending")
        new["revalidation_sha256"] = runner.digest(child / "REVALIDATION.json")
        write_json(child / "plan.json", new)
        (child / "plan.sha256").write_text(
            runner.digest(child / "plan.json"), encoding="ascii"
        )
        return new


def transitions(work, plan, document, rows):
    canonical = staged.read(work / "inventory.json", {})
    current = {row["key"]: row for row in rows}
    result = []
    for key, target in document["targets"].items():
        row = current.get(key)
        status = "NOT_REVALIDATED"
        if (work / "inventory.json").exists() and canonical.get(key) != target:
            status = "STALE"
        elif row is not None:
            if row["combined"].startswith("detected ("):
                status = "SURVIVED → KILLED"
            elif row["combined"] == "survived":
                status = "SURVIVED → SURVIVED"
        result.append(
            {
                "key": key,
                "transition": status,
                "cpu_exit": row["cpu"]["exit"] if row else None,
                "gpu_exit": row["gpu"]["exit"] if row and row["gpu"] else None,
            }
        )
    return result


def run(work, plan):
    document = staged.read(work / "REVALIDATION.json")
    parent = Path(document["parent"])
    with runner.locked(parent):
        if revalidation.tree_digest(parent) != document["parent_digest"]:
            raise ValueError("Parent campaign changed since child creation")
        if staged.completed(work, plan):
            print(
                f"Revalidation already completed. Report: {work / 'report/index.html'}",
                flush=True,
            )
            return 0
        code = 2
        write_json(
            work / "execution.json",
            {"state": "running", "kind": "survivor-revalidation"},
        )
        try:
            if not document["targets"]:
                print(
                    "No combined survivors to revalidate; no mutation or GPU work required.",
                    flush=True,
                )
                code = 0
                return code
            cpu, cp = staged.phase(work, plan, "cpu")
            with runner.locked(cpu):
                staged.baseline(cpu, cp)
                canonical = staged.generate(cpu, cp)
                write_json(work / "inventory.json", canonical)
                valid = [
                    key
                    for key, target in document["targets"].items()
                    if canonical.get(key) == target
                ]
                controls = staged.read(work / "controls.json", {})
                if valid and plan["workers"] > 1 and controls.get("state") != "passed":
                    one, op = staged.phase(work, plan, "cpu-one")
                    with runner.locked(one):
                        staged.baseline(one, op)
                        if staged.generate(one, op) != canonical:
                            raise ValueError("Control mutation identities differ")
                        control_keys = document.get("control_keys", {})
                        if any(
                            canonical.get(key) != value
                            for key, value in control_keys.items()
                        ):
                            raise ValueError(
                                "A worker-control mutation changed identity"
                            )
                        sample = (
                            list(control_keys)[: plan["consistency_sample"]]
                            or sorted(valid)[: plan["consistency_sample"]]
                        )
                        for path, spec in ((one, op), (cpu, cp)):
                            code = runner.run(
                                path,
                                {**spec, "_progress_scope": "Controls | " + path.name},
                                sample,
                            )
                            if code:
                                return code
                        staged.compare_controls(
                            staged.outcomes(one, op), staged.outcomes(cpu, cp), sample
                        )
                        write_json(
                            work / "controls.json",
                            {"state": "passed", "sample": sample},
                        )
                rows = staged.outcomes(cpu, cp)
                pending = [
                    key for key in valid if rows.get(key, {}).get("exit") is None
                ]
                code = runner.run(
                    cpu, {**cp, "_progress_scope": "Targeted survivors | CPU"}, pending
                )
                if code:
                    return code
            rows = staged.outcomes(cpu, cp)
            targets = [key for key in valid if rows[key]["exit"] not in staged.KILLED]
            gpu, gp = staged.phase(work, plan, "gpu")
            with runner.locked(gpu):
                # Validate the unmutated GPU path independently whenever GPU work is needed.
                if targets:
                    staged.baseline(gpu, gp)
                    if staged.generate(gpu, gp) != canonical:
                        raise ValueError("CPU/GPU mutation identities differ")
                    pending = [
                        key
                        for key in targets
                        if staged.outcomes(gpu, gp).get(key, {}).get("exit") is None
                    ]
                    code = runner.run(
                        gpu,
                        {**gp, "_progress_scope": "Targeted survivors | GPU"},
                        pending,
                    )
                    if code:
                        return code
            result = staged.report(work, plan)
            code = 0 if result["complete"] else 1
            return code
        except KeyboardInterrupt:
            code = 130
            return code
        except Exception:
            code = 2
            raise
        finally:
            if revalidation.tree_digest(parent) != document["parent_digest"]:
                raise ValueError("Parent campaign changed during child execution")
            write_json(
                work / "execution.json",
                {
                    "state": "finished"
                    if code == 0
                    else "interrupted"
                    if code == 130
                    else "failed",
                    "exit": code,
                    "kind": "survivor-revalidation",
                },
            )
            staged.report(work, plan)
