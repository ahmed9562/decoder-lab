"""Separate uninstrumented compiler checks from native mutation outcomes."""

import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def policy(config, compute):
    nodes = config.get("gpu_compile_preflight", [])
    if not isinstance(nodes, list) or not all(isinstance(n, str) for n in nodes):
        raise ValueError("gpu_compile_preflight must be a list of pytest node IDs")
    if len(set(nodes)) != len(nodes) or any(
        len(node.split("::")) != 2
        or node.split("::")[0] not in config["tests"]
        or not node.split("::")[-1].startswith("test_")
        for node in nodes
    ):
        raise ValueError(
            "Compiler preflight nodes must belong to selected test modules"
        )
    selected = nodes if compute in {"cpu+gpu", "gpu"} else []
    return {
        "preflight_tests": selected,
        "mutmut_deselect": selected,
        "reason": "mutmut 3.10.0 ContextVar trampolines cannot be traced with fullgraph=True. Compiler checks run on frozen uninstrumented source; compiled-graph mutation coverage is not claimed.",
    }


def run(work, plan):
    from scripts.mutation import mutation_testing as runner
    from scripts.mutation.campaigns import write_json

    nodes = plan.get("test_policy", {}).get("preflight_tests", [])
    if not nodes:
        return 0
    parent = work / "gpu-preflight"
    parent.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=parent))
    junit = attempt / "junit.xml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        *nodes,
        "--run-gpu",
        "-q",
        "-p",
        "no:cacheprovider",
        "--junitxml=" + str(junit),
    ]
    env = runner.execution_environment(work)
    env["DECODERLAB_MUTATION_PREFLIGHT"] = "1"
    print("Uninstrumented compiler preflight:", command, flush=True)
    with (attempt / "pytest.log").open("w", encoding="utf-8") as log:
        code = runner.execute_native(command, work, log, env=env)
    record = {
        "kind": "uninstrumented GPU compiler preflight",
        "command": command,
        "pytest_exit": code,
        "gate_exit": code,
        "junit": str(junit),
        "status": "interrupted" if code == 130 else "failed",
        "compiled_graph_mutation_coverage": False,
    }
    if code == 0:
        try:
            cases = list(ET.parse(junit).iter("testcase"))
            if not cases or any(
                c.find("failure") is not None or c.find("error") is not None
                for c in cases
            ):
                raise ValueError("Preflight did not produce successful test results")
            skipped = sum(c.find("skipped") is not None for c in cases)
            record.update(
                passed=len(cases) - skipped,
                skipped=skipped,
                status="skipped" if skipped == len(cases) else "passed",
            )
        except (OSError, ET.ParseError, ValueError) as error:
            record.update(gate_exit=2, reason=str(error))
    write_json(attempt / "result.json", record)
    print("Compiler preflight:", record["status"], "|", attempt, flush=True)
    return record["gate_exit"]
