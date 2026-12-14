"""Offline native-outcome report; no score gate or survivor auto-classification."""

import html
import json
import re
import time
from collections import Counter
from typing import Any

# Native statuses used by mutmut 3.10.0. Timeouts are not counted as detections.
STATUSES = {
    0: "survived",
    1: "detected",
    3: "tool error",
    5: "no tests",
    33: "no tests",
    34: "skipped",
    35: "suspicious",
    36: "timeout",
    37: "type-check detected",
    -24: "timeout",
    24: "timeout",
    152: "timeout",
    255: "timeout",
    -11: "crash",
    -9: "crash",
    2: "interrupted",
    None: "not checked",
}


def read(path, default=None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def inventory(work, plan):
    owners = {
        "src/decoderlab/" + name: group
        for group, files in plan["config"]["scope"].items()
        for name in files
    }
    rows = []
    for path in sorted((work / "mutants/src/decoderlab").rglob("*.meta")):
        source = path.relative_to(work / "mutants").as_posix().removesuffix(".meta")
        if source not in owners:
            raise ValueError(f"Native metadata outside declared scope: {source}")
        for key, code in read(path)["exit_code_by_key"].items():
            rows.append(
                {
                    "key": key,
                    "source": source,
                    "group": owners[source],
                    "exit": code,
                    "status": STATUSES.get(code, "unclassified outcome"),
                }
            )
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate native mutation identity")
    return rows


def targeted_progress(work, plan, targets, label):
    """Present selected native outcomes separately from the full cache inventory."""
    selected = set(targets)
    previous = None
    last = -float("inf")

    def update(line="", *, force=False):
        nonlocal previous, last
        native = re.search(r"\d+/\d+\s+🎉", line)
        if line and not native:
            print(line, end="", flush=True)
        now = time.monotonic()
        if not force and now - last < 1:
            return
        last = now
        try:
            rows = inventory(work, plan)
        except (json.JSONDecodeError, FileNotFoundError):
            # Native metadata can be between writes. Never fabricate a verdict.
            return
        scoped = [row for row in rows if row["key"] in selected]
        counts = dict(Counter(row["status"] for row in scoped))
        done = sum(row["exit"] is not None for row in scoped)
        message = (
            f"{label} | {done}/{len(selected)} checked | "
            + json.dumps(counts, sort_keys=True)
            + f"\nNative inventory (all generated mutants) | {len(rows)} total | "
            + str(sum(row["exit"] is None for row in rows))
            + " not checked; includes mutants outside this selection"
        )
        if force or message != previous:
            print(message, flush=True)
            previous = message

    return update


def render(work, plan):
    rows = inventory(work, plan)
    diffs = read(work / "diffs.json", {})
    associations = read(work / "associations.json", {})
    execution = read(work / "execution.json", {"state": "not run", "native_exit": None})
    revalidation = read(work / "REVALIDATION.json")
    transitions = None
    if revalidation is not None:
        from scripts.mutation.revalidation import transitions as classify_transitions

        transitions = classify_transitions(revalidation, rows, diffs)
        rows = [row for row in rows if row["key"] in revalidation["targets"]]
    counts = dict(Counter(r["status"] for r in rows))
    for row in rows:
        row.update(diff=diffs.get(row["key"]), tests=associations.get(row["key"], []))
    payload = {
        "plan": plan,
        "preflight_results": [
            read(p)
            for p in sorted((work / "gpu-preflight").glob("attempt-*/result.json"))
        ],
        "execution": execution,
        "counts": counts,
        "records": rows,
        "complete": execution["state"] == "finished"
        and execution.get("native_exit") == 0
        and (
            all(
                row["transition"] in {"SURVIVED → KILLED", "SURVIVED → SURVIVED"}
                for row in transitions
            )
            if transitions is not None
            else bool(rows) and not any(r["status"] == "not checked" for r in rows)
        ),
    }
    if revalidation is not None:
        payload["revalidation"] = {**revalidation, "transitions": transitions}
    output = work / "report"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    esc = html.escape
    entries = []
    for row in sorted(
        rows, key=lambda r: (r["status"] != "survived", r["source"], r["key"])
    ):
        entries.append(
            '<details data-status="'
            + esc(row["status"])
            + '"><summary>'
            + esc(row["status"])
            + " · "
            + esc(row["key"])
            + "</summary><p>"
            + esc(row["source"])
            + " · native exit: "
            + esc(str(row["exit"]))
            + "</p><pre>"
            + esc(row["diff"] or "Diff not exported")
            + "</pre><p>Associated tests: "
            + str(len(row["tests"]))
            + "</p><pre>"
            + esc("\n".join(row["tests"]))
            + "</pre></details>"
        )
    summary = "".join(
        "<tr><td>" + esc(status) + "</td><td>" + str(count) + "</td></tr>"
        for status, count in sorted(counts.items())
    )
    options = "<option>All</option>" + "".join(
        "<option>" + esc(status) + "</option>" for status in sorted(counts)
    )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mutation testing</title><style>body{font:15px/1.5 system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#203035;background:#f4f6f5}details,table{background:white;border:1px solid #ccd5d8;border-radius:6px;padding:.7rem;margin:.5rem 0}td{padding:.25rem 1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;overflow-wrap:anywhere}select,input{font:inherit;padding:.4rem}[hidden]{display:none}</style><h1>Mutation testing</h1>"""
    page += (
        "<p>Execution: "
        + esc(execution["state"])
        + " · native command exit: "
        + esc(str(execution.get("native_exit")))
        + " · complete inventory: "
        + str(payload["complete"])
        + "</p>"
    )
    if revalidation is not None:
        page += (
            "<h2>Survivor revalidation</h2><p>Selected survivors only, not a full campaign score. Parent: <code>"
            + esc(revalidation["parent"])
            + "</code></p><pre>"
            + esc(json.dumps(transitions, indent=2, ensure_ascii=False))
            + "</pre>"
        )
    if plan.get("test_policy", {}).get("preflight_tests"):
        page += (
            "<h2>GPU compiler preflight</h2><p>Uninstrumented source checks, not mutation coverage. Native outcome counts below exclude these results.</p><pre>"
            + esc(
                json.dumps(
                    {
                        "policy": plan["test_policy"],
                        "attempts": payload["preflight_results"],
                    },
                    indent=2,
                )
            )
            + "</pre>"
        )
    scope_text = (
        "Counts cover the selected parent survivors only."
        if revalidation is not None
        else "Counts cover all generated definitions in the declared correctness scope."
    )
    page += (
        "<p>"
        + scope_text
        + " CLI/configuration source is excluded. No-tests, timeouts and tool errors remain separate; they are not detections. Survivors require review, including possible equivalence. CPU evidence does not certify CUDA execution.</p><table><tr><th>Native outcome</th><th>Count</th></tr>"
        + summary
        + '</table><p>Source/test fingerprints and tool/environment identity: <a href="results.json">JSON export</a>. <strong>Native cache metadata remains authoritative.</strong></p><label>Outcome <select id="status">'
        + options
        + '</select></label> <label>Search <input id="search"></label>'
    )
    page += "".join(entries)
    page += """<script>const s=document.getElementById('status'),q=document.getElementById('search');function filter(){for(const e of document.querySelectorAll('details'))e.hidden=(s.value!=='All'&&s.value!==e.dataset.status)||!e.textContent.toLowerCase().includes(q.value.toLowerCase())}s.onchange=filter;q.oninput=filter;</script></html>"""
    # Export only after native execution has stopped; no live-file rewriting.
    (output / "index.html").write_text(page, encoding="utf-8")
    return payload
