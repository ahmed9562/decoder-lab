"""Offline CPU analysis of existing Nsight SQLite exports; no torch imports.

Usage: python reproduction/analysis/analyze_nsight_sqlite.py DIRECTORY
DIRECTORY must contain eager.sqlite and reduce-overhead.sqlite.
Optional second argument: a fresh output directory, preserving source reports.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import hashlib
import json
import sqlite3


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(b - a for a, b in union(intervals)) / 1e9


def overlap(a, b):
    a, b = union(a), union(b)
    i = j = 0
    intersections = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            intersections.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return duration(intersections)


def analyze(directory, output=None):
    directory = Path(directory)
    destination = directory if output is None else Path(output)
    if output is not None:
        destination.mkdir(parents=True, exist_ok=False)
    summaries, plot_data = {}, {}
    for mode in ("eager", "reduce-overhead"):
        path = directory / (mode + ".sqlite")
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in conn.execute("select name from sqlite_master where type='table'")
        }
        strings = dict(conn.execute("select id,value from StringIds"))
        nvtx = [
            dict(r)
            for r in conn.execute(
                "select start,end,globalTid,text from NVTX_EVENTS where text like 'rank%/measured_attempt_%'"
            )
        ]
        if len(nvtx) != 10:
            raise ValueError("Expected two ranks and five annotated attempts")
        kernel = [
            dict(r)
            for r in conn.execute(
                "select start,end,deviceId,globalPid,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"
            )
        ]
        graph = (
            [
                dict(r)
                for r in conn.execute(
                    "select start,end,deviceId,globalPid from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
                )
            ]
            if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables
            else []
        )
        copies = [
            dict(r)
            for r in conn.execute(
                "select start,end,deviceId,globalPid,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY"
            )
        ]
        memset = (
            [
                dict(r)
                for r in conn.execute(
                    "select start,end,deviceId,globalPid from CUPTI_ACTIVITY_KIND_MEMSET"
                )
            ]
            if "CUPTI_ACTIVITY_KIND_MEMSET" in tables
            else []
        )
        runtime = [
            dict(r)
            for r in conn.execute(
                "select start,end,globalTid,nameId from CUPTI_ACTIVITY_KIND_RUNTIME"
            )
        ]
        ranks = []
        plot_data[mode] = []
        for rank in (0, 1):
            windows = sorted(
                [r for r in nvtx if r["text"].startswith(f"rank{rank}/")],
                key=lambda r: r["start"],
            )
            tid = windows[0]["globalTid"]
            # Nsight serializes process/thread IDs as (process component << 24) | thread ID.
            pid = (tid >> 24) << 24
            start, end = windows[0]["start"], windows[-1]["end"]

            def clip(events, start=start, end=end):
                return [
                    (max(start, r["start"]), min(end, r["end"]))
                    for r in events
                    if r["end"] > start and r["start"] < end
                ]

            own_k = [r for r in kernel if r["globalPid"] == pid]
            own_g = [r for r in graph if r["globalPid"] == pid]
            own_c = [r for r in copies if r["globalPid"] == pid]
            own_m = [r for r in memset if r["globalPid"] == pid]
            devices = {r["deviceId"] for r in own_k + own_g}
            if len(devices) != 1:
                raise ValueError("Rank must map to exactly one captured device")
            nccl = clip(
                [r for r in own_k if "nccl" in strings[r["demangledName"]].lower()]
            )
            compute = clip(
                [r for r in own_k if "nccl" not in strings[r["demangledName"]].lower()]
            )
            graphs, transfers, sets = clip(own_g), clip(own_c), clip(own_m)
            activity = compute + nccl + graphs + transfers + sets
            api = [
                r
                for r in runtime
                if r["globalTid"] == tid and r["start"] < end and r["end"] > start
            ]
            sync = clip([r for r in api if "Synchronize" in strings[r["nameId"]]])
            by_name = {}
            for r in api:
                name = strings[r["nameId"]]
                entry = by_name.setdefault(name, {"calls": 0, "host_seconds": 0})
                entry["calls"] += 1
                entry["host_seconds"] += (
                    min(end, r["end"]) - max(start, r["start"])
                ) / 1e9
            wall = (end - start) / 1e9
            row = {
                "rank": rank,
                "device": next(iter(devices)),
                "window_seconds": wall,
                "kernel_records": len(own_k),
                "graph_records": len(own_g),
                "activity_envelope_seconds": duration(activity),
                "no_recorded_activity_seconds": wall - duration(activity),
                "individual_compute_seconds": duration(compute),
                "graph_envelope_seconds": duration(graphs),
                "nccl_seconds": duration(nccl),
                "nccl_overlap_compute_or_graph_seconds": overlap(
                    nccl, compute + graphs
                ),
                "nccl_without_compute_or_graph_seconds": duration(nccl)
                - overlap(nccl, compute + graphs),
                "memcpy_seconds": duration(transfers),
                "host_sync_seconds": duration(sync),
                "APIs": by_name,
                "attempts": [
                    {
                        "label": r["text"],
                        "host_duration_seconds": (r["end"] - r["start"]) / 1e9,
                    }
                    for r in windows
                ],
            }
            ranks.append(row)
            plot_data[mode].append(
                {
                    "start": start,
                    "end": end,
                    "windows": windows,
                    "lanes": {
                        "CPU CUDA sync": sync,
                        "CUDA graph envelope": graphs,
                        "Individual compute kernels": compute,
                        "NCCL kernels": nccl,
                        "Memory copy/set": transfers + sets,
                    },
                }
            )
        summaries[mode] = {
            "sqlite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ranks": ranks,
            "total_graph_records": len(graph),
            "total_kernel_records": len(kernel),
        }
        conn.close()
    payload = {
        "classification": "Measured GPU result; CPU tested offline analysis",
        "modes": summaries,
        "methodology": "Main-thread NVTX window from attempt 0 start to attempt 4 end, clipped per rank. Interval unions avoid double counting overlap. Graph duration is an execution envelope, not SM utilization. Work outside these windows, including final synchronization tails and boundary barriers, is excluded. NCCL without compute/graph is temporal exposure, not proven removable communication cost. Host API time can overlap GPU work and must not be added to GPU durations.",
    }
    (destination / "timeline_analysis.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (destination / "timeline_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        rows = [
            dict(
                mode=mode,
                **{k: v for k, v in rank.items() if k not in ("APIs", "attempts")},
            )
            for mode, m in summaries.items()
            for rank in m["ranks"]
        ]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.plotting.plot_style import (
        INK,
        MUTED,
        TIMELINE_COLORS,
        apply_style,
        save_figure,
    )

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(17, 8), sharex=True)
    for index, (mode, ranks) in enumerate(plot_data.items()):
        for rank, d in enumerate(ranks):
            ax = axes[index, rank]
            for lane, (label, intervals) in enumerate(d["lanes"].items()):
                ax.broken_barh(
                    [
                        ((a - d["start"]) / 1e9, (b - a) / 1e9)
                        for a, b in union(intervals)
                    ],
                    (lane - 0.32, 0.64),
                    facecolors=TIMELINE_COLORS[label],
                )
            for window in d["windows"]:
                ax.axvline(
                    (window["start"] - d["start"]) / 1e9,
                    color=INK,
                    alpha=0.22,
                    linewidth=0.7,
                )
            ax.set(
                yticks=range(5),
                yticklabels=list(d["lanes"]),
                title=f"{mode}, rank {rank}",
                xlabel="Seconds since this rank entered attempt 0",
                ylim=(-0.7, 4.7),
            )
            ax.grid(axis="x", alpha=0.15)
    fig.suptitle(
        "Training timeline · five warmed attempts",
        x=0.08,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.025,
        0.015,
        "Graph envelopes include internal work; kernel-only summaries omit that detail. CPU synchronization overlaps GPU execution. Vertical lines mark host attempt starts.",
        fontsize=10,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    for suffix in ("png", "svg"):
        save_figure(fig, destination / f"systems-timeline.{suffix}", dpi=190)
    plt.close(fig)
    print(
        json.dumps(
            {
                mode: [
                    {k: v for k, v in r.items() if k not in ("APIs", "attempts")}
                    for r in m["ranks"]
                ]
                for mode, m in summaries.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    assert union([(0, 2), (1, 3), (4, 4)]) == [(0, 3)]
    assert overlap([(0, 4)], [(2, 6)]) == 2e-9
    analyze(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
