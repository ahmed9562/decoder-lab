"""Render measured HellaSwag evaluator speed/memory tradeoffs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv

from scripts.plotting.plot_style import ORANGE, TEAL, apply_style, save_figure


def render(root, output):
    import matplotlib.pyplot as plt

    apply_style()
    with (root / "docs/data/hellaswag_efficiency/measurements.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    groups = [
        ("baseline", "Original\nB4"),
        ("positions", "Scored positions\nB4"),
        ("cross-b16", "Cross-example\nB16"),
        ("bucketed-b16", "Length-bucketed\nB16"),
        ("bucketed-b128", "Length-bucketed\nB128"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.25, top=0.79, wspace=0.32)
    fig.suptitle(
        "HellaSwag: remove unused work, then batch by length",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.065,
        0.85,
        "Final checkpoint · 10,042 questions · FP32 · two T4s · three full-file repetitions",
        fontsize=10,
    )
    for index, (name, _) in enumerate(groups):
        trials = sorted(
            [r for r in rows if r["configuration"] == name],
            key=lambda r: int(r["repeat"]),
        )
        assert len(trials) == 3
        x = [index + (j - 1) * 0.2 for j in range(3)]
        color = ORANGE if name == "baseline" else TEAL
        for ax, key, scale in [
            (axes[0], "examples_per_second", 1),
            (axes[1], "peak_allocated_bytes", 2**30),
            (axes[2], "peak_reserved_bytes", 2**30),
        ]:
            ax.bar(x, [float(r[key]) / scale for r in trials], width=0.17, color=color)
    for ax, title, label in zip(
        axes,
        ["Evaluation throughput", "Peak allocated memory", "Peak reserved memory"],
        ["Questions / second", "GiB per GPU", "GiB per GPU"],
        strict=True,
    ):
        ax.set_title(title)
        ax.set_ylabel(label)
        ax.set_xticks(
            range(len(groups)),
            [label for _, label in groups],
            fontsize=9,
            rotation=20,
            ha="right",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.text(
        0.065,
        0.045,
        "Each narrow column is one repetition; memory is its worst-rank peak. Reserved includes allocated.\nEvery variant preserved all predictions. B128 is faster but creates substantial allocator pressure.",
        fontsize=9,
    )
    for suffix in ("png", "svg"):
        save_figure(fig, output / f"hellaswag-efficiency.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    render(Path(__file__).resolve().parents[2], args.output)
