"""Plot recorded architecture throughput; no training or statistical interpolation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import statistics

from scripts.plotting.plot_style import (
    INK,
    MUTED,
    REFERENCE,
    TEAL,
    apply_style,
    save_figure,
)


def render(root: Path, output: Path) -> None:
    import matplotlib.pyplot as plt

    apply_style()

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.34, top=0.77, wspace=0.26)
    fig.suptitle(
        "Architecture choices change throughput",
        x=0.075,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.075,
        0.86,
        "Two T4s · B16 · accumulation 16 · FP16 · default compile",
        color=MUTED,
    )
    groups = (
        (
            "individual",
            ("positions", "gelu", "vocabulary", "layernorm", "biases"),
            (
                "Learned\npositions",
                "GELU\nMLP",
                "Native\nvocabulary",
                "LayerNorm",
                "Linear\nbiases",
            ),
            "Individual changes · allocation A",
            2,
        ),
        (
            "combined",
            ("positive", "all", "external"),
            ("Positive-only", "All changes", "External"),
            "Combined configurations · allocation B",
            4,
        ),
    )
    for ax, (study, variants, labels, title, repeats) in zip(axes, groups, strict=True):
        with (root / f"docs/data/architecture/{study}.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        for index, variant in enumerate(variants):
            trials = sorted(
                [r for r in rows if r["variant"] == variant], key=lambda r: r["repeat"]
            )
            if len(trials) != repeats:
                raise ValueError(
                    f"Expected {repeats} measurements for {study}/{variant}"
                )
            values = [float(r["percent_vs_baseline"]) for r in trials]
            center = statistics.median(values)
            width = 0.13 if repeats == 4 else 0.18
            positions = [
                index + (j - (repeats - 1) / 2) * (width + 0.035)
                for j in range(repeats)
            ]
            ax.bar(
                positions,
                values,
                width=width,
                color=TEAL,
                zorder=3,
            )
            # A short median marker supplements the individual trial columns.
            ax.hlines(
                center,
                index - 0.36,
                index + 0.36,
                color=INK,
                linewidth=1.5,
                zorder=4,
            )
            ax.text(
                index,
                max(0, *values) + 0.4,
                f"{center:+.2f}%",
                ha="center",
                fontsize=10,
                weight="bold",
            )
        ax.axhline(0, color=REFERENCE, linewidth=0.8)
        ax.set(
            title=title, xticks=range(len(variants)), xticklabels=labels, ylim=(-3.5, 8)
        )
        ax.set_ylabel("Throughput change versus own baseline (%)")
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.text(
        0.075,
        0.15,
        "Each narrow column is one repetition; the short black line and label show the median.\n"
        "Left: two repetitions per change. Right: four balanced-order repetitions per configuration.\n"
        "Allocations are separate: compare each variant to its own study baseline, not across panels.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    fig.text(
        0.075,
        0.045,
        "Throughput only: fresh random models. Trained-model quality equivalence has not been tested.",
        fontsize=10,
        weight="bold",
        color=INK,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig,
            output / f"architecture-throughput.{suffix}",
            dpi=190,
            bbox_inches="tight",
        )
    plt.close(fig)
