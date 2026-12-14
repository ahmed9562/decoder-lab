"""Render generation before/after peaks and measured gains for both cache modes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import statistics

from scripts.plotting.plot_style import (
    INK,
    MUTED,
    ORANGE,
    REFERENCE,
    SEPARATOR,
    TEAL,
    apply_style,
    save_figure,
)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render(root: Path, output: Path) -> None:
    import matplotlib.pyplot as plt

    apply_style()

    rows = read(root / "docs/data/generation/summary.csv")
    rows.sort(key=lambda row: (int(row["prompt_length"]), row["use_cache"] == "True"))
    positions = [0, 1, 3, 4, 6, 7]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.34, top=0.77, wspace=0.22)
    fig.suptitle(
        "The observation: uncached generation was not lighter",
        x=0.075,
        ha="left",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.075,
        0.865,
        "Original versus last-position projection · one T4 · FP32 · batch one · 32 new tokens",
        fontsize=10,
        color=MUTED,
    )
    for ax, metric in zip(axes, ("allocated", "reserved"), strict=True):
        for boundary in (2, 5):
            ax.axvline(
                boundary, linestyle=(0, (4, 4)), linewidth=1, color=SEPARATOR, zorder=1
            )
        for offset, implementation, label, color in (
            (-0.19, "baseline", "Original", ORANGE),
            (0.19, "optimized", "Last-position projection", TEAL),
        ):
            values = [float(row[f"{implementation}_peak_{metric}_mib"]) for row in rows]
            bar_positions = [x + offset for x in positions]
            ax.bar(
                bar_positions, values, width=0.33, color=color, label=label, zorder=3
            )
            for position, value in zip(bar_positions, values, strict=True):
                ax.text(
                    position,
                    value + (12 if metric == "allocated" else 25),
                    f"{value:.0f}",
                    ha="center",
                    fontsize=8,
                    rotation=90,
                )
        ax.set(
            title=f"Peak {metric} memory",
            ylabel="MiB",
            xticks=positions,
            xticklabels=["Cache\noff", "Cache\non"] * 3,
            ylim=(0, 960 if metric == "allocated" else 2050),
            xlim=(-0.6, 7.6),
        )
        for center, length in ((0.5, 32), (3.5, 256), (6.5, 768)):
            ax.text(
                center,
                -0.22,
                f"{length} prompt tokens",
                transform=ax.get_xaxis_transform(),
                ha="center",
                fontsize=10,
                weight="bold",
            )
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.52, 0.18),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.075,
        0.055,
        "Each prompt-length group contains cache off/on, each measured before and after the change. Dashed lines separate lengths.\n"
        "All three repeats had identical peaks. Reserved includes allocated; do not add the panels. Vertical scales differ.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig, output / f"generation-memory.{suffix}", dpi=190, bbox_inches="tight"
        )
    plt.close(fig)
    render_gains(root, output, rows)


def render_gains(root: Path, output: Path, rows) -> None:
    import matplotlib.pyplot as plt

    apply_style()

    pairs = read(root / "docs/data/generation/pairs.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.1))
    fig.subplots_adjust(
        left=0.075, right=0.98, bottom=0.17, top=0.81, wspace=0.33, hspace=0.48
    )
    fig.suptitle(
        "Result: faster uncached generation, less memory in both modes",
        x=0.075,
        ha="left",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.075,
        0.90,
        "Gains from last-position projection versus the original implementation · same cache mode in every comparison",
        fontsize=10,
        color=MUTED,
    )
    for row_index, cache in enumerate((False, True)):
        name = "Cached" if cache else "Uncached"
        group = sorted(
            [r for r in rows if (r["use_cache"] == "True") == cache],
            key=lambda r: int(r["prompt_length"]),
        )
        for i, r in enumerate(group):
            values = [
                100 * (float(p["speedup"]) - 1)
                for p in pairs
                if int(p["prompt_length"]) == int(r["prompt_length"])
                and (p["use_cache"] == "True") == cache
            ]
            center = statistics.median(values)
            axes[row_index, 0].bar(
                [i - 0.18, i, i + 0.18],
                values,
                width=0.14,
                color=TEAL,
                zorder=3,
            )
            axes[row_index, 0].hlines(
                center, i - 0.32, i + 0.32, color=INK, linewidth=1.5, zorder=4
            )
            axes[row_index, 0].text(
                i,
                max(0, *values) + 2.5,
                f"{center:+.1f}%",
                ha="center",
                fontsize=10,
                weight="bold",
            )
        axes[row_index, 0].set(
            title=f"{name} · throughput change", ylabel="Change (%)", ylim=(-12, 55)
        )
        axes[row_index, 0].axhline(0, color=REFERENCE, linewidth=0.8)
        for column, metric, ceiling in ((1, "allocated", 330), (2, "reserved", 1400)):
            values = [
                float(r[f"baseline_peak_{metric}_mib"])
                - float(r[f"optimized_peak_{metric}_mib"])
                for r in group
            ]
            ax = axes[row_index, column]
            ax.bar(range(3), values, width=0.32, color=TEAL, zorder=3)
            for i, value in enumerate(values):
                ax.text(
                    i,
                    value + ceiling * 0.035,
                    f"{value:.1f}" if metric == "allocated" else f"{value:.0f}",
                    ha="center",
                    fontsize=10,
                    weight="bold",
                )
            ax.set(
                title=f"{name} · {metric} saved", ylabel="MiB saved", ylim=(0, ceiling)
            )
        for ax in axes[row_index]:
            ax.set(
                xticks=range(3),
                xticklabels=[r["prompt_length"] for r in group],
                xlabel="Prompt tokens",
            )
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
    fig.text(
        0.075,
        0.045,
        "Throughput: each narrow column is one repeat; black line/label show the paired median. Cached changes cross zero.\n"
        "Memory: identical peak savings across three repeats. Reserved and allocated savings must not be added.\n"
        "One T4 · FP32 · batch one · 32 generated tokens including prefill; no general cached speedup claimed.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig, output / f"generation-gains.{suffix}", dpi=190, bbox_inches="tight"
        )
    plt.close(fig)
