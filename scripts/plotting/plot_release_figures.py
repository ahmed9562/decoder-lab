"""Render publication previews from measured CSVs; no model execution or interpolation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json

from scripts.plotting.plot_style import (
    MUTED,
    ORANGE,
    REFERENCE,
    TEAL,
    apply_style,
    save_figure,
)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh figure directory"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_style()
    args.output.mkdir(parents=True)
    losses = read(root / "docs/data/final_run/losses.csv")
    scores = read(root / "docs/data/final_run/hellaswag.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.23, top=0.77, wspace=0.25)
    fig.suptitle(
        "DecoderLab · 10 billion tokens", x=0.075, ha="left", fontsize=21, weight="bold"
    )
    fig.text(
        0.075,
        0.86,
        "123.6M parameters  /  12 layers  /  1,024-token context",
        color=MUTED,
    )
    for key, label, color in (
        ("train_loss", "Training split", TEAL),
        ("val_loss", "Validation split", ORANGE),
    ):
        axes[0].scatter(
            [int(r["tokens_seen"]) / 1e9 for r in losses],
            [float(r[key]) for r in losses],
            s=19,
            label=label,
            color=color,
        )
    axes[0].set(title="Loss throughout training", ylabel="Cross-entropy loss")
    for key, label, color in (
        ("accuracy", "Accuracy", TEAL),
        ("accuracy_norm", "Normalized accuracy", ORANGE),
    ):
        axes[1].scatter(
            [int(r["tokens_seen"]) / 1e9 for r in scores],
            [100 * float(r[key]) for r in scores],
            s=19,
            label=label,
            color=color,
        )
    axes[1].set(title="HellaSwag throughout training", ylabel="Accuracy (%)")
    for ax in axes:
        ax.set(xlabel="Cumulative training tokens (billions)", xlim=(0, 10.15))
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, fontsize=9)
    fig.text(
        0.075,
        0.075,
        "50 measured evaluations · dots only, no smoothing or interpolation.\nTraining loss is evaluation-sampled; HellaSwag uses the project's documented scoring protocol.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig,
            args.output / f"training-results.{suffix}",
            dpi=190,
            bbox_inches="tight",
        )
    plt.close(fig)

    from scripts.plotting.plot_architecture_figures import render
    from scripts.plotting.plot_generation_figures import render as render_generation

    render(root, args.output)
    render_generation(root, args.output)
    from scripts.plotting.plot_hellaswag_figures import render as render_hellaswag

    render_hellaswag(root, args.output)
    from scripts.plotting.plot_model_comparison import render as render_model_comparison

    render_model_comparison(root, args.output)
    rows = read(root / "docs/data/performance/benchmarks.csv")
    comparisons = json.loads(
        (root / "docs/data/performance/comparisons.json").read_text()
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.78, wspace=0.35)
    fig.suptitle(
        "Training performance · five repetitions",
        x=0.08,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.08,
        0.86,
        "2 × Tesla T4 · 50 warmups / 200 measured attempts · compiled median paired speedup 1.392×",
        color=MUTED,
        fontsize=10,
    )
    colors = [ORANGE, TEAL]
    for condition, label, offset, color in [
        ("eager", "Eager", -0.16, colors[0]),
        ("compiled", "Compiled", 0.16, colors[1]),
    ]:
        values = [
            float(
                next(
                    r
                    for r in rows
                    if int(r["block"]) == block and r["condition"] == condition
                )["tokens_per_second"]
            )
            / 1000
            for block in range(1, 6)
        ]
        axes[0].bar(
            [block + offset for block in range(1, 6)],
            values,
            width=0.27,
            color=color,
            label=label,
        )
    axes[0].set(
        xticks=range(1, 6),
        xlabel="Repetition",
        ylabel="Global tokens/s (thousands)",
        title="One column per measured trial",
        ylim=(0, 38),
    )
    axes[0].legend(frameon=False, fontsize=9)
    conditions = ["phase-profiler", "monitoring", "prefetch8"]
    for index, name in enumerate(conditions):
        pairs = sorted(
            [
                r
                for r in comparisons["pairs"]
                if r["comparison"] == name and r["comparable"]
            ],
            key=lambda r: r["block"],
        )
        values = [100 * (r["condition_over_baseline_duration"] - 1) for r in pairs]
        axes[1].bar(
            [index + (j - 2) * 0.12 for j in range(5)],
            values,
            width=0.10,
            color=TEAL,
        )
    axes[1].axhline(0, color=REFERENCE, linewidth=1)
    axes[1].set(
        xticks=range(3),
        xticklabels=["Phase profiler", "Monitoring", "Prefetch 8"],
        ylabel="Duration change vs compiled (%)",
        title="One comparison per repetition",
        ylim=(-4, 4),
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.text(
        0.08,
        0.055,
        "Every column is one measurement. Right: repetitions 1–5 appear left to right within each group.\nStartup and compilation excluded. The 1.392× headline is the median of five speedup ratios from matching repetitions.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig, args.output / f"throughput.{suffix}", dpi=190, bbox_inches="tight"
        )
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.34, top=0.77, wspace=0.3)
    fig.suptitle(
        "Scaling efficiency · one GPU versus two",
        x=0.08,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.08,
        0.85,
        "Left: original allocation · Right: separate GPU-balance allocation (different physical devices)",
        color=MUTED,
        fontsize=10,
    )
    colors = [TEAL, ORANGE]
    for name, label, offset, color in [
        ("single-strong", "Strong", -0.16, colors[0]),
        ("single-weak", "Weak", 0.16, colors[1]),
    ]:
        pairs = sorted(
            [
                p
                for p in comparisons["pairs"]
                if p["comparison"] == name and p["comparable"]
            ],
            key=lambda p: p["block"],
        )
        axes[0].bar(
            [p["block"] + offset for p in pairs],
            [100 * p["efficiency"] for p in pairs],
            width=0.27,
            color=color,
            label=label,
        )
    axes[0].axhline(100, color=REFERENCE, linestyle="--", linewidth=0.8)
    axes[0].set(
        xticks=range(1, 6),
        xticklabels=[
            "Repeat 1\nGPU 0",
            "Repeat 2\nGPU 1",
            "Repeat 3\nGPU 0",
            "Repeat 4\nGPU 1",
            "Repeat 5\nGPU 0",
        ],
        ylabel="One-to-two-GPU efficiency (%)",
        xlabel="Single GPU used for comparison with two GPUs",
        ylim=(0, 105),
        title="Reference card for each repetition",
    )
    axes[0].tick_params(axis="x", labelsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        loc="center",
        bbox_to_anchor=(0.275, 0.16),
        ncol=2,
    )
    balance = read(root / "docs/data/gpu_balance/throughput.csv")
    groups = [
        ("gpu0", "GPU 0\nordinary"),
        ("resident0", "GPU 0\nresident"),
        ("gpu1", "GPU 1\nordinary"),
        ("resident1", "GPU 1\nresident"),
    ]
    for index, (condition, _label) in enumerate(groups):
        trials = sorted(
            [r for r in balance if r["condition"] == condition],
            key=lambda r: int(r["block"]),
        )
        axes[1].bar(
            [index + (j - 1) * 0.18 for j in range(3)],
            [float(r["tokens_per_second"]) / 1000 for r in trials],
            width=0.15,
            color=colors[0] if "0" in condition else colors[1],
        )
    axes[1].set(
        xticks=range(4),
        xticklabels=[label for _, label in groups],
        ylabel="Single-GPU tokens/s (thousands)",
        title="New allocation: three trials per condition",
        ylim=(0, 22),
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.text(
        0.08,
        0.055,
        "Left: each repetition compares the labeled card alone with both cards. Strong: fixed global work; weak: fixed per-GPU work.\nThe two allocations are separate experiments. GPU indices identify different physical devices in each allocation.",
        fontsize=9,
        color=MUTED,
        linespacing=1.6,
    )
    for suffix in ("png", "svg"):
        save_figure(
            fig, args.output / f"scaling.{suffix}", dpi=190, bbox_inches="tight"
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
