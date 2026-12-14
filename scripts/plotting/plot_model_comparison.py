"""Plot measured common-protocol HellaSwag scores; no model execution."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv

from scripts.plotting.plot_style import (
    MUTED,
    ORANGE,
    SEPARATOR,
    TEAL,
    apply_style,
    save_figure,
)


def render(root, output):
    import matplotlib.pyplot as plt

    apply_style()
    with (root / "docs/data/model_comparison/scores.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = {row["model"]: row for row in csv.DictReader(stream)}
    order = [
        "decoderlab",
        "gpt2-muon",
        "taby-mm",
        "gpt2",
        "opt",
        "gpt-neo",
        "pythia",
        "smollm2",
    ]
    positions = [0, 1, 2, 3.6, 5.2, 6.2, 7.2, 8.2]
    fig, ax = plt.subplots(figsize=(13.5, 9))
    fig.subplots_adjust(left=0.24, right=0.76, top=0.81, bottom=0.16)
    for index, (name, y) in enumerate(zip(order, positions, strict=True)):
        row = rows[name]
        for key, offset, color, label in [
            ("accuracy", -0.17, TEAL, "Accuracy"),
            ("accuracy_norm", 0.17, ORANGE, "Normalized accuracy"),
        ]:
            value = 100 * float(row[key])
            ax.barh(
                y + offset,
                value,
                height=0.28,
                color=color,
                label=label if index == 0 else None,
            )
            ax.text(value + 0.4, y + offset, f"{value:.2f}%", va="center", fontsize=9)
        ax.text(
            1.04,
            y,
            row["training_tokens"],
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=11,
        )
    ax.set_yticks(
        positions,
        [
            f"{rows[name]['label']}  ({int(rows[name]['parameters']) / 1e6:.1f}M)"
            for name in order
        ],
    )
    ax.get_yticklabels()[0].set_fontweight("bold")
    for y, label in [
        (-0.65, "FineWeb-Edu peers"),
        (2.95, "Historical reference"),
        (4.55, "Broader references"),
    ]:
        ax.text(
            0,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            fontsize=10,
            weight="bold",
            color=MUTED,
        )
    for y in (2.6, 4.2):
        ax.axhline(y, color=SEPARATOR, ls="--", lw=0.8)
    ax.text(
        1.04,
        -0.8,
        "Training tokens*",
        transform=ax.get_yaxis_transform(),
        fontsize=10,
        weight="bold",
    )
    ax.set(ylim=(8.7, -1.1), xlim=(0, 55), xlabel="Correct answers (%)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=10)
    fig.suptitle("HellaSwag: small pretrained base models", fontsize=19, weight="bold")
    fig.text(
        0.04,
        0.9,
        "10,042 questions · zero-shot · native tokenizers · FP32 · batch 1 · context cap 1,024",
        fontsize=10,
    )
    fig.text(
        0.04,
        0.055,
        "*Measured parameter counts; external token budgets are model-card reported. Datasets and tokenizers differ.\n"
        "Unknown cumulative budgets remain unverified; OPT's reported 180B corpus is not a verified consumed budget.\n"
        "Paired uncertainty: docs/data/model_comparison/paired_intervals.json. This is not a controlled training comparison.",
        fontsize=9,
        color=MUTED,
    )
    for suffix in ("png", "svg"):
        save_figure(fig, output / f"model-comparison.{suffix}", dpi=180)
    plt.close(fig)
