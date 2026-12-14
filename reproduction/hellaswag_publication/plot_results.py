"""Optional measured-only standalone summary; no GPU work."""

import importlib.util
import json
import sys
from pathlib import Path


def render(output, repo):
    import matplotlib.pyplot as plt

    output = Path(output)
    spec = importlib.util.spec_from_file_location(
        "study_plot_style", Path(repo) / "scripts/plotting/plot_style.py"
    )
    assert spec is not None and spec.loader is not None
    style = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = style
    spec.loader.exec_module(style)
    style.apply_style()
    rows = json.loads((output / "summary.json").read_text(encoding="utf-8"))[
        "screening"
    ]
    if not rows:
        print("No complete parity-valid repeated standalone results to plot.")
        return
    labels = {
        "baseline": "Original",
        "positions": "Scored positions",
        "cross-b16": "Cross-example B16",
        "bucketed-b16": "Bucketed B16",
        "bucketed-b128": "Bucketed B128",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    colors = [
        style.ORANGE if row["configuration"] == "baseline" else style.TEAL
        for row in rows
    ]
    x = list(range(len(rows)))
    times = [row["median_seconds"] for row in rows]
    axes[0].bar(
        x,
        times,
        color=colors,
        width=0.6,
        yerr=[
            [row["median_seconds"] - row["min_seconds"] for row in rows],
            [row["max_seconds"] - row["median_seconds"] for row in rows],
        ],
        capsize=3,
    )
    axes[0].set_ylabel("Seconds; median and min/max")
    for ax, key, title in [
        (axes[1], "peak_allocated_bytes", "Peak allocated"),
        (axes[2], "peak_reserved_bytes", "Peak reserved"),
    ]:
        ax.bar(x, [row[key] / 2**30 for row in rows], color=colors, width=0.6)
        ax.set_ylabel("GiB; worst rank/repetition")
        ax.set_title(title)
    axes[0].set_title("Full-file evaluation time")
    for ax in axes:
        ax.set_xticks(
            x, [labels[row["configuration"]] for row in rows], rotation=35, ha="right"
        )
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("HellaSwag: final-checkpoint evaluation (FP32)", color=style.INK)
    for suffix in ("png", "svg"):
        fig.savefig(
            output / ("publication-summary." + suffix),
            dpi=180,
            metadata={"Date": None} if suffix == "svg" else None,
        )
    plt.close(fig)
