"""Part 1 presentation from measured results only, no GPU calls."""

import importlib.util
import json
import sys
from pathlib import Path

LABELS = {
    "decoderlab": "DecoderLab (ours)",
    "gpt2": "GPT-2 Small",
    "gpt2-muon": "GPT-2 Muon",
    "taby-mm": "taby-mm",
    "smollm2": "SmolLM2-135M",
    "pythia": "Pythia-160M",
    "opt": "OPT-125M",
    "gpt-neo": "GPT-Neo-125M",
}


def render(output, repo):
    import matplotlib.pyplot as plt

    output = Path(output)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    rows = summary["models"]
    if not rows or any(r["status"] != "completed" for r in rows):
        print(
            "Comparison incomplete; use CSV/status reports. No publication-style chart generated."
        )
        return
    spec = importlib.util.spec_from_file_location(
        "study_style", Path(repo) / "scripts/plotting/plot_style.py"
    )
    assert spec is not None and spec.loader is not None
    style = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = style
    spec.loader.exec_module(style)
    style.apply_style()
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
    by_name = {r["model"]: r for r in rows}
    order = [name for name in order if name in by_name]
    metadata = json.loads(
        Path(__file__).with_name("reference_metadata.json").read_text(encoding="utf-8")
    )
    fig, ax = plt.subplots(figsize=(13.5, 9))
    fig.subplots_adjust(left=0.24, right=0.76, top=0.81, bottom=0.16)
    positions = {
        name: i + (0 if i < 3 else 0.6 if i == 3 else 1.2)
        for i, name in enumerate(order)
    }
    for i, name in enumerate(order):
        y = positions[name]
        r = by_name[name]
        for key, offset, color, label in [
            ("accuracy_norm", -0.17, style.TEAL, "Normalized accuracy"),
            ("accuracy", 0.17, style.ORANGE, "Accuracy"),
        ]:
            value = 100 * r[key]
            ax.barh(
                y + offset,
                value,
                height=0.28,
                color=color,
                label=label if i == 0 else None,
            )
            ax.text(value + 0.4, y + offset, f"{value:.2f}%", va="center", fontsize=9)
    ax.set_yticks(
        [positions[name] for name in order],
        [LABELS[n] + f"  ({by_name[n]['parameters'] / 1e6:.1f}M)" for n in order],
    )
    for name in order:
        ax.text(
            1.04,
            positions[name],
            metadata[name]["training_tokens"],
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=11,
        )
    ax.text(
        1.04,
        -0.8,
        "Training tokens*",
        transform=ax.get_yaxis_transform(),
        fontsize=10,
        weight="bold",
    )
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
            color=style.MUTED,
        )
    for y in (2.6, 4.2):
        ax.axhline(y, color="#b9c3ce", ls="--", lw=0.8)
    ax.set_ylim(max(positions.values()) + 0.5, -1.1)
    ax.set_xlim(0, 55)
    ax.set_xlabel("Correct answers (%)")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=10)
    fig.suptitle("HellaSwag: small pretrained base models", fontsize=19, weight="bold")
    fig.text(
        0.04,
        0.9,
        "10,042 questions · shared independent harness · native tokenizers · FP32 · batch 1 · context cap 1,024",
        fontsize=10,
    )
    fig.text(
        0.04,
        0.055,
        "*Parameter counts are measured; external token budgets are model-card reported. Tokenizers and datasets differ.\nUnknown cumulative budgets stay unverified; OPT reports a 180B-token corpus, not verified consumed tokens here.\nPaired uncertainty is in summary.json. Similar size/token budget does not establish a controlled comparison.",
        fontsize=9,
        color=style.MUTED,
    )
    for suffix in ("png", "svg"):
        style.save_figure(fig, output / ("model-comparison." + suffix), dpi=180)
    plt.close(fig)
    # Standalone readable Markdown table, usable immediately after Part 1.
    lines = [
        "# HellaSwag comparison",
        "",
        "All rows: zero-shot, FP32, B1, 1024-token cap. Training recipes differ.",
        "",
        "| Model | Parameters | Accuracy | Normalized accuracy |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name in order:
        r = by_name[name]
        lines.append(
            f"| {LABELS[name]} | {r['parameters']:,} | {100 * r['accuracy']:.2f}% | {100 * r['accuracy_norm']:.2f}% |"
        )
    for name in order:
        m = metadata[name]
        lines.append(
            "\n"
            + LABELS[name]
            + ": "
            + m["dataset"]
            + "; training tokens "
            + m["training_tokens"]
            + " ("
            + m["budget_status"]
            + ")."
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
