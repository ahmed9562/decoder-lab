"""Shared publication style: colors identify series, never the sign of a value."""

from pathlib import Path

TEAL = "#087f8c"
ORANGE = "#d17b35"
INK = "#18283b"
MUTED = "#546174"
REFERENCE = "#657488"
SEPARATOR = "#8191a4"

# Distinct timeline lanes need more than the two comparison colors.
TIMELINE_COLORS = {
    "CPU CUDA sync": MUTED,
    "CUDA graph envelope": "#8064a2",
    "Individual compute kernels": TEAL,
    "NCCL kernels": ORANGE,
    "Memory copy/set": "#a3adb9",
}


def save_figure(figure, path, **kwargs):
    """Keep automatic SVG creation dates out of publication artifacts."""
    if Path(path).suffix.lower() == ".svg":
        kwargs["metadata"] = {**kwargs.get("metadata", {}), "Date": None}
    figure.savefig(path, **kwargs)


def apply_style():
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": "#b9c3ce",
            "axes.prop_cycle": cycler(color=[TEAL, ORANGE]),
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
