"""Shared colors and typography for the course figures and replay."""

INK = "#152238"
GRID = "#E6EDF5"
WHITE = "#FFFFFF"
UNVERIFIED = "#94A3B8"

METHOD_COLORS = {
    "horizon": "#7047EB",
    "horizon-v2": "#008C95",
    "reference": "#1675D1",
    "default": "#64748B",
    "recovery-on": "#E07817",
    "recovery-off": "#B98B11",
    "recovery-both": "#D65353",
    "top-k": "#4E63CE",
    "margin": "#C3449C",
    "random-k": "#258A52",
    "random-time": "#258A52",
    "successive-halving": "#0284C7",
    "gp": "#B94275",
    "tpe": "#0D9488",
}

METHOD_LABELS = {
    "horizon": "TrainFit",
    "reference": "Exhaustive search",
    "default": "Fixed default",
    "recovery-on": "Batch reduction (checkpoint on)",
    "recovery-off": "Batch reduction (checkpoint off)",
    "recovery-both": "Batch reduction (both modes)",
    "top-k": "Top-k search",
    "margin": "Margin-based search",
    "manual": "Manual selection",
    "random-k": "Random search",
    "random-time": "Time-limited random search",
    "successive-halving": "Successive halving",
}


METHOD_MARKERS = {
    "horizon": "D",
    "reference": "s",
    "default": "o",
    "recovery-on": "v",
    "recovery-both": "^",
    "top-k": "P",
    "random-k": "o",
}

ABLATION_COLORS = {
    "full": METHOD_COLORS["horizon"],
    "no-feasibility-weight": "#5267AA",
    "no-cost-term": "#9C63D3",
    "no-stopping": "#B367A0",
}


def use_course_style():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.facecolor": WHITE,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": GRID,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.dpi": 300,
            "legend.frameon": False,
        }
    )
