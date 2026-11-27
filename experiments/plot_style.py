"""Matplotlib style and colours shared by the figure scripts; call
plot_style.apply() before plotting.
"""

import matplotlib.pyplot as plt
from cycler import cycler

# Tableau 10 palette.
PALETTE = {
    "blue":   "#4E79A7",
    "orange": "#F28E2B",
    "red":    "#E15759",
    "teal":   "#76B7B2",
    "green":  "#59A14F",
    "yellow": "#EDC948",
    "purple": "#B07AA1",
    "pink":   "#FF9DA7",
    "brown":  "#9C755F",
    "gray":   "#BAB0AC",
}

# Order in which colours come out of the default prop_cycle ("C0", "C1" and so on).
PALETTE_ORDER = [
    "blue", "orange", "red", "green", "purple",
    "teal", "yellow", "pink", "brown", "gray",
]
PALETTE_CYCLE = [PALETTE[k] for k in PALETTE_ORDER]

# Colours by role.
THEORY    = "black"
EMPIRICAL = PALETTE["blue"]
OPT       = PALETTE["red"]
ARCH = {"DL": PALETTE["blue"], "FCN": PALETTE["orange"]}
PATTERN = {
    "uniform":  PALETTE["blue"],
    "fg_only":  PALETTE["red"],
    "bg_only":  PALETTE["green"],
}
DISTORTION = PALETTE["blue"]    # D / MSE
PERCEPTION = PALETTE["red"]     # P / LPIPS
UNCERTAINTY = PALETTE["purple"] # U
# Codec families for Pareto plots
CODEC = {
    "vanilla": PALETTE["blue"],
    "msssim":  PALETTE["green"],
    "phi":     PALETTE["red"],
}
RATE_CMAP = "viridis"


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif":  ["Times", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "grid.color": "#cccccc",
        "lines.linewidth": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.prop_cycle": cycler(color=PALETTE_CYCLE),
    })


def rate_colors(rates):
    """Return a list of colours for a given sequence of rates, using viridis."""
    import matplotlib
    cmap = matplotlib.colormaps[RATE_CMAP]
    if len(rates) == 1:
        return [cmap(0.5)]
    return [cmap(0.15 + 0.7 * i / (len(rates) - 1)) for i in range(len(rates))]
