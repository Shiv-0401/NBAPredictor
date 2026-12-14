"""
chart_style.py

Shared matplotlib style so every generated chart matches the web app's
palette (app/static/css/style.css): cream paper, navy ink, and
red / maple / navy series. Use as:

    with plt.style.context(SITE_STYLE):
        fig, ax = plt.subplots(...)
        ...
"""

import matplotlib

CREAM = "#F6F1E7"
MAPLE = "#D9A66B"
NAVY = "#0E2240"
RED = "#C8102E"
SURFACE = "#FFFFFF"
BORDER = "#E2D9C8"
MUTED = "#5E6472"
PROB_LOW = "#8A94A6"

SITE_STYLE = {
    "figure.facecolor": CREAM,
    "savefig.facecolor": CREAM,
    "axes.facecolor": CREAM,
    "axes.edgecolor": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": BORDER,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=[RED, NAVY, MAPLE, PROB_LOW, MUTED]),
    "text.color": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
    "legend.facecolor": SURFACE,
    "legend.edgecolor": BORDER,
    "legend.labelcolor": NAVY,
    "legend.fontsize": 8,
    "legend.framealpha": 1.0,
}
