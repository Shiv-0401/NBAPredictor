"""
chart_style.py

Shared matplotlib style so every generated chart matches the web app's
"arena at night" palette (app/static/css/style.css): a navy figure, a
jumbotron-dark plot area, light text, and red / amber / maple series.
Use as:

    with plt.style.context(SITE_STYLE):
        fig, ax = plt.subplots(...)
        ...
"""

import matplotlib

ARENA = "#0B1A33"
ARENA_DARK = "#07111F"
ARENA_RULE = "#1E2C44"
CHALK = "#F3EEE4"
CHALK_MUTED = "#A9B4C8"
RED = "#C8102E"
AMBER = "#FFC845"
MAPLE = "#D9B07A"
SLATE = "#5E6B84"

SITE_STYLE = {
    "figure.facecolor": ARENA,
    "savefig.facecolor": ARENA,
    # The plot area is a dark jumbotron screen: red series keep 3:1 contrast on it.
    "axes.facecolor": ARENA_DARK,
    "axes.edgecolor": CHALK_MUTED,
    "axes.labelcolor": CHALK,
    "axes.titlecolor": CHALK,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": ARENA_RULE,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=[RED, AMBER, MAPLE, CHALK_MUTED, SLATE]),
    "text.color": CHALK,
    "xtick.color": CHALK_MUTED,
    "ytick.color": CHALK_MUTED,
    "xtick.labelcolor": CHALK,
    "ytick.labelcolor": CHALK,
    "legend.facecolor": ARENA,
    "legend.edgecolor": ARENA_RULE,
    "legend.labelcolor": CHALK,
    "legend.fontsize": 8,
    "legend.framealpha": 1.0,
}
