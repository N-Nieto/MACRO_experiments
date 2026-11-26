"""
Colors and axis style of the analysis figures (2-plotting/plot_*.py).

Categorical colors in a fixed order, one per entity (validated for color
vision deficiency; contrast against white is below 3:1 for some slots, so
every figure also labels its lines directly and writes a table).
"""

import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4
# One color per model or score in every figure; the benchmark scores are drawn
# with dashed lines (secondary encoding)
MODEL_COLORS = {
    "Admission": SERIES[0], "Full": SERIES[1], "BOS,MA2": SERIES[2], "CLIP": SERIES[2], "SAPS II": SERIES[3],
}
COHORT_COLORS = {"CULPRIT-SHOCK": SERIES[0], "eICU": SERIES[1]}
OUTCOME_COLORS = {"Alive": SERIES[0], "Expired": SERIES[1]}
TEXT, TEXT_SECONDARY, GRID, REFERENCE = "#191919", "#666666", "#e6e6e6", "#8c8c8c"


def use_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TEXT_SECONDARY, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "axes.titlesize": 10,
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def clean_axes(ax) -> None:
    """Recessive grid, no top/right spines."""
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
