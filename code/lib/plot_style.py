"""
Style of the figures (code/2-plotting): the style of the figures of the first
submission, i.e. the matplotlib defaults (default color cycle C0, C1, ...,
'b-', 'r--', 'k:' lines, full grid, framed legends) with large fonts, drawn
on large figures.
"""

import matplotlib.pyplot as plt

SMALL_SIZE = 20
MEDIUM_SIZE = 25
BIGGER_SIZE = 30

# Default color cycle of matplotlib (as in the first submission)
COHORT_COLORS = {"CULPRIT-SHOCK": "C0", "eICU": "C1"}
OUTCOME_COLORS = {"Alive": "C0", "Expired": "C1"}


def use_style() -> None:
    """Font sizes of the plotting notebooks of the first submission."""
    plt.rc("font", size=SMALL_SIZE)  # controls default text sizes
    plt.rc("axes", titlesize=BIGGER_SIZE)  # fontsize of the axes title
    plt.rc("axes", labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc("xtick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc("ytick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc("legend", fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc("figure", titlesize=BIGGER_SIZE)  # fontsize of the figure title
