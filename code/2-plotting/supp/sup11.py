# %%
"""
Supplementary Figure 11: Admission model in CULPRIT-SHOCK, share of the
patients classified as Expired by group against the threshold: deaths on the
admission day (the "73%" of the manuscript at 0.5), all deaths (sensitivity),
survivors (false-positive rate), and the positive predictive value. Mean over
the CV repetitions (out-of-fold predictions). Values at 0.5:
table_early_death_flags.py.

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID,severity}.csv
Output: output/figures/sup11/sup11.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.clinical_utility import subgroup_flag_rates
from lib.figures import save
from lib.plot_style import use_style
from lib.prediction_sources import load_admission_early_deaths

use_style()
THRESHOLD = 0.5
SHOWN = [
    ("flagged_early_deaths", "Deaths on the admission day classified as Expired"),
    ("flagged_all_deaths", "All deaths classified as Expired (sensitivity)"),
    ("flagged_survivors", "Survivors classified as Expired (false-positive rate)"),
    ("PPV", "Positive predictive value (% of the classified as Expired who died)"),
]
long = load_admission_early_deaths()
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
curves = pd.concat([subgroup_flag_rates(long, t) for t in grid]).groupby("threshold").mean(numeric_only=True)
at_threshold = subgroup_flag_rates(long, THRESHOLD).mean(numeric_only=True)

# %%
fig, ax = plt.subplots(figsize=(14, 10))
for col, label in SHOWN:
    value = 100 * at_threshold[col]
    line, = ax.plot(curves.index, 100 * curves[col], lw=2, label=f"{label}: {value:.0f}% at {THRESHOLD}")
    ax.plot(THRESHOLD, value, marker="o", markersize=10, color=line.get_color())
ax.axvline(THRESHOLD, color="black", linestyle="--", lw=2)
ax.set_xlabel("Threshold Probability")
ax.set_ylabel("Patients classified as Expired (%)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 100)
ax.grid(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12))
save(fig, "sup11")

# %%
