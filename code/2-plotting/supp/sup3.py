# %%
"""
Supplementary Figure 3: IABP-SHOCK II score (as recorded in CULPRIT-SHOCK) and
30-day outcome, in the patients alive at 24 h with a recorded score (the
patients of the score comparison, 1-model_training/scores/). Above each score:
the % of the patients with that score who died.

Inputs: CULPRIT-SHOCK data (lib/paths.CULPRIT_DIR)
Output: output/figures/sup3/sup3.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import ENDPOINT, model_cohort
from lib.figures import PANEL, save
from lib.paths import CULPRIT_DIR
from lib.plot_style import OUTCOME_COLORS, TEXT, clean_axes, use_style

use_style()
SCORE = "had_dem_iabpscore_c"
cohort = model_cohort(load_CULPRIT_data(CULPRIT_DIR), "Full")
data = cohort[[SCORE, ENDPOINT]].dropna()
counts = pd.crosstab(data[SCORE].astype(int), data[ENDPOINT].map({0: "Alive", 1: "Expired"}))
counts = counts.reindex(columns=list(OUTCOME_COLORS), fill_value=0)
counts = counts.reindex(range(int(counts.index.min()), int(counts.index.max()) + 1), fill_value=0)

# %%
width = 0.38
fig, ax = plt.subplots(figsize=(PANEL[0] + 0.6, PANEL[1]))
for j, (outcome, color) in enumerate(OUTCOME_COLORS.items()):
    ax.bar(counts.index + (j - 0.5) * width, counts[outcome], width=width, color=color, edgecolor="white",
           linewidth=1, label=f"{outcome} ({int(counts[outcome].sum())} patients)")
total = counts.sum(axis=1)
for score, n, top, died in zip(counts.index.to_numpy(), total.to_numpy(), counts.max(axis=1).to_numpy(),
                               counts["Expired"].to_numpy()):
    if n:
        ax.text(score, top + 0.02 * counts.to_numpy().max(), f"{100 * died / n:.0f}%", ha="center", va="bottom",
                fontsize=7.5, color=TEXT)
ax.set_xticks(counts.index)
ax.set_xlabel("IABP-SHOCK II score")
ax.set_ylabel("Number of patients")
ax.set_ylim(0, counts.to_numpy().max() * 1.15)
ax.set_title(f"Patients alive at 24 h with the score ({len(data)}); above the bars: % died")
clean_axes(ax)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", fontsize=8)
print(counts.assign(died_pct=np.round(100 * counts["Expired"] / total.replace(0, np.nan), 1)).to_string())
save(fig, "sup3")

# %%
