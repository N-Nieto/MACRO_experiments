# %%
"""
Supplementary Figure 1: age of the CULPRIT-SHOCK patients by sex and 30-day
outcome (one dot per patient).

Inputs: CULPRIT-SHOCK data (lib/paths.CULPRIT_DIR)
Output: output/figures/sup1/sup1.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import ENDPOINT, model_cohort
from lib.figures import PANEL, save
from lib.paths import CULPRIT_DIR
from lib.plot_style import OUTCOME_COLORS, clean_axes, use_style

use_style()
cohort = model_cohort(load_CULPRIT_data(CULPRIT_DIR), "Admission")
data = pd.DataFrame({
    "Age (years)": cohort["had_dem_age_yr"].to_numpy(dtype=float),
    "Sex": cohort["had_dem_male_yn"].map({1: "Male", 0: "Female"}).to_numpy(),
    "30-day outcome": cohort[ENDPOINT].map({0: "Alive", 1: "Expired"}).to_numpy(),
}).dropna()
SEXES = ["Male", "Female"]
n_sex = data["Sex"].value_counts()
n_outcome = data["30-day outcome"].value_counts()

# %%
fig, ax = plt.subplots(figsize=(PANEL[0] + 1.6, PANEL[1] + 0.4))
sns.swarmplot(data=data, x="Sex", y="Age (years)", hue="30-day outcome", order=SEXES,
              hue_order=list(OUTCOME_COLORS), palette=OUTCOME_COLORS, dodge=True, size=2.2, ax=ax)
ax.set_xticks(range(len(SEXES)), [f"{s} ({n_sex.get(s, 0)} patients)" for s in SEXES])
ax.set_xlabel("")
clean_axes(ax)
ax.grid(axis="x", visible=False)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, [f"{label} ({n_outcome.get(label, 0)} patients)" for label in labels], title="30-day outcome",
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, title_fontsize=8, markerscale=1.5)
save(fig, "sup1")

# %%
