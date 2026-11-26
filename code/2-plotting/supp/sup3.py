# %%
"""
Supplementary Figure 3: IABP-SHOCK II score (as recorded in CULPRIT-SHOCK) and
30-day outcome, in the patients alive at 24 h with a recorded score (the
patients of the score comparison, 1-model_training/scores/), as in the first
submission. The number of patients and the % who died per score are printed.

Inputs: CULPRIT-SHOCK data (lib/paths.CULPRIT_DIR)
Output: output/figures/sup3/sup3.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import ENDPOINT, model_cohort
from lib.figures import save
from lib.paths import CULPRIT_DIR
from lib.plot_style import use_style

use_style()
SCORE = "had_dem_iabpscore_c"
cohort = model_cohort(load_CULPRIT_data(CULPRIT_DIR), "Full")
X_IABP_SCORE = cohort[[SCORE, ENDPOINT]].dropna()
X_IABP_SCORE["30-day outcome"] = X_IABP_SCORE[ENDPOINT].map({0: "Alive", 1: "Expired"})
counts = pd.crosstab(X_IABP_SCORE[SCORE].astype(int), X_IABP_SCORE["30-day outcome"])
print(counts.assign(died_pct=np.round(100 * counts["Expired"] / counts.sum(axis=1), 1)).to_string())

# %%
fig, ax = plt.subplots(1, 1, figsize=[10, 7])
sns.histplot(data=X_IABP_SCORE, x=SCORE, hue="30-day outcome", hue_order=["Alive", "Expired"], discrete=True,
             ax=ax)
ax.set_xlabel("IABP-SHOCK II score")
ax.set_title("Data size: " + str(X_IABP_SCORE.shape[0]))
save(fig, "sup3")

# %%
