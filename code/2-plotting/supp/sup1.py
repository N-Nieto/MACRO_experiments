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

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import ENDPOINT, model_cohort
from lib.figures import save
from lib.paths import CULPRIT_DIR
from lib.plot_style import OUTCOME_COLORS, use_style

use_style()
cohort = model_cohort(load_CULPRIT_data(CULPRIT_DIR), "Admission")
patient_measures = pd.DataFrame({
    "Age": cohort["had_dem_age_yr"].to_numpy(dtype=float),
    "Sex": cohort["had_dem_male_yn"].map({1: "Male", 0: "Female"}).to_numpy(),
    "30-day outcome": cohort[ENDPOINT].map({0: "Alive", 1: "Expired"}).to_numpy(),
}).dropna()
print(patient_measures["Sex"].value_counts().to_string())
print(patient_measures["30-day outcome"].value_counts().to_string())

# %%
fig, ax = plt.subplots(1, 1, figsize=[10, 7])
sns.swarmplot(patient_measures, y="Age", hue="30-day outcome", x="Sex", order=["Male", "Female"],
              hue_order=list(OUTCOME_COLORS), ax=ax)
save(fig, "sup1")

# %%
