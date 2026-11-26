# %%
"""
Supplementary Figure 6: distribution of the admission features in CULPRIT-SHOCK
and eICU (all patients). Box plots for continuous features (log scale
for skewed labs), % positive for binary features; standardized mean
difference below each panel. Values: 0-preprocessing/compare_culprit_eicu.py.

Inputs: CULPRIT-SHOCK data and the preprocessed eICU cohort (lib/cohort_plots.py)
Output: output/figures/sup6/sup6.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.cohort_plots import cohort_figure, load_cohorts
from lib.figures import save
from lib.plot_style import use_style

use_style()
cohorts = load_cohorts()
# %%
fig = cohort_figure(cohorts, "Admission", "Admission features: CULPRIT-SHOCK vs eICU")
save(fig, "sup6")

# %%
