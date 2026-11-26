# %%
"""
Supplementary Figure 7: distribution of the 24-hour features in CULPRIT-SHOCK
and eICU (patients alive at 24 h). Box plots for continuous features (log scale
for skewed labs), % positive for binary features; standardized mean
difference below each panel. Values: 0-preprocessing/compare_culprit_eicu.py.

Inputs: CULPRIT-SHOCK data and the preprocessed eICU cohort (lib/cohort_plots.py)
Output: output/figures/sup7/sup7.png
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
fig = cohort_figure(cohorts, "Full", "24 h features (patients alive at 24 h): CULPRIT-SHOCK vs eICU")
save(fig, "sup7")

# %%
