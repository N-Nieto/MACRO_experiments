# %%
"""
Figure 5b: waterfall plot of an Expired patient correctly classified by the
Admission model (cross-validated SHAP values).

ROW is the patient of the first submission (row of X_Admission.csv); if that
patient is not a correctly classified Expired patient in this run, a random one
is chosen (seed RANDOM_STATE). The chosen row and its feature values are
printed (for the figure caption).

Inputs: output/shap/Admission_model/
Output: output/figures/fig5/fig5b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import shap_waterfall
from lib.figures import save
from lib.plot_style import use_style

use_style()
MAX_DISPLAY = 10  # shap default, as in the first submission
ROW = 122
OUTCOME = 1  # 30-day outcome: 0 Alive, 1 Expired
# %%
fig = shap_waterfall("Admission", OUTCOME, ROW, MAX_DISPLAY)
save(fig, "fig5b")

# %%
