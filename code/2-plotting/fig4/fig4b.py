# %%
"""
Figure 4b: Admission model, SHAP value of every patient and feature, colored by the feature value
(red: high, blue: low, gray: missing).

Cross-validated SHAP values (mean over the CV repetitions of the values from
the outer-fold models, shap_analysis/Admission_shap_values.py).

Inputs: output/shap/Admission_model/
Output: output/figures/fig4/fig4b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import shap_beeswarm
from lib.figures import save
from lib.plot_style import use_style

use_style()
MAX_DISPLAY = 20  # as in the first submission
# %%
fig = shap_beeswarm("Admission", MAX_DISPLAY)
save(fig, "fig4b")

# %%
