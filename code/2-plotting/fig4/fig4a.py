# %%
"""
Figure 4a: Admission model, mean absolute SHAP value of every feature.

Cross-validated SHAP values (mean over the CV repetitions of the values from
the outer-fold models, shap_analysis/Admission_shap_values.py).

Inputs: output/shap/Admission_model/
Output: output/figures/fig4/fig4a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figure_panels import shap_bar
from lib.figures import save

# %%
fig = shap_bar("Admission")
save(fig, "fig4a")

# %%
