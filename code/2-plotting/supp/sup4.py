# %%
"""
Supplementary Figure 4: redundant-feature clustering of the Admission model.

Mean absolute SHAP values with the hierarchical clustering of the features
(shap.utils.hclust, model-based redundancy); clusters joined below a distance
of 0.8 are drawn.

Inputs: output/shap/Admission_model/
Output: output/figures/sup4/sup4.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import shap_clustering
from lib.figures import save
from lib.plot_style import use_style

use_style()
MAX_DISPLAY = 20  # as in the first submission
CUTOFF = 0.8
# %%
fig = shap_clustering("Admission", MAX_DISPLAY, CUTOFF)
save(fig, "sup4")

# %%
