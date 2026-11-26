# %%
"""
Supplementary Figure 5: redundant-feature clustering of the Full model.

Mean absolute SHAP values with the hierarchical clustering of the features
(shap.utils.hclust, model-based redundancy); clusters joined below a distance
of 0.8 are drawn.

Inputs: output/shap/Full_model/
Output: output/figures/sup5/sup5.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import shap_clustering
from lib.figures import save
from lib.plot_style import use_style

use_style()
MAX_DISPLAY = 35  # as in the first submission
CUTOFF = 0.8
# %%
fig = shap_clustering("Full", MAX_DISPLAY, CUTOFF)
save(fig, "sup5")

# %%
