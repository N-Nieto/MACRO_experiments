# %%
"""
Supplementary Figure 2b: number of missing values per patient in the 24-hour
features of the Full model (patients alive at 24 h), by 30-day outcome.

Inputs: CULPRIT-SHOCK data (lib/paths.CULPRIT_DIR), features of the model
(lib.experiment_config.get_model_data)
Output: output/figures/sup2/sup2b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import get_model_data
from lib.experiment_definitions import get_features
from lib.figure_panels import missing_per_patient
from lib.figures import save
from lib.paths import CULPRIT_DIR
from lib.plot_style import use_style

use_style()
X, y, _ = get_model_data(load_CULPRIT_data(CULPRIT_DIR), "Full")
# 24-hour features only (the admission features are those of Supplementary Figure 2a)
admission = get_features("Admission")
X = X[[f for f in X.columns if f not in admission]]
# %%
fig = missing_per_patient(X, y, f"24-hour features, patients alive at 24 h ({len(y)} patients)")
save(fig, "sup2b")

# %%
