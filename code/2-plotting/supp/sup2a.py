# %%
"""
Supplementary Figure 2a: number of missing values per patient in the
Admission-model features (all patients), by 30-day outcome.

Inputs: CULPRIT-SHOCK data (lib/paths.CULPRIT_DIR), features of the model
(lib.experiment_config.get_model_data)
Output: output/figures/sup2/sup2a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import get_model_data
from lib.figure_panels import missing_per_patient
from lib.figures import save
from lib.paths import CULPRIT_DIR
from lib.plot_style import use_style

use_style()
X, y, _ = get_model_data(load_CULPRIT_data(CULPRIT_DIR), "Admission")
# %%
fig = missing_per_patient(X, y, f"Admission features ({len(y)} patients)")
save(fig, "sup2a")

# %%
