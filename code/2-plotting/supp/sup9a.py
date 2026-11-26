# %%
"""
Supplementary Figure 9a: ROC curve of the Admission model in eICU (in-hospital
death) with the operating points at thresholds selected in CULPRIT-SHOCK
(pooled out-of-fold predictions): 0.5, maximal Youden index, 80% and 90%
sensitivity. Values: table_eicu_operating_points.py.

Inputs: lib/prediction_sources.py (CULPRIT-SHOCK CV and eICU predictions)
Output: output/figures/sup9/sup9a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figure_panels import eicu_operating_points_roc
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import CV_SOURCES, EICU_FILES, load_predictions

use_style()
MODEL = "Admission"
OUTCOME = "in_hospital_death"
require(*CV_SOURCES[MODEL], EICU_FILES[MODEL])
predictions = load_predictions([MODEL, f"{MODEL} (eICU, {OUTCOME})"])
# %%
fig = eicu_operating_points_roc(predictions, MODEL, OUTCOME)
save(fig, "sup9a")

# %%
