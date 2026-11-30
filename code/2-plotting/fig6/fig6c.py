# %%
"""
Figure 6c: decision curve of the Admission model in eICU (external validation;
model trained on CULPRIT-SHOCK, death within 30 days of ICU admission,
all patients).
Net benefit of treating the patients with a predicted probability at or above
the threshold, against treating all and treating none. Values:
table_eicu_operating_points.py (eicu_net_benefit.csv, decision_curves.md).

Inputs: output/eICU/Admission_model/Admission_eICU_predictions.csv
Output: output/figures/fig6/fig6c.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import decision_curve
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import EICU_FILES, eicu_name, load_predictions

use_style()
MODEL = "Admission"
require(EICU_FILES[MODEL])
name = eicu_name(MODEL)
# %%
fig = decision_curve(load_predictions([name])[name], "Decision Curve Analysis: Admission Model (eICU)")
save(fig, "fig6c")

# %%
