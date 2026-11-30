# %%
"""
Figure 6d: decision curve of the Full model in eICU (external validation;
model trained on CULPRIT-SHOCK, death within 30 days of ICU admission,
patients alive 24 h after ICU admission).
Net benefit of treating the patients with a predicted probability at or above
the threshold, against treating all and treating none. Values:
table_eicu_operating_points.py (eicu_net_benefit.csv, decision_curves.md).

Inputs: output/eICU/Full_model/Full_eICU_predictions.csv
Output: output/figures/fig6/fig6d.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import decision_curve
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import EICU_FILES, eicu_name, load_predictions

use_style()
MODEL = "Full"
require(EICU_FILES[MODEL])
name = eicu_name(MODEL)
# %%
fig = decision_curve(load_predictions([name])[name], "Decision Curve Analysis: Full Model (eICU)")
save(fig, "fig6d")

# %%
