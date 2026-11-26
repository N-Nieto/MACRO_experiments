# %%
"""
Supplementary Figure 10b: decision curve of the Full model in eICU (in-hospital death),
on its own patients. Values: table_eicu_operating_points.py (eicu_net_benefit.csv).

Inputs: lib/prediction_sources.py (eICU predictions)
Output: output/figures/sup10/sup10b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import decision_curve
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import EICU_FILES, load_predictions

use_style()
MODEL = "Full"
OUTCOME = "in_hospital_death"
require(EICU_FILES[MODEL])
name = f"{MODEL} (eICU, {OUTCOME})"
# %%
fig = decision_curve(load_predictions([name])[name], "Decision Curve Analysis: Full Model (eICU)")
save(fig, "sup10b")

# %%
