# %%
"""
Figure 2c: calibration of the Admission model in CULPRIT-SHOCK.

One curve per CV repetition (pooled out-of-fold predictions, 10 bins of equal
width; black stars) and their mean +- SD per bin.

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID}.csv
Output: output/figures/fig2/fig2c.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import calibration
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import CV_SOURCES, load_predictions

use_style()
MODEL = "Admission"
require(*CV_SOURCES[MODEL])
# %%
fig = calibration(load_predictions([MODEL])[MODEL])
save(fig, "fig2c")

# %%
