# %%
"""
Figure 6a: decision curve of the Admission model in CULPRIT-SHOCK.

Net benefit of treating the patients with a predicted probability at or above
the threshold, averaged over the test folds (10 folds x 10 repetitions),
against treating all and treating none.

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID}.csv
Output: output/figures/fig6/fig6a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import decision_curve
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import CV_SOURCES, load_predictions

use_style()
MODEL = "Admission"
require(*CV_SOURCES[MODEL])
# %%
fig = decision_curve(load_predictions([MODEL])[MODEL], "Decision Curve Analysis: Admission Model (CULPRIT-SHOCK)")
save(fig, "fig6a")

# %%
