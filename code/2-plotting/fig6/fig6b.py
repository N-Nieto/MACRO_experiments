# %%
"""
Figure 6b: decision curve of the Full model in CULPRIT-SHOCK.

Net benefit of treating the patients with a predicted probability at or above
the threshold, averaged over the test folds (10 folds x 10 repetitions),
against treating all and treating none.

Inputs: output/Full_model/Full_{predictions,y_true,patient_ID}.csv
Output: output/figures/fig6/fig6b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import decision_curve
from lib.figures import require, save
from lib.plot_style import use_style
from lib.prediction_sources import CV_SOURCES, load_predictions

use_style()
MODEL = "Full"
require(*CV_SOURCES[MODEL])
# %%
fig = decision_curve(load_predictions([MODEL])[MODEL], "Decision Curve Analysis: Full Model (CULPRIT-SHOCK)")
save(fig, "fig6b")

# %%
