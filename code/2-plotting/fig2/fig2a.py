# %%
"""
Figure 2a: average ROC curve of the models and the scores in CULPRIT-SHOCK.

The true positive rate of every test fold (10 folds x 10 repetitions) is
interpolated on a common false-positive-rate grid and averaged. Legend: AUC
with the patient-level bootstrap 95% CI of output/analysis/auc_ci.csv
(bootstrap_ci.py), else the AUC of the mean curve.

Inputs: output/<model>_model/ and output/scores/ predictions (lib/prediction_sources.py)
Output: output/figures/fig2/fig2a.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figures import PANEL, fold_roc, model_label, read_table, save
from lib.plot_style import MODEL_COLORS, REFERENCE, clean_axes, use_style
from lib.prediction_sources import load_predictions

use_style()
# Order of the legend; the scores are dashed
MODELS = ["SAPS II", "Admission", "CLIP", "Full"]
SCORES = {"SAPS II", "CLIP"}

predictions = load_predictions(MODELS)
auc_ci = read_table("auc_ci.csv")
auc_ci = auc_ci.set_index("model") if auc_ci is not None else None
grid = np.linspace(0, 1, 101)

# %%
fig, ax = plt.subplots(figsize=PANEL)
ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle=":", label="Chance")
for model in MODELS:
    if model not in predictions:
        continue
    tpr = fold_roc(predictions[model], grid)
    if auc_ci is not None and model in auc_ci.index:
        r = auc_ci.loc[model]
        value = f"AUC {r['AUC']:.2f} [{r['CI_low']:.2f}, {r['CI_high']:.2f}]"
    else:
        value = f"AUC {auc(grid, tpr):.2f}"
    ax.plot(grid, tpr, color=MODEL_COLORS[model], linewidth=1.8,
            linestyle="--" if model in SCORES else "-", label=f"{model_label(model)}: {value}")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
ax.set_aspect("equal")
clean_axes(ax)
# White background: the legend sits in the lower right, below the curves
ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
save(fig, "fig2a")

# %%
