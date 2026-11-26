# %%
"""
Figure 2a: average ROC curve of the models and the scores in CULPRIT-SHOCK.

The true positive rate of every test fold (10 folds x 10 repetitions) is
interpolated on a common false-positive-rate grid and averaged. The AUC values
(with the bootstrap 95% CI) are in output/analysis/auc_ci.csv (bootstrap_ci.py).

Inputs: output/<model>_model/ and output/scores/ predictions (lib/prediction_sources.py)
Output: output/figures/fig2/fig2a.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figures import fold_roc, save
from lib.plot_style import use_style
from lib.prediction_sources import load_predictions

use_style()
# Source of the predictions and legend label, in the order of the first submission
METHODS = {"SAPS II": "SAPS II", "Admission": "Admission Model", "CLIP": "CLIP", "Full": "Full Model"}

predictions = load_predictions(list(METHODS))
all_fpr = np.linspace(0, 1, 100)

# %%
fig, ax = plt.subplots(figsize=(18, 13))
for method, label in METHODS.items():
    if method not in predictions:
        continue
    # Mean over the test folds of the interpolated TPR
    mean_tpr = fold_roc(predictions[method], all_fpr)
    ax.plot(all_fpr, mean_tpr, lw=2, label=label)

# Chance level
ax.plot([0, 1], [0, 1], "k--", lw=2)
ax.set_xlabel("False Positive Rate (FPR)")
ax.set_ylabel("True Positive Rate (TPR)")
ax.legend(loc="lower right")
ax.grid(True)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
save(fig, "fig2a")

# %%
