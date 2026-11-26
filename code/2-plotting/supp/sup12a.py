# %%
"""
Supplementary Figure 12a: precision-recall curves in CULPRIT-SHOCK (out-of-fold
predictions of all CV repetitions). Legend: average precision with the
bootstrap 95% CI of output/analysis/pr_auc.csv (table_precision_recall.py).

Inputs: lib/prediction_sources.py
Output: output/figures/sup12/sup12a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figure_panels import precision_recall
from lib.figures import save
from lib.plot_style import use_style
from lib.prediction_sources import load_predictions

use_style()
NAMES = {"Admission": "Admission", "Full": "Full"}  # model -> prediction source
predictions = load_predictions(list(NAMES.values()))
# %%
fig = precision_recall(predictions, NAMES, "CULPRIT-SHOCK, out-of-fold predictions")
save(fig, "sup12a")

# %%
