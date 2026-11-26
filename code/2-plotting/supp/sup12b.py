# %%
"""
Supplementary Figure 12b: precision-recall curves in eICU (in-hospital death).
Legend: average precision with the bootstrap 95% CI of
output/analysis/pr_auc.csv (table_precision_recall.py).

Inputs: lib/prediction_sources.py
Output: output/figures/sup12/sup12b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figure_panels import precision_recall
from lib.figures import save
from lib.plot_style import use_style
from lib.prediction_sources import load_predictions

use_style()
OUTCOME = "in_hospital_death"
NAMES = {m: f"{m} (eICU, {OUTCOME})" for m in ["Admission", "Full", "BOS,MA2"]}  # model -> prediction source
predictions = load_predictions(list(NAMES.values()))
# %%
fig = precision_recall(predictions, NAMES, "eICU, in-hospital death")
save(fig, "sup12b")

# %%
