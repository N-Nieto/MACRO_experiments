# %%
"""
Supplementary Figure 12b: precision-recall curves in eICU (death within 30 days).
Legend: average precision with the bootstrap 95% CI of
output/tables/pr_auc.csv (table_precision_recall.py).

Inputs: lib/prediction_sources.py
Output: output/figures/sup12/sup12b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import precision_recall
from lib.figures import save
from lib.plot_style import use_style
from lib.prediction_sources import eicu_name, load_predictions

use_style()
NAMES = {m: eicu_name(m) for m in ["Admission", "Full", "BOS,MA2"]}  # model -> prediction source
predictions = load_predictions(list(NAMES.values()))
# %%
fig = precision_recall(predictions, NAMES, "eICU, death within 30 days")
save(fig, "sup12b")

# %%
