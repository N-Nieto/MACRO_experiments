# %%
"""
Figure 3b: impact of missing values on the Full model.

Balanced accuracy (0.5 threshold; mean and 95% CI over the test folds) when
features are replaced by missing values: worst case (in the order of the
feature importance, output/feature_importance/), best case (inverse order)
and random order.

Inputs: output/Full_model/Full_{direct,inverse,random}_remove.csv
Output: output/figures/fig3/fig3b.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import missing_values
from lib.figures import save
from lib.plot_style import use_style

use_style()
METRIC = "Balanced ACC"
# %%
fig = missing_values("Full", METRIC)
save(fig, "fig3b")

# %%
