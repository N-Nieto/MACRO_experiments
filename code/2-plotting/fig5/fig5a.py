# %%
"""
Figure 5a: waterfall plot of a typical Alive patient correctly classified by
the Admission model (cross-validated SHAP values): the 9 features with the
largest contributions, the other 10 summed in one bar. Same patient selection
and layout as Figure 5b (lib.figure_panels.shap_waterfall): among the
correctly classified Alive patients with the fewest missing values, the one
whose model output is closest to their median. The chosen patient, its
feature values and contributions are printed (for the caption;
single-patient values).

Inputs: output/shap/Admission_model/
Output: output/figures/fig5/fig5a.png
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figure_panels import shap_waterfall
from lib.figures import save
from lib.plot_style import use_style

use_style()
OUTCOME = 0  # 30-day outcome: 0 Alive, 1 Expired
MAX_DISPLAY = 10  # 9 features and one bar for the other 10 (same in Figure 5b)
# %%
fig = shap_waterfall("Admission", OUTCOME, MAX_DISPLAY)
save(fig, "fig5a")

# %%
