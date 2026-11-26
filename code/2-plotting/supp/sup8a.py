# %%
"""
Supplementary Figure 8a: learning curve of the Admission model. AUC on the training
subsample (in-sample) and on the held-out fold against the number of training
patients (mean +- SD over the outer folds of the first CV repetition).
Values: table_learning_curves.py.

Inputs: output/Admission_model/Admission_learning_curve.csv
Output: output/figures/sup8/sup8a.png
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.figure_panels import learning_curve
from lib.figures import require, save
from lib.paths import OUTPUT_DIR
from lib.plot_style import use_style

use_style()
MODEL = "Admission"
file = OUTPUT_DIR / f"{MODEL}_model" / f"{MODEL}_learning_curve.csv"
require(file)
# %%
fig = learning_curve(pd.read_csv(file), MODEL)
save(fig, "sup8a")

# %%
