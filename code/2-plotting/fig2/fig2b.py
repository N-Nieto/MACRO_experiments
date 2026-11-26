# %%
"""
Figure 2b: random permutation experiment. Balanced accuracy (0.5 threshold)
of every test fold with the true labels (10 folds x 10 repetitions, no feature
removed) and with randomly permuted labels (10 folds x number of
permutations), compared with a Mann-Whitney test as in the first submission.
The permutation-test p-values are in output/analysis/permutation_pvalues.csv
(bootstrap_ci.py).

Inputs: output/<model>_model/<model>_direct_remove.csv and <model>_permutation_test.csv
Output: output/figures/fig2/fig2b.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statannotations.Annotator import Annotator

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.figures import removal_results, require, save
from lib.paths import OUTPUT_DIR
from lib.plot_style import use_style

use_style()
METRIC = "Balanced ACC"
# Model name on the x axis
MODELS = {"Admission": "Admission", "Full": "Full Model"}

# %% Per-fold results
results = []
for model, name in MODELS.items():
    true = removal_results(model, "direct")
    true = true[true["Number of Removed Features"] == 0].assign(Model=name)
    true["Random State"] = False
    file = OUTPUT_DIR / f"{model}_model" / f"{model}_permutation_test.csv"
    require(file)
    permuted = pd.read_csv(file, index_col=0)
    permuted = permuted[(permuted["Thresholds"] == 0.5) & (permuted["Number of Removed Features"] == 0)]
    permuted = permuted.drop_duplicates(subset=["Fold", "Random Permutation Number"], keep="first")
    permuted = permuted.assign(Model=name)
    permuted["Random State"] = True
    results += [true, permuted]
res = pd.concat(results, ignore_index=True)

# %% Figure
fig, ax = plt.subplots(1, 1, figsize=[18, 13])
sns.swarmplot(data=res, x="Model", y=METRIC, order=list(MODELS.values()), dodge=True, hue="Random State",
              hue_order=[False, True], ax=ax)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["True labels", "Randomized labels"])

# Comparisons for the statistical test
box_list = [((name, True), (name, False)) for name in MODELS.values()]
ax.grid(alpha=0.5, axis="y", c="black")
annotator = Annotator(ax, box_list, data=res, x="Model", y=METRIC, order=list(MODELS.values()),
                      hue="Random State", hue_order=[False, True])
annotator.configure(test="Mann-Whitney", text_format="star", loc="outside",
                    pvalue_thresholds=[[1, "ns"], [0.001, "*p<0.001"]])
annotator.apply_and_annotate()
save(fig, "fig2b")

# %%
