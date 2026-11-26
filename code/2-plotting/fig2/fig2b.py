# %%
"""
Figure 2b: permutation test. Balanced accuracy (0.5 threshold) of every test
fold with the true labels (10 folds x 10 repetitions) and with randomly
permuted labels (10 folds x 100 permutations).

p-value: (1 + number of permutations whose mean over the folds is at least
the observed mean) / (1 + number of permutations), as in bootstrap_ci.py
(which tests the AUC).

Inputs: output/<model>_model/<model>_direct_remove.csv (true labels, no feature
removed) and <model>_permutation_test.csv
Output: output/figures/fig2/fig2b.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.experiment_config import RANDOM_STATE
from lib.figures import PANEL, removal_results, require, save
from lib.paths import OUTPUT_DIR
from lib.plot_style import REFERENCE, SERIES, TEXT, clean_axes, use_style

use_style()
METRIC = "Balanced ACC"  # or "AUC"
MODELS = ["Admission", "Full"]
GROUPS = {"True labels": SERIES[0], "Permuted labels": REFERENCE}

# %% Per-fold results
values = {}
for model in MODELS:
    true = removal_results(model, "direct")
    true = true[true["Number of Removed Features"] == 0]
    file = OUTPUT_DIR / f"{model}_model" / f"{model}_permutation_test.csv"
    require(file)
    permuted = pd.read_csv(file, index_col=0)
    permuted = permuted[(permuted["Thresholds"] == 0.5) & (permuted["Number of Removed Features"] == 0)]
    permuted = permuted.drop_duplicates(subset=["Fold", "Random Permutation Number"], keep="first")
    null = permuted.groupby("Random Permutation Number")[METRIC].mean().to_numpy()
    observed = true[METRIC].mean()
    values[model] = {
        "True labels": true[METRIC].to_numpy(),
        "Permuted labels": permuted[METRIC].to_numpy(),
        "p": (1 + int(np.sum(null >= observed))) / (1 + len(null)),
        "n_permutations": len(null),
    }

# %% Figure
rng = np.random.default_rng(RANDOM_STATE)
fig, ax = plt.subplots(figsize=PANEL)
for i, model in enumerate(MODELS):
    for j, (group, color) in enumerate(GROUPS.items()):
        x = i + (j - 0.5) * 0.4
        y = values[model][group]
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(y)), y, s=6, color=color, alpha=0.5, linewidth=0,
                   label=group if i == 0 else None, zorder=2)
        ax.boxplot([y], positions=[x], widths=0.3, showfliers=False, zorder=3,
                   medianprops={"color": TEXT, "linewidth": 1.4}, boxprops={"color": TEXT, "linewidth": 0.8},
                   whiskerprops={"color": TEXT, "linewidth": 0.8}, capprops={"color": TEXT, "linewidth": 0.8})
    top = max(values[model]["True labels"].max(), values[model]["Permuted labels"].max())
    p, n = values[model]["p"], values[model]["n_permutations"]
    ax.plot([i - 0.2, i - 0.2, i + 0.2, i + 0.2], [top + 0.01, top + 0.02, top + 0.02, top + 0.01], color=TEXT,
            linewidth=0.8)
    ax.text(i, top + 0.025, f"p = {p:.3f} ({n} permutations)", ha="center", va="bottom", fontsize=7.5)
ax.axhline(0.5, color=REFERENCE, linewidth=1, linestyle=":")
ax.set_xticks(range(len(MODELS)), [f"{m} model" for m in MODELS])
ax.set_xlim(-0.6, len(MODELS) - 0.4)
ax.set_ylabel("Balanced accuracy" if METRIC == "Balanced ACC" else METRIC)
ax.set_ylim(top=ax.get_ylim()[1] + 0.03)
clean_axes(ax)
ax.grid(axis="x", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5, markerscale=2)
save(fig, "fig2b")

# %%
