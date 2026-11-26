# %%
"""
Table of the learning curves (Reviewer 3, comment 6), from the outputs of
1-model_training/<model>_model/<model>_learning_curve.py. Figure:
Supplementary Figure 8 (sup8a.py, sup8b.py).

Output (output/analysis/): learning_curves.md, per model and training
fraction the training patients, events, events per feature and the mean (SD)
over the outer folds of the training and held-out AUC.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.learning_curve import summarize_learning_curve
from lib.paths import OUTPUT_DIR
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)

# %% Load
curves = {}
for model in ["Admission", "Full"]:
    file = OUTPUT_DIR / f"{model}_model" / f"{model}_learning_curve.csv"
    if file.exists():
        curves[model] = pd.read_csv(file)
    else:
        print(f"skipped {model}: missing {file}")
if not curves:
    raise SystemExit("No learning-curve results found")
summary = summarize_learning_curve(pd.concat(curves.values(), ignore_index=True))

# %% Table
lines = [
    "# Learning curves (mean and SD over the outer folds)",
    "",
    "| model | fraction | training patients | events | events per feature | train AUC | held-out AUC | gap |",
    "|---|---|---|---|---|---|---|---|",
]
for _, r in summary.iterrows():
    lines.append(
        f"| {r['model']} | {r['fraction']:.0%} | {r['n_train']:.0f} | {r['n_events']:.0f} | "
        f"{r['events_per_feature']:.1f} | {r['train_AUC_mean']:.3f} ({r['train_AUC_sd']:.3f}) | "
        f"{r['test_AUC_mean']:.3f} ({r['test_AUC_sd']:.3f}) | {r['AUC_gap_mean']:.3f} |"
    )
(save_dir / "learning_curves.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %%
