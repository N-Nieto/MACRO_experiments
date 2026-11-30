# %%
"""
95% confidence intervals by patient-level bootstrap of the AUC and of the
metrics at the 0.5 threshold, and permutation-test p-values.

Uses only the predictions saved by the other scripts (no model is refitted):
    CULPRIT-SHOCK CV  output/<model>_model/<model>_{predictions,y_true,patient_ID}.csv
                      output/scores/<score>_{predictions,y_true,patient_ID}.csv
                      code/1-model_training/missing_value_analysis/output/missing_values/{predictions,y_true,patient_ID}_<model>_base_missing.csv
    eICU              output/eICU/<model>_model/<model>_eICU_predictions.csv
                      output/eICU/BOSMAN_eICU_predictions.csv
                      (death within 30 days of ICU admission)
    permutation tests output/<model>_model/<model>_permutation_test.csv
Missing inputs are skipped with a message.

Every CV metric is the mean over CV repetitions of the metric of the pooled
out-of-fold predictions; the CI resamples patients (lib/bootstrap.py). The
previous "CIs" of the AUC (mean +/- 1.96 SD over the 100 test folds) are
reported next to it for comparison.

Models are not compared with statistical tests: each model and score is
evaluated in its own cohort (Admission model: all patients; Full model:
patients alive at 24 h; scores: patients in whom they can be calculated).

Outputs (output/tables/, aggregate values only): auc_ci.csv,
threshold_metrics_ci.csv, permutation_pvalues.csv, bootstrap_report.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.bootstrap import (
    bootstrap_auc,
    bootstrap_threshold_metrics,
    fold_auc_summary,
)
from lib.experiment_config import QUICK, RANDOM_STATE
from lib.paths import OUTPUT_DIR, TABLES_DIR
from lib.prediction_sources import load_predictions
from lib.utils import ensure_dir

# %%
n_boot = 200 if QUICK else 2000
save_dir = TABLES_DIR
ensure_dir(save_dir)
THRESHOLD = 0.5

# %% Load predictions (lib/prediction_sources.py)
predictions = load_predictions()

# %% AUC with bootstrap CI
rows = []
for name, long in predictions.items():
    result = {"model": name, **bootstrap_auc(long, n_boot=n_boot, seed=RANDOM_STATE)}
    if long["fold"].nunique() > 1:
        folds = fold_auc_summary(long)
        result.update(
            folds,
            fold_CI_low=folds["fold_AUC_mean"] - 1.96 * folds["fold_AUC_sd"],
            fold_CI_high=folds["fold_AUC_mean"] + 1.96 * folds["fold_AUC_sd"],
            n_repetitions=long["repetition"].nunique(),
        )
    rows.append(result)
    print(
        f"{name}: AUC {result['AUC']:.3f} [{result['CI_low']:.3f}, {result['CI_high']:.3f}]"
    )
auc_ci = pd.DataFrame(rows)

# %% Metrics at the 0.5 threshold with bootstrap CI (same resampled patients)
threshold_ci = pd.concat(
    [
        bootstrap_threshold_metrics(long, THRESHOLD, n_boot=n_boot, seed=RANDOM_STATE).assign(model=name)
        for name, long in predictions.items()
    ],
    ignore_index=True,
)

# %% Permutation tests
rows = []
for model in ["Admission", "Full"]:
    file = OUTPUT_DIR / f"{model}_model" / f"{model}_permutation_test.csv"
    if not file.exists() or model not in predictions:
        print(f"skipped {model} permutation test")
        continue
    permuted = pd.read_csv(file, index_col=0)
    permuted = permuted[permuted["Model"] == model]
    permuted = permuted.drop_duplicates(
        subset=["Fold", "Random Permutation Number"], keep="first"
    )
    null = permuted.groupby("Random Permutation Number")["AUC"].mean().to_numpy()
    observed = fold_auc_summary(predictions[model])["fold_AUC_mean"]
    rows.append(
        {
            "model": model,
            "observed_fold_AUC_mean": observed,
            "n_permutations": len(null),
            "null_AUC_mean": float(np.mean(null)),
            "null_AUC_max": float(np.max(null)),
            "p_value": (1 + int(np.sum(null >= observed))) / (1 + len(null)),
        }
    )
perm = pd.DataFrame(rows)

# %% Saving
auc_ci.to_csv(save_dir / "auc_ci.csv", index=False)
threshold_ci.to_csv(save_dir / "threshold_metrics_ci.csv", index=False)
perm.to_csv(save_dir / "permutation_pvalues.csv", index=False)


lines = [
    "# AUC confidence intervals (patient-level bootstrap)",
    "",
    f"{n_boot} bootstrap samples. CV AUC = mean over repetitions of the pooled out-of-fold AUC.",
    "'fold mean +/- 1.96 SD' is the interval reported so far (spread of the test folds).",
    "",
    "| model | patients | events | AUC [95% CI] | fold mean +/- 1.96 SD |",
    "|---|---|---|---|---|",
]
for _, r in auc_ci.iterrows():
    folds = (
        f"{r['fold_AUC_mean']:.3f} [{r['fold_CI_low']:.3f}, {r['fold_CI_high']:.3f}]"
        if "fold_AUC_mean" in r and pd.notna(r["fold_AUC_mean"])
        else ""
    )
    lines.append(
        f"| {r['model']} | {r['n_patients']} | {r['n_events']} | "
        f"{r['AUC']:.3f} [{r['CI_low']:.3f}, {r['CI_high']:.3f}] | {folds} |"
    )
lines += [
    "",
    f"## Metrics at the {THRESHOLD} threshold [95% CI]",
    "",
    "| model | " + " | ".join(threshold_ci["statistic"].unique()) + " |",
    "|---|" + "---|" * threshold_ci["statistic"].nunique(),
]
for name, t in threshold_ci.groupby("model", sort=False):
    cells = [f"{r['value']:.3f} [{r['CI_low']:.3f}, {r['CI_high']:.3f}]" for _, r in t.iterrows()]
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
if len(perm):
    lines += [
        "",
        "## Permutation tests",
        "",
        "| model | observed | permutations | null mean | null max | p |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in perm.iterrows():
        lines.append(
            f"| {r['model']} | {r['observed_fold_AUC_mean']:.3f} | {r['n_permutations']} | "
            f"{r['null_AUC_mean']:.3f} | {r['null_AUC_max']:.3f} | {r['p_value']:.3f} |"
        )
(save_dir / "bootstrap_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %%
