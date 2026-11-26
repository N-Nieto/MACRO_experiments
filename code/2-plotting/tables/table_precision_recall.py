# %%
"""
Precision-recall analysis (Reviewer 3, comment 7): average precision
(precision-recall AUC) with a patient-level bootstrap 95% CI, as for the AUC
(lib/bootstrap.py), for every model and score in CULPRIT-SHOCK and in eICU
(every eICU outcome). Figure: Supplementary Figure 12 (sup12a.py, sup12b.py).

Inputs: lib/prediction_sources.py (saved predictions; no model is refitted)
Outputs (output/analysis/, aggregate values only):
    pr_auc.csv/.md      average precision [95% CI] and prevalence (no-skill value)
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.bootstrap import bootstrap_average_precision
from lib.experiment_config import QUICK, RANDOM_STATE
from lib.paths import OUTPUT_DIR
from lib.prediction_sources import load_predictions
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)
n_boot = 200 if QUICK else 2000

predictions = load_predictions()
if not predictions:
    raise SystemExit("No predictions found: run the experiments first")

# %% Average precision with bootstrap CI
rows = []
for name, long in predictions.items():
    result = bootstrap_average_precision(long, n_boot=n_boot, seed=RANDOM_STATE)
    rows.append(
        {
            "model": name,
            "cohort": "eICU" if "(eICU" in name else "CULPRIT-SHOCK (CV)",
            **result,
        }
    )
    print(
        f"{name}: AP {result['AP']:.3f} [{result['CI_low']:.3f}, {result['CI_high']:.3f}], "
        f"prevalence {result['prevalence']:.3f}"
    )
table = pd.DataFrame(rows)
table.to_csv(save_dir / "pr_auc.csv", index=False)
lines = [
    "# Precision-recall AUC (average precision)",
    "",
    f"Patient-level bootstrap ({n_boot} samples); CULPRIT-SHOCK: mean over CV repetitions of the pooled "
    "out-of-fold value. The prevalence is the average precision of a model without skill.",
    "",
    "| cohort | model | patients | events | prevalence | average precision [95% CI] |",
    "|---|---|---|---|---|---|",
] + [
    f"| {r['cohort']} | {r['model']} | {r['n_patients']} | {r['n_events']} | {r['prevalence']:.3f} | "
    f"{r['AP']:.3f} [{r['CI_low']:.3f}, {r['CI_high']:.3f}] |"
    for _, r in table.iterrows()
]
(save_dir / "pr_auc.md").write_text("\n".join(lines) + "\n")
print(f"Saved in {save_dir}")

# %%
