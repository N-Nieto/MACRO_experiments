# %%
"""
Precision-recall analysis (Reviewer 3, comment 7): average precision
(precision-recall AUC) with a patient-level bootstrap 95% CI, as for the AUC
(lib/bootstrap.py), for every model and score in CULPRIT-SHOCK and in eICU
(every eICU outcome), and precision-recall curves of the models.

Inputs: lib/prediction_sources.py (saved predictions; no model is refitted)
Outputs (output/analysis/, aggregate values only):
    pr_auc.csv/.md                    average precision [95% CI] and prevalence (no-skill value)
    precision_recall.png/.pdf         curves: CULPRIT-SHOCK (out-of-fold) and eICU (in-hospital death)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.bootstrap import bootstrap_average_precision
from lib.experiment_config import QUICK, RANDOM_STATE
from lib.paths import OUTPUT_DIR
from lib.plot_style import MODEL_COLORS, clean_axes, use_style
from lib.prediction_sources import load_predictions
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)
use_style()
n_boot = 200 if QUICK else 2000
MAIN = "in_hospital_death"

predictions = load_predictions()
if not predictions:
    raise SystemExit("No predictions found: run the experiments first")

# %% Average precision with bootstrap CI
rows = []
for name, long in predictions.items():
    result = bootstrap_average_precision(long, n_boot=n_boot, seed=RANDOM_STATE)
    rows.append({"model": name, "cohort": "eICU" if "(eICU" in name else "CULPRIT-SHOCK (CV)", **result})
    print(f"{name}: AP {result['AP']:.3f} [{result['CI_low']:.3f}, {result['CI_high']:.3f}], "
          f"prevalence {result['prevalence']:.3f}")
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

# %% Precision-recall curves
panels = [
    ("CULPRIT-SHOCK, out-of-fold predictions (all CV repetitions)", {m: m for m in ["Admission", "Full"]}),
    ("eICU, in-hospital death", {m: f"{m} (eICU, {MAIN})" for m in ["Admission", "Full", "BOS,MA2"]}),
]
ap = table.set_index("model")
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
for ax, (title, names) in zip(axes, panels):
    for model, name in names.items():
        if name not in predictions:
            continue
        long = predictions[name]
        precision, recall, _ = precision_recall_curve(long["y"], long["prediction"])
        color = MODEL_COLORS[model]
        label = "BOS,MA$_2$" if model == "BOS,MA2" else f"{model} model"
        r = ap.loc[name]
        ax.plot(recall, precision, color=color, linewidth=1.5,
                label=f"{label}: AP {r['AP']:.2f} [{r['CI_low']:.2f}, {r['CI_high']:.2f}] "
                f"(no skill {r['prevalence']:.2f}), n = {r['n_patients']}")
        # No-skill line: the prevalence of the patients of this model
        ax.axhline(r["prevalence"], color=color, linewidth=1, linestyle="--", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    clean_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7)
axes[0].set_ylabel("Precision (positive predictive value)")
fig.suptitle("Precision-recall curves. Dashed: no-skill level (prevalence) of each model's patients",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(save_dir / f"precision_recall.{ext}", dpi=200)
plt.close(fig)
print(f"Saved in {save_dir}")

# %%
