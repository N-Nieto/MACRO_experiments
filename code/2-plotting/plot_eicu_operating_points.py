# %%
"""
Operating points and decision curves of the models in the eICU cohort
(Reviewer 3, comment 4), from the saved predictions (no model is refitted).

Thresholds: the default 0.5 and thresholds selected in the development cohort
(pooled out-of-fold predictions of CULPRIT-SHOCK, all CV repetitions): maximal
Youden index, 80% and 90% sensitivity. They are applied unchanged to eICU, so
the eICU values show what a user of the published model would obtain.

Inputs: lib/prediction_sources.py (CULPRIT-SHOCK CV and eICU predictions)
Outputs (output/analysis/, aggregate values only):
    eicu_operating_points.csv/.md   per model, eICU outcome and threshold: confusion
                                    matrix, sensitivity, specificity, PPV and NPV
                                    (95% Wilson intervals), and the values in CULPRIT-SHOCK
    eicu_operating_points.png/.pdf  eICU ROC curves with the operating points
    eicu_decision_curves.png/.pdf   net benefit in eICU (in-hospital death)
    eicu_net_benefit.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.clinical_utility import (
    net_benefit,
    operating_point,
    sensitivity_threshold,
    treat_all_net_benefit,
    youden_threshold,
)
from lib.paths import OUTPUT_DIR
from lib.plot_style import MODEL_COLORS, REFERENCE, TEXT_SECONDARY, clean_axes, use_style
from lib.prediction_sources import load_predictions
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)
use_style()

MODELS = ["Admission", "Full"]
# eICU outcomes in the table (main outcome first; Supplementary Table 14)
OUTCOMES = ["in_hospital_death", "in_hospital_death_30d_icu"]
MAIN = OUTCOMES[0]
THRESHOLD_NAMES = ["default (0.5)", "max. Youden", "80% sensitivity", "90% sensitivity"]
DCA_THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)

predictions = load_predictions(
    MODELS + [f"{m} (eICU, {o})" for m in [*MODELS, "BOS,MA2"] for o in OUTCOMES]
)

# %% Thresholds from the development cohort
thresholds = {}
for model in MODELS:
    if model not in predictions:
        continue
    dev = predictions[model]
    y, prob = dev["y"].to_numpy(), dev["prediction"].to_numpy()
    thresholds[model] = dict(zip(THRESHOLD_NAMES, [
        0.5, youden_threshold(y, prob), sensitivity_threshold(y, prob, 0.8), sensitivity_threshold(y, prob, 0.9),
    ]))

# %% Operating points
rows = []
for model, model_thresholds in thresholds.items():
    dev = predictions[model]
    for outcome in OUTCOMES:
        name = f"{model} (eICU, {outcome})"
        if name not in predictions:
            continue
        ext = predictions[name]
        for threshold_name, t in model_thresholds.items():
            development = operating_point(dev["y"].to_numpy(), dev["prediction"].to_numpy(), t)
            validation = operating_point(ext["y"].to_numpy(), ext["prediction"].to_numpy(), t)
            rows.append({
                "model": model, "eICU outcome": outcome, "threshold rule": threshold_name, **validation,
                "CULPRIT sensitivity": development["sensitivity"], "CULPRIT specificity": development["specificity"],
            })
table = pd.DataFrame(rows)
if table.empty:
    raise SystemExit("No predictions found: run the main experiments and the eICU scripts first")
table.to_csv(save_dir / "eicu_operating_points.csv", index=False)


def ci(r, name):
    if pd.isna(r[name]):
        return "--"
    return f"{r[name]:.2f} [{r[name + '_low']:.2f}, {r[name + '_high']:.2f}]"


lines = [
    "# Operating points in eICU",
    "",
    "Thresholds selected in CULPRIT-SHOCK (pooled out-of-fold predictions) and applied unchanged to eICU. "
    "Classified as Expired when the predicted probability is above the threshold. 95% Wilson intervals.",
    "",
    "| model | eICU outcome | rule | threshold | patients | events | flagged | sensitivity | specificity | PPV | NPV "
    "| CULPRIT sens. | CULPRIT spec. |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for _, r in table.iterrows():
    lines.append(
        f"| {r['model']} | {r['eICU outcome']} | {r['threshold rule']} | {r['threshold']:.3f} | {r['n']} | "
        f"{r['events']} | {r['flagged']} | {ci(r, 'sensitivity')} | {ci(r, 'specificity')} | {ci(r, 'PPV')} | "
        f"{ci(r, 'NPV')} | {r['CULPRIT sensitivity']:.2f} | {r['CULPRIT specificity']:.2f} |"
    )
(save_dir / "eicu_operating_points.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %% Figure: eICU ROC curves with the operating points
fig, axes = plt.subplots(1, len(thresholds), figsize=(5.2 * len(thresholds), 4.8), squeeze=False)
markers = dict(zip(THRESHOLD_NAMES, ["o", "s", "^", "D"]))
for ax, model in zip(axes[0], thresholds):
    ext = predictions.get(f"{model} (eICU, {MAIN})")
    if ext is None:
        ax.axis("off")
        continue
    fpr, tpr, _ = roc_curve(ext["y"], ext["prediction"])
    color = MODEL_COLORS[model]
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--")
    ax.plot(fpr, tpr, color=color, linewidth=1.5)
    sub = table[(table["model"] == model) & (table["eICU outcome"] == MAIN)]
    for _, r in sub.iterrows():
        x, y = 1 - r["specificity"], r["sensitivity"]
        # Values in the legend (points can be close together)
        ax.plot(x, y, marker=markers[r["threshold rule"]], markersize=7, color=color,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none",
                label=f"{r['threshold rule']}, t = {r['threshold']:.2f}: sens. {y:.2f}, spec. {1 - x:.2f}")
    n, events = len(ext), int(ext["y"].sum())
    ax.set_title(f"{model} model in eICU ({n} patients, {events} deaths)")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    clean_axes(ax)
    ax.legend(loc="lower right", fontsize=7, title="Threshold (from CULPRIT-SHOCK)", title_fontsize=7)
fig.suptitle("Operating points in eICU (in-hospital death) at thresholds selected in CULPRIT-SHOCK",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
for ext_name in ("png", "pdf"):
    fig.savefig(save_dir / f"eicu_operating_points.{ext_name}", dpi=200)
plt.close(fig)

# %% Figure: decision curves in eICU (one panel per model, each on its own patients)
nb_rows = []
panels = [m for m in [*MODELS, "BOS,MA2"] if f"{m} (eICU, {MAIN})" in predictions]
fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.0), squeeze=False, sharey=True)
for ax, model in zip(axes[0], panels):
    ext = predictions[f"{model} (eICU, {MAIN})"]
    y, prob = ext["y"].to_numpy(), ext["prediction"].to_numpy()
    nb_model = net_benefit(y, prob, DCA_THRESHOLDS)
    nb_all = treat_all_net_benefit(y, DCA_THRESHOLDS)
    nb_rows.append(pd.DataFrame({"model": model, "threshold": DCA_THRESHOLDS, "net_benefit_model": nb_model,
                                 "net_benefit_treat_all": nb_all, "n": len(y), "events": int(y.sum())}))
    color = MODEL_COLORS[model]
    best_default = np.maximum(nb_all, 0)
    ax.fill_between(DCA_THRESHOLDS, nb_model, best_default, where=nb_model > best_default, color=color,
                    alpha=0.15, linewidth=0, interpolate=True)
    ax.plot(DCA_THRESHOLDS, nb_all, color=REFERENCE, linewidth=1.2, linestyle="--", label="Treat all")
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1, linestyle=":", label="Treat none")
    ax.plot(DCA_THRESHOLDS, nb_model, color=color, linewidth=1.5,
            label="BOS,MA$_2$" if model == "BOS,MA2" else f"{model} model")
    title = "BOS,MA$_2$" if model == "BOS,MA2" else f"{model} model"
    ax.set_title(f"{title} ({len(y)} patients, {int(y.sum())} deaths)")
    ax.set_xlabel("Threshold probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, max(0.1, float(y.mean()) + 0.05))
    clean_axes(ax)
    ax.legend(loc="upper right", fontsize=7)
axes[0][0].set_ylabel("Net benefit")
fig.suptitle("Decision curves in eICU (in-hospital death). Shaded: net benefit above the better default strategy",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
for ext_name in ("png", "pdf"):
    fig.savefig(save_dir / f"eicu_decision_curves.{ext_name}", dpi=200)
plt.close(fig)
pd.concat(nb_rows, ignore_index=True).to_csv(save_dir / "eicu_net_benefit.csv", index=False)
print(f"Saved in {save_dir}")

# %%
