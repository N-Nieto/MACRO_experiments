# %%
"""
Operating points and net benefit of the models in the eICU cohort
(Reviewer 3, comment 4), from the saved predictions (no model is refitted).
Outcome: death within 30 days of ICU admission (lib.eICU_processing.EICU_OUTCOME).
Figures: Supplementary Figure 9 (sup9a.py, sup9b.py) and Figure 6c-d (fig6c.py, fig6d.py).

Thresholds: the default 0.5 and thresholds selected in the development cohort
(pooled out-of-fold predictions of CULPRIT-SHOCK, all CV repetitions): maximal
Youden index, 80% and 90% sensitivity (lib.clinical_utility.THRESHOLD_RULES).
They are applied unchanged to eICU, so the eICU values show what a user of the
published model would obtain.

Inputs: lib/prediction_sources.py (CULPRIT-SHOCK CV and eICU predictions)
Outputs (output/tables/, aggregate values only):
    eicu_operating_points.csv/.md   per model and threshold: confusion matrix,
                                    sensitivity, specificity, PPV and NPV (95% CI,
                                    patient-level bootstrap), and the values in CULPRIT-SHOCK
    eicu_net_benefit.csv            net benefit of the Admission and Full models in eICU
    decision_curves.md              thresholds where the net benefit is above both default
                                    strategies (Figure 6: CULPRIT-SHOCK, averaged over the
                                    test folds as fig6a-b, and eICU)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.clinical_utility import (
    eicu_operating_points,
    net_benefit,
    ranges_above_defaults,
    treat_all_net_benefit,
)
from lib.experiment_config import QUICK, RANDOM_STATE
from lib.figure_panels import DCA_THRESHOLDS
from lib.figures import fold_net_benefit
from lib.paths import TABLES_DIR
from lib.prediction_sources import eicu_name, load_predictions
from lib.utils import ensure_dir

save_dir = TABLES_DIR
ensure_dir(save_dir)

MODELS = ["Admission", "Full"]
n_boot = 200 if QUICK else 2000

predictions = load_predictions(MODELS + [eicu_name(m) for m in MODELS])

# %% Operating points
table = eicu_operating_points(predictions, MODELS, n_boot=n_boot, seed=RANDOM_STATE)
if table.empty:
    raise SystemExit(
        "No predictions found: run the main experiments and the eICU scripts first"
    )
table.to_csv(save_dir / "eicu_operating_points.csv", index=False)


def ci(r, name):
    if pd.isna(r[name]):
        return "--"
    return f"{r[name]:.2f} [{r[name + '_low']:.2f}, {r[name + '_high']:.2f}]"


lines = [
    "# Operating points in eICU",
    "",
    "Thresholds selected in CULPRIT-SHOCK (pooled out-of-fold predictions) and applied unchanged to eICU. "
    "Classified as Expired when the predicted probability is above the threshold. "
    f"95% CI: patient-level bootstrap ({n_boot} resamples).",
    "",
    "| model | rule | threshold | patients | events | flagged | sensitivity | specificity | PPV | NPV "
    "| CULPRIT sens. | CULPRIT spec. |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for _, r in table.iterrows():
    lines.append(
        f"| {r['model']} | {r['threshold rule']} | {r['threshold']:.3f} | {r['n']} | "
        f"{r['events']} | {r['flagged']} | {ci(r, 'sensitivity')} | {ci(r, 'specificity')} | {ci(r, 'PPV')} | "
        f"{ci(r, 'NPV')} | {r['CULPRIT sensitivity']:.2f} | {r['CULPRIT specificity']:.2f} |"
    )
(save_dir / "eicu_operating_points.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %% Net benefit in eICU (each model on its own patients)
rows = []
for model in MODELS:
    ext = predictions.get(eicu_name(model))
    if ext is None:
        continue
    y, prob = ext["y"].to_numpy(), ext["prediction"].to_numpy()
    rows.append(
        pd.DataFrame(
            {
                "model": model,
                "threshold": DCA_THRESHOLDS,
                "net_benefit_model": net_benefit(y, prob, DCA_THRESHOLDS),
                "net_benefit_treat_all": treat_all_net_benefit(y, DCA_THRESHOLDS),
                "n": len(y),
                "events": int(np.sum(y)),
            }
        )
    )
pd.concat(rows, ignore_index=True).to_csv(
    save_dir / "eicu_net_benefit.csv", index=False
)

# %% Decision curves of Figure 6 (as lib.figure_panels.decision_curve)
lines = [
    "# Decision curves (Figure 6)",
    "",
    (
        "Threshold probabilities where the net benefit of the model is above treating all and treating none, "
        "and the largest improvement over the better default strategy. CULPRIT-SHOCK: averaged over the test folds."
    ),
    "",
    "| panel | patients | events | above both defaults | largest improvement (threshold) |",
    "|---|---|---|---|---|",
]
for name in [*MODELS, *(eicu_name(m) for m in MODELS)]:
    long = predictions.get(name)
    if long is None:
        continue
    nb_model = fold_net_benefit(long, DCA_THRESHOLDS)
    y = long.drop_duplicates("patient_ID")["y"].to_numpy()
    nb_all = treat_all_net_benefit(y, DCA_THRESHOLDS)
    improvement = nb_model - np.maximum(nb_all, 0)
    best = int(np.argmax(improvement))
    ranges = ", ".join(f"{a:.2f}-{b:.2f}" for a, b in ranges_above_defaults(DCA_THRESHOLDS, nb_model, nb_all))
    lines.append(
        f"| {name if '(eICU)' in name else name + ' (CULPRIT-SHOCK)'} | {len(y)} | {int(y.sum())} | "
        f"{ranges or 'none'} | {improvement[best]:.3f} ({DCA_THRESHOLDS[best]:.2f}) |"
    )
(save_dir / "decision_curves.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"Saved in {save_dir}")

# %%
