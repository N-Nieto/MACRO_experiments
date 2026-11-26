# %%
"""
Operating points and net benefit of the models in the eICU cohort
(Reviewer 3, comment 4), from the saved predictions (no model is refitted).
Figures: Supplementary Figures 9 and 10 (sup9a.py, sup9b.py, sup10a-c.py).

Thresholds: the default 0.5 and thresholds selected in the development cohort
(pooled out-of-fold predictions of CULPRIT-SHOCK, all CV repetitions): maximal
Youden index, 80% and 90% sensitivity (lib.clinical_utility.THRESHOLD_RULES).
They are applied unchanged to eICU, so the eICU values show what a user of the
published model would obtain.

Inputs: lib/prediction_sources.py (CULPRIT-SHOCK CV and eICU predictions)
Outputs (output/analysis/, aggregate values only):
    eicu_operating_points.csv/.md   per model, eICU outcome and threshold: confusion
                                    matrix, sensitivity, specificity, PPV and NPV
                                    (95% Wilson intervals), and the values in CULPRIT-SHOCK
    eicu_net_benefit.csv            net benefit in eICU (in-hospital death)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.clinical_utility import (
    eicu_operating_points,
    net_benefit,
    treat_all_net_benefit,
)
from lib.figure_panels import DCA_THRESHOLDS
from lib.paths import OUTPUT_DIR
from lib.prediction_sources import load_predictions
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)

MODELS = ["Admission", "Full"]
# eICU outcomes in the table (main outcome first; Supplementary Table 14)
OUTCOMES = ["in_hospital_death", "in_hospital_death_30d_icu"]
MAIN = OUTCOMES[0]

predictions = load_predictions(
    MODELS + [f"{m} (eICU, {o})" for m in [*MODELS, "BOS,MA2"] for o in OUTCOMES]
)

# %% Operating points
table = eicu_operating_points(predictions, MODELS, OUTCOMES)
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

# %% Net benefit in eICU (each model on its own patients)
rows = []
for model in [*MODELS, "BOS,MA2"]:
    ext = predictions.get(f"{model} (eICU, {MAIN})")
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
print(f"Saved in {save_dir}")

# %%
