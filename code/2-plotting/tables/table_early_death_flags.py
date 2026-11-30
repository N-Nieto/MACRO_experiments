# %%
"""
Classification of the Admission model by patient group (Reviewer 3, comment
4): the share of the patients who died early that the model classifies as
Expired (the "72%" of the manuscript, a sensitivity in that subgroup),
together with the share of survivors classified as Expired (false-positive
rate) and the predictive values. Figure: Supplementary Figure 11 (sup11.py).

    CULPRIT-SHOCK   out-of-fold predictions of the main experiment (10
                    repetitions of 10-fold CV); early deaths: died on the
                    admission day
    eICU            model trained on CULPRIT-SHOCK (Admission_model_on_eicu.py);
                    early deaths: died within 24 h of ICU admission; outcome:
                    death within 30 days of ICU admission

Values: mean over the CV repetitions of the value of the pooled predictions
(CULPRIT-SHOCK) or value in eICU, with 95% CI from a patient-level bootstrap
(lib.bootstrap.bootstrap_subgroup_flags).

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID,severity}.csv
        output/eICU/Admission_model/Admission_eICU_predictions.csv
Outputs (output/tables/, aggregate values only):
    early_death_flags.csv/.md       rates at the 0.5 threshold
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.bootstrap import bootstrap_subgroup_flags
from lib.experiment_config import QUICK, RANDOM_STATE
from lib.paths import TABLES_DIR
from lib.prediction_sources import (
    load_admission_early_deaths,
    load_eicu_admission_early_deaths,
)
from lib.utils import ensure_dir

save_dir = TABLES_DIR
ensure_dir(save_dir)
THRESHOLD = 0.5
n_boot = 200 if QUICK else 2000
COHORTS = {
    "CULPRIT-SHOCK": (load_admission_early_deaths, "on the admission day"),
    "eICU": (load_eicu_admission_early_deaths, "within 24 h of ICU admission"),
}

# %% Rates at the default threshold
tables = []
for cohort, (load, _) in COHORTS.items():
    tables.append(
        bootstrap_subgroup_flags(load(), THRESHOLD, n_boot=n_boot, seed=RANDOM_STATE).assign(cohort=cohort)
    )
rates = pd.concat(tables, ignore_index=True)
rates.to_csv(save_dir / "early_death_flags.csv", index=False)

lines = [
    "# Admission model: classification by patient group",
    "",
    (
        f"Threshold {THRESHOLD} (classified as Expired when the probability is above it). CULPRIT-SHOCK: "
        "out-of-fold predictions, mean over the CV repetitions; eICU: model trained on CULPRIT-SHOCK. "
        f"95% CI: patient-level bootstrap ({n_boot} resamples)."
    ),
]
for cohort, (_, early) in COHORTS.items():
    t = rates[rates["cohort"] == cohort].set_index("statistic")
    first = t.iloc[0]
    labels = {
        "flagged_early_deaths": f"Deaths {early} classified as Expired (n = {int(first['n_early_deaths'])})",
        "flagged_later_deaths": f"Later deaths (within 30 days) classified as Expired (n = {int(first['n_later_deaths'])})",
        "flagged_all_deaths": "All deaths classified as Expired (sensitivity)",
        "flagged_survivors": f"Survivors classified as Expired, false-positive rate (n = {int(first['n_survivors'])})",
        "PPV": "Patients classified as Expired who died (positive predictive value)",
        "NPV": "Patients classified as Alive who survived (negative predictive value)",
        "flagged_all": "All patients classified as Expired",
    }
    lines += ["", f"## {cohort}", "", "| group | % [95% CI] |", "|---|---|"]
    lines += [
        f"| {label} | {100 * t.loc[col, 'value']:.1f} [{100 * t.loc[col, 'CI_low']:.1f}, "
        f"{100 * t.loc[col, 'CI_high']:.1f}] |"
        for col, label in labels.items()
    ]
(save_dir / "early_death_flags.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %%
