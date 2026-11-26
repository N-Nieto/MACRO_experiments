# %%
"""
Classification of the Admission model by patient group in CULPRIT-SHOCK
(Reviewer 3, comment 4): the share of the patients who died on the admission
day that the model classifies as Expired (the "73%" of the manuscript, a
sensitivity in that subgroup), together with the share of survivors classified
as Expired (false-positive rate) and the positive predictive value. Figure:
Supplementary Figure 11 (sup11.py).

Out-of-fold predictions of the main experiment (10 repetitions of 10-fold CV);
values are the mean and SD over the repetitions.

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID,severity}.csv
Outputs (output/analysis/, aggregate values only):
    early_death_flags.csv/.md       rates at the 0.5 threshold
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.clinical_utility import subgroup_flag_rates
from lib.paths import OUTPUT_DIR
from lib.prediction_sources import load_admission_early_deaths
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)
THRESHOLD = 0.5

# %% Rates at the default threshold
rates = subgroup_flag_rates(load_admission_early_deaths(), THRESHOLD)
rates.to_csv(save_dir / "early_death_flags.csv", index=False)
first = rates.iloc[0]
ROWS = [
    (
        "flagged_early_deaths",
        f"Deaths on the admission day classified as Expired (n = {int(first['n_early_deaths'])})",
    ),
    (
        "flagged_later_deaths",
        f"Later deaths (within 30 days) classified as Expired (n = {int(first['n_later_deaths'])})",
    ),
    ("flagged_all_deaths", "All deaths classified as Expired (sensitivity)"),
    (
        "flagged_survivors",
        f"Survivors classified as Expired, false-positive rate (n = {int(first['n_survivors'])})",
    ),
    ("PPV", "Patients classified as Expired who died (positive predictive value)"),
    ("NPV", "Patients classified as Alive who survived (negative predictive value)"),
    ("flagged_all", "All patients classified as Expired"),
]
lines = [
    "# Admission model: classification by patient group (CULPRIT-SHOCK)",
    "",
    f"Out-of-fold predictions, threshold {THRESHOLD} (classified as Expired when the probability is above it). "
    f"Mean (SD) over {len(rates)} CV repetitions.",
    "",
    "| group | % |",
    "|---|---|",
] + [
    f"| {label} | {100 * rates[col].mean():.1f}"
    + (f" ({100 * rates[col].std():.1f})" if len(rates) > 1 else "")
    + " |"
    for col, label in ROWS
]
(save_dir / "early_death_flags.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %%
