# %%
"""
Classification of the Admission model by patient group in CULPRIT-SHOCK
(Reviewer 3, comment 4): the share of the patients who died on the admission
day that the model classifies as Expired (the "73%" of the manuscript, a
sensitivity in that subgroup), together with the share of survivors classified
as Expired (false-positive rate) and the positive predictive value.

Out-of-fold predictions of the main experiment (10 repetitions of 10-fold CV);
values are the mean and SD over the repetitions.

Inputs: output/Admission_model/Admission_{predictions,y_true,patient_ID,severity}.csv
Outputs (output/analysis/, aggregate values only):
    early_death_flags.csv/.md       rates at the 0.5 threshold
    early_death_flags.png/.pdf      rates against the threshold
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.bootstrap import read_fold_predictions
from lib.clinical_utility import subgroup_flag_rates
from lib.experiment_config import OUT_N_SPLITS
from lib.paths import OUTPUT_DIR
from lib.plot_style import SERIES, TEXT_SECONDARY, clean_axes, use_style
from lib.utils import ensure_dir

save_dir = OUTPUT_DIR / "analysis"
ensure_dir(save_dir)
use_style()
THRESHOLD = 0.5

# %% Out-of-fold predictions with the early-death flag (died on the admission day)
folder = OUTPUT_DIR / "Admission_model"
files = [folder / f"Admission_{s}.csv" for s in ("predictions", "y_true", "patient_ID", "severity")]
missing = [f.name for f in files if not f.exists()]
if missing:
    raise SystemExit(f"Missing {missing}: run Admission_model_experiment.py first")
long = read_fold_predictions(*files[:3], n_splits=OUT_N_SPLITS)
pred = pd.read_csv(files[0], index_col=0)
severity = pd.read_csv(files[3], index_col=0)
long["early"] = np.concatenate([severity.loc[pred[c].notna(), c].to_numpy() for c in pred.columns]).astype(int)

# %% Rates at the default threshold
rates = subgroup_flag_rates(long, THRESHOLD)
rates.to_csv(save_dir / "early_death_flags.csv", index=False)
first = rates.iloc[0]
ROWS = [
    ("flagged_early_deaths", f"Deaths on the admission day classified as Expired (n = {int(first['n_early_deaths'])})"),
    ("flagged_later_deaths", f"Later deaths (within 30 days) classified as Expired (n = {int(first['n_later_deaths'])})"),
    ("flagged_all_deaths", "All deaths classified as Expired (sensitivity)"),
    ("flagged_survivors", f"Survivors classified as Expired, false-positive rate (n = {int(first['n_survivors'])})"),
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
    + (f" ({100 * rates[col].std():.1f})" if len(rates) > 1 else "") + " |"
    for col, label in ROWS
]
(save_dir / "early_death_flags.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %% Rates against the threshold
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
curves = pd.concat([subgroup_flag_rates(long, t) for t in grid]).groupby("threshold").mean(numeric_only=True)
SHOWN = [
    ("flagged_early_deaths", "Deaths on admission day classified as Expired"),
    ("flagged_all_deaths", "All deaths classified as Expired (sensitivity)"),
    ("flagged_survivors", "Survivors classified as Expired (false-positive rate)"),
    ("PPV", "Positive predictive value"),
]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for (col, label), color in zip(SHOWN, SERIES):
    value = 100 * rates[col].mean()
    # Value at the default threshold in the legend (the points can be close together)
    ax.plot(curves.index, 100 * curves[col], color=color, linewidth=1.5, label=f"{label}: {value:.0f}% at {THRESHOLD}")
    ax.plot(THRESHOLD, value, marker="o", markersize=6, color=color, markeredgecolor="white", markeredgewidth=1.2)
ax.axvline(THRESHOLD, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
ax.set_xlabel("Threshold probability")
ax.set_ylabel("%")
ax.set_xlim(0, 1)
ax.set_ylim(0, 102)
clean_axes(ax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
n_rep = len(rates)
ax.set_title(f"Admission model, CULPRIT-SHOCK out-of-fold predictions (mean of {n_rep} CV "
             f"repetition{'s' if n_rep > 1 else ''}); dotted line: threshold {THRESHOLD}", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(save_dir / f"early_death_flags.{ext}", dpi=200)
plt.close(fig)
print(f"Saved in {save_dir}")

# %%
