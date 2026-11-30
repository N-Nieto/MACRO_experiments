# %%
"""
Distribution of every model feature in CULPRIT-SHOCK and eICU, as the models
see them (after unit harmonization, BNP -> NT-proBNP and troponin I -> T
proxies), to check that the two cohorts are comparable before validating.

Admission features: all patients of both cohorts. 24 h features: patients
alive after 24 h (cohort of the Full model). Cohorts and panels:
lib/cohort_plots.py; the figures are Supplementary Figures 6 and 7
(2-plotting/supp/sup6.py and sup7.py).

Requires the preprocessed eICU cohort (eICU_extract_CS_patients.py).
Outputs (output/data_checks/, aggregate values only):
    culprit_vs_eicu_features.md   n, % missing, median [IQR] or n (%), and the
        standardized mean difference (SMD) per feature
    features_by_outcome.md        per cohort, median [IQR] or n (%) and missing
        values n (%) for patients alive and dead (CULPRIT-SHOCK: 30-day death;
        eICU: death in hospital within 30 days), for the supplementary tables
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from lib.cohort_comparison import outcome_summary
from lib.cohort_plots import GROUP, MIN_GROUP, comparison, load_cohorts
from lib.paths import OUTPUT_DIR
from lib.utils import ensure_dir

# %%
save_dir = OUTPUT_DIR / "data_checks"
ensure_dir(save_dir)

# %% Data
cohorts = load_cohorts()
labels, in_model = cohorts.labels, cohorts.in_model

# %% Table
tables = []
for name in ["Admission", "Full"]:
    t = comparison(cohorts, name)
    t.insert(0, "cohort", GROUP[name])
    tables.append(t)
table = pd.concat(tables, ignore_index=True)
table.insert(2, "label", table["feature"].map(labels))
table.insert(3, "in model", table["feature"].map(lambda f: "yes" if f in in_model else f"no ({cohorts.excluded[f]})"))
table = table.rename(columns={
    "a_missing_%": "CULPRIT % missing", "a_summary": "CULPRIT", "b_missing_%": "eICU % missing", "b_summary": "eICU",
})


def markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.0f}" if isinstance(v, float) and str(c).endswith("missing") else
                 (f"{v:+.2f}" if c == "SMD" and pd.notna(v) else str(v)) for c, v in r.items()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


n_text = cohorts.n_text
(save_dir / "culprit_vs_eicu_features.md").write_text(
    "# Feature distributions: CULPRIT-SHOCK vs eICU\n\n" + n_text + "\n\n"
    "Binary: n positive (%); continuous: median [Q1, Q3]. SMD: standardized mean difference "
    "(log10 scale for skewed labs); |SMD| > 0.1 is a common threshold for imbalance, > 0.2 notable. "
    "eICU NT-proBNP is converted from BNP and troponin T includes the troponin-I proxy.\n\n"
    + markdown(table) + "\n"
)
print(n_text)
print(table.loc[:, ["feature", "in model", "CULPRIT % missing", "eICU % missing", "SMD"]].to_string())

# %% By outcome (supplementary tables of patient characteristics)
sections = []
for cohort_name, data in (("CULPRIT-SHOCK", cohorts.culprit), ("eICU", cohorts.eicu)):
    for name in ["Admission", "Full"]:
        y = cohorts.outcome[cohort_name][name]
        t = outcome_summary(data[name], y, cohorts.features(name), MIN_GROUP)
        t.insert(1, "label", t["feature"].map(labels))
        t.insert(2, "in model", t["feature"].isin(in_model).map({True: "yes", False: "no"}))
        sections.append(
            f"## {cohort_name}, {'admission' if name == 'Admission' else '24 h'} features ({GROUP[name]}): "
            f"{int((y == 0).sum())} alive, {int((y == 1).sum())} died\n\n" + markdown(t)
        )
(save_dir / "features_by_outcome.md").write_text(
    "# Features by outcome\n\nCULPRIT-SHOCK: 30-day death; eICU: death in hospital within 30 days. "
    "Binary: n positive (%); continuous: median [Q1, Q3]; missing: n (% of the group).\n\n"
    + "\n\n".join(sections) + "\n"
)

print(f"Saved in {save_dir}")
# %%
