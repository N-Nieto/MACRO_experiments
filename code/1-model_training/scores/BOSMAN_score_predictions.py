# %%
"""
BOS,MA2 score in the eICU Cardiac-ICU cohort, evaluated as the Full model:
outcome death in hospital within 30 days of ICU admission
(lib.eICU_processing.EICU_OUTCOME), patients who died within 24 h of ICU
admission excluded (the score uses laboratory values of the first 24 h).

Outputs (output/eICU/):
    BOSMAN_performance_eICU.csv   metrics ("BOSMAN (eICU)")
    BOSMAN_eICU_predictions.csv   prediction and label (y) per patientunitstayid
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.data_load_utils import load_eicu_outcomes
from lib.eICU_processing import EICU_OUTCOME
from lib.ml_utils import compute_results, results_to_df
from lib.paths import DATA_DIR, EICU_PREPROCESSED_DIR, OUTPUT_DIR
from lib.utils import ensure_dir

patient_BOSMAN = pd.read_csv(EICU_PREPROCESSED_DIR / "BOSMAN_info.csv", index_col=0)
patient_BOSMAN = patient_BOSMAN.dropna().set_index("patientunitstayid")

# Cardiac-ICU cohort and its labels (eICU_extract_CS_patients.py): known
# outcome, alive 24 h after ICU admission
outcomes = load_eicu_outcomes(DATA_DIR)
eligible = outcomes[EICU_OUTCOME].notna() & (outcomes["death_within_24h"] != 1)
patients = patient_BOSMAN.index.intersection(outcomes.index[eligible])
print(
    f"BOS,MA2: {len(patients)} patients alive at 24 h with all score components "
    f"({int(outcomes.loc[patients, EICU_OUTCOME].sum())} events)"
)

predictions = pd.DataFrame(
    {
        "prediction": patient_BOSMAN.loc[patients, "BOSMAN_risk"] / 100,
        "y": outcomes.loc[patients, EICU_OUTCOME].astype(int),
    }
)
results_BOSMAN = compute_results(
    1, "BOSMAN (eICU)", predictions["prediction"].to_numpy(), predictions["y"].to_numpy(), []
)
results_BOSMAN = results_to_df(results_BOSMAN)

print(results_BOSMAN)

# Saving (output/eICU/): metrics and per-patient predictions (for bootstrap CIs)
save_dir = OUTPUT_DIR / "eICU"
ensure_dir(save_dir)
results_BOSMAN.to_csv(save_dir / "BOSMAN_performance_eICU.csv")
predictions.rename_axis("patientunitstayid").to_csv(save_dir / "BOSMAN_eICU_predictions.csv")

# %%
