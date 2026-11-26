"""
Saved predictions of every model, for the analyses that do not refit models
(2-plotting/bootstrap_ci.py, plot_precision_recall.py, plot_eicu_operating_points.py).

    CULPRIT-SHOCK CV  output/<model>_model/<model>_{predictions,y_true,patient_ID}.csv
                      output/scores/<score>_{predictions,y_true,patient_ID}.csv
                      missing_value_analysis/output/missing_values/{predictions,y_true,patient_ID}_<model>_base_missing.csv
    eICU              output/eICU/<model>_model/<model>_eICU_predictions.csv
                      output/eICU/BOSMAN_eICU_predictions.csv
                      (one entry per eICU label, from the y_<label> columns)

All are returned in the long format of lib.bootstrap (patient_ID, fold,
repetition, prediction, y). Missing inputs are skipped with a message.
"""

from pathlib import Path

import pandas as pd
from lib.bootstrap import read_fold_predictions, single_test_set
from lib.eICU_processing import EICU_OUTCOMES
from lib.experiment_config import OUT_N_SPLITS
from lib.paths import MISSING_VALUES_DIR, OUTPUT_DIR


def cv_files(folder: Path, name: str) -> list[Path]:
    return [folder / f"{name}_{s}.csv" for s in ("predictions", "y_true", "patient_ID")]


def missing_files(model: str) -> list[Path]:
    folder = MISSING_VALUES_DIR
    return [folder / f"{s}_{model}_base_missing.csv" for s in ("predictions", "y_true", "patient_ID")]


CV_SOURCES = {
    "Admission": cv_files(OUTPUT_DIR / "Admission_model", "Admission"),
    "Full": cv_files(OUTPUT_DIR / "Full_model", "Full"),
    "SAPS II": cv_files(OUTPUT_DIR / "scores", "SAPS"),
    "IABP-SHOCK II": cv_files(OUTPUT_DIR / "scores", "IABP"),
    "CLIP": cv_files(OUTPUT_DIR / "scores", "CLIP"),
    "CardShock": cv_files(OUTPUT_DIR / "scores", "CardShock"),
    "Admission (missingness only)": missing_files("Admission"),
    "Full (missingness only)": missing_files("Full"),
}
EICU_FILES = {
    "Admission": OUTPUT_DIR / "eICU" / "Admission_model" / "Admission_eICU_predictions.csv",
    "Full": OUTPUT_DIR / "eICU" / "Full_model" / "Full_eICU_predictions.csv",
    "BOS,MA2": OUTPUT_DIR / "eICU" / "BOSMAN_eICU_predictions.csv",
}
# One entry per model and eICU label, e.g. "Full (eICU, in_hospital_death)"
EICU_SOURCES = {
    f"{model} (eICU, {outcome})": (file, outcome)
    for outcome in EICU_OUTCOMES
    for model, file in EICU_FILES.items()
}


def load_predictions(names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Predictions of the given sources (all of CV_SOURCES and EICU_SOURCES by default)."""
    names = names if names is not None else [*CV_SOURCES, *EICU_SOURCES]
    predictions = {}
    for name in names:
        if name in CV_SOURCES:
            files = CV_SOURCES[name]
            if all(f.exists() for f in files):
                predictions[name] = read_fold_predictions(*files, n_splits=OUT_N_SPLITS)
            else:
                print(f"skipped {name}: missing {[f.name for f in files if not f.exists()]}")
            continue
        file, outcome = EICU_SOURCES[name]
        label = f"y_{outcome}"
        if not file.exists():
            print(f"skipped {name}: missing {file.name}")
            continue
        d = pd.read_csv(file, index_col=0)
        if label not in d:
            print(f"skipped {name}: no {label} column in {file.name} (rerun the eICU scripts)")
            continue
        d = d.dropna(subset=[label])
        predictions[name] = single_test_set(
            d["prediction"].to_numpy(), d[label].astype(int).to_numpy(), d.index.to_numpy()
        )
    return predictions
