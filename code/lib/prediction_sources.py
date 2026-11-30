"""
Saved predictions of every model, for the analyses that do not refit models
(2-plotting/bootstrap_ci.py, the table_*.py scripts and the figure scripts).

    CULPRIT-SHOCK CV  output/<model>_model/<model>_{predictions,y_true,patient_ID}.csv
                      output/scores/<score>_{predictions,y_true,patient_ID}.csv
                      missing_value_analysis/output/missing_values/{predictions,y_true,patient_ID}_<model>_base_missing.csv
    eICU              output/eICU/<model>_model/<model>_eICU_predictions.csv
                      output/eICU/BOSMAN_eICU_predictions.csv
                      (named "<model> (eICU)"; label: death within 30 days)

All are returned in the long format of lib.bootstrap (patient_ID, fold,
repetition, prediction, y). Missing inputs are skipped with a message.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lib.bootstrap import read_fold_predictions, single_test_set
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


def eicu_name(model: str) -> str:
    """Name of the eICU predictions of a model ("Admission", "Full", "BOS,MA2")."""
    return f"{model} (eICU)"


EICU_FILES = {
    "Admission": OUTPUT_DIR / "eICU" / "Admission_model" / "Admission_eICU_predictions.csv",
    "Full": OUTPUT_DIR / "eICU" / "Full_model" / "Full_eICU_predictions.csv",
    "BOS,MA2": OUTPUT_DIR / "eICU" / "BOSMAN_eICU_predictions.csv",
}
# Prediction source of a model in eICU, e.g. "Full (eICU)"
EICU_SOURCES = {eicu_name(model): file for model, file in EICU_FILES.items()}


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
        file = EICU_SOURCES[name]
        if not file.exists():
            print(f"skipped {name}: missing {file.name}")
            continue
        d = pd.read_csv(file, index_col=0)
        if "y" not in d:
            print(f"skipped {name}: no y column in {file.name} (rerun the eICU scripts)")
            continue
        predictions[name] = single_test_set(d["prediction"].to_numpy(), d["y"].astype(int).to_numpy(), d.index.to_numpy())
    return predictions


def load_eicu_admission_early_deaths() -> pd.DataFrame:
    """
    Admission-model predictions in eICU (long format, as load_predictions)
    with the column early: 1 for the patients who died within 24 h of ICU
    admission.
    """
    file = EICU_FILES["Admission"]
    if not file.exists():
        raise SystemExit(f"Missing {file}: run Admission_model_on_eicu.py first")
    d = pd.read_csv(file, index_col=0)
    if "death_within_24h" not in d:
        raise SystemExit(f"No death_within_24h column in {file.name}: rerun Admission_model_on_eicu.py")
    long = single_test_set(d["prediction"].to_numpy(), d["y"].astype(int).to_numpy(), d.index.to_numpy())
    long["early"] = d["death_within_24h"].astype(int).to_numpy()
    return long


def load_admission_early_deaths() -> pd.DataFrame:
    """
    Admission-model CV predictions (long format) with the column early: 1 for
    the patients who died on the admission day (Admission_severity.csv).
    """
    folder = OUTPUT_DIR / "Admission_model"
    files = [*cv_files(folder, "Admission"), folder / "Admission_severity.csv"]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {missing}: run Admission_model_experiment.py first")
    long = read_fold_predictions(*files[:3], n_splits=OUT_N_SPLITS)
    # Same rows as read_fold_predictions: the non-missing predictions of each fold column
    pred = pd.read_csv(files[0], index_col=0)
    severity = pd.read_csv(files[3], index_col=0)
    long["early"] = np.concatenate([severity.loc[pred[c].notna(), c].to_numpy() for c in pred.columns]).astype(int)
    return long
