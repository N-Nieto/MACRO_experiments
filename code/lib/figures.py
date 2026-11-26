"""
Helpers of the figure scripts (code/2-plotting/fig<N>/ and supp/): output
paths, labels and loaders of the saved results. The figure scripts train no
model; they read the outputs of run_rev2.sh (make_figures.sh runs them all).

Every panel is saved as <OUTPUT_DIR>/figures/<figure>/<panel>.png, e.g.
figures/fig2/fig2a.png or figures/sup2/sup2b.png. Panel names follow the
compiled manuscript (fig<N><letter>) and Supplementary Information (sup<N><letter>).
"""

import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lib.clinical_utility import net_benefit
from lib.paths import OUTPUT_DIR
from lib.utils import ensure_dir
from sklearn.metrics import roc_curve

FIGURES_DIR = OUTPUT_DIR / "figures"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"
# The figures are drawn large with large fonts (lib.plot_style), as in the
# first submission
DPI = 150


def figure_path(panel: str) -> Path:
    """'fig2a' -> figures/fig2/fig2a.png, 'sup1' -> figures/sup1/sup1.png."""
    match = re.fullmatch(r"(fig|sup)(\d+)[a-z]?", panel)
    if match is None:
        raise ValueError(f"Panel names are fig<N>[letter] or sup<N>[letter], got {panel!r}")
    folder = FIGURES_DIR / f"{match.group(1)}{match.group(2)}"
    ensure_dir(folder)
    return folder / f"{panel}.png"


def save(fig, panel: str) -> Path:
    path = figure_path(panel)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
    return path


def require(*files: Path) -> None:
    """Stop with a clear message if an input of the figure is missing."""
    missing = [str(f) for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit("Missing inputs (run the experiments first):\n  " + "\n  ".join(missing))


def model_label(name: str) -> str:
    """Legend label of a model or score."""
    return {"Admission": "Admission model", "Full": "Full model", "BOS,MA2": "BOS,MA$_2$"}.get(name, name)


def read_table(name: str) -> pd.DataFrame | None:
    """A table of output/analysis/ (written by bootstrap_ci.py and the table_*.py scripts), None if absent."""
    file = ANALYSIS_DIR / name
    if not file.exists():
        print(f"{file} not found: labels without confidence intervals (run the table scripts first)")
        return None
    return pd.read_csv(file)


def removal_results(model: str, scenario: str) -> pd.DataFrame:
    """
    Results of the missing-values scenarios (scenario: direct = worst case,
    inverse = best case, random) at the 0.5 threshold, one row per test fold
    and number of removed features.
    """
    file = OUTPUT_DIR / f"{model}_model" / f"{model}_{scenario}_remove.csv"
    require(file)
    results = pd.read_csv(file, index_col=0)
    return results[results["Thresholds"] == 0.5]


# SHAP outputs of shap_analysis/<model>_shap_values.py (values and baseline are
# the mean over the CV repetitions; columns of X are the readable feature names)
SHAP_FILES = {
    "Admission": ("shap_values_Admission", "shap_baselineAdmission", "X_Admission.csv", "Y_Admission.csv"),
    "Full": ("shap_24hs_values", "shap_24hs_baseline", "X_24hs_v2.csv", "Y_24hs.csv"),
}


def load_shap(model: str) -> tuple[shap.Explanation, pd.DataFrame, pd.Series]:
    """Cross-validated SHAP explanation of every patient, the features and the outcome."""
    folder = OUTPUT_DIR / "shap" / f"{model}_model"
    values_file, base_file, x_file, y_file = (folder / name for name in SHAP_FILES[model])
    require(values_file, base_file, x_file, y_file)
    with open(values_file, "rb") as fp:
        values = np.asarray(pickle.load(fp), dtype=float)
    with open(base_file, "rb") as fp:
        base_values = np.asarray(pickle.load(fp), dtype=float)
    X = pd.read_csv(x_file, index_col=0)
    y = pd.read_csv(y_file, index_col=0).iloc[:, 0]
    explanation = shap.Explanation(
        values=values, base_values=base_values, data=X.to_numpy(dtype=float), feature_names=list(X.columns)
    )
    return explanation, X, y


def fold_roc(long: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Mean over the test folds of the ROC curve interpolated on a false-positive-rate grid."""
    curves = []
    for _, fold in long.groupby("fold"):
        if fold["y"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(fold["y"], fold["prediction"])
        curves.append(np.interp(grid, fpr, tpr))
    mean = np.mean(curves, axis=0)
    mean[0] = 0.0
    return mean


def calibration_by_repetition(long: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """
    Calibration curve of every CV repetition (pooled out-of-fold predictions):
    mean predicted probability and observed fraction of deaths per bin of
    equal width, as sklearn.calibration.calibration_curve (strategy
    "uniform"). Empty bins are omitted.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for repetition, d in long.groupby("repetition"):
        prediction, y = d["prediction"].to_numpy(), d["y"].to_numpy()
        bins = np.searchsorted(edges[1:-1], prediction)
        for k in range(n_bins):
            in_bin = bins == k
            if in_bin.any():
                rows.append({"repetition": repetition, "bin": k, "mean_predicted": prediction[in_bin].mean(),
                             "fraction_positive": y[in_bin].mean(), "n": int(in_bin.sum())})
    return pd.DataFrame(rows)


def fold_net_benefit(long: pd.DataFrame, thresholds: np.ndarray) -> np.ndarray:
    """Net benefit of the model (prob >= threshold) in every test fold, averaged over the folds."""
    return np.mean(
        [net_benefit(f["y"].to_numpy(), f["prediction"].to_numpy(), thresholds) for _, f in long.groupby("fold")],
        axis=0,
    )
