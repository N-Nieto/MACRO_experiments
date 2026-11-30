"""
Patient-level bootstrap confidence intervals of the performance metrics of
cross-validated (repeated k-fold) and external-validation predictions.

For repeated k-fold CV, each repetition gives one out-of-fold prediction per
patient. A metric of a model (AUC, average precision, or a metric at a
threshold: balanced accuracy, F1, sensitivity, specificity, predictive values)
is the mean over repetitions of the metric of the pooled out-of-fold
predictions. Bootstrap samples resample patients (with replacement, as many as
in the cohort) and apply the same patient weights to every repetition, so the
interval reflects the uncertainty due to the finite cohort rather than the
fold-to-fold spread. The same seed gives the same resampled patients for every
metric.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def read_fold_predictions(
    pred_file: Path, y_file: Path, id_file: Path, n_splits: int
) -> pd.DataFrame:
    """
    Out-of-fold predictions saved as one column per outer fold (rows padded
    with NaN), as long table: patient_ID, fold, repetition, prediction, y.
    The repetition of fold f is f // n_splits.
    """
    pred = pd.read_csv(pred_file, index_col=0)
    y = pd.read_csv(y_file, index_col=0)
    ids = pd.read_csv(id_file, index_col=0)
    rows = []
    for i_fold, col in enumerate(pred.columns):
        mask = pred[col].notna()
        rows.append(
            pd.DataFrame(
                {
                    "patient_ID": ids.loc[mask, col].astype(str).to_numpy(),
                    "fold": i_fold,
                    "repetition": i_fold // n_splits,
                    "prediction": pred.loc[mask, col].to_numpy(dtype=float),
                    "y": y.loc[mask, col].to_numpy().astype(int),
                }
            )
        )
    long = pd.concat(rows, ignore_index=True)
    duplicated = long.duplicated(["patient_ID", "repetition"])
    if duplicated.any():
        raise ValueError(f"{pred_file}: a patient appears twice in one repetition")
    return long


def single_test_set(prediction: np.ndarray, y: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    """External validation (one prediction per patient) in the same long format."""
    return pd.DataFrame(
        {
            "patient_ID": np.asarray(ids).astype(str),
            "fold": 0,
            "repetition": 0,
            "prediction": np.asarray(prediction, dtype=float),
            "y": np.asarray(y).astype(int),
        }
    )


class _RepetitionAUC:
    """AUC of one repetition for many patient-weight vectors at once."""

    def __init__(self, patient_index: np.ndarray, prediction: np.ndarray, y: np.ndarray):
        values, groups = np.unique(prediction, return_inverse=True)
        self.patient_index = patient_index
        self.positive = y == 1
        # one-hot matrix: prediction -> group of tied predictions (sorted)
        self.groups = np.zeros((len(prediction), len(values)))
        self.groups[np.arange(len(prediction)), groups] = 1.0

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        """weights: (n_samples, n_patients) -> AUC per sample (Mann-Whitney, ties 1/2)."""
        w = weights[:, self.patient_index]
        pos = (w * self.positive) @ self.groups
        neg = (w * ~self.positive) @ self.groups
        neg_below = np.cumsum(neg, axis=1) - neg
        numerator = np.sum(pos * (neg_below + 0.5 * neg), axis=1)
        return numerator / (pos.sum(axis=1) * neg.sum(axis=1))


class _RepetitionAP:
    """
    Average precision (area under the precision-recall curve, as
    sklearn.metrics.average_precision_score) of one repetition for many
    patient-weight vectors at once.
    """

    def __init__(self, patient_index: np.ndarray, prediction: np.ndarray, y: np.ndarray):
        values, groups = np.unique(prediction, return_inverse=True)
        self.patient_index = patient_index
        self.positive = y == 1
        self.groups = np.zeros((len(prediction), len(values)))
        self.groups[np.arange(len(prediction)), groups] = 1.0

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        """weights: (n_samples, n_patients) -> average precision per sample."""
        w = weights[:, self.patient_index]
        # Weighted positives / negatives per group of tied predictions, from the
        # highest prediction down (one threshold per group)
        pos = ((w * self.positive) @ self.groups)[:, ::-1]
        neg = ((w * ~self.positive) @ self.groups)[:, ::-1]
        tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
        flagged = tp + fp
        precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
        return np.sum(pos * precision, axis=1) / tp[:, -1]


def _per_repetition(long: pd.DataFrame, patients: np.ndarray, metric: Callable) -> list:
    """metric(patient_index, rows) of every repetition, rows restricted to the given patients."""
    position = pd.Series(np.arange(len(patients)), index=patients)
    long = long[long["patient_ID"].isin(position.index)]
    return [metric(position.loc[d["patient_ID"]].to_numpy(), d) for _, d in long.groupby("repetition")]


def _auc_function(long: pd.DataFrame, patients: np.ndarray, metric: type = _RepetitionAUC):
    per_repetition = _per_repetition(
        long, patients, lambda index, d: metric(index, d["prediction"].to_numpy(), d["y"].to_numpy())
    )
    return lambda weights: np.mean([value(weights) for value in per_repetition], axis=0)


def _bootstrap_weights(n_patients: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Patient counts of n_boot bootstrap samples, shape (n_boot, n_patients)."""
    return rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=n_boot).astype(float)


def bootstrap_auc(
    long: pd.DataFrame, n_boot: int = 2000, seed: int = 23, alpha: float = 0.05
) -> dict:
    """AUC (mean over repetitions of the pooled out-of-fold AUC) with a percentile CI."""
    patients = np.sort(long["patient_ID"].unique())
    auc = _auc_function(long, patients)
    point = float(auc(np.ones((1, len(patients))))[0])
    boots = auc(_bootstrap_weights(len(patients), n_boot, np.random.default_rng(seed)))
    y = long.drop_duplicates("patient_ID")["y"]
    return {
        "n_patients": len(patients),
        "n_events": int(y.sum()),
        "AUC": point,
        "CI_low": float(np.quantile(boots, alpha / 2)),
        "CI_high": float(np.quantile(boots, 1 - alpha / 2)),
    }


def bootstrap_average_precision(
    long: pd.DataFrame, n_boot: int = 2000, seed: int = 23, alpha: float = 0.05
) -> dict:
    """
    Average precision (precision-recall AUC; mean over repetitions of the
    pooled out-of-fold value) with a patient-level bootstrap percentile CI, as
    bootstrap_auc. The prevalence is the value of a model without skill.
    """
    patients = np.sort(long["patient_ID"].unique())
    ap = _auc_function(long, patients, _RepetitionAP)
    point = float(ap(np.ones((1, len(patients))))[0])
    boots = ap(_bootstrap_weights(len(patients), n_boot, np.random.default_rng(seed)))
    y = long.drop_duplicates("patient_ID")["y"]
    return {
        "n_patients": len(patients),
        "n_events": int(y.sum()),
        "prevalence": float(y.mean()),
        "AP": point,
        "CI_low": float(np.quantile(boots, alpha / 2)),
        "CI_high": float(np.quantile(boots, 1 - alpha / 2)),
    }


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """numerator / denominator, NaN where the denominator is 0."""
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def bootstrap_weighted_sums(
    long: pd.DataFrame,
    columns: list[str],
    statistics: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
    n_boot: int = 2000,
    seed: int = 23,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Statistics computed from patient-weighted sums of per-row values (e.g.
    the cells of a confusion matrix), with a patient-level bootstrap
    percentile CI. In every repetition, the sums of ``columns`` over the
    pooled out-of-fold rows are passed to ``statistics`` (dict column -> sums,
    one value per weight vector), which returns dict name -> values; each
    statistic is averaged over the repetitions. The point estimate uses unit
    weights. Same resampled patients as bootstrap_auc for the same seed.

    Returns one row per statistic: statistic, value, CI_low, CI_high,
    n_patients, n_events.
    """
    patients = np.sort(long["patient_ID"].unique())
    per_repetition = _per_repetition(long, patients, lambda index, d: (index, d[columns].to_numpy(dtype=float)))
    weights = np.vstack([np.ones((1, len(patients))), _bootstrap_weights(len(patients), n_boot, np.random.default_rng(seed))])
    values = [statistics(dict(zip(columns, (weights[:, index] @ x).T))) for index, x in per_repetition]
    y = long.drop_duplicates("patient_ID")["y"]
    rows = []
    for name in values[0]:
        mean = np.mean([v[name] for v in values], axis=0)
        boots = mean[1:][~np.isnan(mean[1:])]
        rows.append({
            "statistic": name,
            "value": float(mean[0]),
            "CI_low": float(np.quantile(boots, alpha / 2)) if len(boots) else np.nan,
            "CI_high": float(np.quantile(boots, 1 - alpha / 2)) if len(boots) else np.nan,
            "n_patients": len(patients),
            "n_events": int(y.sum()),
        })
    return pd.DataFrame(rows)


# Metrics at a threshold, as lib.ml_utils.compute_results (classified as
# Expired when prob > threshold), plus the predictive values
THRESHOLD_METRICS = ["Balanced ACC", "F1", "Sensitivity", "Specificity", "PPV", "NPV"]


def threshold_metrics(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> dict[str, np.ndarray]:
    """THRESHOLD_METRICS from the (weighted) cells of the confusion matrix; NaN when undefined."""
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    return {
        "Balanced ACC": (sensitivity + specificity) / 2,
        "F1": _ratio(2 * tp, 2 * tp + fp + fn),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": _ratio(tp, tp + fp),
        "NPV": _ratio(tn, tn + fn),
    }


def bootstrap_threshold_metrics(
    long: pd.DataFrame, threshold: float = 0.5, n_boot: int = 2000, seed: int = 23, alpha: float = 0.05
) -> pd.DataFrame:
    """
    THRESHOLD_METRICS at a threshold (mean over repetitions of the value of the
    pooled out-of-fold predictions) with patient-level bootstrap percentile
    CIs (bootstrap_weighted_sums).
    """
    flagged = long["prediction"].to_numpy() > threshold
    died = long["y"].to_numpy() == 1
    cells = {"tp": flagged & died, "fp": flagged & ~died, "fn": ~flagged & died, "tn": ~flagged & ~died}
    table = bootstrap_weighted_sums(
        long.assign(**cells), list(cells), lambda s: threshold_metrics(**s), n_boot, seed, alpha
    )
    return table.assign(threshold=threshold)


def bootstrap_subgroup_flags(
    long: pd.DataFrame, threshold: float = 0.5, n_boot: int = 2000, seed: int = 23, alpha: float = 0.05
) -> pd.DataFrame:
    """
    For predictions with the column early (1 for the patients who died early,
    e.g. on the admission day): the proportion classified as Expired (prob >
    threshold) among early deaths, later deaths, all deaths and survivors
    (false-positive rate), the positive and negative predictive values and the
    proportion of all patients classified as Expired, with patient-level
    bootstrap percentile CIs (bootstrap_weighted_sums). The numbers of
    patients per group are in the columns n_early_deaths, n_later_deaths and
    n_survivors.
    """
    flagged = long["prediction"].to_numpy() > threshold
    died = long["y"].to_numpy() == 1
    early = long["early"].to_numpy().astype(int) == 1
    groups = {"early_deaths": early, "later_deaths": died & ~early, "all_deaths": died, "survivors": ~died}
    columns = {f"flagged_{g}": flagged & m for g, m in groups.items()} | groups
    columns |= {"flagged_died": flagged & died, "flagged": flagged, "not_flagged_survived": ~flagged & ~died,
                "not_flagged": ~flagged, "all": np.ones(len(long), dtype=bool)}

    def statistics(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {f"flagged_{g}": _ratio(s[f"flagged_{g}"], s[g]) for g in groups} | {
            "PPV": _ratio(s["flagged_died"], s["flagged"]),
            "NPV": _ratio(s["not_flagged_survived"], s["not_flagged"]),
            "flagged_all": _ratio(s["flagged"], s["all"]),
        }

    table = bootstrap_weighted_sums(long.assign(**columns), list(columns), statistics, n_boot, seed, alpha)
    patients = long.drop_duplicates("patient_ID")
    patient_died, patient_early = patients["y"].to_numpy() == 1, patients["early"].to_numpy().astype(int) == 1
    return table.assign(
        threshold=threshold,
        n_early_deaths=int(patient_early.sum()),
        n_later_deaths=int((patient_died & ~patient_early).sum()),
        n_survivors=int((~patient_died).sum()),
    )


def fold_auc_summary(long: pd.DataFrame) -> dict:
    """Mean and SD of the AUC over the outer test folds (as reported so far)."""
    aucs = np.asarray(
        [
            roc_auc_score(fold["y"], fold["prediction"])
            for _, fold in long.groupby("fold")
            if fold["y"].nunique() == 2
        ]
    )
    sd = float(aucs.std(ddof=1)) if len(aucs) > 1 else float("nan")
    return {"fold_AUC_mean": float(aucs.mean()), "fold_AUC_sd": sd}
