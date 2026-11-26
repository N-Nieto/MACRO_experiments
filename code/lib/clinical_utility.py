"""
Threshold-dependent evaluation: operating points, decision curves and the
classification of patient subgroups (Reviewer 3, comment 4).

Conventions: a patient is classified as Expired when the predicted
probability is above the threshold (prob > threshold), as in
lib.ml_utils.compute_results; the decision curves count a patient as treated
when prob >= threshold, as in the decision curve analysis of the manuscript.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of the proportion k / n (NaN if n = 0)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def operating_point(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """
    Confusion matrix, sensitivity, specificity, positive and negative
    predictive values (with 95% Wilson intervals) at one threshold.
    """
    y = np.asarray(y).astype(int)
    flagged = np.asarray(prob, dtype=float) > threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    out = {"threshold": float(threshold), "n": len(y), "events": tp + fn, "flagged": tp + fp,
           "TP": tp, "FP": fp, "TN": tn, "FN": fn}
    for name, k, n in [("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
                       ("PPV", tp, tp + fp), ("NPV", tn, tn + fn)]:
        low, high = wilson_interval(k, n)
        out[name] = k / n if n else float("nan")
        out[f"{name}_low"], out[f"{name}_high"] = low, high
    return out


def youden_threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold that maximizes sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y, prob)
    best = int(np.argmax(tpr - fpr))
    # roc_curve flags prob >= threshold; just below it gives the same split with prob > t
    return float(np.nextafter(thresholds[best], -np.inf))


def sensitivity_threshold(y: np.ndarray, prob: np.ndarray, target: float) -> float:
    """Highest threshold (prob > threshold) whose sensitivity is at least ``target``."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    positives = np.sort(prob[y == 1])[::-1]
    # Need at least ceil(target * n_pos) positives above the threshold
    k = int(np.ceil(target * len(positives)))
    if k == 0:
        return float(positives.max())
    return float(np.nextafter(positives[k - 1], -np.inf))


# Thresholds selected in the development cohort (CULPRIT-SHOCK out-of-fold
# predictions) and applied unchanged to eICU
THRESHOLD_RULES = ["default (0.5)", "max. Youden", "80% sensitivity", "90% sensitivity"]


def development_thresholds(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Threshold of every rule of THRESHOLD_RULES."""
    return dict(zip(THRESHOLD_RULES, [
        0.5, youden_threshold(y, prob), sensitivity_threshold(y, prob, 0.8), sensitivity_threshold(y, prob, 0.9),
    ]))


def eicu_operating_points(predictions: dict[str, pd.DataFrame], models: list[str], outcomes: list[str]) -> pd.DataFrame:
    """
    Operating points in eICU at the thresholds selected in CULPRIT-SHOCK, for
    the predictions of lib.prediction_sources.load_predictions ("<model>" for
    the CV predictions, "<model> (eICU, <outcome>)" for eICU). One row per
    model, eICU outcome and threshold rule, with the sensitivity and
    specificity of the same threshold in CULPRIT-SHOCK.
    """
    rows = []
    for model in models:
        if model not in predictions:
            continue
        dev = predictions[model]
        y_dev, prob_dev = dev["y"].to_numpy(), dev["prediction"].to_numpy()
        for outcome in outcomes:
            ext = predictions.get(f"{model} (eICU, {outcome})")
            if ext is None:
                continue
            for rule, t in development_thresholds(y_dev, prob_dev).items():
                development = operating_point(y_dev, prob_dev, t)
                validation = operating_point(ext["y"].to_numpy(), ext["prediction"].to_numpy(), t)
                rows.append({
                    "model": model, "eICU outcome": outcome, "threshold rule": rule, **validation,
                    "CULPRIT sensitivity": development["sensitivity"],
                    "CULPRIT specificity": development["specificity"],
                })
    return pd.DataFrame(rows)


def net_benefit(y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Net benefit of treating the patients with prob >= threshold."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    n = len(y)
    treated = prob[None, :] >= np.asarray(thresholds)[:, None]
    tp = (treated & (y == 1)).sum(axis=1)
    fp = (treated & (y == 0)).sum(axis=1)
    return tp / n - fp / n * thresholds / (1 - thresholds)


def treat_all_net_benefit(y: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Net benefit of treating every patient."""
    prevalence = float(np.mean(y))
    return prevalence - (1 - prevalence) * thresholds / (1 - thresholds)


def subgroup_flag_rates(long: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """
    For cross-validated predictions (columns repetition, prediction, y and
    early, 1 for patients who died on the admission day), per repetition:
    the proportion classified as Expired among early deaths, later deaths,
    all deaths and survivors (false-positive rate), and the positive and
    negative predictive values.
    """
    rows = []
    for repetition, d in long.groupby("repetition"):
        flagged = d["prediction"].to_numpy() > threshold
        y = d["y"].to_numpy().astype(int)
        early = d["early"].to_numpy().astype(int) == 1
        died = y == 1
        rows.append({
            "repetition": repetition,
            "threshold": threshold,
            "flagged_early_deaths": flagged[early].mean(),
            "flagged_later_deaths": flagged[died & ~early].mean(),
            "flagged_all_deaths": flagged[died].mean(),
            "flagged_survivors": flagged[~died].mean(),
            "PPV": died[flagged].mean() if flagged.any() else np.nan,
            "NPV": (~died[~flagged]).mean() if (~flagged).any() else np.nan,
            "flagged_all": flagged.mean(),
            "n_early_deaths": int(early.sum()),
            "n_later_deaths": int((died & ~early).sum()),
            "n_survivors": int((~died).sum()),
        })
    return pd.DataFrame(rows)
