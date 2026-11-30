"""lib.clinical_utility and the average precision of lib.bootstrap."""
import numpy as np
import pandas as pd
import pytest
from lib.bootstrap import (
    _RepetitionAP,
    bootstrap_average_precision,
    bootstrap_subgroup_flags,
    bootstrap_threshold_metrics,
    single_test_set,
)
from lib.clinical_utility import (
    net_benefit,
    operating_point,
    ranges_above_defaults,
    sensitivity_threshold,
    subgroup_flag_rates,
    treat_all_net_benefit,
    youden_threshold,
)
from lib.ml_utils import compute_results, results_to_df
from sklearn.metrics import average_precision_score, roc_curve


def test_operating_point():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    prob = np.array([0.9, 0.6, 0.4, 0.7, 0.2, 0.1, 0.5, 0.5])
    op = operating_point(y, prob, 0.5)  # prob > 0.5: 0.5 is not flagged
    assert (op["TP"], op["FP"], op["TN"], op["FN"]) == (2, 1, 3, 2)
    assert op["sensitivity"] == 0.5 and op["specificity"] == 0.75 and op["PPV"] == pytest.approx(2 / 3)


def _cv_predictions(n=200, repetitions=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.concat([
        pd.DataFrame({"patient_ID": np.arange(n).astype(str), "fold": r, "repetition": r,
                      "prediction": np.clip(0.3 * y + rng.uniform(0, 0.7, n), 0, 1), "y": y})
        for r in range(repetitions)
    ], ignore_index=True)


def test_bootstrap_threshold_metrics_point_matches_compute_results():
    long = _cv_predictions()
    table = bootstrap_threshold_metrics(long, 0.5, n_boot=200).set_index("statistic")
    pooled = pd.concat([
        results_to_df(compute_results(1, "m", d["prediction"].to_numpy(), d["y"].to_numpy(), []))
        for _, d in long.groupby("repetition")
    ]).mean(numeric_only=True)
    for name in ["Balanced ACC", "F1", "Sensitivity", "Specificity"]:
        low, value, high = table.loc[name, ["CI_low", "value", "CI_high"]].to_numpy(dtype=float)
        assert value == pytest.approx(pooled[name])
        assert low <= value <= high
    assert (table["n_patients"] == 200).all()


def test_bootstrap_subgroup_flags_point_matches_subgroup_flag_rates():
    long = _cv_predictions()
    rng = np.random.default_rng(1)
    early = pd.Series((rng.random(200) < 0.3).astype(int), index=np.arange(200).astype(str))
    long["early"] = early.loc[long["patient_ID"]].to_numpy() * long["y"].to_numpy()
    table = bootstrap_subgroup_flags(long, 0.5, n_boot=200).set_index("statistic")
    expected = subgroup_flag_rates(long, 0.5).mean(numeric_only=True)
    for name in ["flagged_early_deaths", "flagged_later_deaths", "flagged_survivors", "PPV", "NPV", "flagged_all"]:
        assert table.loc[name, "value"] == pytest.approx(expected[name])
    assert table["n_early_deaths"].iloc[0] == int(long.drop_duplicates("patient_ID")["early"].sum())


def test_ranges_above_defaults():
    t = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    nb_model = np.array([0.30, 0.25, 0.10, 0.05, 0.02])
    nb_all = np.array([0.35, 0.20, 0.05, 0.10, -0.1])
    assert ranges_above_defaults(t, nb_model, nb_all) == [(0.2, 0.3), (0.5, 0.5)]


def test_threshold_selection():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    prob = np.clip(0.3 * y + rng.random(300) * 0.7, 0, 1)
    t = sensitivity_threshold(y, prob, 0.8)
    assert operating_point(y, prob, t)["sensitivity"] >= 0.8
    assert operating_point(y, prob, np.nextafter(t, 2) + 1e-9)["sensitivity"] < 0.8 + 1 / y.sum()
    fpr, tpr, _ = roc_curve(y, prob)
    op = operating_point(y, prob, youden_threshold(y, prob))
    assert op["sensitivity"] + op["specificity"] - 1 == pytest.approx(np.max(tpr - fpr))


def test_net_benefit():
    y = np.array([1, 0, 1, 0])
    prob = np.array([0.8, 0.6, 0.3, 0.1])
    nb = net_benefit(y, prob, np.array([0.5]))
    assert nb[0] == pytest.approx(1 / 4 - 1 / 4 * 1.0)
    assert treat_all_net_benefit(y, np.array([0.5]))[0] == pytest.approx(0.0)


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 80)
    prob = np.round(rng.random(80), 1)  # with ties
    ap = _RepetitionAP(np.arange(80), prob, y)
    assert ap(np.ones((1, 80)))[0] == pytest.approx(average_precision_score(y, prob))
    weights = rng.integers(0, 3, 80).astype(float)
    assert ap(weights[None, :])[0] == pytest.approx(average_precision_score(y, prob, sample_weight=weights))
    result = bootstrap_average_precision(single_test_set(prob, y, np.arange(80)), n_boot=200)
    assert result["CI_low"] <= result["AP"] <= result["CI_high"]
    assert result["prevalence"] == pytest.approx(y.mean())


def test_subgroup_flag_rates():
    long = pd.DataFrame({
        "repetition": 0,
        "prediction": [0.9, 0.2, 0.7, 0.6, 0.1, 0.3],
        "y": [1, 1, 1, 0, 0, 0],
        "early": [1, 1, 0, 0, 0, 0],
    })
    r = subgroup_flag_rates(long, 0.5).iloc[0]
    assert r["flagged_early_deaths"] == 0.5 and r["flagged_later_deaths"] == 1.0
    assert r["flagged_survivors"] == pytest.approx(1 / 3) and r["PPV"] == pytest.approx(2 / 3)
