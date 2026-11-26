"""lib.clinical_utility and the average precision of lib.bootstrap."""
import numpy as np
import pandas as pd
import pytest
from lib.bootstrap import _RepetitionAP, bootstrap_average_precision, single_test_set
from lib.clinical_utility import (
    net_benefit,
    operating_point,
    sensitivity_threshold,
    subgroup_flag_rates,
    treat_all_net_benefit,
    wilson_interval,
    youden_threshold,
)
from sklearn.metrics import average_precision_score, roc_curve


def test_operating_point_and_wilson():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    prob = np.array([0.9, 0.6, 0.4, 0.7, 0.2, 0.1, 0.5, 0.5])
    op = operating_point(y, prob, 0.5)  # prob > 0.5: 0.5 is not flagged
    assert (op["TP"], op["FP"], op["TN"], op["FN"]) == (2, 1, 3, 2)
    assert op["sensitivity"] == 0.5 and op["specificity"] == 0.75 and op["PPV"] == pytest.approx(2 / 3)
    low, high = wilson_interval(2, 4)
    assert low < 0.5 < high and wilson_interval(0, 10)[0] == pytest.approx(0, abs=1e-12)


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
