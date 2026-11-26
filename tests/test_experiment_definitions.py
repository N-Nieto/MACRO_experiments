"""Tests for lib.experiment_definitions."""
import pandas as pd
import pytest
from lib import experiment_definitions
from lib.experiment_definitions import get_features, get_important_features, removal_order


def test_legacy_importance_list_is_valid():
    ranked = get_important_features("Admission_less_features")
    assert len(ranked) == 10 and len(set(ranked)) == 10
    assert set(ranked) <= set(get_features("Admission_less_features"))


def test_removal_order_skips_always_available_features():
    admission = get_features("Admission")
    importance = pd.DataFrame({"feature": admission, "mean_abs_shap": range(len(admission))})
    order = removal_order(importance, "Admission")
    assert order[0] == admission[-1]  # largest mean |SHAP| first
    assert "had_dem_age_yr" not in order and "had_dem_male_yn" not in order
    assert len(order) == len(admission) - 2

    full = get_features("24hs")
    order = removal_order(pd.DataFrame({"feature": full, "mean_abs_shap": 1.0}), "Full")
    assert set(order) == set(full) - set(admission)


def test_order_read_from_feature_importance_file(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_definitions, "FEATURE_IMPORTANCE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        get_important_features("Full")
    pd.DataFrame(
        {"feature": ["had_dem_age_yr", "creatine", "pbnp"], "mean_abs_shap": [0.5, 0.1, 0.3]}
    ).to_csv(tmp_path / "Full_feature_importance.csv", index=False)
    assert get_important_features("Full") == ["pbnp", "creatine"]


@pytest.mark.parametrize("func", [get_features, get_important_features])
def test_unknown_experiment_raises(func):
    with pytest.raises(RuntimeError):
        func("does_not_exist")


def test_outdated_importance_file_raises(tmp_path, monkeypatch):
    importance = pd.DataFrame({"feature": ["had_dem_age_yr", "renal_replacement_therapy", "pbnp"],
                               "mean_abs_shap": [0.3, 2.6, 0.2]})
    importance.to_csv(tmp_path / "Full_feature_importance.csv", index=False)
    monkeypatch.setattr(experiment_definitions, "FEATURE_IMPORTANCE_DIR", tmp_path)
    with pytest.raises(ValueError, match="renal_replacement_therapy"):
        get_important_features("Full", ["had_dem_age_yr", "pbnp"])
    assert get_important_features("Full", ["had_dem_age_yr", "renal_replacement_therapy", "pbnp"]) == [
        "renal_replacement_therapy", "pbnp"]
