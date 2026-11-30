"""Output paths of the figure scripts and the eICU operating-point table."""

import numpy as np
import pandas as pd
import pytest
from lib import figures
from lib.bootstrap import single_test_set
from lib.clinical_utility import THRESHOLD_RULES, eicu_operating_points
from lib.figures import figure_path, fold_net_benefit


def test_figure_path(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "FIGURES_DIR", tmp_path)
    assert figure_path("fig2a") == tmp_path / "fig2" / "fig2a.png"
    assert figure_path("sup8b") == tmp_path / "sup8" / "sup8b.png"
    assert figure_path("sup1") == tmp_path / "sup1" / "sup1.png"
    assert (tmp_path / "sup8").is_dir()
    with pytest.raises(ValueError):
        figure_path("Figure 2a")


def test_fold_net_benefit_single_fold_matches_definition():
    long = pd.DataFrame({"fold": 0, "y": [1, 1, 0, 0], "prediction": [0.9, 0.4, 0.6, 0.1], "patient_ID": list("abcd")})
    t = np.array([0.5])
    # Treated (>= 0.5): one death, one survivor
    assert fold_net_benefit(long, t)[0] == pytest.approx(1 / 4 - 1 / 4 * 0.5 / 0.5)


def test_eicu_operating_points_rows():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    long = single_test_set(np.clip(0.3 * y + rng.uniform(0, 0.7, 200), 0, 1), y, np.arange(200))
    predictions = {"Admission": long, "Admission (eICU)": long.iloc[:100]}
    table = eicu_operating_points(predictions, ["Admission", "Full"], n_boot=100)
    assert list(table["threshold rule"]) == THRESHOLD_RULES
    assert (table["n"] == 100).all()
    assert (table["sensitivity_low"] <= table["sensitivity"]).all()
    assert (table["sensitivity"] <= table["sensitivity_high"]).all()
    # The 80% sensitivity threshold reaches 80% in the development predictions
    rule = table["threshold rule"] == "80% sensitivity"
    assert table.loc[rule, "CULPRIT sensitivity"].to_numpy()[0] >= 0.8
