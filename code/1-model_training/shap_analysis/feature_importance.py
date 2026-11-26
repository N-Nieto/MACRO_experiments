# %%
"""
Feature importance used to order the feature removal of the missing-values
analysis (worst-case and best-case scenarios of <model>_model_experiment.py).

Computed on the whole data, as in the first submission: every patient is
explained by the model of the outer fold where it was a test patient (one
repetition of the stratified 10-fold CV, the same folds, search space and inner
CV as the first repetition of the main experiment), and the importance of a
feature is its mean absolute SHAP value over all patients. The SHAP values are
computed as in shap_analysis/<model>_shap_values.py (interventional TreeExplainer
with the fold's training patients as background).

Run before the main experiments: lib.experiment_definitions.get_important_features
reads the order from these files.

Outputs (output/feature_importance/, aggregate values only):
    <model>_feature_importance.csv   feature, label, mean_abs_shap, rank
"""
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from lib.data_load_utils import load_CULPRIT_data
from lib.experiment_config import (
    INNER_N_SPLITS,
    OUT_N_SPLITS,
    RANDOM_STATE,
    get_model_data,
    get_params_optuna,
    selected_models,
)
from lib.experiment_definitions import FEATURE_IMPORTANCE_DIR, removal_order
from lib.feature_names import feature_label
from lib.ml_utils import get_inner_loop_optuna
from lib.paths import CULPRIT_DIR
from lib.utils import ensure_dir

ensure_dir(FEATURE_IMPORTANCE_DIR)
patient_info = load_CULPRIT_data(CULPRIT_DIR)

# %%
# Both models, or the one in MACRO_MODEL (run_rev2.sh <model>)
for model_name in selected_models():
    X, Y, _ = get_model_data(patient_info, model_name)
    params_optuna = get_params_optuna(model_name)
    # Same folds as the first repetition of the main experiment
    kf_out = RepeatedStratifiedKFold(n_splits=OUT_N_SPLITS, n_repeats=1, random_state=RANDOM_STATE)
    kf_inner = StratifiedKFold(n_splits=INNER_N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    shap_values = np.full(X.shape, np.nan)
    for i_fold, (train_index, test_index) in enumerate(kf_out.split(X, Y)):
        print(f"{model_name} fold {i_fold}")
        model = get_inner_loop_optuna(X.iloc[train_index], Y[train_index], kf_inner, params_optuna)
        explainer = shap.TreeExplainer(model["model"], X.iloc[train_index])
        shap_values[test_index, :] = explainer(X.iloc[test_index]).values

    importance = pd.DataFrame(
        {
            "feature": X.columns,
            "label": [feature_label(f) for f in X.columns],
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance.to_csv(FEATURE_IMPORTANCE_DIR / f"{model_name}_feature_importance.csv", index=False)

    print(importance.to_string(index=False))
    print(f"{model_name} removal order (most important first): {removal_order(importance, model_name)}")

# %%
