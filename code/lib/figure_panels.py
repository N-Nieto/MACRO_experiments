"""
Panels drawn the same way for several models (one figure script per panel in
code/2-plotting/fig<N>/ and supp/ calls one of these and saves the figure with
lib.figures.save). Style of the first submission (lib.plot_style: call
use_style() first). Every function returns the matplotlib figure.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lib.clinical_utility import eicu_operating_points, treat_all_net_benefit
from lib.experiment_config import RANDOM_STATE
from lib.figures import (
    calibration_by_repetition,
    fold_net_benefit,
    load_shap,
    model_label,
    read_table,
    removal_results,
)
from lib.learning_curve import summarize_learning_curve
from lib.plot_style import OUTCOME_COLORS
from lib.prediction_sources import eicu_name
from matplotlib.cm import ScalarMappable
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

DCA_THRESHOLDS = np.round(np.arange(0.01, 0.99, 0.01), 2)


# %% Calibration (Figure 2c-d)
def calibration(long: pd.DataFrame, n_bins: int = 10):
    """
    Calibration curve of every CV repetition (pooled out-of-fold predictions,
    bins of equal width; black stars) and their mean +- SD per bin.
    """
    curves = calibration_by_repetition(long, n_bins)
    summary = curves.groupby("bin").agg(
        mean_predicted=("mean_predicted", "mean"), fraction=("fraction_positive", "mean"),
        sd=("fraction_positive", "std"),
    )
    fig, ax = plt.subplots(1, 1, figsize=[15, 15])
    for i, (_, rep) in enumerate(curves.groupby("repetition")):
        ax.plot(rep["mean_predicted"], rep["fraction_positive"], label="Repetitions" if i == 0 else None,
                marker="*", alpha=0.2, color="black")
    ax.plot(summary["mean_predicted"], summary["fraction"], label="Mean", marker="o")
    lim = (0, 1)
    # Diagonal line for perfect calibration
    ax.plot(lim, lim, linestyle="--", color="black", label="Perfectly Calibrated")
    sd = summary["sd"].fillna(0)
    ax.fill_between(summary["mean_predicted"], summary["fraction"] - sd, summary["fraction"] + sd, alpha=0.1)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.legend()
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.grid()
    return fig


# %% Missing values (Figure 3)
SCENARIOS = {"direct": "Worst case", "inverse": "Best case", "random": "Random"}
# Model name in the results files
RESULTS_MODEL = {"Admission": "Admission", "Full": "Full Model"}


def missing_values(model: str, metric: str = "Balanced ACC"):
    """
    Metric against the number of features replaced by missing values in the
    three scenarios (seaborn lineplot: mean and 95% CI over the test folds).
    """
    results = []
    for scenario, label in SCENARIOS.items():
        r = removal_results(model, scenario)
        results.append(r[r["Model"] == RESULTS_MODEL[model]].assign(Scenario=label))
    results_mv = pd.concat(results, ignore_index=True)
    n_max = int(results_mv["Number of Removed Features"].max())
    fig, ax = plt.subplots(1, 1, figsize=[20, 10])
    sns.lineplot(data=results_mv, x="Number of Removed Features", y=metric, hue="Scenario", seed=RANDOM_STATE,
                 ax=ax)
    ax.grid()
    ax.set_xlim(0, n_max)
    ax.set_xlabel("Number of removed features")
    ax.set_xticks(np.arange(0, n_max + 1, 1))
    return fig


# %% SHAP (Figure 4, Figure 5, Supplementary Figures 4-5)
def shap_bar(model: str, max_display: int):
    """Mean absolute SHAP value of every feature."""
    explanation, _, _ = load_shap(model)
    shap.plots.bar(explanation, max_display=max_display, show=False)
    return plt.gcf()


def shap_beeswarm(model: str, max_display: int):
    """SHAP value of every patient and feature, colored by the feature value (missing values in gray)."""
    explanation, _, _ = load_shap(model)
    shap.plots.beeswarm(explanation, color_bar=False, max_display=max_display, show=False)
    # Color bar without ticks, as in the first submission (shap's own red-blue map)
    plt.colorbar(ScalarMappable(cmap=shap.plots.colors.red_blue), ax=plt.gca(), location="right",
                 label="Feature value", ticks=[], shrink=0.3)
    return plt.gcf()


def shap_clustering(model: str, max_display: int, cutoff: float = 0.8):
    """Mean absolute SHAP values with the feature-redundancy clustering (shap.utils.hclust)."""
    explanation, X, y = load_shap(model)
    clustering = shap.utils.hclust(X, y)
    shap.plots.bar(explanation, clustering=clustering, clustering_cutoff=cutoff, max_display=max_display, show=False)
    return plt.gcf()


def shap_waterfall(model: str, outcome: int, max_display: int):
    """
    Waterfall plot of a typical patient with the given 30-day outcome (0
    Alive, 1 Expired) that the model classified correctly (SHAP output f(x)
    on the right side of 0): among those patients, the ones with the fewest
    missing feature values, and among them the one whose output is closest to
    their median. The same rule is used for every panel. The max_display - 1
    features with the largest absolute SHAP values are shown; the others are
    summed in one bar ("N other features"). The chosen patient, its feature
    values and its contributions are printed (for the caption; single-patient
    values, keep the log local).
    """
    explanation, X, y = load_shap(model)
    output = np.asarray(explanation.base_values) + np.asarray(explanation.values).sum(axis=1)  # log-odds of death
    correct = np.flatnonzero((y.to_numpy() == outcome) & ((output > 0) == (outcome == 1)))
    n_missing = X.iloc[correct].isna().sum(axis=1).to_numpy()
    candidates = correct[n_missing == n_missing.min()]
    row = int(candidates[np.argmin(np.abs(output[candidates] - np.median(output[candidates])))])
    label = "Expired" if outcome else "Alive"
    print(f"{model} model: {len(correct)} correctly classified {label} patients, {len(candidates)} with "
          f"{n_missing.min()} missing feature values (the fewest)")
    print(f"Chosen: row {row} of the SHAP data (index {X.index[row]}), f(x) = {output[row]:.2f} "
          f"(probability {1 / (1 + np.exp(-output[row])):.2f}), E[f(X)] = {float(np.asarray(explanation.base_values)[row]):.2f}")
    contributions = pd.DataFrame({"value": X.iloc[row], "SHAP": np.asarray(explanation.values)[row]})
    print(contributions.reindex(contributions["SHAP"].abs().sort_values(ascending=False).index).to_string())
    shap.plots.waterfall(explanation[row], max_display=max_display, show=False)
    return plt.gcf()


# %% Decision curves (Figure 6)
def decision_curve(long: pd.DataFrame, title: str):
    """
    Net benefit of the model (prob >= threshold; averaged over the test folds
    for CV predictions), of treating all and of treating none. Shaded: net
    benefit above the better of the two default strategies.
    """
    nb_model = fold_net_benefit(long, DCA_THRESHOLDS)
    # Treat all on the patients of the model (each patient once)
    y_all = long.drop_duplicates("patient_ID")["y"].to_numpy()
    nb_all = treat_all_net_benefit(y_all, DCA_THRESHOLDS)
    nb_none = np.zeros_like(DCA_THRESHOLDS)
    nb_best_benchmark = np.maximum(nb_all, nb_none)

    fig, ax = plt.subplots(figsize=(14, 10))
    # Fill only where the model is better than the benchmark
    ax.fill_between(DCA_THRESHOLDS, nb_model, nb_best_benchmark, where=(nb_model >= nb_best_benchmark),
                    color="blue", alpha=0.3, interpolate=True, label="Net Benefit Improvement")
    ax.plot(DCA_THRESHOLDS, nb_model, "b-", linewidth=2, label="Model (CV averaged)" if long["fold"].nunique() > 1
            else "Model")
    ax.plot(DCA_THRESHOLDS, nb_all, "r--", linewidth=2, label="Treat All")
    ax.plot(DCA_THRESHOLDS, nb_none, "k:", linewidth=2, label="Treat None")
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 0.6)
    fig.tight_layout()
    return fig


# %% eICU operating points (Supplementary Figure 9)
MARKERS = {"default (0.5)": "o", "max. Youden": "s", "80% sensitivity": "^", "90% sensitivity": "D"}


def eicu_operating_points_roc(predictions: dict[str, pd.DataFrame], model: str):
    """eICU ROC curve with the operating points at the thresholds selected in CULPRIT-SHOCK."""
    ext = predictions[eicu_name(model)]
    table = eicu_operating_points(predictions, [model])
    fpr, tpr, _ = roc_curve(ext["y"], ext["prediction"])
    fig, ax = plt.subplots(figsize=(15, 15))
    ax.plot(fpr, tpr, lw=2, label=f"{model_label(model)} (eICU)")
    for color, (_, r) in zip(["C1", "C2", "C3", "C4"], table.iterrows()):
        x, y = 1 - r["specificity"], r["sensitivity"]
        ax.plot(x, y, marker=MARKERS[r["threshold rule"]], markersize=15, color=color, linestyle="none",
                label=f"{r['threshold rule']} (t = {r['threshold']:.2f}): sens. {y:.2f}, spec. {1 - x:.2f}")
    ax.plot([0, 1], [0, 1], "k--", lw=2, label="Chance Level")
    ax.set_title(f"{model_label(model)} in eICU ({len(ext)} patients, {int(ext['y'].sum())} deaths)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.legend(loc="lower right", title="Thresholds selected in CULPRIT-SHOCK")
    ax.grid(True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig


# %% Precision-recall (Supplementary Figure 12)
def precision_recall(predictions: dict[str, pd.DataFrame], names: dict[str, str], title: str):
    """
    Precision-recall curves; names maps the model to its prediction source.
    Dashed: no-skill level (prevalence of the model's patients). Legend: average
    precision with the bootstrap CI of output/tables/pr_auc.csv when present.
    """
    table = read_table("pr_auc.csv")
    table = table.set_index("model") if table is not None else None
    fig, ax = plt.subplots(figsize=(15, 13))
    for color, (model, name) in zip(["C0", "C1", "C2"], names.items()):
        if name not in predictions:
            continue
        long = predictions[name]
        precision, recall, _ = precision_recall_curve(long["y"], long["prediction"])
        prevalence = float(long.drop_duplicates("patient_ID")["y"].mean())
        if table is not None and name in table.index:
            r = table.loc[name]
            value = f"AP = {r['AP']:.2f} [{r['CI_low']:.2f}, {r['CI_high']:.2f}]"
        else:
            ap = np.mean([average_precision_score(d["y"], d["prediction"]) for _, d in long.groupby("repetition")])
            value = f"AP = {ap:.2f}"
        ax.plot(recall, precision, lw=2, color=color, label=f"{model_label(model)} ({value})")
        ax.axhline(prevalence, color=color, lw=2, linestyle="--", label=f"No skill, {model_label(model)} ({prevalence:.2f})")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    ax.grid(True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig


# %% Missing values per patient (Supplementary Figure 2)
def missing_per_patient(X: pd.DataFrame, y: np.ndarray):
    """
    Number of patients by number of missing values, by 30-day outcome. As in
    the first submission, the patients without missing values are not drawn
    (their numbers are printed, for the caption).
    """
    n_missing = pd.Series(X.isna().sum(axis=1).to_numpy())
    outcome = pd.Series(np.where(np.asarray(y) == 1, "Expired", "Alive"))
    counts = pd.crosstab(n_missing, outcome).reindex(columns=list(OUTCOME_COLORS), fill_value=0)
    counts = counts.reindex(range(0, max(int(n_missing.max()), 1) + 1), fill_value=0)
    for name in OUTCOME_COLORS:
        print(f"{name}: {int(counts[name].sum())} patients, {int(counts[name].to_numpy()[0])} without missing values")
    x = np.arange(len(counts))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, counts["Alive"], width, label="Alive", alpha=0.75, edgecolor="black")
    ax.bar(x + width / 2, counts["Expired"], width, label="Expired", alpha=0.75, edgecolor="black")
    ax.set_xlabel("Number of Missing Values")
    ax.set_ylabel("Number of Patients")
    ax.set_xticks(x)
    ax.set_xticklabels(counts.index)
    ax.legend()
    # Patients without missing values not shown
    ax.set_xlim(0.51, len(counts) - 0.5)
    ax.set_ylim(0, 1.1 * max(1, int(counts.iloc[1:].to_numpy().max())))
    ax.grid(axis="y")
    return fig


# %% Learning curves (Supplementary Figure 8)
def learning_curve(curve: pd.DataFrame, model: str):
    """
    AUC on the training subsample (in-sample) and on the held-out fold against
    the number of training patients (mean +- SD over the outer folds), from
    <model>_learning_curve.csv. x tick labels: training patients and, in
    parentheses, events per feature (EPV).
    """
    s = summarize_learning_curve(curve).sort_values("fraction")
    n_features = int(curve["n_features"].iloc[0])
    x = s["n_train"]
    fig, ax = plt.subplots(figsize=(14, 10))
    for metric, label in [("test_AUC", "Held-out fold"), ("train_AUC", "Training (in-sample)")]:
        mean, sd = s[f"{metric}_mean"], s[f"{metric}_sd"].fillna(0)
        line, = ax.plot(x, mean, lw=2, marker="o", label=label)
        ax.fill_between(x, mean - sd, (mean + sd).clip(upper=1), color=line.get_color(), alpha=0.1)
    ax.set_xticks(x, [f"{n:.0f}\n({e:.1f})" for n, e in zip(x, s["events_per_feature"])])
    ax.set_title(f"{model_label(model)} ({n_features} features)")
    ax.set_xlabel("Number of training patients (events per feature)")
    ax.set_ylabel("AUC")
    ax.set_ylim(top=1)
    ax.legend(loc="lower right")
    ax.grid(True)
    return fig
