"""
Panels drawn the same way for several models (one figure script per panel in
code/2-plotting/fig<N>/ and supp/ calls one of these and saves the figure with lib.figures.save).
Every function returns the matplotlib figure.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lib.clinical_utility import eicu_operating_points, treat_all_net_benefit
from lib.experiment_config import RANDOM_STATE
from lib.figures import (
    PANEL,
    calibration_by_repetition,
    fold_net_benefit,
    load_shap,
    model_label,
    read_table,
    removal_results,
)
from lib.learning_curve import summarize_learning_curve
from lib.plot_style import MODEL_COLORS, OUTCOME_COLORS, REFERENCE, SERIES, TEXT, TEXT_SECONDARY, clean_axes
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

DCA_THRESHOLDS = np.round(np.arange(0.01, 0.99, 0.01), 2)


# %% Calibration (Figure 2c-d)
def calibration(long: pd.DataFrame, model: str, n_bins: int = 10):
    """
    Calibration curve of every CV repetition (pooled out-of-fold predictions,
    bins of equal width) and their mean +- SD per bin.
    """
    curves = calibration_by_repetition(long, n_bins)
    summary = curves.groupby("bin").agg(
        mean_predicted=("mean_predicted", "mean"), fraction=("fraction_positive", "mean"),
        sd=("fraction_positive", "std"), n=("n", "mean"),
    )
    color = MODEL_COLORS[model]
    n_rep = curves["repetition"].nunique()
    fig, ax = plt.subplots(figsize=(PANEL[1] + 0.3, PANEL[1] + 0.3))
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle=":", label="Perfect calibration")
    for i, (_, rep) in enumerate(curves.groupby("repetition")):
        ax.plot(rep["mean_predicted"], rep["fraction_positive"], color=TEXT_SECONDARY, linewidth=0.7, alpha=0.35,
                label=f"Each CV repetition ({n_rep})" if i == 0 else None)
    sd = summary["sd"].fillna(0)
    ax.fill_between(summary["mean_predicted"], (summary["fraction"] - sd).clip(0, 1),
                    (summary["fraction"] + sd).clip(0, 1), color=color, alpha=0.2, linewidth=0, label="Mean ± SD")
    ax.plot(summary["mean_predicted"], summary["fraction"], color=color, linewidth=1.8, marker="o", markersize=5,
            markeredgecolor="white", markeredgewidth=1, label="Mean")
    ax.set_xlabel("Predicted probability of death")
    ax.set_ylabel("Observed fraction of deaths")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"{model_label(model)} ({long['patient_ID'].nunique()} patients, {n_bins} bins)")
    clean_axes(ax)
    ax.legend(loc="upper left", fontsize=7.5)
    return fig


# %% Missing values (Figure 3)
SCENARIOS = {"direct": ("Worst case", SERIES[0]), "inverse": ("Best case", SERIES[1]), "random": ("Random", SERIES[2])}


def missing_values(model: str, metric: str = "Balanced ACC"):
    """Mean +- SD over the test folds of the metric against the number of features replaced by missing values."""
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    n_max = 0
    for scenario, (label, color) in SCENARIOS.items():
        results = removal_results(model, scenario)
        g = results.groupby("Number of Removed Features")[metric]
        mean, sd = g.mean(), g.std().fillna(0)
        n_max = max(n_max, int(mean.index.max()))
        ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(mean.index, mean, color=color, linewidth=1.8, marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.8, label=label)
    ax.axhline(0.5, color=REFERENCE, linewidth=1, linestyle=":")
    ax.text(0.1, 0.505, "chance", color=TEXT_SECONDARY, fontsize=7.5, va="bottom")
    ax.set_xticks(range(n_max + 1))
    ax.set_xlim(-0.3, n_max + 0.3)
    ax.set_xlabel("Number of features replaced by missing values")
    ax.set_ylabel("Balanced accuracy" if metric == "Balanced ACC" else metric)
    ax.set_title(f"{model_label(model)} (mean ± SD over the test folds)")
    clean_axes(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8)
    return fig


# %% SHAP (Figure 4, Figure 5, Supplementary Figures 4-5)
def shap_bar(model: str):
    """Mean absolute SHAP value of every feature."""
    explanation, _, _ = load_shap(model)
    shap.plots.bar(explanation, max_display=explanation.shape[1], show=False)
    return plt.gcf()


def shap_beeswarm(model: str):
    """SHAP value of every patient and feature, colored by the feature value (missing values in gray)."""
    explanation, _, _ = load_shap(model)
    shap.plots.beeswarm(explanation, max_display=explanation.shape[1], show=False)
    return plt.gcf()


def shap_clustering(model: str, max_display: int | None = None, cutoff: float = 0.8):
    """
    Mean absolute SHAP values with the feature-redundancy clustering
    (shap.utils.hclust); max_display None shows every feature.
    """
    explanation, X, y = load_shap(model)
    max_display = max_display or explanation.shape[1]
    clustering = shap.utils.hclust(X, y)
    shap.plots.bar(explanation, clustering=clustering, clustering_cutoff=cutoff, max_display=max_display, show=False)
    return plt.gcf()


def shap_waterfall(model: str, outcome: int, row: int):
    """
    Waterfall plot of one patient with the given 30-day outcome (0 Alive, 1
    Expired) that the model classified correctly (SHAP output f(x) on the
    right side of 0). ``row`` (position in X) is used when it fits, else a
    random such patient (seed RANDOM_STATE) is chosen and printed.
    """
    explanation, X, y = load_shap(model)
    output = np.asarray(explanation.base_values) + np.asarray(explanation.values).sum(axis=1)  # log-odds of death
    correct = np.flatnonzero((y.to_numpy() == outcome) & ((output > 0) == (outcome == 1)))
    if row not in correct:
        chosen = int(np.random.default_rng(RANDOM_STATE).choice(correct))
        print(f"row {row} is not a correctly classified {'Expired' if outcome else 'Alive'} patient; using row {chosen}")
        row = chosen
    print(f"{model} model, row {row} of the SHAP data (index {X.index[row]}): outcome {outcome}, "
          f"f(x) = {output[row]:.2f}, probability {1 / (1 + np.exp(-output[row])):.2f}")
    print(X.iloc[row].to_string())
    shap.plots.waterfall(explanation[row], max_display=explanation.shape[1], show=False)
    return plt.gcf()


# %% Decision curves (Figure 6, Supplementary Figure 10)
def decision_curve(long: pd.DataFrame, model: str, title: str):
    """
    Net benefit of the model (prob >= threshold; averaged over the test folds
    for CV predictions), of treating all and of treating none. Shaded: net
    benefit above the better default strategy.
    """
    nb_model = fold_net_benefit(long, DCA_THRESHOLDS)
    # Treat all on the patients of the model (each patient once)
    first = long.drop_duplicates("patient_ID")
    nb_all = treat_all_net_benefit(first["y"].to_numpy(), DCA_THRESHOLDS)
    best_default = np.maximum(nb_all, 0)
    color = MODEL_COLORS[model]
    fig, ax = plt.subplots(figsize=PANEL)
    ax.fill_between(DCA_THRESHOLDS, nb_model, best_default, where=nb_model > best_default, color=color, alpha=0.2,
                    linewidth=0, interpolate=True, label="Net benefit above the defaults")
    ax.plot(DCA_THRESHOLDS, nb_all, color=REFERENCE, linewidth=1.3, linestyle="--", label="Treat all")
    ax.axhline(0, color=TEXT, linewidth=1, linestyle=":", label="Treat none")
    ax.plot(DCA_THRESHOLDS, nb_model, color=color, linewidth=1.8, label=model_label(model))
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_xlim(0, 1)
    prevalence = float(first["y"].mean())
    ax.set_ylim(-0.1, max(0.1, prevalence + 0.05))
    ax.set_title(f"{title} ({len(first)} patients, {int(first['y'].sum())} deaths)")
    clean_axes(ax)
    ax.legend(loc="upper right", fontsize=7.5)
    return fig


# %% eICU operating points (Supplementary Figure 9)
MARKERS = {"default (0.5)": "o", "max. Youden": "s", "80% sensitivity": "^", "90% sensitivity": "D"}


def eicu_operating_points_roc(predictions: dict[str, pd.DataFrame], model: str, outcome: str):
    """eICU ROC curve with the operating points at the thresholds selected in CULPRIT-SHOCK."""
    ext = predictions[f"{model} (eICU, {outcome})"]
    table = eicu_operating_points(predictions, [model], [outcome])
    fpr, tpr, _ = roc_curve(ext["y"], ext["prediction"])
    color = MODEL_COLORS[model]
    fig, ax = plt.subplots(figsize=(PANEL[1] + 0.6, PANEL[1] + 0.6))
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle=":")
    ax.plot(fpr, tpr, color=color, linewidth=1.8)
    for _, r in table.iterrows():
        x, y = 1 - r["specificity"], r["sensitivity"]
        # Values in the legend (the points can be close together)
        ax.plot(x, y, marker=MARKERS[r["threshold rule"]], markersize=7, color=color, markeredgecolor="white",
                markeredgewidth=1.2, linestyle="none",
                label=f"{r['threshold rule']}, t = {r['threshold']:.2f}: sens. {y:.2f}, spec. {1 - x:.2f}")
    ax.set_title(f"{model_label(model)} in eICU ({len(ext)} patients, {int(ext['y'].sum())} deaths)")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    clean_axes(ax)
    ax.legend(loc="lower right", fontsize=7, title="Threshold (from CULPRIT-SHOCK)", title_fontsize=7)
    return fig


# %% Precision-recall (Supplementary Figure 12)
def precision_recall(predictions: dict[str, pd.DataFrame], names: dict[str, str], title: str):
    """
    Precision-recall curves; names maps the model to its prediction source.
    Dashed: no-skill level (prevalence of the model's patients). Legend: average
    precision with the bootstrap CI of output/analysis/pr_auc.csv when present.
    """
    table = read_table("pr_auc.csv")
    table = table.set_index("model") if table is not None else None
    fig, ax = plt.subplots(figsize=(PANEL[0] + 0.4, PANEL[1] + 0.6))
    for model, name in names.items():
        if name not in predictions:
            continue
        long = predictions[name]
        precision, recall, _ = precision_recall_curve(long["y"], long["prediction"])
        prevalence = float(long.drop_duplicates("patient_ID")["y"].mean())
        n = long["patient_ID"].nunique()
        if table is not None and name in table.index:
            r = table.loc[name]
            value = f"AP {r['AP']:.2f} [{r['CI_low']:.2f}, {r['CI_high']:.2f}]"
        else:
            ap = np.mean([average_precision_score(d["y"], d["prediction"]) for _, d in long.groupby("repetition")])
            value = f"AP {ap:.2f}"
        color = MODEL_COLORS[model]
        ax.plot(recall, precision, color=color, linewidth=1.8,
                label=f"{model_label(model)}: {value} (no skill {prevalence:.2f}), n = {n}")
        ax.axhline(prevalence, color=color, linewidth=1, linestyle="--", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (positive predictive value)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    clean_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7)
    return fig


# %% Missing values per patient (Supplementary Figure 2)
def missing_per_patient(X: pd.DataFrame, y: np.ndarray, title: str):
    """
    Number of patients by number of missing values, by 30-day outcome. The
    patients without missing values are given in the legend (their bars would
    dwarf the others).
    """
    n_missing = X.isna().sum(axis=1).to_numpy()
    counts = pd.crosstab(n_missing, np.where(np.asarray(y) == 1, "Expired", "Alive"))
    counts = counts.reindex(columns=list(OUTCOME_COLORS), fill_value=0)
    counts = counts.reindex(range(0, max(int(n_missing.max()), 1) + 1), fill_value=0)
    shown = counts.loc[1:]
    width = 0.38
    fig, ax = plt.subplots(figsize=PANEL)
    for j, (outcome, color) in enumerate(OUTCOME_COLORS.items()):
        n_group = int(counts[outcome].sum())
        none = int(counts[outcome].to_numpy()[0])
        ax.bar(shown.index + (j - 0.5) * width, shown[outcome], width=width, color=color, edgecolor="white",
               linewidth=1, label=f"{outcome} ({n_group} patients; {none} without missing values)")
    ax.set_xticks(shown.index)
    ax.set_xlabel(f"Number of missing values (of {X.shape[1]} features)")
    ax.set_ylabel("Number of patients")
    ax.set_title(title)
    clean_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5)
    return fig


# %% Learning curves (Supplementary Figure 8)
LEARNING_CURVE_SERIES = {"test_AUC": ("Held-out fold", SERIES[0]), "train_AUC": ("Training (in-sample)", SERIES[1])}


def learning_curve(curve: pd.DataFrame, model: str, y_min: float | None = None):
    """
    AUC on the training subsample (in-sample) and on the held-out fold against
    the number of training patients (mean +- SD over the outer folds), from
    <model>_learning_curve.csv. x tick labels: training patients and events
    per feature (EPV).
    """
    s = summarize_learning_curve(curve).sort_values("fraction")
    n_features = int(curve["n_features"].iloc[0])
    x = s["n_train"]
    fig, ax = plt.subplots(figsize=(PANEL[0] + 0.8, PANEL[1] + 0.4))
    for metric, (label, color) in LEARNING_CURVE_SERIES.items():
        mean, sd = s[f"{metric}_mean"], s[f"{metric}_sd"].fillna(0)
        ax.fill_between(x, mean - sd, (mean + sd).clip(upper=1), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=1.8, marker="o", markersize=5, markeredgecolor="white",
                markeredgewidth=1, label=label)
        # Direct label at the end of the line
        ax.annotate(f"{label}\n{mean.iloc[-1]:.2f}", (x.iloc[-1], mean.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"{n:.0f}\n{e:.1f}" for n, e in zip(x, s["events_per_feature"])], fontsize=7.5)
    ax.set_xlim(x.min() - 0.03 * x.max(), x.max() * 1.25)
    if y_min is None:
        y_min = min(0.5, float((s["test_AUC_mean"] - s["test_AUC_sd"].fillna(0)).min()) - 0.02)
    ax.set_ylim(y_min, 1.0)
    ax.set_title(f"{model_label(model)} ({n_features} features, {int(s['n_folds'].max())} outer folds)")
    ax.set_xlabel("Training patients (top) and events per feature (bottom)", color=TEXT_SECONDARY)
    ax.set_ylabel("AUC")
    clean_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=7.5)
    return fig
