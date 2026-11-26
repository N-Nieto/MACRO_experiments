"""
CULPRIT-SHOCK and eICU cohorts as the models see them, and the panels that
compare their feature distributions. Used by 0-preprocessing/compare_culprit_eicu.py
(tables) and 2-plotting/supp/sup6.py, sup7.py (Supplementary Figures 6 and 7).

Admission features: all patients of both cohorts. 24 h features: patients
alive after 24 h (cohort of the Full model). eICU values after the same
proxies and alignment as in the validation (lib.data_load_utils.load_eICU).
"""

import textwrap
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lib.cohort_comparison import compare_cohorts, is_binary, use_log_scale
from lib.data_load_utils import get_data_from_features, load_CULPRIT_data, load_eICU
from lib.data_processing import remove_low_variance_features
from lib.experiment_config import ENDPOINT, VARIANCE_THS, model_cohort
from lib.experiment_definitions import get_features
from lib.feature_names import feature_label
from lib.paths import CULPRIT_DIR, DATA_DIR
from lib.plot_style import COHORT_COLORS, GRID, TEXT, TEXT_SECONDARY

COHORTS = ("CULPRIT-SHOCK", "eICU")
MIN_GROUP = 10  # groups with fewer values are not described or drawn
GROUP = {"Admission": "all patients", "Full": "alive at 24 h"}


@dataclass
class Cohorts:
    culprit: dict[str, pd.DataFrame]  # "Admission" (all patients) and "Full" (alive at 24 h)
    eicu: dict[str, pd.DataFrame]
    # CULPRIT-SHOCK: 30-day death; eICU: in-hospital death
    outcome: dict[str, dict[str, np.ndarray]]
    in_model: set[str]  # features kept by the variance filter (CULPRIT-SHOCK)
    labels: dict[str, str]  # readable feature names (lib/feature_names.py)
    admission_features: list[str]
    day1_features: list[str]

    @property
    def n_text(self) -> str:
        return (
            f"CULPRIT-SHOCK: {len(self.culprit['Admission'])} patients ({len(self.culprit['Full'])} alive at 24 h); "
            f"eICU: {len(self.eicu['Admission'])} patients ({len(self.eicu['Full'])} alive at 24 h)."
        )

    def features(self, name: str) -> list[str]:
        """Features compared for the Admission cohort (admission) or the Full cohort (24 h only)."""
        return self.admission_features if name == "Admission" else self.day1_features


def load_cohorts() -> Cohorts:
    """Requires the CULPRIT-SHOCK data and the preprocessed eICU cohort (eICU_extract_CS_patients.py)."""
    patient_info = load_CULPRIT_data(CULPRIT_DIR)
    admission_features = get_features("Admission")
    day1_features = [f for f in get_features("24hs") if f not in admission_features]
    culprit = {
        "Admission": get_data_from_features(model_cohort(patient_info, "Admission"), admission_features),
        "Full": get_data_from_features(model_cohort(patient_info, "Full"), get_features("24hs")),
    }
    eicu_xy = {
        name: load_eICU(DATA_DIR, name, X.astype(float), outcome="in_hospital_death") for name, X in culprit.items()
    }
    in_model = set(remove_low_variance_features(culprit["Admission"].astype(float), VARIANCE_THS).columns) | set(
        remove_low_variance_features(culprit["Full"].astype(float), VARIANCE_THS).columns
    )
    return Cohorts(
        culprit=culprit,
        eicu={name: xy[0] for name, xy in eicu_xy.items()},
        outcome={
            "CULPRIT-SHOCK": {name: model_cohort(patient_info, name)[ENDPOINT].to_numpy() for name in culprit},
            "eICU": {name: xy[1] for name, xy in eicu_xy.items()},
        },
        in_model=in_model,
        labels={f: feature_label(f) for f in get_features("24hs")},
        admission_features=admission_features,
        day1_features=day1_features,
    )


def comparison(cohorts: Cohorts, name: str) -> pd.DataFrame:
    """compare_cohorts (n, % missing, summary, SMD) of the features of one cohort."""
    return compare_cohorts(cohorts.culprit[name], cohorts.eicu[name], cohorts.features(name), MIN_GROUP)


def draw_feature(ax, cohorts: Cohorts, feature: str, a: pd.Series, b: pd.Series, smd: float) -> None:
    """Box plots (continuous; log scale for skewed labs) or % positive (binary), SMD below."""
    data = {"CULPRIT-SHOCK": a.dropna().astype(float), "eICU": b.dropna().astype(float)}
    binary = is_binary(pd.concat([a, b]))
    title = cohorts.labels[feature] + ("" if feature in cohorts.in_model else " (not in model)")
    # Long names on two lines (the panels are narrow)
    ax.set_title(textwrap.fill(title, 34), fontsize=8, color=TEXT, loc="left", pad=4)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7, length=2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    shown = [c for c in COHORTS if len(data[c]) >= MIN_GROUP]
    ticks = [f"{c}\nn={len(data[c])}" if c in shown else f"{c}\nnot available" for c in COHORTS]
    if binary:
        values = [100 * data[c].mean() if c in shown else 0 for c in COHORTS]
        bars = ax.bar([0, 1], values, width=0.55, color=[COHORT_COLORS[c] for c in COHORTS], edgecolor="white",
                      linewidth=2)
        for bar, c, v in zip(bars, COHORTS, values):
            if c in shown:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=7, color=TEXT)
        ax.set_ylim(0, 115)
        ax.set_ylabel("% positive", fontsize=7, color=TEXT_SECONDARY)
    else:
        positions = [i for i, c in enumerate(COHORTS) if c in shown]
        if positions:
            box = ax.boxplot(
                [data[COHORTS[i]] for i in positions], positions=positions, widths=0.5, patch_artist=True,
                showfliers=True, medianprops={"color": TEXT, "linewidth": 1.2},
                whiskerprops={"color": TEXT_SECONDARY, "linewidth": 0.8},
                capprops={"color": TEXT_SECONDARY, "linewidth": 0.8},
                flierprops={"marker": "o", "markersize": 2, "markeredgewidth": 0, "alpha": 0.5},
            )
            for patch, flier, i in zip(box["boxes"], box["fliers"], positions):
                patch.set_facecolor(COHORT_COLORS[COHORTS[i]])
                patch.set_alpha(0.85)
                patch.set_edgecolor("white")
                flier.set_markerfacecolor(COHORT_COLORS[COHORTS[i]])
        if use_log_scale(a, b):
            ax.set_yscale("log")
    ax.set_xticks([0, 1], ticks)
    ax.set_xlim(-0.6, 1.6)
    if np.isfinite(smd):
        large = abs(smd) > 0.2
        ax.set_xlabel(f"SMD {smd:+.2f}", fontsize=7, color=TEXT if large else TEXT_SECONDARY,
                      fontweight="bold" if large else "normal", labelpad=3)


def cohort_figure(cohorts: Cohorts, name: str, title: str, n_cols: int = 6):
    """One panel per feature of the Admission ("Admission") or 24 h ("Full") comparison."""
    features = cohorts.features(name)
    smd = comparison(cohorts, name).set_index("feature")["SMD"]
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.3 * n_rows), squeeze=False)
    culprit, eicu = cohorts.culprit[name], cohorts.eicu[name]
    for ax, f in zip(axes.flat, features):
        draw_feature(ax, cohorts, f, culprit[f], eicu[f] if f in eicu else pd.Series(dtype=float), smd[f])
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=11, color=TEXT)
    fig.text(0.01, 0.995 - 0.35 / fig.get_figheight(), cohorts.n_text + " Box plots: median, IQR, 1.5 IQR whiskers; "
             "log scale for skewed labs. SMD (below each panel) in bold when |SMD| > 0.2.",
             fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.65 / fig.get_figheight()))
    return fig
