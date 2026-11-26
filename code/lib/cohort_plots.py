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
from lib.data_processing import (
    remove_high_missing_features,
    remove_low_variance_features,
)
from lib.experiment_config import ENDPOINT, MAX_MISSING, VARIANCE_THS, model_cohort
from lib.experiment_definitions import get_features
from lib.feature_names import feature_label
from lib.paths import CULPRIT_DIR, DATA_DIR
from lib.plot_style import COHORT_COLORS, MEDIUM_SIZE

COHORTS = ("CULPRIT-SHOCK", "eICU")
MIN_GROUP = 10  # groups with fewer values are not described or drawn
GROUP = {"Admission": "all patients", "Full": "alive at 24 h"}


@dataclass
class Cohorts:
    culprit: dict[str, pd.DataFrame]  # "Admission" (all patients) and "Full" (alive at 24 h)
    eicu: dict[str, pd.DataFrame]
    # CULPRIT-SHOCK: 30-day death; eICU: in-hospital death
    outcome: dict[str, dict[str, np.ndarray]]
    # Features not in the models (CULPRIT-SHOCK, lib.experiment_config.filter_features) and why
    excluded: dict[str, str]
    labels: dict[str, str]  # readable feature names (lib/feature_names.py)
    admission_features: list[str]
    day1_features: list[str]

    @property
    def n_text(self) -> str:
        return (
            f"CULPRIT-SHOCK: {len(self.culprit['Admission'])} patients ({len(self.culprit['Full'])} alive at 24 h); "
            f"eICU: {len(self.eicu['Admission'])} patients ({len(self.eicu['Full'])} alive at 24 h)."
        )

    @property
    def in_model(self) -> set[str]:
        return {f for f in self.labels if f not in self.excluded}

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
    # Same filters as lib.experiment_config.filter_features, keeping the reason of each exclusion
    reasons, kept = {}, set()
    for X in (culprit["Admission"].astype(float), culprit["Full"].astype(float)):
        complete = remove_high_missing_features(X, MAX_MISSING)
        selected = remove_low_variance_features(complete, VARIANCE_THS)
        kept |= set(selected.columns)
        reasons.update({f: "low variance" for f in complete.columns.difference(selected.columns)})
        reasons.update({f: f"more than {100 * MAX_MISSING:.0f}% missing" for f in X.columns.difference(complete.columns)})
    excluded = {f: reason for f, reason in reasons.items() if f not in kept}
    return Cohorts(
        culprit=culprit,
        eicu={name: xy[0] for name, xy in eicu_xy.items()},
        outcome={
            "CULPRIT-SHOCK": {name: model_cohort(patient_info, name)[ENDPOINT].to_numpy() for name in culprit},
            "eICU": {name: xy[1] for name, xy in eicu_xy.items()},
        },
        excluded=excluded,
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
    ax.set_title(textwrap.fill(title, 30), fontsize=MEDIUM_SIZE)
    shown = [c for c in COHORTS if len(data[c]) >= MIN_GROUP]
    ticks = [f"{c}\nn={len(data[c])}" if c in shown else f"{c}\nnot available" for c in COHORTS]
    if binary:
        values = [100 * data[c].mean() if c in shown else 0 for c in COHORTS]
        bars = ax.bar([0, 1], values, width=0.55, color=[COHORT_COLORS[c] for c in COHORTS], alpha=0.75,
                      edgecolor="black")
        for bar, c, v in zip(bars, COHORTS, values):
            if c in shown:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom")
        ax.set_ylim(0, 115)
        ax.set_ylabel("% positive")
    else:
        positions = [i for i, c in enumerate(COHORTS) if c in shown]
        if positions:
            box = ax.boxplot([data[COHORTS[i]] for i in positions], positions=positions, widths=0.5,
                             patch_artist=True, medianprops={"color": "black", "linewidth": 2})
            for patch, i in zip(box["boxes"], positions):
                patch.set_facecolor(COHORT_COLORS[COHORTS[i]])
                patch.set_alpha(0.75)
        if use_log_scale(a, b):
            ax.set_yscale("log")
    ax.set_xticks([0, 1], ticks)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y")
    if np.isfinite(smd):
        ax.set_xlabel(f"SMD {smd:+.2f}", fontweight="bold" if abs(smd) > 0.2 else "normal")


def cohort_figure(cohorts: Cohorts, name: str, title: str, n_cols: int = 6):
    """One panel per feature of the Admission ("Admission") or 24 h ("Full") comparison."""
    features = cohorts.features(name)
    smd = comparison(cohorts, name).set_index("feature")["SMD"]
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 7 * n_rows), squeeze=False)
    culprit, eicu = cohorts.culprit[name], cohorts.eicu[name]
    for ax, f in zip(axes.flat, features):
        draw_feature(ax, cohorts, f, culprit[f], eicu[f] if f in eicu else pd.Series(dtype=float), smd[f])
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.suptitle(title + "\n" + cohorts.n_text + " SMD (below each panel) in bold when |SMD| > 0.2.")
    fig.tight_layout()
    return fig
