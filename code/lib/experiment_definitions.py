import pandas as pd
from lib.paths import OUTPUT_DIR


def get_features(exp_name: str) -> list[str]:
    """
    Get the list of features based on the experiment name.

    Parameters:
        exp_name (str): The name of the experiment.

    Returns:
        List[str]: The list of features for the specified experiment.
    """
    features_list: list[str]

    if exp_name == "Admission":
        # Baseline Model features
        features_list = [
            # Patient Information
            "had_dem_age_yr",  # 1 Age
            "had_dem_male_yn",  # 2 Gender
            "had_pex_weight_kg",  # 3 Weight
            "had_pex_height_cm",  # 4 Height
            # Comorbilities
            "previous_heart_complications",  # 5  Combined variable: Previous myocardial infarction, Previous PCI, Previous CABG
            "p_mh_hfail_yn",  # 6  Previous congestive heart
            "p_mh_stroke_yn",  # 7  Previous stroke
            "p_mh_pad_yn",  # 8  Known peripheral artery disease
            "p_mh_renf_yn",  # 9  Known renal insufficiency (GFR < 30 ml/min)
            "p_mh_dial_yn",  # 10 Chronic dialysis
            "p_rf_aht_yn",  # 11 Arterial Hypertension
            "p_rf_dyslip_yn",  # 12 Dyslipidemia
            "p_rf_dm_yn",  # 13 Diabetes mellitus
            # ECG
            "hpr_ecg_sinrhy_y",  # 14 Sinus rhythm
            "hpr_ecg_afib_y",  # 15 Atrial fibrillation
            "hpr_ecg_avblock3_y",  # 16 AV-block III
            "hpr_ecg_stemi_yn",  # 17 ST-segment elevation
            # Clinical shock characteristics
            "hpr_hmdyn_hr_bpm",  # 18 Heart rate [bpm]
            "hpr_hmdyn_sbp_mmhg",  # 19 Systolic blood pressure                                                            #
            "hpr_hmdyn_dbp_mmhg",  # 20 Diastolic blood pressure
            "had_sy_ams_yn",  # 21 Altered mental status
            "had_sy_extremity_yn",  # 22 Cold, clammy skin and extremities
            "had_base_mechvent_yn",  # 23 Mechanical ventilation
            "had_base_cpr24h_yn",  # 24 Resuscitation within 24 hs before admission
        ]

    elif exp_name == "24hs":
        # Baseline Model features
        features_list = [
            # Admission Features
            # Patient Information
            "had_dem_age_yr",  # 1 Age
            "had_dem_male_yn",  # 2 Gender
            "had_pex_weight_kg",  # 3 Weight
            "had_pex_height_cm",  # 4 Height
            # Comorbilities
            "previous_heart_complications",  # 5  Combined variable: Previous myocardial infarction, Previous PCI, Previous CABG
            "p_mh_hfail_yn",  # 6  Previous congestive heart
            "p_mh_stroke_yn",  # 7  Previous stroke
            "p_mh_pad_yn",  # 8  Known peripheral artery disease
            "p_mh_renf_yn",  # 9  Known renal insufficiency (GFR < 30 ml/min)
            "p_mh_dial_yn",  # 10 Chronic dialysis
            "p_rf_aht_yn",  # 11 Arterial Hypertension
            "p_rf_dyslip_yn",  # 12 Dyslipidemia
            "p_rf_dm_yn",  # 13 Diabetes mellitus
            # ECG
            "hpr_ecg_sinrhy_y",  # 14 Sinus rhythm
            "hpr_ecg_afib_y",  # 15 Atrial fibrillation
            "hpr_ecg_avblock3_y",  # 16 AV-block III
            "hpr_ecg_stemi_yn",  # 17 ST-segment elevation
            # Clinical shock characteristics
            "hpr_hmdyn_hr_bpm",  # 18 Heart rate [bpm]
            "hpr_hmdyn_sbp_mmhg",  # 19 Systolic blood pressure
            "hpr_hmdyn_dbp_mmhg",  # 20 Diastolic blood pressure
            "had_sy_ams_yn",  # 21 Altered mental status
            "had_sy_extremity_yn",  # 22 Cold, clammy skin and extremities
            "had_base_mechvent_yn",  # 23 Mechanical ventilation
            "had_base_cpr24h_yn",  # 24 Resuscitation within 24 hs before admission
            # Added 24hs features
            # Organ perfusion
            "admission_lactate",  # 25 Admission Lactate: Pre-PCI or Post-PCI if Pre is missing
            "icu_lab_lact8hpci_x",  # 26 Serum lactated measured 8hs after admission
            "icu_lab_lact16hpci_x",  # 27 Serum lactated measured 16hs after admission
            "icu_lab_lact24hpci_x",  # 28 Serum lactated measured 24hs after admission
            # Laboratory assessment
            "pbnp",  # 29 Nt-pro BNP
            "icu_lab_ck_x",  # 30 CK (Can be filled)
            "tnt",  # 31 Troponine V1 pg/ml
            "creatine",  # 32 Creatine
            "white_cell_count",  # 33 White cell count
            "hematocrit",  # 34 Hematocrit
            "crp",  # 35 CRP
            "icu_lab_inr_r",  # 36 INR
            "glucose",  # 37 Glucose
            "alat",  # 38 ALAT
            # Treatment modalities
            "hpe_proc_mechs_yn",  # 39 Mechanical support
            "renal_replacement_therapy",  # 40 Renal Replac. Ther
            "cathecholamine_therapy",  # 41 Catecholamine thet
            "sepsis",  # 42 Sepsis
            "ventricular_fibrillation",  # 43 Ventricular fib
            "stroke",  # 44 Stroke
        ]

    elif exp_name == "Admission_less_features":
        # Baseline Model features
        features_list = [
            # Patient Information
            "had_dem_age_yr",  # 1 Age
            "had_pex_weight_kg",  # 3 Weight
            "had_pex_height_cm",  # 4 Height
            # Comorbilities
            "p_mh_hfail_yn",  # 6  Previous congestive heart
            "p_mh_stroke_yn",  # 7  Previous stroke
            "p_mh_renf_yn",  # 9  Known renal insufficiency (GFR < 30 ml/min)
            "p_mh_dial_yn",  # 10 Chronic dialysis
            "p_rf_dyslip_yn",  # 13 Dyslipidemia
            "p_rf_dm_yn",  # 14 Diabetes mellitus
            # ECG
            "hpr_ecg_sinrhy_y",  # 15 Sinus rhythm
            "hpr_ecg_avblock3_y",  # 17 AV-block III
            # Clinical shock characteristics
            "hpr_hmdyn_hr_bpm",  # 19 Heart rate [bpm]
            "hpr_hmdyn_sbp_mmhg",  # 20 Systolic blood pressure
            "hpr_hmdyn_dbp_mmhg",  # 21 Diastolic blood pressure
            "had_sy_ams_yn",  # 22 Altered mental status
            "had_base_mechvent_yn",  # 24 Mechanical ventilation
        ]

    elif exp_name == "CLIP_SCORE":
        features_list = [
            "CLIP_Score",
        ]

    elif exp_name == "IABP_SCORE":
        features_list = ["had_dem_iabpscore_c"]

    elif exp_name == "SAPS_SCORE":
        features_list = ["icu_the_saps2score_num_x"]

    else:
        raise RuntimeError("Experiment not set")

    return features_list


# Features never removed in the missing-values scenarios (always available):
# age and sex for the Admission model, all admission features for the Full model
ALWAYS_AVAILABLE = {
    "Admission": ["had_dem_age_yr", "had_dem_male_yn"],
    "Full": get_features("Admission"),
}
# Written by 1-model_training/shap_analysis/feature_importance.py
FEATURE_IMPORTANCE_DIR = OUTPUT_DIR / "feature_importance"


def removal_order(importance: pd.DataFrame, model_name: str) -> list[str]:
    """
    Features removed in the worst-case scenario, most important first: the
    model features sorted by mean absolute SHAP value, without the features
    that are always available.
    """
    ranked = importance.sort_values("mean_abs_shap", ascending=False)["feature"]
    return [str(f) for f in ranked if f not in ALWAYS_AVAILABLE[model_name]]


def get_important_features(exp_name: str, features: list[str] | None = None) -> list[str]:
    """
    Get the list of features with the most relevant features first.

    For the Admission and Full models the order is the mean absolute SHAP value
    over the whole data, computed by shap_analysis/feature_importance.py, which
    has to be run first (the order of the first submission no longer applies:
    the search space, the features and the unit harmonization changed).

    Parameters:
        exp_name (str): The name of the model.
        features (list[str]): Features of the model (columns of X). If given,
            the importance file must rank exactly these features (it is
            outdated when the feature selection changed).

    Returns:
        List[str]: The list of features.
    """
    features_list: list[str]

    if exp_name in ("Admission", "Full"):
        file = FEATURE_IMPORTANCE_DIR / f"{exp_name}_feature_importance.csv"
        if not file.exists():
            raise FileNotFoundError(
                f"{file} not found: run code/1-model_training/shap_analysis/feature_importance.py first."
            )
        importance = pd.read_csv(file)
        if features is not None and set(importance["feature"]) != set(features):
            raise ValueError(
                f"{file} does not rank the features of the {exp_name} model "
                f"(differences: {sorted(set(importance['feature']) ^ set(features))}): "
                "rerun code/1-model_training/shap_analysis/feature_importance.py."
            )
        return removal_order(importance, exp_name)

    if exp_name == "Admission_less_features":
        # Direct order of importance
        features_list = [
            "p_rf_dyslip_yn",
            "hpr_hmdyn_hr_bpm",
            "hpr_hmdyn_dbp_mmhg",
            "had_sy_ams_yn",
            "hpr_ecg_sinrhy_y",
            "had_pex_height_cm",
            "had_base_mechvent_yn",
            "p_rf_dm_yn",
            "had_pex_weight_kg",
            "hpr_hmdyn_sbp_mmhg",
        ]
    else:
        raise RuntimeError("Experiment not set")

    return features_list
