#!/usr/bin/env bash
# Full run of the second revision: tests, eICU cohort extraction, CULPRIT-SHOCK
# models and scores, eICU validation, SHAP, learning curves, final models,
# permutation tests, the analyses that use their outputs and the figures.
#
#   bash run_rev2.sh                  full run, both models -> output/rev2/
#   bash run_rev2.sh Full             only the Full model (or: Admission), see below
#   bash run_rev2.sh eICU             only the eICU part, see below
#   MACRO_QUICK=1 bash run_rev2.sh    quick run              -> output_quick/rev2/
#
# With a model name, only the steps of that model are run (feature importance,
# experiment, missingness-only baseline, SHAP, eICU validation, learning curve,
# final model, permutation test), followed by the CULPRIT-SHOCK vs eICU tables,
# the analyses of step 8 and the figures, which use the saved results of both
# models. The eICU extraction, unit checks and the risk scores are not rerun.
# The other model's results in the output folder are kept as they are.
#
# With eICU, only the eICU part is rerun for both models (after a new eICU
# extraction): eICU cohort extraction, unit checks, CULPRIT-SHOCK vs eICU
# tables, BOS,MA2, validation of both models on eICU (refitted on CULPRIT-SHOCK
# as before) and eICU SHAP, then the tables of step 8 and the figures. The
# CULPRIT-SHOCK experiments (cross-validation, SHAP, learning curves, final
# models, permutation tests) are not rerun.
#
# The output folder is lib/paths.OUTPUT_DIR; the data folder is lib/paths.DATA_DIR
# (set MACRO_DATA_DIR to use another one). Each step writes its log to
# <output>/logs/<step>.log and the run stops at the first failing step.
# The tables (step 8) and figures (step 9) can be redone alone with make_figures.sh.
set -euo pipefail

cd "$(dirname "$0")"
# No plot windows: figures shown with plt.show() must not block the run
export MPLBACKEND=Agg

MODEL="${1:-all}"
case "$MODEL" in
    all | eICU) unset MACRO_MODEL ;;
    # Read by the scripts that loop over both models (lib.experiment_config.selected_models)
    Admission | Full) export MACRO_MODEL="$MODEL" ;;
    *) echo "usage: bash run_rev2.sh [Admission|Full|eICU]"; exit 2 ;;
esac
# True for the CULPRIT-SHOCK steps of the given model (all steps for a full run)
model_step() { [ "$MODEL" = all ] || [ "$MODEL" = "$1" ]; }
# True for the eICU steps of the given model (also in the eICU run)
eicu_step() { [ "$MODEL" = eICU ] || model_step "$1"; }
# True for the steps run once for both models (full run or eICU run)
eicu_data_step() { [ "$MODEL" = all ] || [ "$MODEL" = eICU ]; }
# True for the CULPRIT-SHOCK steps run for any model (not in the eICU run)
culprit_step() { [ "$MODEL" != eICU ]; }

PY=(uv run --frozen python)
OUT=$("${PY[@]}" -c "import sys; sys.path.insert(0, 'code'); from lib.paths import OUTPUT_DIR; print(OUTPUT_DIR)")
LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS"

# Run information (code version, settings) for this output folder; a run of
# one model is appended to the information of the earlier runs
{
    echo "started: $(date '+%F %T')"
    echo "models: $MODEL"
    echo "MACRO_QUICK=${MACRO_QUICK:-0}"
    echo "MACRO_DATA_DIR=${MACRO_DATA_DIR:-<default, lib/paths.py>}"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "uncommitted changes:"
    git status --short 2>/dev/null || true
} > "$OUT/run_info.new"
if [ "$MODEL" = all ]; then
    mv "$OUT/run_info.new" "$OUT/run_info.txt"
else
    { echo; cat "$OUT/run_info.new"; } >> "$OUT/run_info.txt"
    rm "$OUT/run_info.new"
fi

run() {
    local script="$1"
    local log="$LOGS/$(basename "$script" .py).log"
    local start=$SECONDS
    echo "[$(date '+%F %T')] $script"
    if ! "${PY[@]}" "$script" > "$log" 2>&1; then
        echo "FAILED: $script (log: $log)"
        tail -n 20 "$log"
        exit 1
    fi
    echo "    done in $(( (SECONDS - start) / 60 )) min"
}

echo "Output folder: $OUT (models: $MODEL)"

# 0. Tests
echo "[$(date '+%F %T')] tests"
uv run --frozen pytest -q > "$LOGS/tests.log" 2>&1 || { echo "FAILED: tests (log: $LOGS/tests.log)"; tail -n 20 "$LOGS/tests.log"; exit 1; }

# 1. Preprocessing: eICU cohort, data checks, BOS,MA2 score
if eicu_data_step; then
    run code/0-preprocessing/eICU_extract_CS_patients.py
    run code/0-preprocessing/check_lab_units.py
fi
run code/0-preprocessing/compare_culprit_eicu.py
if eicu_data_step; then
    run code/0-preprocessing/BOSMA_score_experiment.py
fi

# 2. CULPRIT-SHOCK: feature importance on the whole data (order of the feature
#    removal in the missing-values scenarios), models (repeated nested CV),
#    scores, missingness-only baseline
if culprit_step; then
    run code/1-model_training/shap_analysis/feature_importance.py
fi
if model_step Admission; then
    run code/1-model_training/Admission_model/Admission_model_experiment.py
fi
if model_step Full; then
    run code/1-model_training/Full_model/Full_model_experiment.py
fi
if [ "$MODEL" = all ]; then
    run code/1-model_training/scores/score_main_script_experiment.py
fi
if culprit_step; then
    run code/1-model_training/missing_value_analysis/missing_values_baseline_model.py
fi

# 3. SHAP values from the outer-fold models of step 2
if model_step Admission; then
    run code/1-model_training/shap_analysis/Admission_shap_values.py
fi
if model_step Full; then
    run code/1-model_training/shap_analysis/Full_shapy_values.py
fi

# 4. eICU validation (all outcome labels) and BOS,MA2
if eicu_step Admission; then
    run code/1-model_training/Admission_model/Admission_model_on_eicu.py
fi
if eicu_step Full; then
    run code/1-model_training/Full_model/Full_model_on_eicu.py
fi
if eicu_data_step; then
    run code/1-model_training/scores/BOSMAN_score_predictions.py
fi
if eicu_step Admission; then
    run code/1-model_training/shap_analysis/Admission_shap_on_eicu.py
fi

# 5. Learning curves (Reviewer 3, comment 6)
if model_step Admission; then
    run code/1-model_training/Admission_model/Admission_learning_curve.py
fi
if model_step Full; then
    run code/1-model_training/Full_model/Full_learning_curve.py
fi

# 6. Final models for the web service (hyperparameters from step 2)
if culprit_step; then
    run code/1-model_training/train_final_models.py
fi

# 7. Permutation tests (the longest step)
if model_step Admission; then
    run code/1-model_training/Admission_model/Admission_model_permutation_test.py
fi
if model_step Full; then
    run code/1-model_training/Full_model/Full_model_experiment_permutation_test.py
fi

# 8. Tables from the saved predictions (output/tables/): bootstrap CIs and
#    permutation p-values, learning curves, eICU operating points and net
#    benefit, classification of early deaths and survivors, precision-recall AUC
run code/2-plotting/bootstrap_ci.py
run code/2-plotting/tables/table_learning_curves.py
run code/2-plotting/tables/table_eicu_operating_points.py
run code/2-plotting/tables/table_early_death_flags.py
run code/2-plotting/tables/table_precision_recall.py

# 9. Figures of the manuscript and the Supplementary Information (<output>/figures/)
echo "[$(date '+%F %T')] figures"
bash make_figures.sh figures || { echo "FAILED: figures (logs: $LOGS/figures)"; exit 1; }

echo "finished: $(date '+%F %T')" >> "$OUT/run_info.txt"
echo "All steps done. Results in $OUT"
