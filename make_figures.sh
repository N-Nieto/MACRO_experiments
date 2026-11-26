#!/usr/bin/env bash
# Tables and figures of the manuscript and the Supplementary Information, from
# the results of run_rev2.sh (no model is trained here):
#
#   bash make_figures.sh                  tables, then all figure panels
#   bash make_figures.sh tables           only the tables   -> output/rev2/tables/
#   bash make_figures.sh figures          only the figures  -> output/rev2/figures/
#   bash make_figures.sh fig2 sup10       all panels of Figure 2 and of Supplementary Figure 10
#   bash make_figures.sh supp             all supplementary panels
#   bash make_figures.sh fig2a sup9a      only these panels
#   MACRO_QUICK=1 bash make_figures.sh    results of the quick run -> output_quick/rev2/
#
# Scripts in code/2-plotting/:
#   bootstrap_ci.py, tables/table_*.py   tables (output/rev2/tables/; the figures
#                                        read the confidence intervals from them)
#   fig<N>/fig<N><letter>.py             main figures (fig2/fig2a.py, ...)
#   supp/sup<N>[<letter>].py             supplementary figures (supp/sup9a.py, ...)
# Figures are saved as <output>/figures/<figure>/<panel>.png, e.g. figures/fig2/fig2a.png.
# A failing script does not stop the others: the failures are listed at the
# end, with the logs in <output>/logs/figures/<script>.log.
set -uo pipefail

cd "$(dirname "$0")"
# No plot windows
export MPLBACKEND=Agg

PY=(uv run --frozen python)
PLOTS=code/2-plotting
OUT=$("${PY[@]}" -c "import sys; sys.path.insert(0, 'code'); from lib.paths import OUTPUT_DIR; print(OUTPUT_DIR)") || exit 1
LOGS="$OUT/logs/figures"
mkdir -p "$OUT/figures" "$LOGS"

# Scripts of the tables, of all figures, of a folder (fig2, supp), of a panel
# (fig2a -> fig2/fig2a.py, sup9a -> supp/sup9a.py) or of all panels of a
# supplementary figure (sup10)
scripts_of() {
    local name="${1%.py}"
    if [ "$name" = tables ]; then
        printf '%s\n' "$PLOTS/bootstrap_ci.py" "$PLOTS"/tables/*.py
    elif [ "$name" = figures ]; then
        printf '%s\n' "$PLOTS"/fig*/fig*.py "$PLOTS"/supp/sup*.py | sort -V
    elif [ -d "$PLOTS/$name" ]; then
        printf '%s\n' "$PLOTS/$name"/*.py | sort -V
    elif [[ "$name" =~ ^(fig[0-9]+)[a-z]$ ]]; then
        echo "$PLOTS/${BASH_REMATCH[1]}/$name.py"
    elif [ -f "$PLOTS/supp/$name.py" ]; then
        echo "$PLOTS/supp/$name.py"
    elif compgen -G "$PLOTS/supp/${name}[a-z].py" > /dev/null; then
        printf '%s\n' "$PLOTS/supp/$name"[a-z].py
    else
        # Reported as missing below
        echo "$PLOTS/supp/$name.py"
    fi
}

# Default: the tables first (the figures read them), then the figures
[ $# -gt 0 ] || set -- tables figures
mapfile -t scripts < <(for arg in "$@"; do scripts_of "$arg"; done)

echo "Tables and figures of $OUT"
failed=()
for script in "${scripts[@]}"; do
    panel=$(basename "$script" .py)
    log="$LOGS/$panel.log"
    if [ ! -f "$script" ]; then
        echo "  $panel: no script $script"
        failed+=("$panel")
        continue
    fi
    start=$SECONDS
    if "${PY[@]}" "$script" > "$log" 2>&1; then
        echo "  $panel: done ($(( SECONDS - start )) s)"
    else
        echo "  $panel: FAILED (log: $log)"
        tail -n 5 "$log" | sed 's/^/      /'
        failed+=("$panel")
    fi
done

echo "Tables in $OUT/tables, figures in $OUT/figures"
if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed (${#failed[@]}): ${failed[*]}"
    exit 1
fi
