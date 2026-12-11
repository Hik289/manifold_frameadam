#!/usr/bin/env bash
# Regenerate the figures and tables of the paper from the logged results in analysis/results/ and check every
# number quoted in the text. Outputs go to analysis/out/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
for script in fig_speed.py fig_exp.py fig_teacher.py make_results_tex.py make_design_table.py fig_theory.py fig_lt.py \
              fig_app_drift.py fig_app_glove.py make_main_table.py make_appendix_tables.py make_teacher_table.py \
              make_cost_table.py claims_check.py; do
  echo "== $script"
  python "$script"
done
