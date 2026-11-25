#!/usr/bin/env bash
# Regenerate every figure and every reported statistic, front to back, on one command.
#
# Usage: ./run_all.sh
# Requires the `final_paper_pipeline` conda env (see environment.yml) to be active,
# or edit PYTHON below to point at an interpreter with those packages installed.
#
# The Jupyter kernel is pinned explicitly (KERNEL_NAME below, registered once via
# `python -m ipykernel install --user --name final_paper_pipeline ...`) rather than
# left to nbconvert's default kernel resolution: this machine has several
# identically-named "python3" kernelspecs registered across different environments
# (conda base, a system Python, etc.), and which one nbconvert picks by default is
# not guaranteed -- it silently ran one Fig1 notebook execution on the wrong
# interpreter/matplotlib version during development, producing a spurious
# TypeError. Pinning the kernel name removes that ambiguity.

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
KERNEL_NAME="${KERNEL_NAME:-final_paper_pipeline}"
# Per-cell timeout for nbconvert (seconds; -1 = none). Fig8_3cond and Fig9 run long simulations.
CELL_TIMEOUT="${CELL_TIMEOUT:--1}"

echo "=== Final_Paper_Pipeline: run_all ==="
echo "Figures 1-9 and Supplementary Figures 1-5 (+ the RL-by-schedule supplement) of the revised manuscript:"
echo "  Fig1-Fig5 (task, reversal, bandit, Q-learning with choice kernel, Q-value adherence);"
echo "  Fig6 (K-means states: Exploitation, Exploration, Left/Right Bias), Fig7 (one value-guided"
echo "  process vs the mode-free agent), Fig8 = notebooks/Fig8_3cond.ipynb (three reward schedules,"
echo "  fixed-strategy control), Fig9 (marmoset vs PT2026 and Beron mice);"
echo "  SuppFig1-SuppFig5 (SuppFig1 panels a-b are placeholders, not data-derived) and"
echo "  SuppFig_RL_by_schedule (sticky Q-learning by reward schedule, parameter recovery; number assigned later)."
echo "Order matters: Fig9 reads Fig8_3cond.json; SuppFig5 and SuppFig_RL_by_schedule read Fig9.json"
echo "  (SuppFig_RL_by_schedule also reads Fig8_3cond.json)."
echo "Not run: notebooks/Fig8.ipynb (superseded rule-based Fig 8; its outputs are in"
echo "  outputs/*/_archived_rule_based_2026-11-04/) and notebooks/reviewer_analyses/."
echo

NOTEBOOKS=(
  notebooks/Fig1.ipynb
  notebooks/Fig2.ipynb
  notebooks/Fig3.ipynb
  notebooks/Fig4.ipynb
  notebooks/Fig5.ipynb
  notebooks/Fig6.ipynb
  notebooks/Fig7.ipynb
  notebooks/Fig8_3cond.ipynb   # Figure 8; writes Fig8_3cond.json (read by Fig9)
  notebooks/Fig9.ipynb         # reads Fig8_3cond.json; writes Fig9.json (read by SuppFig5 and SuppFig_RL_by_schedule)
  notebooks/SuppFig_RL_by_schedule.ipynb   # RL parameters by schedule + recovery; reads Fig8_3cond.json and Fig9.json
  notebooks/SuppFig1.ipynb
  notebooks/SuppFig2.ipynb
  notebooks/SuppFig3.ipynb
  notebooks/SuppFig4.ipynb
  notebooks/SuppFig5.ipynb     # reads Fig9.json
)

for nb in "${NOTEBOOKS[@]}"; do
  echo "--- Executing $nb ---"
  # nbconvert runs each notebook with its own folder (notebooks/) as working directory,
  # which the notebooks' relative paths ("../outputs", "../config.yaml") rely on
  "$PYTHON" -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name="$KERNEL_NAME" \
    --ExecutePreprocessor.timeout="$CELL_TIMEOUT" "$nb"
done

echo
echo "--- Assembling the Source Data workbook (outputs/Source_Data.xlsx) ---"
"$PYTHON" build_source_data.py

echo
echo "=== Done. Figures in outputs/figures/, values manifests in outputs/values_manifests/,"
echo "    per-panel Source Data in outputs/source_data/ and outputs/Source_Data.xlsx ==="
