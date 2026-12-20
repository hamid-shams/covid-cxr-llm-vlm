#!/usr/bin/env bash
# Rebuilds every table, statistical result and figure in the paper from the clinical file and the saved predictions (CPU only, about 5 minutes).
# The GPU steps (image download, U-Net, fine-tuning) are in notebooks/ and their outputs are already in pred/.
set -euo pipefail
cd "$(dirname "$0")/src"
echo "== Text records (data/records.csv)";            python 02_build_records.py
echo "== Conventional baselines (pred/baselines.csv)"; python 03_baselines.py
echo "== Model results and combinations";             python 04_combine_models.py
echo "== Clinical utility, calibration, subgroups"; python 08_decision_analysis.py
echo "== Sensitivity analyses (post hoc)";          python 09_sensitivity.py
echo "== Fully nested XGBoost + LLM stacking (post hoc; uses the saved GPU inner runs)"; python 10_nested_stacking.py
echo "== Table 1";                                    python 05_table1.py
echo "== Result figures (figures/)";                  python 06_result_figures.py
echo "== Procedure figures (figures/)";               python 07_procedure_figures.py
echo "Done. Compare with expected_results.txt"
