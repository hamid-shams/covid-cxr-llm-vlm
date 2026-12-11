#!/usr/bin/env bash
# Reproduces every table, number and figure in the paper from the files in this repository (CPU only, about 2 minutes).
# The GPU steps (image download, U-Net, fine-tuning) are in notebooks/ and their outputs are already in pred/.
set -euo pipefail
cd "$(dirname "$0")/src"
echo "== Text records (data/records.csv)";            python 02_build_records.py
echo "== Conventional baselines (pred/baselines.csv)"; python 03_baselines.py
echo "== Model results and combinations";             python 04_combine_models.py
echo "== Clinical utility, calibration, subgroups"; python 08_decision_analysis.py
echo "== Table 1";                                    python 05_table1.py
echo "== Result figures (figures/)";                  python 06_result_figures.py
echo "== Procedure figures (figures/)";               python 07_procedure_figures.py
echo "Done. Compare with expected_results.txt"
