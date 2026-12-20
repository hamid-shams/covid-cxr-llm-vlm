# Changelog

## Version 2 (December 2026): revision after pre-submission review

Analysis code
* `src/03_baselines.py`: the logistic regression now tunes C over the whole imputation, scaling and model pipeline
  (the imputer and scaler were previously fitted outside the inner folds). AUROC unchanged at 0.850; XGBoost and
  random forest predictions are identical to version 1. Bootstrap: 2,000 paired resamples, seed 0.
* `src/04_combine_models.py`: paired comparisons between ensembles with and without the image models; a label-free
  combination (within-fold standardised average) as a check on the stacking; the image contribution before and after
  fine-tuning. New outputs: `pred/ensemble_comparisons.csv`, `pred/image_contribution.csv`.
* `src/08_decision_analysis.py`: exactly k% of patients flagged at each triage capacity (ties broken by PatientID);
  XGBoost + LLM reported as its own model; paired differences in deaths flagged (`pred/triage_differences.csv`);
  bootstrap intervals for every subgroup AUROC.
* `kaggle/v2_nested_and_fullfilm.py` (new, GPU, post hoc): fully nested stacking of XGBoost + LLM and a re-run of the
  zero-shot full-film model, whose original predictions were not kept.
* `src/10_nested_stacking.py` (new, post hoc): fully nested XGBoost + LLM stacking from the 20 inner runs in `pred/nested/`
  (with the Kaggle logs): 0.869 vs 0.854, +0.015 (0.004 to 0.025); non-nested minus nested −0.002 (−0.005 to 0.002).
  Full-film zero-shot re-run: AUROC 0.563 (0.512–0.613); original run 0.548, predictions not kept.
* `src/09_sensitivity.py` (new, post hoc): size of the sex artifact for every model, film-timing sensitivity, and a
  CPU replica comparing fully nested with non-nested stacking.
* `src/05_table1.py`: denominators shown when a variable is missing; a "sex not recorded" row.
* `src/06_result_figures.py`, `src/07_procedure_figures.py`, `src/08_decision_analysis.py`: 600-dpi TIFF copies of every figure;
  ROC and calibration figures include XGBoost + LLM.
* Docstrings corrected from 41 to 40 predictors.

Notebooks
* Notebooks 05–08 previously embedded a copy of the admission records that still mentioned sex. They now read
  `data/records.csv` and `pred/baselines.csv` from this repository. The paper's language-model predictions were produced
  by `kaggle/rerun_nosex.py`, which already used the sex-free records.

Data and predictions
* Added `data/xray_selection_log.csv`, `data/selected_film_day.csv`, `data/excluded_patients.csv` and `data/support_device_verification.md` (physician verification: 30/30 flagged and 30/30 sampled unflagged radiographs confirmed; not outcome-blinded).
* Added `pred/archive_v1_with_sex/` (first-analysis predictions).

Documentation
* README: results restated (two-model and four-model ensembles separated; triage attribution corrected), the sex
  artifact quantified per model, the stacking design described, reproducibility claims narrowed.
* `requirements.txt`: CPU package versions pinned to those used for the paper.

## Version 1 (December 2026)
Initial release.
