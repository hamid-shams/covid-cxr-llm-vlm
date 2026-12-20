# Archived first-analysis predictions (version 1, records included sex)

These are the out-of-fold predictions from the first analysis, made before we found that "sex not recorded"
identifies every patient aged 18-59 who died. They are kept only so the size of that artifact can be measured
(`src/09_sensitivity.py`, Supplementary Table S2). None of the paper's main results use them.

Same folds, models and settings as the current predictions in `pred/`; the only difference is that the admission
records and the tabular predictors included sex. The X-ray-only VLM never saw the record, so it was not re-run and has
no archived copy. `baselines.csv` here used the version-1 logistic regression (imputer and scaler fitted outside its
inner tuning folds).
