"""Fully nested stacking of XGBoost + the fine-tuned LLM (post hoc, version 2).

In 04_combine_models.py the combiner for outer fold f is fitted on out-of-fold scores whose base models were trained
with fold f. Here the combiner for fold f is fitted only on INNER out-of-fold scores: for every other fold g, each base
model is retrained on the three folds that are neither f nor g and scores fold g. Fold f is never seen by anything used
to build its combiner. The combiner is then applied to fold f's usual out-of-fold scores (base models trained on all
four other folds), exactly as in 04_combine_models.py.

Inputs:  pred/nested/ft_LLM_record_inner_f{f}_g{g}.csv  (20 GPU runs, kaggle/v2_nested_and_fullfilm.py)
         pred/nested/xgb_inner.csv                       (computed here on CPU the first time, then reused)
Output:  pred/nested_llm_stacking.csv
"""
import glob, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc, brier_score_loss as brier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier
from features import load, feature_matrix, log_skewed
from paths import PRED
warnings.filterwarnings("ignore")

c, d = load(); Z = log_skewed(feature_matrix(d)); y = c.died.values.astype(int); F = c.fold.values; ids = c.index.values
N = PRED / "nested"; N.mkdir(exist_ok=True)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

# ---- XGBoost inner out-of-fold predictions (same nested tuning as 03_baselines.py) ----
if not (N / "xgb_inner.csv").exists():
    K = StratifiedKFold(5, shuffle=True, random_state=1)
    grid = dict(n_estimators=[100, 200, 300, 500], max_depth=[1, 2, 3, 4], learning_rate=[.01, .03, .06], subsample=[.6, .8],
                colsample_bytree=[.3, .5, .8], min_child_weight=[1, 5, 10], reg_lambda=[1, 5, 20])
    rows = []
    for f in range(5):
        for g in range(5):
            if g == f: continue
            tr, te = ~np.isin(F, [f, g]), F == g
            m = RandomizedSearchCV(XGBClassifier(random_state=0, n_jobs=1), grid, n_iter=40, cv=K, scoring="neg_log_loss", random_state=0, n_jobs=2)
            p = m.fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
            rows += [(f, g, i, s) for i, s in zip(ids[te], p)]
            print(f"XGB inner f{f} g{g} done", flush=True)
    pd.DataFrame(rows, columns=["outer", "inner", "PatientID", "score"]).to_csv(N / "xgb_inner.csv", index=False)
X_in = pd.read_csv(N / "xgb_inner.csv")

files = sorted(glob.glob(str(N / "ft_LLM_record_inner_f*_g*.csv")))
if len(files) < 20:
    raise SystemExit(f"{len(files)} of 20 inner LLM runs found in {N}; run kaggle/v2_nested_and_fullfilm.py first.")
L_in = pd.concat([pd.read_csv(fn).assign(outer=int(fn.split("_f")[-1][0]), inner=int(fn.split("_g")[-1][0])) for fn in files])

# outer out-of-fold scores (as in 04_combine_models.py)
xgb = logit(pd.read_csv(PRED / "baselines.csv").set_index("PatientID")["XGB tuned (nested)"].reindex(ids).values)
llm = pd.concat([pd.read_csv(f) for f in glob.glob(str(PRED / "ft_LLM_record_fold*.csv"))]).set_index("PatientID").score.reindex(ids).values
OUT = {"XGB": xgb, "LLM": llm}


def inner_matrix(f, keys):
    """Training matrix for outer fold f: inner OOF scores of the patients in the other four folds."""
    cols = []
    for k in keys:
        t = (X_in if k == "XGB" else L_in); t = t[t.outer == f].set_index("PatientID").score
        v = t.reindex(ids[F != f]).values
        cols.append(logit(v) if k == "XGB" else v)
    M = np.column_stack(cols); assert np.isfinite(M).all(), (f, keys)
    return M


def stack(keys, nested):
    X = np.column_stack([OUT[k] for k in keys]); out = np.zeros(len(y))
    for f in range(5):
        Xtr = inner_matrix(f, keys) if nested else X[F != f]
        out[F == f] = LogisticRegression(max_iter=1000).fit(Xtr, y[F != f]).predict_proba(X[F == f])[:, 1]
    return out


rng = np.random.default_rng(0)
B = [b for b in (rng.integers(0, len(y), len(y)) for _ in range(2000)) if 0 < y[b].sum() < len(y)]
R = {}
for nested in (False, True):
    for keys in (["XGB"], ["LLM"], ["XGB", "LLM"]):
        R[("nested" if nested else "non-nested", " + ".join(keys))] = stack(keys, nested)
ba = {k: np.array([auc(y[b], v[b]) for b in B]) for k, v in R.items()}
rows = []
for (design, model), v in R.items():
    lo, hi = np.percentile(ba[(design, model)], [2.5, 97.5])
    d = ba[(design, model)] - ba[(design, "XGB")]
    rows.append([design, model, auc(y, v), lo, hi, brier(y, v), auc(y, v) - auc(y, R[(design, "XGB")]), *np.percentile(d, [2.5, 97.5])])
for model in ("XGB", "XGB + LLM"):
    d = ba[("non-nested", model)] - ba[("nested", model)]
    rows.append(["non-nested minus nested", model, auc(y, R[("non-nested", model)]) - auc(y, R[("nested", model)]), *np.percentile(d, [2.5, 97.5]),
                 np.nan, np.nan, np.nan, np.nan])
T = pd.DataFrame(rows, columns=["design", "model", "AUROC", "lo", "hi", "Brier", "dAUROC_vs_XGB", "d_lo", "d_hi"])
print(T.round(4).to_string(index=False)); T.to_csv(PRED / "nested_llm_stacking.csv", index=False)
