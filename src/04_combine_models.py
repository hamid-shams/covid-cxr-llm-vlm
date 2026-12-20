"""Single-model results and out-of-fold stacked combinations of XGBoost with the fine-tuned language models.

Inputs (all out-of-fold, one score per patient):
  pred/baselines.csv                      from 03_baselines.py
  pred/ft_LLM_record_fold{0-4}.csv        from notebook 06
  pred/ft_VLM_{record,xray,record_xray}_fold{0-4}.csv   from notebook 08
Outputs: pred/combination_results.csv, pred/ensemble_comparisons.csv, pred/image_contribution.csv

Version 2 additions
* Paired comparisons between ensembles (with vs without the image models), not only against XGBoost.
* A label-free sensitivity analysis: the average of within-fold standardised scores, which learns no weights
  and therefore cannot leak outcome information through the combiner.
* Note on the stacking design: the combiner for fold f is fitted on the out-of-fold scores of the other folds.
  Those scores came from base models whose training data included fold f, so the procedure is not fully nested.
  The label-free combination and src/09_sensitivity.py (a CPU replica of fully nested stacking) bound the effect.
"""
import glob, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc, brier_score_loss as brier
from sklearn.linear_model import LogisticRegression
from paths import COHORT, PRED


def load_scores():
    D = pd.read_csv(COHORT).set_index("PatientID")[["died", "fold"]]
    D["xgb"] = pd.read_csv(PRED / "baselines.csv").set_index("PatientID")["XGB tuned (nested)"]
    for f in sorted(glob.glob(str(PRED / "ft_*_fold*.csv"))):
        run = re.sub(r"^ft_", "", f.split("/")[-1]).rsplit("_fold", 1)[0]
        s = pd.read_csv(f).set_index("PatientID").score
        D[run] = D[run].fillna(s) if run in D else s
    assert not D.isna().any().any(), D.isna().sum()
    return D


D = load_scores(); y = D.died.values.astype(int); F = D.fold.values
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
S = {"XGB": logit(D.xgb.values), "LLM": D.LLM_record.values, "VLM record": D.VLM_record.values,
     "VLM CXR": D.VLM_xray.values, "VLM record+CXR": D.VLM_record_xray.values}


def stack(keys):
    """Logistic regression on the other folds' scores, applied to the held-out fold."""
    X = np.column_stack([S[k] for k in keys]); out = np.zeros(len(y))
    for f in sorted(set(F)):
        out[F == f] = LogisticRegression(max_iter=1000).fit(X[F != f], y[F != f]).predict_proba(X[F == f])[:, 1]
    return out


rng = np.random.default_rng(0)
B = [b for b in (rng.integers(0, len(y), len(y)) for _ in range(2000)) if 0 < y[b].sum() < len(y)]

print("Single models (raw scores):")
for k, v in S.items():
    ci = np.percentile([auc(y[b], v[b]) for b in B], [2.5, 97.5])
    print(f"  {k:16s} AUROC {auc(y, v):.3f} ({ci[0]:.3f}-{ci[1]:.3f})")
d = np.array([auc(y[b], S["VLM record+CXR"][b]) - auc(y[b], S["VLM record"][b]) for b in B])
print(f"  Adding the CXR to the VLM: dAUROC {auc(y, S['VLM record+CXR']) - auc(y, S['VLM record']):+.3f} "
      f"({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")

R = {"XGBoost alone": stack(["XGB"]), "LLM alone": stack(["LLM"])}
for keys in [["XGB", "LLM"], ["XGB", "VLM record"], ["XGB", "VLM CXR"], ["XGB", "LLM", "VLM CXR"], ["XGB", "LLM", "VLM record", "VLM CXR"]]:
    R[" + ".join(keys)] = stack(keys)
def cal_int_slope(p):
    """Calibration intercept (calibration-in-the-large, linear predictor as offset) and slope."""
    lp = logit(p); slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]; a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp))); a += (y - q).sum() / (q * (1 - q)).sum()
    return a, slope


base = np.array([auc(y[b], R["XGBoost alone"][b]) for b in B]); a0 = auc(y, R["XGBoost alone"])
rows = []
for k, r in R.items():
    bs = np.array([auc(y[b], r[b]) for b in B]); diff = bs - base
    rows.append([k, auc(y, r), *np.percentile(bs, [2.5, 97.5]), brier(y, r), *cal_int_slope(r), auc(y, r) - a0, *np.percentile(diff, [2.5, 97.5])])
T = pd.DataFrame(rows, columns=["model", "AUROC", "lo", "hi", "Brier", "cal_intercept", "cal_slope", "dAUROC_vs_XGB", "d_lo", "d_hi"])
print("\nRecalibrated and stacked (out-of-fold):\n", T.round(3).to_string(index=False))
T.to_csv(PRED / "combination_results.csv", index=False)


def zavg(keys):
    """Label-free combination: mean of scores standardised within each held-out fold (no learned weights)."""
    out = np.zeros(len(y))
    for f in sorted(set(F)):
        m = F == f
        out[m] = np.mean([(S[k][m] - S[k][m].mean()) / S[k][m].std() for k in keys], axis=0)
    return out


SETS = {"A: XGB": ["XGB"], "B: XGB+LLM": ["XGB", "LLM"], "C: XGB+LLM+VLM CXR": ["XGB", "LLM", "VLM CXR"],
        "D: XGB+LLM+VLM record+VLM CXR": ["XGB", "LLM", "VLM record", "VLM CXR"]}
PAIRS = [("B: XGB+LLM", "A: XGB"), ("C: XGB+LLM+VLM CXR", "B: XGB+LLM"), ("D: XGB+LLM+VLM record+VLM CXR", "B: XGB+LLM"),
         ("D: XGB+LLM+VLM record+VLM CXR", "C: XGB+LLM+VLM CXR"), ("C: XGB+LLM+VLM CXR", "A: XGB"), ("D: XGB+LLM+VLM record+VLM CXR", "A: XGB")]
rows = []
for method, fn in [("stacked", stack), ("label-free average", zavg)]:
    Q = {k: fn(v) for k, v in SETS.items()}
    BS = {k: np.array([auc(y[b], q[b]) for b in B]) for k, q in Q.items()}
    for k, q in Q.items():
        rows.append([method, k, "", auc(y, q), *np.percentile(BS[k], [2.5, 97.5])])
    for a, b_ in PAIRS:
        dd = BS[a] - BS[b_]
        rows.append([method, a, b_, auc(y, Q[a]) - auc(y, Q[b_]), *np.percentile(dd, [2.5, 97.5])])
C = pd.DataFrame(rows, columns=["method", "model", "compared_with", "AUROC_or_difference", "lo", "hi"])
print("\nEnsemble comparisons (paired bootstrap, 2,000 resamples):\n", C.round(4).to_string(index=False))
C.to_csv(PRED / "ensemble_comparisons.csv", index=False)

# ---- contribution of the image before and after fine-tuning ----
zs = lambda n: pd.read_csv(PRED / f"zeroshot_{n}.csv").set_index("PatientID").score.reindex(D.index).values
rows = []
for label, a, b_ in [("zero-shot", zs("VLM_record_X-ray"), zs("VLM_record")), ("fine-tuned", S["VLM record+CXR"], S["VLM record"])]:
    dd = np.array([auc(y[b], a[b]) - auc(y[b], b_[b]) for b in B])
    rows.append([label, auc(y, b_), auc(y, a), auc(y, a) - auc(y, b_), *np.percentile(dd, [2.5, 97.5])])
I = pd.DataFrame(rows, columns=["setting", "AUROC_record", "AUROC_record_CXR", "dAUROC", "lo", "hi"])
print("\nAdding the chest X-ray to the VLM:\n", I.round(4).to_string(index=False))
I.to_csv(PRED / "image_contribution.csv", index=False)

# ---- Table 2: every single model, same 2,000 paired resamples ----
sig = lambda v: 1 / (1 + np.exp(-v))
b0 = pd.read_csv(PRED / "baselines.csv").set_index("PatientID").reindex(D.index)
T2 = [("zero-shot", "LLM", "Record", zs("LLM_record"), False), ("zero-shot", "LLM", "Record + 3 similar patients", zs("LLM_record_RAG"), False),
      ("zero-shot", "VLM", "Record", zs("VLM_record"), False), ("zero-shot", "VLM", "Record + CXR", zs("VLM_record_X-ray"), False),
      ("zero-shot", "VLM", "Record + CXR + 3 similar patients", zs("VLM_record_X-ray_RAG"), False), ("zero-shot", "VLM", "CXR only (cropped)", zs("VLM_X-ray"), False),
      ("zero-shot", "VLM", "CXR only (full film)", zs("VLM_X-ray_full"), False),
      ("fine-tuned", "LLM", "Record", sig(S["LLM"]), True), ("fine-tuned", "VLM", "Record", sig(S["VLM record"]), True),
      ("fine-tuned", "VLM", "CXR only", sig(S["VLM CXR"]), True), ("fine-tuned", "VLM", "Record + CXR", sig(S["VLM record+CXR"]), True),
      ("baseline", "Logistic regression", "Record features", b0["LogReg tuned"].values, True), ("baseline", "Random forest", "Record features", b0["RandomForest"].values, True),
      ("baseline", "XGBoost", "Record features", b0["XGB tuned (nested)"].values, True)]
rows = []
for st, m, inp, v, br in T2:
    rows.append([st, m, inp, auc(y, v), *np.percentile([auc(y[b], v[b]) for b in B], [2.5, 97.5]), brier(y, v) if br else np.nan])
T2 = pd.DataFrame(rows, columns=["stage", "model", "inputs", "AUROC", "lo", "hi", "Brier"])
print("\nTable 2:\n", T2.round(3).to_string(index=False)); T2.to_csv(PRED / "table2.csv", index=False)
