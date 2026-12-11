"""Single-model results and out-of-fold stacked combinations of XGBoost with the fine-tuned language models.

Inputs (all out-of-fold, one score per patient):
  pred/baselines.csv                      from 03_baselines.py
  pred/ft_LLM_record_fold{0-4}.csv        from notebook 06
  pred/ft_VLM_{record,xray,record_xray}_fold{0-4}.csv   from notebook 08
Output: pred/combination_results.csv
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
base = np.array([auc(y[b], R["XGBoost alone"][b]) for b in B]); a0 = auc(y, R["XGBoost alone"])
rows = []
for k, r in R.items():
    bs = np.array([auc(y[b], r[b]) for b in B]); diff = bs - base
    rows.append([k, auc(y, r), *np.percentile(bs, [2.5, 97.5]), brier(y, r), auc(y, r) - a0, *np.percentile(diff, [2.5, 97.5])])
T = pd.DataFrame(rows, columns=["model", "AUROC", "lo", "hi", "Brier", "dAUROC_vs_XGB", "d_lo", "d_hi"])
print("\nRecalibrated and stacked (out-of-fold):\n", T.round(3).to_string(index=False))
T.to_csv(PRED / "combination_results.csv", index=False)
