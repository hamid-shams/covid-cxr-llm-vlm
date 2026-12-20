"""Sensitivity analyses added in version 2 (Supplementary Tables S2-S4). All post hoc.

S2  Size of the sex de-identification artifact: the same models and folds with and without sex
    (archived version-1 predictions in pred/archive_v1_with_sex/ versus the current predictions).
S3  Timing of the radiograph: results restricted to films taken on or before the day of admission
    (excludes the 9 films taken the day after admission).
S4  Fully nested versus non-nested stacking, on a CPU replica with three conventional base models
    (logistic regression, random forest, XGBoost with fixed settings). The fine-tuned language models
    are too expensive to re-train inside inner folds, so this replica measures how much the non-nested
    design used in 04_combine_models.py can bias a stacked AUROC on this cohort.
Outputs: pred/sex_artifact.csv, pred/timing_sensitivity.csv, pred/nested_stacking.csv
"""
import glob, re, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from paths import COHORT, PRED, DATA, CLINICAL_CSV
from features import load, feature_matrix, log_skewed
warnings.filterwarnings("ignore")

c = pd.read_csv(COHORT).set_index("PatientID"); y = c.died.values.astype(int); F = c.fold.values; n = len(y)
rng = np.random.default_rng(0)
B = [b for b in (rng.integers(0, n, n) for _ in range(2000)) if 0 < y[b].sum() < n]
raw = pd.read_csv(CLINICAL_CSV).set_index("to_patient_id")
young = raw.loc[c.index, "age.splits"].eq("[18,59]").values


def oof(pattern):
    fs = sorted(glob.glob(str(pattern)))
    assert fs, pattern
    return pd.concat([pd.read_csv(f) for f in fs]).set_index("PatientID").score.reindex(c.index).values


# ---------------- S2: sex artifact ----------------
dead = raw["last.status"].eq("deceased"); miss = raw.gender_concept_name.isna(); yg = raw["age.splits"].eq("[18,59]")
cc = raw.loc[c.index]
print(f"Full clinical file: sex missing {miss.sum()} (deaths {(miss & dead).sum()}); deaths aged 18-59 {(dead & yg).sum()}, "
      f"of whom sex missing {(dead & yg & miss).sum()}")
print(f"Analysis cohort:   sex missing {cc.gender_concept_name.isna().sum()} (deaths {(cc.gender_concept_name.isna() & cc['last.status'].eq('deceased')).sum()}); "
      f"deaths aged 18-59 {(young & (y == 1)).sum()}")
_, d0 = load(); Xm = feature_matrix(d0)
mm = sorted(((max(auc(y, Xm[k].isna()), 1 - auc(y, Xm[k].isna())), k) for k in Xm if Xm[k].isna().any()), reverse=True)[:3]
dr = sorted(((y[Xm[k].isna().values].mean(), k, int(Xm[k].isna().sum())) for k in Xm if Xm[k].isna().sum() >= 5), reverse=True)[:3]
print(f"Death rate when missing: sex {y[cc.gender_concept_name.isna().values].mean():.3f} (n={cc.gender_concept_name.isna().sum()}); "
      "highest among predictors missing for >= 5 patients: " + ", ".join(f"{k} {v:.3f} (n={m})" for v, k, m in dr))
print(f"Missing sex vs outcome, AUROC {auc(y, cc.gender_concept_name.isna()):.3f}; strongest missingness among the 40 predictors: "
      + ", ".join(f"{k} {v:.3f}" for v, k in mm))
A = PRED / "archive_v1_with_sex"
b1 = pd.read_csv(A / "baselines.csv").set_index("PatientID").reindex(c.index)
b2 = pd.read_csv(PRED / "baselines.csv").set_index("PatientID").reindex(c.index)
pairs = {
    "Logistic regression": (b1["LogReg tuned"].values, b2["LogReg tuned"].values),
    "Random forest": (b1["RandomForest"].values, b2["RandomForest"].values),
    "XGBoost": (b1["XGB tuned (nested)"].values, b2["XGB tuned (nested)"].values),
    "LLM, zero-shot": (oof(A / "zeroshot_LLM_record.csv"), oof(PRED / "zeroshot_LLM_record.csv")),
    "VLM record, zero-shot": (oof(A / "zeroshot_VLM_record.csv"), oof(PRED / "zeroshot_VLM_record.csv")),
    "LLM, fine-tuned": (oof(A / "ft_LLM_record_fold*.csv"), oof(PRED / "ft_LLM_record_fold*.csv")),
    "VLM record, fine-tuned": (oof(A / "ft_VLM_record_fold*.csv"), oof(PRED / "ft_VLM_record_fold*.csv")),
    "VLM record + CXR, fine-tuned": (oof(A / "ft_VLM_record_xray_fold*.csv"), oof(PRED / "ft_VLM_record_xray_fold*.csv")),
    "VLM CXR only, fine-tuned (never saw the record)": (oof(PRED / "ft_VLM_xray_fold*.csv"), oof(PRED / "ft_VLM_xray_fold*.csv")),
}
rows = []
for k, (o, w) in pairs.items():
    assert np.isfinite(o).all() and np.isfinite(w).all(), k
    dd = [auc(y[b], o[b]) - auc(y[b], w[b]) for b in B]
    rows.append([k, auc(y, o), auc(y, w), auc(y, o) - auc(y, w), *np.percentile(dd, [2.5, 97.5]),
                 auc(y[young], o[young]), auc(y[young], w[young])])
S2 = pd.DataFrame(rows, columns=["model", "AUROC_with_sex", "AUROC_without_sex", "difference", "lo", "hi",
                                 "AUROC_18_59_with", "AUROC_18_59_without"])
print("\nS2. With versus without sex:\n", S2.round(3).to_string(index=False)); S2.to_csv(PRED / "sex_artifact.csv", index=False)

# ---------------- S3: timing of the radiograph ----------------
day = pd.read_csv(DATA / "selected_film_day.csv").set_index("PatientID").film_day_offset.reindex(c.index).values
keep = day <= 0
print(f"\nFilm day relative to the admission date: {dict(zip(*np.unique(day, return_counts=True)))}")
vr, vrx = oof(PRED / "ft_VLM_record_fold*.csv"), oof(PRED / "ft_VLM_record_xray_fold*.csv")
models = {"XGBoost": b2["XGB tuned (nested)"].values, "LLM, fine-tuned": oof(PRED / "ft_LLM_record_fold*.csv"),
          "VLM CXR only": oof(PRED / "ft_VLM_xray_fold*.csv"), "VLM record": vr, "VLM record + CXR": vrx}
yk = y[keep]; idx = np.where(keep)[0]
rk = np.random.default_rng(0)
Bk = [idx[b] for b in (rk.integers(0, len(idx), len(idx)) for _ in range(2000))]
Bk = [b for b in Bk if 0 < y[b].sum() < len(b)]
rows = [[k, auc(y, v), auc(yk, v[keep])] for k, v in models.items()]
dd = [auc(y[b], vrx[b]) - auc(y[b], vr[b]) for b in Bk]
rows.append(["Adding CXR to the VLM (difference)", auc(y, vrx) - auc(y, vr), auc(yk, vrx[keep]) - auc(yk, vr[keep])])
S3 = pd.DataFrame(rows, columns=["model", "all_925", f"films_on_or_before_admission_day_{keep.sum()}"])
print(f"S3. Excluding {(~keep).sum()} films taken the day after admission ({y[~keep].sum()} deaths):\n", S3.round(4).to_string(index=False))
print(f"   CXR difference, restricted cohort: 95% CI {np.percentile(dd, 2.5):+.4f} to {np.percentile(dd, 97.5):+.4f}")
S3.to_csv(PRED / "timing_sensitivity.csv", index=False)

# ---------------- S4: nested versus non-nested stacking (CPU replica) ----------------
_, d = load(); X = log_skewed(feature_matrix(d)).values
base = {"LR": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        "RF": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), RandomForestClassifier(400, min_samples_leaf=3, random_state=0, n_jobs=2)),
        "XGB": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0, n_jobs=2)}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def base_oof(mask):
    """Out-of-fold base-model predictions computed within `mask`, using the paper's folds."""
    out = {k: np.full(n, np.nan) for k in base}
    for g in np.unique(F[mask]):
        tr, te = mask & (F != g), mask & (F == g)
        for k, m in base.items():
            out[k][te] = m().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return np.column_stack([lg(out[k]) for k in base])


Z = base_oof(np.ones(n, bool)); non_nested = np.zeros(n); nested = np.zeros(n)
for f in range(5):
    tr, te = F != f, F == f
    non_nested[te] = LogisticRegression(max_iter=1000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    Zi = base_oof(tr)                                    # base models re-trained inside the 4 training folds only
    nested[te] = LogisticRegression(max_iter=1000).fit(Zi[tr], y[tr]).predict_proba(Z[te])[:, 1]
dd = [auc(y[b], non_nested[b]) - auc(y[b], nested[b]) for b in B]
S4 = pd.DataFrame([["non-nested (as in 04_combine_models.py)", auc(y, non_nested)], ["fully nested", auc(y, nested)],
                   ["difference", auc(y, non_nested) - auc(y, nested)]], columns=["stacking", "AUROC"])
S4["lo"] = [np.nan, np.nan, np.percentile(dd, 2.5)]; S4["hi"] = [np.nan, np.nan, np.percentile(dd, 97.5)]
print("\nS4. Stacking design (CPU replica, LR + RF + XGB):\n", S4.round(4).to_string(index=False))
S4.to_csv(PRED / "nested_stacking.csv", index=False)
