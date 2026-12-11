"""Clinical-utility and robustness analyses (Table 4, Figure 6, Supplementary Table S1).

* Decision curves: net benefit of acting on each model's risk across threshold probabilities.
* Capacity-constrained triage: if a ward can review only the top k% highest-risk patients,
  how many of the deaths does each model place in that group?
* Calibration intercept and slope of the recalibrated models.
* Subgroups (age, sex, hypoxaemia): AUROC and the added value of the chest X-ray.
All scores are out-of-fold; single models are recalibrated by out-of-fold logistic regression,
exactly as in 04_combine_models.py.
"""
import glob, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from paths import COHORT, PRED, FIGURES
from features import load, feature_matrix

c, d = load(); X = feature_matrix(d)
D = c[["died", "fold"]].copy()
D["xgb"] = pd.read_csv(PRED / "baselines.csv").set_index("PatientID")["XGB tuned (nested)"]
for f in sorted(glob.glob(str(PRED / "ft_*_fold*.csv"))):
    run = re.sub(r"^ft_", "", f.split("/")[-1]).rsplit("_fold", 1)[0]
    s = pd.read_csv(f).set_index("PatientID").score
    D[run] = D[run].fillna(s) if run in D else s
y = D.died.values.astype(int); F = D.fold.values; n = len(y)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
S = {"XGB": logit(D.xgb.values), "LLM": D.LLM_record.values, "VR": D.VLM_record.values,
     "VX": D.VLM_xray.values, "VRX": D.VLM_record_xray.values}

def stack(keys):
    Z = np.column_stack([S[k] for k in keys]); out = np.zeros(n)
    for f in sorted(set(F)):
        out[F == f] = LogisticRegression(max_iter=1000).fit(Z[F != f], y[F != f]).predict_proba(Z[F == f])[:, 1]
    return out

P = {"XGBoost": stack(["XGB"]), "Fine-tuned LLM": stack(["LLM"]), "Fine-tuned VLM (record)": stack(["VR"]),
     "Fine-tuned VLM (record + X-ray)": stack(["VRX"]), "Stacked ensemble": stack(["XGB", "LLM", "VR", "VX"])}
rng = np.random.default_rng(0)
B = [b for b in (rng.integers(0, n, n) for _ in range(2000)) if 0 < y[b].sum() < n]

# ---- capacity-constrained triage (Table 4) ----
def flagged(p, k):
    return p >= np.sort(p)[::-1][int(round(k * len(p))) - 1]
rows = []
for k in (0.10, 0.20, 0.30):
    for name, p in P.items():
        m = flagged(p, k); tp = (m & (y == 1)).sum()
        sens_b = [((flagged(p[b], k)) & (y[b] == 1)).sum() / y[b].sum() for b in B]
        rows.append([f"Top {int(k*100)}%", name, m.sum(), tp, y.sum(), tp / y.sum(), *np.percentile(sens_b, [2.5, 97.5]), tp / m.sum()])
T4 = pd.DataFrame(rows, columns=["capacity", "model", "flagged", "deaths_flagged", "deaths", "sensitivity", "sens_lo", "sens_hi", "PPV"])
# paired difference in deaths captured, ensemble vs XGBoost and VLM record+X-ray vs record
for k in (0.10, 0.20, 0.30):
    for a, b_ in [("Stacked ensemble", "XGBoost"), ("Fine-tuned VLM (record + X-ray)", "Fine-tuned VLM (record)")]:
        dd = [((flagged(P[a][b], k) & (y[b] == 1)).sum() - (flagged(P[b_][b], k) & (y[b] == 1)).sum()) / y[b].sum() for b in B]
        d0 = ((flagged(P[a], k) & (y == 1)).sum() - (flagged(P[b_], k) & (y == 1)).sum()) / y.sum()
        print(f"Top {int(k*100)}%: {a} vs {b_}: dSensitivity {d0:+.3f} ({np.percentile(dd, 2.5):+.3f} to {np.percentile(dd, 97.5):+.3f})")
print("\nCapacity-constrained triage:\n", T4.round(3).to_string(index=False))
T4.to_csv(PRED / "triage_capacity.csv", index=False)

# ---- calibration intercept and slope ----
print("\nCalibration (intercept, slope):")
cal = []
for name, p in P.items():
    lp = logit(p)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]
    # calibration-in-the-large: intercept with the linear predictor as offset (one Newton solve)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp))); a += (y - q).sum() / (q * (1 - q)).sum()
    cal.append([name, a, slope]); print(f"  {name:32s} intercept {a:+.3f}  slope {slope:.3f}")
pd.DataFrame(cal, columns=["model", "intercept", "slope"]).to_csv(PRED / "calibration.csv", index=False)

# ---- decision curves (Figure 6) ----
th = np.linspace(0.02, 0.60, 59)
def nb(p, t):
    m = p >= t; return ((m & (y == 1)).sum() - (m & (y == 0)).sum() * t / (1 - t)) / n
prev = y.mean()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=220)
ax.plot(th, [prev - (1 - prev) * t / (1 - t) for t in th], color="#7f7f7f", lw=1, ls="--", label="Treat all")
ax.axhline(0, color="#bfbfbf", lw=1, label="Treat none")
style = {"XGBoost": ("#1f3864", "-", 1.4), "Fine-tuned LLM": ("#c55a11", "-", 1.4), "Fine-tuned VLM (record)": ("#548235", "--", 1.2),
         "Fine-tuned VLM (record + X-ray)": ("#7030a0", ":", 1.4), "Stacked ensemble": ("#c00000", "-", 2.0)}
NB = {}
for name, p in P.items():
    NB[name] = [nb(p, t) for t in th]; col, ls, lw = style[name]
    ax.plot(th, NB[name], color=col, ls=ls, lw=lw, label=name)
ax.set_xlim(0.02, 0.6); ax.set_ylim(-0.02, 0.17); ax.set_xlabel("Threshold probability of in-hospital death"); ax.set_ylabel("Net benefit")
ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIGURES / "fig_dca.png"); plt.close(fig)
pd.DataFrame({"threshold": th, **NB}).to_csv(PRED / "decision_curves.csv", index=False)
for t in (0.10, 0.20, 0.30):
    i = int(np.argmin(abs(th - t)))
    print(f"Net benefit at {t:.2f}: " + ", ".join(f"{k} {v[i]:.3f}" for k, v in NB.items()))

# ---- subgroups (Supplementary Table S1) ----
spo2 = X[[c_ for c_ in X if "oxygen" in c_.lower()][0]].values
G = {"Age 18–59": X.age.values == 0, "Age 60–74": X.age.values == 1, "Age 75–90": X.age.values == 2,
     # sex is not a predictor (see README) but is reported as a subgroup
     "Male": (d.gender_concept_name == "MALE").values, "Female": (d.gender_concept_name == "FEMALE").values,
     "SpO2 < 90%": spo2 < 90, "SpO2 ≥ 90%": spo2 >= 90}
rows = []
for g, m in G.items():
    m = m & ~np.isnan(spo2) if "SpO2" in g else m
    idx = np.where(m)[0]; yy = y[idx]
    bs = [idx[b] for b in (rng.integers(0, len(idx), len(idx)) for _ in range(1000))]
    bs = [b for b in bs if 0 < y[b].sum() < len(b)]
    r = [g, len(idx), int(yy.sum())]
    for k in ["XGBoost", "Fine-tuned LLM", "Stacked ensemble"]:
        r.append(auc(yy, P[k][idx]))
    dx = [auc(y[b], S["VRX"][b]) - auc(y[b], S["VR"][b]) for b in bs]
    r += [auc(yy, S["VRX"][idx]) - auc(yy, S["VR"][idx]), *np.percentile(dx, [2.5, 97.5])]
    rows.append(r)
TS = pd.DataFrame(rows, columns=["subgroup", "n", "deaths", "AUROC_XGBoost", "AUROC_LLM", "AUROC_ensemble", "dAUROC_xray", "d_lo", "d_hi"])
print("\nSubgroups:\n", TS.round(3).to_string(index=False))
TS.to_csv(PRED / "subgroups.csv", index=False)
