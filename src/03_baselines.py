"""Conventional baselines on the 41 admission predictors, evaluated out-of-fold on the paper's folds.

Logistic regression (cross-validated L2), random forest, and XGBoost with nested randomized search.
Output: pred/baselines.csv (one out-of-fold probability per patient and model).
"""
import warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
from features import load, feature_matrix, log_skewed
from paths import PRED
warnings.filterwarnings("ignore")

c, d = load()
Z = log_skewed(feature_matrix(d)); y = c.died.values
K = StratifiedKFold(5, shuffle=True, random_state=1)          # inner folds for tuning
grid = dict(n_estimators=[100, 200, 300, 500], max_depth=[1, 2, 3, 4], learning_rate=[.01, .03, .06], subsample=[.6, .8],
            colsample_bytree=[.3, .5, .8], min_child_weight=[1, 5, 10], reg_lambda=[1, 5, 20])
models = {
    "LogReg tuned": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                          LogisticRegressionCV(Cs=np.logspace(-3, 0, 8), cv=K, scoring="neg_log_loss", max_iter=3000)),
    "RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          RandomForestClassifier(800, min_samples_leaf=3, max_features=.2, random_state=0, n_jobs=2)),
    "XGB tuned (nested)": lambda: RandomizedSearchCV(XGBClassifier(random_state=0, n_jobs=1), grid, n_iter=40, cv=K,
                                                     scoring="neg_log_loss", random_state=0, n_jobs=2),
}
rng = np.random.default_rng(0); B = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
P = {}
for name, make in models.items():
    p = np.zeros(len(y))
    for f in range(5):
        tr = (c.fold != f).values
        p[~tr] = make().fit(Z[tr], y[tr]).predict_proba(Z[~tr])[:, 1]
    P[name] = p
    ci = np.percentile([roc_auc_score(y[i], p[i]) for i in B], [2.5, 97.5])
    print(f"{name:20s} AUROC {roc_auc_score(y, p):.3f} ({ci[0]:.3f}-{ci[1]:.3f})  Brier {brier_score_loss(y, p):.3f}")
pd.DataFrame(P, index=c.index).to_csv(PRED / "baselines.csv")
