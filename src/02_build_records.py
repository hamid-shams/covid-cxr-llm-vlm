"""Text records for the language models, plus the 3 most similar patients from other folds (used for retrieval).

Output: data/records.csv with PatientID, died, fold, record, similar.
The notebooks embed this table, so they run without this script; it is here for transparency.
"""
import numpy as np
from features import load, feature_matrix, log_skewed, record_text
from paths import RECORDS

c, d = load()
X = feature_matrix(d)
c["record"] = [record_text(d.loc[p], d) for p in c.index]

# nearest neighbours on z-scored, log-transformed features, fitted on the other four folds only
Z = log_skewed(X); nn = {}
for f in range(5):
    tr, te = c.index[c.fold != f], c.index[c.fold == f]
    med = Z.loc[tr].median(); A = Z.loc[tr].fillna(med); mu, sd = A.mean(), A.std().replace(0, 1)
    T = ((A - mu) / sd).clip(-3, 3).values
    Q = ((Z.loc[te].fillna(med) - mu) / sd).clip(-3, 3).values
    order = ((Q[:, None] - T[None]) ** 2).sum(-1).argsort(1)
    for i, p in enumerate(te):
        nn[p] = list(tr[order[i, :3]])
c["similar"] = [" ".join(nn[p]) for p in c.index]
assert all(c.fold[q] != c.fold[p] for p in c.index for q in nn[p]), "similar patients must come from other folds"

c.to_csv(RECORDS)
print("saved", RECORDS, "|", X.shape[1], "predictors")
print(c.record.iloc[0])
