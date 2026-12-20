"""Admission predictors (40 variables; sex is excluded, see README) and the plain-text record given to the language models.

Only information available at admission is used. Hospital-course variables (ICU, ventilation,
length of stay, in-hospital complications) are never used as predictors.
"""
import numpy as np
import pandas as pd
from paths import CLINICAL_CSV, COHORT

# LOINC prefix, display name, unit
NUMERIC = [("8331-1", "temperature", "C"), ("59408-5", "oxygen saturation", "%"), ("9279-1", "respiratory rate", "/min"),
           ("76282-3", "heart rate", "/min"), ("8480-6", "systolic blood pressure", "mmHg"), ("39156-5", "BMI", ""),
           ("33256-9", "white cells", "K/uL"), ("751-8", "neutrophils", "K/uL"), ("731-0", "lymphocytes", "K/uL"),
           ("1988-5", "CRP", "mg/dL"), ("75241-0", "procalcitonin", "ng/mL"), ("2276-4", "ferritin", "ng/mL"),
           ("48058-2", "D-dimer", "ng/mL"), ("6598-7", "troponin T", "ng/mL"), ("33762-6", "NT-proBNP", "pg/mL"),
           ("2524-7", "lactate", "mmol/L"), ("2160-0", "creatinine", "mg/dL"), ("3094-0", "urea nitrogen", "mg/dL"),
           ("2951-2", "sodium", "mmol/L"), ("2823-3", "potassium", "mmol/L"), ("1963-8", "bicarbonate", "mmol/L"),
           ("2345-7", "glucose", "mg/dL"), ("1920-8", "AST", "U/L"), ("1744-2", "ALT", "U/L")]
CONDITIONS = dict(htn_v="hypertension", dm_v="diabetes", cad_v="coronary artery disease", hf_ef_v="heart failure",
                  ckd_v="chronic kidney disease", malignancies_v="cancer", copd_v="COPD", other_lung_disease_v="other lung disease")
SYMPTOMS = dict(cough_v="cough", dyspnea_admission_v="shortness of breath", fever_v="fever", diarrhea_v="diarrhea", nausea_v="nausea")
AGE_TEXT = {"[18,59]": "18-59", "(59,74]": "60-74", "(74,90]": "75 or older"}
SKEWED = ["CRP", "procalcitonin", "ferritin", "D-dimer", "troponin T", "NT-proBNP", "lactate", "creatinine", "urea nitrogen",
          "AST", "ALT", "glucose", "white cells", "neutrophils", "lymphocytes", "days"]


def load():
    """Cohort (with folds) and the matching rows of the clinical file."""
    c = pd.read_csv(COHORT).set_index("PatientID")
    d = pd.read_csv(CLINICAL_CSV).set_index("to_patient_id").loc[c.index]
    return c, d


def column(d, loinc):
    return next(x for x in d if x.startswith(loinc))


def feature_matrix(d):
    X = pd.DataFrame(index=d.index)
    X["age"] = d["age.splits"].map({"[18,59]": 0, "(59,74]": 1, "(74,90]": 2})
    # Sex is NOT used: in the public release it is suppressed for every patient aged 18-59 who died
    # (21 of 21), so its missingness would leak the outcome. See README, "Known data artifact".
    for k in {**CONDITIONS, **SYMPTOMS}:
        X[k] = d[k].map(lambda v: np.nan if pd.isna(v) else float(v != "No"))
    X["smoke"] = d.smoking_status_v.map({"Never": 0.0, "Former": 1.0, "Current": 2.0})
    X["days"] = d.days_prior_sx
    for k, n, _ in NUMERIC:
        X[n] = d[column(d, k)]
    return X


def log_skewed(X):
    Z = X.copy()
    for k in SKEWED:
        Z[k] = np.log1p(Z[k].clip(lower=0))
    return Z


def record_text(r, d):
    """One patient's admission record as a short paragraph. Missing items are listed, not invented."""
    miss = []

    def yes_no(D, name):
        if all(pd.isna(r[k]) for k in D):
            miss.append(name); return ""
        y = [v for k, v in D.items() if not pd.isna(r[k]) and r[k] != "No"]
        return f"{name.capitalize()}: {', '.join(y) or 'none reported'}. "

    s = f"Age {AGE_TEXT[r['age.splits']]}. " + yes_no(CONDITIONS, "conditions") + yes_no(SYMPTOMS, "symptoms")
    if pd.isna(r.smoking_status_v): miss.append("smoking")
    else: s += f"Smoking: {r.smoking_status_v.lower()}. "
    if pd.isna(r.days_prior_sx): miss.append("days of symptoms")
    else: s += f"Days of symptoms: {r.days_prior_sx:g}. "
    vals = []
    for k, n, u in NUMERIC:
        z = r[column(d, k)]
        if pd.isna(z): miss.append(n)
        else: vals.append(f"{n} {z:g}{'' if u in ('%', '/min') else ' '}{u}".strip())
    return s + "First measurements: " + ", ".join(vals) + "." + (f" Not recorded: {', '.join(miss)}." if miss else "")
