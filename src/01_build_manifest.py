"""Choose the candidate admission radiographs for each admitted patient.

Keeps AP/PA chest series taken from one day before to one day after admission, on the earliest such day.
The result (manifest.csv) is what notebook 01 downloads; that notebook then keeps one
natural-style film per patient (copies with a ReferencedImageSequence are skipped).
"""
import pandas as pd
from paths import CLINICAL_CSV, IDC_INDEX, DATA

d = pd.read_csv(CLINICAL_CSV)
d = d[d.visit_concept_name == "Inpatient Visit"].copy()
d["visit"] = d.visit_start_datetime.map(pd.Timestamp)
print("inpatients:", len(d))

x = pd.read_pickle(IDC_INDEX)
x["sd"] = pd.to_datetime(x.StudyDate)
x = x[(x.BodyPartExamined == "CHEST") & x.SeriesDescription.isin(["AP", "PA"])
      & ~x.StudyDescription.str.contains("CENTRAL LINE|ABD|LATERAL", na=False)]

m = x.merge(d[["to_patient_id", "visit", "last.status", "was_ventilated"]], left_on="PatientID", right_on="to_patient_id")
m["day"] = (m.sd - m.visit).dt.days
q = m[m.day.between(-1, 1)].copy().reset_index(drop=True)
q = q[(q.day == q.groupby("PatientID").day.transform("min")).values]     # earliest eligible day
k = q.drop_duplicates("PatientID")
print("patients with an eligible film:", len(k), "| deaths:", (k["last.status"] == "deceased").sum())

man = q[["PatientID", "SeriesInstanceUID", "day", "StudyDescription", "series_size_MB"]].sort_values(["PatientID", "SeriesInstanceUID"])
man.to_csv(DATA / "manifest.csv", index=False)
print("saved", DATA / "manifest.csv", "|", len(man), "series")
