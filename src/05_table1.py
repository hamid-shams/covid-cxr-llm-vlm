"""Table 1: cohort characteristics by outcome.

Version 2: denominators are shown (n/N) whenever a variable is missing for some patients, and a row reports
patients whose sex is not recorded (the de-identification artifact described in the README)."""
import pandas as pd, json
from paths import CLINICAL_CSV, COHORT, PRED
d=pd.read_csv(CLINICAL_CSV)
m=pd.read_csv(COHORT).merge(d,left_on='PatientID',right_on='to_patient_id')
G=[('All',m),('Died',m[m.died==1]),('Survived',m[m.died==0])]
def f(cond,col):
    out=[]
    for _,g in G:
        k=g[col].notna(); n=int(cond(g[col][k]).sum()); N=int(k.sum())
        out.append(f"{n} ({100*n/max(N,1):.0f}%)" if N==len(g) else f"{n}/{N} ({100*n/max(N,1):.0f}%)")
    return out
rows=[["Patients, n"]+[str(len(g)) for _,g in G]]
for lab,val in [("Age 18–59 y","[18,59]"),("Age 60–74 y","(59,74]"),("Age 75–90 y","(74,90]")]: rows.append([lab]+f(lambda s,v=val:s==v,'age.splits'))
rows.append(["Male sex (of patients with sex recorded)"]+f(lambda s:s=="MALE",'gender_concept_name'))
rows.append(["Sex not recorded"]+[f"{int(g.gender_concept_name.isna().sum())} ({100*g.gender_concept_name.isna().mean():.0f}%)" for _,g in G])
for lab,col in [("Hypertension","htn_v"),("Diabetes","dm_v"),("Coronary artery disease","cad_v"),("Chronic kidney disease","ckd_v"),("COPD","copd_v"),("Malignancy","malignancies_v")]:
    rows.append([lab]+f(lambda s:s=="Yes",col))
rows.append(["Heart failure"]+f(lambda s:s.isin(["HFpEF","HFrEF"]),'hf_ef_v'))
rows.append(["Current or former smoker"]+f(lambda s:s.isin(["Current","Former"]),'smoking_status_v'))
for lab,col in [("SpO2 < 90% at admission","pulseOx.under90"),("Respiratory rate > 24/min","Respiration.over24"),("Lymphocytes < 1,000/µL","Lymphocytes.under1k")]:
    rows.append([lab]+f(lambda s:s==True,col))
rows.append(["ICU admission (hospital course)"]+f(lambda s:s==True,'is_icu'))
rows.append(["Mechanical ventilation (hospital course)"]+f(lambda s:s=="Yes",'was_ventilated'))
json.dump(rows,open(PRED/'table1.json','w'),ensure_ascii=False); [print(r) for r in rows]
