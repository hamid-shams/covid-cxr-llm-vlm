"""Shared file locations. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SBU_DATA", ROOT / "data"))

# Clinical file from TCIA (COVID-19-NY-SBU), downloaded by the user
CLINICAL_CSV = Path(os.environ.get("SBU_CLINICAL_CSV", DATA / "deidentified_overlap_tcia.csv.cleaned.csv_20210806.csv"))
# Imaging Data Commons series index for the collection (made by 00_idc_index.py)
IDC_INDEX = Path(os.environ.get("SBU_IDC_INDEX", DATA / "idc_series_index.pkl"))
# Cohort with the cross-validation folds used in the paper (PatientID, died, fold)
COHORT = Path(os.environ.get("SBU_COHORT", DATA / "cohort_folds.csv"))
# Text records, similar-patient lists and simple scores (made by 02_build_records.py)
RECORDS = Path(os.environ.get("SBU_RECORDS", DATA / "records.csv"))
# Out-of-fold predictions: baselines.csv plus the notebooks' pred/*.csv files
PRED = Path(os.environ.get("SBU_PRED", ROOT / "pred"))
FIGURES = Path(os.environ.get("SBU_FIGURES", ROOT / "figures"))
for p in (PRED, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
