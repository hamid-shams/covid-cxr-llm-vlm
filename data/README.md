# Data

| File | Source | Notes |
|---|---|---|
| `deidentified_overlap_tcia.csv.cleaned.csv_20210806.csv` | [COVID-19-NY-SBU, The Cancer Imaging Archive](https://doi.org/10.7937/TCIA.BBAG-2923) | Clinical data for 1,384 patients, redistributed unchanged under CC BY 4.0. Cite: Saltz J, et al. Stony Brook University COVID-19 Positive Cases. TCIA, 2021. doi:10.7937/TCIA.BBAG-2923 |
| `cohort_folds.csv` | This study | 925 included patients: `PatientID`, `died` (in-hospital death), `fold` (0–4) |
| `records.csv` | `src/02_build_records.py` | Admission record of each patient as text (40 variables; sex excluded, see main README), plus similar patients from other folds |
| `idc_series_index.pkl`, `manifest.csv` | `src/00_idc_index.py`, `src/01_build_manifest.py` | Not included; made when you rerun the image download |

The radiographs (DICOM) are not stored in this repository; notebook 01 downloads them from the NCI Imaging Data Commons.

Cohort flow: 1,384 patients → 1,025 inpatients → 958 with an AP/PA chest film within ±1 day of admission → 925 after excluding 33 whose film showed an endotracheal tube or other support device.
