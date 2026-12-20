# Data

| File | Source | Notes |
|---|---|---|
| `deidentified_overlap_tcia.csv.cleaned.csv_20210806.csv` | [COVID-19-NY-SBU, The Cancer Imaging Archive](https://doi.org/10.7937/TCIA.BBAG-2923) | Clinical data for 1,384 patients, redistributed unchanged under CC BY 4.0. Cite: Saltz J, et al. Stony Brook University COVID-19 Positive Cases. TCIA, 2021. doi:10.7937/TCIA.BBAG-2923 |
| `cohort_folds.csv` | This study | 925 included patients: `PatientID`, `died` (in-hospital death), `fold` (0–4) |
| `records.csv` | `src/02_build_records.py` | Admission record of each patient as text (40 variables; sex excluded, see main README), plus similar patients from other folds |
| `xray_selection_log.csv` | notebook 01 | Selected film for each of the 958 eligible inpatients: series UID, day relative to admission, acquisition time, sharpness score (natural films about 2; sharpened copies about 8–11), `style_ok` |
| `selected_film_day.csv` | notebook 01 | Day of the selected film relative to the admission date for the 925 included patients (−1, 0, +1) |
| `excluded_patients.csv` | This study | The 33 excluded patients with the reason for each |
| `support_device_verification.md` | This study | How the support-device screen was clinically verified |
| `idc_series_index.pkl`, `manifest.csv` | `src/00_idc_index.py`, `src/01_build_manifest.py` | Not included; made when you rerun the image download |

The radiographs (DICOM) are not stored in this repository; notebook 01 downloads them from the NCI Imaging Data Commons.

Cohort flow: 1,384 patients → 1,025 inpatients → 958 with an AP/PA chest film within ±1 day of admission → 955 after excluding 3 for image quality (only film was a sharpened, post-processed copy) → 203 ever-ventilated patients screened → 925 after excluding 30 whose film showed an endotracheal tube or other support device (AI-assisted screen; all 30 confirmed by a physician, who also verified a random 30 of the 173 unflagged films; see `support_device_verification.md`).

In the clinical file the admission date (`visit_start_datetime`) has no time of day, so "day −1" means the calendar day before the recorded admission date; most of these films were probably taken in the emergency department before formal admission, but the dataset does not say so.
