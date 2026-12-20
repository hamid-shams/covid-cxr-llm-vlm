# Does the chest X-ray add value to the admission record?

Code for the study **"Does the chest radiograph add value to the admission record? Fine-tuned language and vision–language models versus gradient boosting for predicting in-hospital mortality in COVID-19."**

We fine-tune a text-only LLM (Qwen2.5-3B-Instruct) and a vision–language model (Qwen2.5-VL-3B-Instruct) with **QLoRA** on a single 16 GB GPU, and compare them with nested-tuned **XGBoost** on 925 admitted COVID-19 patients from the public Stony Brook University dataset. The VLM is trained three ways (record only, chest X-ray only, both), so the image's contribution can be measured directly.

![Study overview](figures/fig_pipeline.png)

## Main results (out-of-fold, n = 925, 153 deaths)

| Model | Inputs | AUROC (95% CI) |
|---|---|---|
| XGBoost (nested tuning) | record | 0.854 (0.819–0.887) |
| Fine-tuned LLM | record | **0.861** (0.830–0.889) |
| Fine-tuned VLM | record | 0.837 (0.803–0.868) |
| Fine-tuned VLM | chest X-ray only | 0.705 (0.658–0.752) |
| Fine-tuned VLM | record + chest X-ray | 0.840 (0.807–0.870) |
| Stacked: XGBoost + LLM | — | **0.867** (0.835–0.895) |
| Stacked: XGBoost + LLM + VLM record + VLM X-ray | — | 0.870 (0.838–0.898) |

* The VLM learns real signal from the X-ray (0.705 from the image alone), but once fine-tuned, adding the X-ray to the record gave no demonstrable gain (ΔAUROC +0.003, 95% CI −0.005 to +0.011). Before fine-tuning, the X-ray did help the VLM (+0.040, 0.016 to 0.065).
* The fine-tuned LLM performs similarly to XGBoost (difference +0.007, −0.015 to +0.026), and **combining the two improves discrimination** (+0.014, 0.003 to 0.025). The same gain appears with a label-free average that learns no weights (+0.015, 0.006 to 0.024) and with fully nested stacking (+0.015, 0.004 to 0.025; `src/10_nested_stacking.py`).
* Adding the image models to XGBoost + LLM gave no demonstrable further gain (+0.003, −0.005 to +0.011).
* If a ward can review the highest-risk 30% of admissions, XGBoost flags 115 of 153 deaths, XGBoost + LLM 119 and the four-model ensemble 124 (paired difference vs XGBoost +9, 0 to +16). At 10% capacity the four-model ensemble flags fewer deaths than XGBoost (59 vs 62), so no model is uniformly better.
* Decision curves, capacity-constrained triage, calibration and subgroup results are produced by `src/08_decision_analysis.py`; post hoc sensitivity analyses by `src/09_sensitivity.py`.

## Known data artifact: sex is not used

In the public COVID-19-NY-SBU clinical file, sex is blank for 32 patients, 30 of whom died, and those 30 are every patient aged 18–59 who died. In our 925-patient cohort the corresponding numbers are 22 patients with sex missing, 21 deaths, and 21 of 21 young deaths. This looks like a de-identification step, but it means that "sex missing" reveals the outcome. Models given sex (or the text "Sex not recorded") learn this shortcut. In our first analysis it inflated AUROC by 0.011 to 0.054, depending on the model (XGBoost +0.054, fine-tuned LLM +0.040, fine-tuned VLM record + X-ray +0.011); the X-ray-only VLM was unaffected (`pred/sex_artifact.csv`, archived predictions in `pred/archive_v1_with_sex/`). Sex is therefore excluded from all predictors and from the text records (40 admission variables), and every model that reads the record was retrained (`kaggle/rerun_nosex.py`). Anyone using this dataset for outcome prediction should check for the same artifact.

## How it works

| Step | What | Where |
|---|---|---|
| 1 | Pick the earliest AP/PA chest film within ±1 day of admission for each inpatient | `src/00_idc_index.py`, `src/01_build_manifest.py`, `notebooks/01_admission_xrays.ipynb` |
| 2 | Train a U-Net (ResNet34 encoder) for lung segmentation on COVID-QU-Ex; crop each film to the chest | `notebooks/02_unet_lung_segmentation.ipynb`, `notebooks/03_chest_crops.ipynb` |
| 3 | Exclude 3 patients whose only film was a sharpened, post-processed copy (`data/xray_selection_log.csv`), then screen the films of the 203 ever-ventilated patients (AI-assisted) and exclude the 30 flagged for an endotracheal tube or other support device, all confirmed by a physician who also checked a random 30 of the 173 unflagged films (60/60 agreement; not outcome-blinded; see `data/support_device_verification.md`); all 33 are listed with reasons in `data/excluded_patients.csv` | `notebooks/04_support_device_review.ipynb` (review interface) |
| 4 | Write each admission record (40 variables, sex excluded) as a short paragraph; find 3 similar patients from other folds | `src/features.py`, `src/02_build_records.py` |
| 5 | Zero-shot LLM and VLM, with and without retrieved similar patients | `notebooks/05_zero_shot.ipynb` |
| 6 | QLoRA fine-tuning of the LLM (5 folds) | `notebooks/06_finetune_llm_qlora.ipynb` |
| 7 | QLoRA fine-tuning of the VLM: record, X-ray, record + X-ray (5 folds); untrained full-X-ray comparison | `notebooks/08_finetune_vlm_qlora_kaggle.ipynb` (used for the paper) or `notebooks/07_finetune_vlm_qlora_colab.ipynb` |
| 8 | Logistic regression, random forest and nested-tuned XGBoost | `src/03_baselines.py` |
| 8b | Re-run of every model that reads the record, without sex (Kaggle, 2 × T4) | `kaggle/rerun_nosex.py` |
| 9 | Results, image ablation and stacked combinations with bootstrap CIs | `src/04_combine_models.py` |
| 9b | Decision curves, triage capacity, calibration slope, subgroups | `src/08_decision_analysis.py` |
| 9c | Post hoc sensitivity analyses: size of the sex artifact, film timing, nested vs non-nested stacking | `src/09_sensitivity.py` |
| 9d | GPU, post hoc: fully nested XGBoost + LLM stacking (20 inner LLM fine-tuning runs) and the zero-shot full-film run | `kaggle/v2_nested_and_fullfilm.py` |
| 10 | Table 1 and figures | `src/05_table1.py`, `src/06_result_figures.py`, `src/07_procedure_figures.py` |

![Image preprocessing](figures/fig_preprocess.png)

**Scoring.** The model reads the prompt and we take one forward pass: the risk score is `logit("Yes") − logit("No")` for the next token. Fine-tuning trains only LoRA adapters (r = 16, α = 32, dropout 0.05; attention layers of the language model and, for the VLM, the vision encoder) on 4-bit NF4 base weights, with binary cross-entropy on that score (AdamW, lr 1e-4, 3 epochs, effective batch 8, 10% warm-up, gradient checkpointing for image runs).

![Prompt, model and scoring](figures/fig_model.png)

## Reproducing

```bash
git clone https://github.com/hamid-shams/covid-cxr-llm-vlm.git
cd covid-cxr-llm-vlm
pip install -r requirements.txt
./reproduce.sh
```

`reproduce.sh` rebuilds every table, statistical result and figure in the paper on a CPU in about 5 minutes, starting from the clinical file and the saved out-of-fold predictions of the GPU models; compare its output with `expected_results.txt`. It does not re-download the radiographs or re-train the language models (see below). GPU training times are not rebuilt. The zero-shot full-film result was re-run (AUROC 0.563, 0.512–0.613; `pred/zeroshot_VLM_X-ray_full.csv`) because the original run (0.548) did not keep its predictions.

**Stacking design.** Combinations are fitted by logistic regression on the other folds' out-of-fold scores. Those scores came from base models trained with the held-out fold, so the stacking is not fully nested. For XGBoost + LLM we also ran fully nested stacking (20 extra LLM fine-tuning runs, `kaggle/v2_nested_and_fullfilm.py`; predictions in `pred/nested/`): 0.869 vs 0.854, +0.015 (0.004 to 0.025), and the non-nested design was not optimistic (−0.002, −0.005 to 0.002). `src/04_combine_models.py` also repeats every comparison with a label-free average that learns no weights.

**What is included**

* `data/deidentified_overlap_tcia.csv.cleaned.csv_20210806.csv`: the clinical file of the COVID-19-NY-SBU collection (CC BY 4.0, redistributed with attribution; see below).
* `data/cohort_folds.csv`: the 925 study patients, outcome and the 5 cross-validation folds.
* `data/records.csv`: each patient's admission record as text (rebuilt by the script).
* `data/xray_selection_log.csv`: the film selected for each of the 958 eligible inpatients (series UID, day, sharpness score).
* `data/selected_film_day.csv`: day of the selected film relative to the admission date (−1, 0 or +1).
* `data/excluded_patients.csv`: the 33 excluded patients and the reason for each.
* `pred/`: out-of-fold predictions of every language and vision-language model, produced by the GPU notebooks.
* `pred/archive_v1_with_sex/`: predictions from the first analysis (records included sex), kept only to measure the artifact.

**Rerunning the GPU steps (optional).** The radiographs are not stored here because of their size; notebook 01 downloads them free from the [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/) with `idc-index`. Then run notebooks 02 to 08 in order (notebooks 05–08 read the sex-free `data/records.csv` from this repository). They were written for Google Colab (T4 GPU) with Google Drive at `MyDrive/sbu_covid`; notebook 08 is the Kaggle version (GPU T4, the PNG crops attached as a dataset) that produced the paper's VLM results. Each writes its out-of-fold predictions to `pred/`. Fine-tuning on a GPU is not bit-for-bit deterministic, so rerun scores can differ slightly in the third decimal.

**Compute.** VLM fine-tuning took about 10.5 GPU-hours on one NVIDIA T4 (16 GB): per fold about 20 min (record), 45 min (X-ray) and 63 min (record + X-ray).

## Repository layout

```
reproduce.sh  one command that rebuilds all results and figures
notebooks/   GPU steps (image download, U-Net, cropping, zero-shot, fine-tuning)
src/         CPU steps (cohort, records, baselines, analysis, figures)
data/        clinical file (TCIA), folds and text records
pred/        out-of-fold predictions for every model (archive_v1_with_sex/: first analysis)
figures/     figures used in the paper (PNG for viewing, 600-dpi TIFF for the journal)
example/     one example radiograph, lung mask and crop (public data) for the preprocessing figure
```

## Version history

See `CHANGELOG.md`. Version 1 (tag `v1`) is the state of the repository before the revision; nothing in it was deleted.

## Data licence and ethics

The clinical data and images come from COVID-19-NY-SBU (Saltz J, et al. Stony Brook University COVID-19 Positive Cases [Data set]. The Cancer Imaging Archive, 2021. doi:10.7937/TCIA.BBAG-2923), released under CC BY 4.0. The clinical file in `data/` is redistributed unchanged under that licence; please cite the dataset if you use it. This is a secondary analysis of public, de-identified data. The example image in `example/` comes from this collection.

## AI assistance

AI tools (Claude, Anthropic) assisted with writing code and analysis; all code and results were reviewed by the author.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`).
