# When Synthetic Clinical Notes Leak Labels

Code for the paper *"When Synthetic Clinical Notes Leak Labels: A Cautionary Multimodal
Explainable AI Study of 30-Day Diabetes Readmission Prediction"*.

The study tests whether LLM-generated synthetic clinical notes can serve as a second modality for
30-day readmission prediction on the Diabetes 130-US Hospitals dataset, and measures what happens
when the note prompt contains the outcome label.

> **Earlier versions of this repository reported a large multimodal gain (Late Fusion AUC-ROC ≈ 0.90).
> That gain was an artefact of label leakage:** the note-generation prompt contained the true outcome.
> Those results are withdrawn. The current notebook generates notes without the label and keeps the
> label-conditioned notes only as a positive control.

## Main results

All models on the same patient-disjoint multimodal test set (n = 1,472 encounters, 162 readmissions).

| Model | AUC-ROC | 95% CI |
|---|---|---|
| XGBoost (global train) | 0.686 | 0.644–0.727 |
| Logistic Regression | 0.670 | 0.627–0.712 |
| Tab-NN (tabular only) | 0.665 | 0.625–0.710 |
| Random Forest | 0.665 | 0.625–0.708 |
| EF-NN (tabular + label-free notes) | 0.658 | 0.617–0.702 |
| XGBoost (multimodal train only) | 0.642 | 0.599–0.686 |
| LF-NN (tabular + label-free notes) | 0.639 | 0.599–0.681 |
| *Positive control:* EF-NN, label-conditioned notes | 0.957 | 0.941–0.971 |
| *Positive control:* LF-NN, label-conditioned notes | 0.989 | 0.983–0.995 |

- Label-free notes add nothing: a text-only probe scores 0.513 (95% CI 0.468–0.559).
- Putting the outcome into the note prompt inflates AUC-ROC by 0.30–0.35.
- The positive-control rows are **not valid predictors**.

Neural-network rows use the prediction averaged over five seeds.

## Pipeline

One notebook, `Multimodal_System_ML_Research.ipynb`:

1. **Data** — preprocessing, exclusion of death/hospice discharges, patient-grouped 70/15/15 split,
   multimodal cohort (random sample of 10,000 encounters, 9,761 eligible).
2. **Notes** — label-free notes and label-conditioned control notes with Llama-3.1-8B-Instruct
   (4-bit, local), leak-term audit, Bio+ClinicalBERT embeddings.
3. **Models** — LR, RF, XGBoost, Tab-NN, Early/Late Fusion (5 seeds), linear probes; DeLong tests,
   paired bootstrap, Holm correction; SMOTE sensitivity check.
4. **Clinical evaluation** — approximated LACE index, Platt recalibration, calibration metrics,
   decision curve analysis.
5. **Explainability** — grouped SHAP values for XGBoost, SHAP-to-LLM recommendation prototype,
   automatic audit, rule-based checks, annotation sheets.
6. **Outputs** — figures, tables and `paper_numbers.json`.

## Requirements

- Python 3.10+, Google Colab with a T4 GPU (or any 16 GB GPU)
- A Hugging Face account that has accepted the Llama 3.1 licence; token in the Colab secret `HF_TOKEN`
- Packages are installed by the first cell; the versions of a run are stored in
  `paper_numbers.json` under `versions`

## Running

1. Open the notebook in Colab with a GPU runtime and add the `HF_TOKEN` secret.
2. Run all cells top to bottom. Note generation (about 20,000 notes) takes several hours on a T4;
   checkpoints are written to Google Drive and the run resumes after a disconnect.
3. Outputs are written to `MyDrive/diabetes_project/data/results/`:
   - `figures/figure1…figure9` — the paper's figures
   - `tables/table01…table10` — the paper's Tables I–X; `tableS…` are supplementary
   - `paper_numbers.json` — every number reported in the paper

Notes are sampled at temperature 0.4, so a fresh generation gives different texts and slightly
different numbers. Every generation checkpoint stores a fingerprint of the prompts, the model and the
settings; the run stops if a checkpoint does not match the current prompts.

## Dataset

Diabetes 130-US Hospitals for Years 1999–2008, UCI Machine Learning Repository (ID 296, CC BY 4.0),
downloaded by the notebook through `ucimlrepo`.

## Limitations

Synthetic notes only (no real clinical notes); one LLM and one prompt design; recommendations were
not reviewed by clinicians; retrospective data from 1999–2008 without external validation.
The recommendation layer is a prototype and must not be used for clinical decisions.

## Authors

Aiman Sadiev, Tattybubu Arap kyzy, Mehtab Khan — Ala-Too International University, Bishkek, Kyrgyzstan
