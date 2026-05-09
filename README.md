# Multi-Disease fMRI Biomarker Detection

Schizophrenia detection from resting-state fMRI using literature-curated functional connectivity — **AUC 0.718 ± 0.034** across 326 subjects and two acquisition sites. Parkinson's pilot at AUC 0.595 (N=55, preliminary).

---

## Results

### Schizophrenia (production)

| Metric | Value |
|--------|-------|
| Model | Soft ensemble (LR×0.5 + SVM×0.25 + LGBM×0.25) |
| AUC | 0.718 ± 0.034 (5-fold CV) |
| Accuracy | 0.650 ± 0.038 |
| HC Recall | 0.750 |
| SZ Recall | 0.483 |
| COBRE site AUC | 0.811 |
| Training subjects | 326 (COBRE + ds000030, resting-state only) |

### Parkinson's (pilot — N=55)

| Metric | Value |
|--------|-------|
| Model | XGB Multimodal (T1w + fMRI) |
| AUC | 0.595 ± 0.225 |
| PD Recall | 0.667 |
| Training subjects | 55 |

> **Note:** Parkinson's results are preliminary. High variance (±0.225) reflects N=55. PPMI integration planned (target N=500+).

---

## How the schizophrenia model was built

Getting a reliable biomarker from fMRI is harder than it looks. The naive approach — throw all 6670 functional connectivity features at a classifier — fails completely with small samples. Seven iterations were needed to reach something credible.

![Model Development Journey](figures/schizophrenia/development_history.png)

**v2.0** — Baseline MLP on all 2110 FC features from 71 subjects. Training accuracy was high; validation collapsed. Classic overfit with N << features.

**v2.2** — Replaced data-driven feature selection with 15 FC pairs from schizophrenia meta-analyses (DMN, fronto-temporal, thalamo-cortical, ACC-DLPFC, hippocampal-prefrontal, bilateral STG). Same subjects, same model, 140× fewer features — AUC held at 0.614. The signal was real, just buried.

**v5-mixed → v5-REST** — Expanded to 326 subjects by merging COBRE with ds000030. During this step, healthy controls from a *task-fMRI* paradigm (ds004302) were accidentally included with *resting-state* patients — a paradigm mismatch that inflated apparent AUC. Once identified and corrected (resting-state subjects only), AUC stabilised at 0.693.

**v6-GNN** — Graph neural network on the full 116×116 connectivity matrix. More parameters, worse result (AUC 0.655). With N=326, simpler models generalise better.

**Ensemble** — Soft vote of LR (weight 0.5) + SVM (0.25) + LGBM (0.25) with ComBat site harmonisation on the 15 features. Final result: **AUC 0.718 ± 0.034**.

---

## What the model detects

The 15 literature-curated FC pairs are dominated by three circuits:

![Feature Importance](figures/schizophrenia/feature_importance.png)
![Glass Brain](figures/schizophrenia/glass_brain.png)

**DMN disruption** (purple) — Insula_L–Cingulum_Ant_L and bilateral Cingulum connectivity are the two strongest predictors. Reduced anterior cingulate connectivity is one of the most replicated findings in schizophrenia neuroimaging.

**Thalamo-cortical dysconnectivity** (pink) — Thalamus_L–Temporal_Sup_L and Thalamus_L–Frontal_Sup_L. Thalamic gating disruption is consistent with sensory filtering deficits in psychosis.

**Hippocampal-prefrontal decoupling** (teal) — Hippocampus_R–Frontal_Mid_R, implicated in working memory and episodic encoding deficits.

The glass brain shows these connections as LR coefficients — red edges increase schizophrenia probability, blue decrease it.

---

## Model comparison and site generalisation

All five model types were benchmarked on the same 5-fold stratified CV:

![ROC Curves](figures/schizophrenia/roc_curves.png)
![Per-Site Comparison](figures/schizophrenia/per_site_comparison.png)

LR alone achieves AUC 0.698. The ensemble adds a modest 0.019 but improves calibration across sites. The per-site chart shows the harder problem: COBRE generalises well (ensemble AUC 0.811) while ds000030 is noisier (0.624), likely reflecting a higher proportion of mild-symptom subjects in the UCLA cohort.

![SHAP Summary](figures/schizophrenia/shap_summary.png)
![Confusion Matrix](figures/schizophrenia/confusion_matrix.png)

SHAP values confirm what LR coefficients suggest: high insula-cingulate FC drives predictions toward healthy; low values push toward schizophrenia. The asymmetric recall (HC: 0.750, SZ: 0.483) reflects class imbalance in the training data and the conservative decision threshold.

---

## Parkinson's pilot

Three model variants on 55 subjects (25 HC, 30 PD): fMRI-only (FC features), T1w structural (subcortical volumes), and a multimodal combination.

![Model Comparison](figures/parkinson/model_comparison.png)
![ROC Curves](figures/parkinson/roc_curves.png)

Error bars span the chance line for all three variants — N=55 is too small for firm conclusions. Additionally, the HC pool came from a different dataset than the PD subjects (ds004302 task-fMRI vs ds004392 resting-state), a paradigm mismatch that is documented, flagged in API responses, and targeted for correction via PPMI (N=500+).

![Feature Importance](figures/parkinson/feature_importance.png)
![Confusion Matrix](figures/parkinson/confusion_matrix.png)

---

## System architecture

```
NIfTI upload → AAL-116 preprocessor → 6670-dim FC vector
  → feature mask (15 pairs) → ensemble predict
  → clinical explainer (literature patterns + gradient importance)
  → JSON response
```

FastAPI backend with lazy-loaded per-task components, React frontend, Docker Compose deployment. See [ARCHITECTURE.md](ARCHITECTURE.md) for full design.

**Adding a new disease:** implement a preprocessor, model, and explainer, then register one entry in `src/api/task_registry.py`.

---

## Datasets

| Dataset | N | Modality | Role |
|---------|---|----------|------|
| COBRE | 146 (74 HC, 72 SZ) | rs-fMRI | Schizophrenia training |
| ds000030 (UCLA) | 180 (130 HC, 50 SZ) | rs-fMRI | Schizophrenia training |
| ds004392 | 30 PD | rs-fMRI | Parkinson's training |
| ds004302 | 25 HC | task-fMRI* | Parkinson's training |

*paradigm mismatch with ds004392 — flagged, PPMI replacement in progress.

```bash
# Schizophrenia datasets
python scripts/download_cobre_niak.py --out_dir cobre_bids
# ds000030: manual download → https://openneuro.org/datasets/ds000030

# Parkinson's dataset
bash scripts/download_parkinson_fmri.sh
```

---

## Setup

```bash
git clone https://github.com/yatinaz/schizo-detect-biomarkerv2
cd schizo-detect-biomarkerv2

python -m venv venv && source venv/bin/activate
pip install -e .
pip install torch==2.0.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

pytest tests/ -v
```

Docker:

```bash
docker compose up -d
# Frontend: http://localhost:3000   API: http://localhost:8000
```

---

## Citation

```bibtex
@software{fmri_biomarker_2026,
  title   = {Multi-Disease fMRI Biomarker Detection System},
  author  = {Yatin Azad},
  year    = {2026},
  version = {2.0},
  url     = {https://github.com/yatinaz/schizo-detect-biomarkerv2}
}
```

---

Datasets via [OpenNeuro](https://openneuro.org). Neuroimaging tools: [Nilearn](https://nilearn.github.io). Atlas: AAL (Tzourio-Mazoyer et al., 2002).

Contact: yatinazadk1@gmail.com
