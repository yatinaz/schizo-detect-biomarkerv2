# Multi-Disease fMRI Biomarker Detection System

AI-powered neurological disease screening from
resting-state fMRI and structural MRI.

## Results Summary

### Schizophrenia Detection
| Metric | Value |
|--------|-------|
| Final model | Soft ensemble (LR + SVM + LGBM) |
| AUC | 0.718 ± 0.034 |
| Accuracy | 0.650 ± 0.038 |
| HC Recall | 0.750 |
| SZ Recall | 0.483 |
| COBRE site AUC | 0.811 |
| Training subjects | 326 (2 resting-state sites) |

![Model Development](figures/schizophrenia/development_history.png)
![ROC Curves](figures/schizophrenia/roc_curves.png)
![Glass Brain](figures/schizophrenia/glass_brain.png)
![SHAP Summary](figures/schizophrenia/shap_summary.png)
![Feature Importance](figures/schizophrenia/feature_importance.png)
![FC Heatmap](figures/schizophrenia/fc_heatmap.png)
![Per-Site Comparison](figures/schizophrenia/per_site_comparison.png)
![Confusion Matrix](figures/schizophrenia/confusion_matrix.png)

### Parkinson's Disease Detection (Pilot)
| Metric | Value |
|--------|-------|
| Best model | XGB Multimodal (T1w + fMRI) |
| AUC | 0.677 ± 0.225 |
| PD Recall | 0.667 |
| Training subjects | 55 (pilot — PPMI integration pending) |

> Note: Parkinson's results are preliminary (N=55).
> PPMI dataset integration in progress (target N=500+)
> which is expected to push AUC to 0.82-0.90.

![ROC Curves](figures/parkinson/roc_curves.png)
![Feature Importance](figures/parkinson/feature_importance.png)
![Confusion Matrix](figures/parkinson/confusion_matrix.png)
![Model Comparison](figures/parkinson/model_comparison.png)

## Model Development Journey — Schizophrenia

| Version | AUC | Key Change |
|---------|-----|------------|
| v2.0 | 0.571 | Baseline, 2110 features, 71 subjects |
| v2.1 | 0.471 | SVM — wrong direction |
| v2.2 | 0.614 | 15 literature FC pairs, LR |
| v5-mixed | 0.524 | Paradigm mismatch identified |
| v5-REST | 0.693 | 326 subjects, resting-state only |
| v6-GNN | 0.655 | Graph neural network |
| Ensemble | 0.718 | Final production model |

## Key Technical Contributions
- Identified and fixed data leakage in Parkinson's model
  (site confound: HC from ds004302, PD from ds004392)
- Identified paradigm mismatch (task-fMRI vs resting-state)
  that caused AUC to drop from 0.614 to 0.524
- Applied ComBat harmonization for multi-site FC features
- Reduced features from 2110 to 15 literature-curated
  FC pairs — improved LR AUC from 0.355 to 0.614
- Scaled from 71 to 326 subjects via resting-state-only
  dataset curation (COBRE + ds000030)
- Benchmarked LR vs SVM vs XGB vs LGBM vs GNN vs Ensemble

## Tech Stack
Backend: FastAPI, PyTorch, Nilearn, Scikit-learn, XGBoost
Frontend: React, Vite, TailwindCSS
Infrastructure: Docker, Docker Compose, Nginx
Explainability: SHAP, gradient saliency, glass brain plots
Data: NIfTI, AAL-116 atlas, BIDS-compatible, ComBat harmonized

---

Both models use **literature-based feature selection** focusing on brain regions implicated in each disease:

**Schizophrenia**: Top-15 FC pairs from meta-analyses — DMN, fronto-temporal connections, thalamo-cortical circuits, ACC-DLPFC, hippocampal-prefrontal, bilateral STG
**Parkinson's**: Motor cortex, striatum (putamen, caudate), thalamus, cerebellum

This approach:
- Reduces overfitting (fewer features relative to sample size)
- Improves interpretability (clinically relevant circuits)
- Maintains biological plausibility

---

## Dataset Information

### Required Downloads

```bash
# Schizophrenia — resting-state datasets
python scripts/download_cobre_niak.py --out_dir cobre_bids          # COBRE (~657 MB, no login)
# ds000030 (UCLA): download from OpenNeuro manually → ds000030/

# Parkinson's dataset (58 subjects, ~2.2 GB)
bash scripts/download_parkinson_fmri.sh
```

### Dataset Details

**COBRE** (Schizophrenia — primary):
- 146 subjects: 74 healthy controls, 72 schizophrenia patients
- Resting-state fMRI, 3T Siemens Trio, TR=2s, 150 volumes
- NIAK 0.17 preprocessed (MNI 6mm, bandpass 0.01–0.1 Hz)
- Source: Figshare article 4197885 (CC-BY 4.0, no login required)

**ds000030 — UCLA Consortium** (Schizophrenia — secondary):
- 180 subjects used: 130 healthy controls, 50 schizophrenia patients
- Resting-state fMRI, multi-disorder cohort (BIPOLAR/ADHD dropped)
- OpenNeuro: https://openneuro.org/datasets/ds000030

**ds004302** (Parkinson's HC pool only):
- 71 subjects: 25 HC used as controls for Parkinson's classifier
- Task-fMRI (speech paradigm) — **not used for schizophrenia** due to paradigm mismatch with resting-state

**ds004392** (Parkinson's):
- 58 Parkinson's Disease patients
- Resting-state fMRI, cognitive domains assessed
- No healthy controls (uses HC from ds004302)

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
# {"status":"healthy","models_loaded":2}
```

### List Available Tasks

```bash
curl http://localhost:8000/tasks
```

### Upload & Analyze

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/fmri.nii.gz" \
  -F "task=schizophrenia_fmri"
```

Response:
```json
{
  "prediction": "schizophrenia",
  "confidence": 0.92,
  "risk_score": 0.85,
  "explanation": {
    "detected_patterns": [...],
    "brain_regions": [...]
  }
}
```

---

## Development

### Setup Local Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/ -v
```

### Adding New Tasks

1. Create model in `src/models/`
2. Add training script in `src/train/experiments/<task_name>/`
3. Create explainer in `src/inference/<task>_explainer.py`
4. Register in `src/api/task_registry.py`
5. Train model and save to `models/<task_name>/`
6. Update `models/registry.json`

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed system design.

---

## Key Features

### Multi-Task Support
- Plug-and-play architecture for multiple diseases
- Shared preprocessing pipeline
- Task-specific models and explainers

### Production Ready
- Docker containerization
- Comprehensive error handling
- Health checks and monitoring
- Model versioning and registry

### Clinical Explainability
- Literature-based pattern detection
- Region-specific analysis
- Confidence scores

### Efficient Processing
- Preprocessing cache (saves hours on retraining)
- Feature selection reduces compute
- Optimized for CPU/GPU

---

## Model Files & Git Strategy

**IMPORTANT**: All model files are tracked in git (< 50MB limit).

- Schizophrenia model: 4.7 MB
- Parkinson's model: 8.6 MB
- Total: **13.3 MB** (well under GitHub's 50 MB limit)

Never add `models/*.pth` to .gitignore — this causes model loss on clone!

If models exceed 50 MB in future: use [Git LFS](https://git-lfs.github.com/)

---

## Citation

If you use this system in your research, please cite:

```bibtex
@software{fmri_biomarker_2026,
  title={Multi-Disease fMRI Biomarker Detection System},
  author={Yatin Azad},
  year={2026},
  version={2.0},
  url={https://github.com/yatinaz/schizo-detect-biomarkerv2}
}
```

---

## License

MIT License - see LICENSE file for details.

---

## Acknowledgments

- OpenNeuro platform for open datasets
- Nilearn library for neuroimaging tools
- AAL atlas developers (Tzourio-Mazoyer et al., 2002)

---

## Contact

For questions or collaboration: yatinazadk1@gmail.com

**Last Updated**: March 24, 2026
