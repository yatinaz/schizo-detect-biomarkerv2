# Parkinson's Disease fMRI Classification Experiment

Binary classification of Parkinson's Disease (PD) vs Healthy Controls using resting-state fMRI functional connectivity.

## Dataset

**OpenNeuro Dataset**: ds004392  
**Description**: Resting-state fMRI in Parkinson's Disease patients and healthy controls  
**Modality**: Functional MRI (resting-state)  
**Atlas**: AAL 116 ROIs  
**Features**: Functional connectivity (6670 → ~800 after feature selection)

## Download Dataset

```bash
bash scripts/download_parkinson_fmri.sh
```

This will download the dataset to `data/parkinson_fmri/`.

## Feature Selection Strategy

The experiment uses **literature-based ROI selection** focusing on brain regions known to be affected in Parkinson's Disease:

### Motor System
- **Primary Motor Cortex** (Precentral): Movement execution
- **Supplementary Motor Area** (SMA): Movement planning
- **Somatosensory Cortex** (Postcentral): Sensory feedback

### Basal Ganglia (Most Critical in PD)
- **Putamen**: Motor control, most affected by dopamine depletion
- **Caudate**: Executive function, habit formation
- **Globus Pallidus**: Motor regulation
- **Thalamus**: Relay station for motor signals

### Frontal Executive Regions
- **Superior/Middle/Inferior Frontal**: Executive function, attention
- Cognitive decline commonly seen in PD

### Default Mode Network (DMN)
- **Precuneus, Posterior Cingulate**: DMN hub, disrupted in PD
- **Angular Gyrus**: Attention, memory
- Associated with cognitive symptoms

### Cerebellum
- Shows compensatory changes in PD
- Motor coordination, learning

### Temporal/Limbic
- **Hippocampus**: Memory (affected in PD dementia)
- **Superior/Middle Temporal**: Language, cognition

**Total ROIs**: ~45-50 (out of 116 AAL regions)  
**Feature Reduction**: 6670 → ~800-1000 features  
**Reduction Rate**: ~85-88%

## Training

```bash
# From project root
cd src/train/experiments/parkinson_fmri
python train_parkinson_fc.py
```

## Model Architecture

```
Input: FC features (~800-1000 after selection)
  ↓
FC Layer 1: 512 neurons (ReLU + Dropout 0.5)
  ↓
FC Layer 2: 256 neurons (ReLU + Dropout 0.5)
  ↓
Output: 2 classes (Healthy, Parkinson's)
```

## Expected Performance

- **Target Accuracy**: >70% (PD typically has clearer FC biomarkers than schizophrenia)
- **ROC-AUC**: >0.75
- **Training Time**: ~10-20 minutes on CPU

## Key Differences from Schizophrenia Experiment

1. **ROI Selection**: Motor-Striatal-Thalamic circuits vs Prefrontal-Temporal in schizophrenia
2. **Expected Accuracy**: Higher (~70%+) due to clearer structural/functional changes in PD
3. **Clinical Relevance**: Motor symptoms in PD are more directly linked to FC abnormalities

## Output

Trained models are saved to:
- **Experiment models**: `models/experiments/parkinson_fmri/`
- **Production model** (if accuracy ≥70%): `models/parkinson_fmri/fc_mlp.pth`

## References

1. **Wu et al. (2012)** - Motor-Striatal Dysconnectivity in PD
2. **Hacker et al. (2012)** - Striatal-Thalamic Disconnection
3. **Tessitore et al. (2012)** - DMN Disruption in PD
4. **Helmich et al. (2010)** - Cerebellum-Motor Connectivity
5. **Baggio et al. (2014)** - Functional Connectivity in Cognitive Decline

## Task Registry Integration

Once trained, the model automatically integrates with the multi-task system:
- Task ID: `parkinson_fmri`
- Status: `development` → `production` (when accuracy ≥70%)
- Frontend: Automatically appears in task selector
- API: Available via `/api/upload?task=parkinson_fmri`
