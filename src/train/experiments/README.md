# Training Experiments

This directory contains task-specific training experiments for the multi-task neuro-biomarker detection system.

## Directory Structure

```
experiments/
├── schizophrenia_fmri/          # Schizophrenia detection experiments
│   ├── v1_baseline.py           # Baseline: All 6670 FC features
│   ├── v2_feature_selection.py  # Literature-based feature selection
│   └── README.md
│
└── parkinson_fmri/              # Parkinson's disease detection experiments
    ├── train_parkinson_fc.py    # FC-based PD classification
    └── README.md
```

## Task-Specific Experiments

### 1. Schizophrenia fMRI (`schizophrenia_fmri/`)

**Dataset**: ds004302 (OpenNeuro)  
**Goal**: Binary classification (Healthy vs Schizophrenia)  
**Current Best**: v2.0 with feature selection (~72% accuracy)

**Key ROIs**: Prefrontal cortex, Temporal lobes, Thalamus, DMN  
**Features**: 6670 → 2110 (literature-based selection)

### 2. Parkinson's fMRI (`parkinson_fmri/`)

**Dataset**: ds004392 (OpenNeuro)  
**Goal**: Binary classification (Healthy vs Parkinson's)  
**Target**: >70% accuracy

**Key ROIs**: Motor cortex, Striatum, Thalamus, DMN, Cerebellum  
**Features**: 6670 → ~800-1000 (motor-circuit focused)

## Adding New Experiments

To add a new task experiment:

1. **Create task directory**:
   ```bash
   mkdir experiments/my_task_name/
   ```

2. **Create training script**:
   ```python
   # experiments/my_task_name/train_my_task.py
   from src.train.base import BaseExperiment
   
   class MyTaskExperiment(BaseExperiment):
       def load_data(self): ...
       def build_model(self): ...
       def train_model(self): ...
   ```

3. **Add to task registry**:
   ```python
   # src/api/task_registry.py
   'my_task_name': {
       'preprocessor_module': 'preprocessing.my_preprocessor',
       'model_path': 'models/my_task/model.pth',
       ...
   }
   ```

4. **Create README.md** documenting:
   - Dataset source
   - Feature selection strategy
   - Expected performance
   - Clinical relevance

## Shared Components

All experiments use shared utilities from `src/train/`:

- **`base.py`**: BaseExperiment abstract class
- **`data_loading.py`**: Dataset loading, BIDS discovery
- **`training_utils.py`**: Data splits, dataloaders, class weighting
- **`components/`**: Feature selectors, augmentation

## Model Registry

Trained models are automatically registered in:
- `models/experiments/{task_name}/` - All experiment checkpoints
- `models/{task_name}/` - Production models (accuracy threshold met)

## Best Practices

1. ✅ Use `BaseExperiment` as parent class
2. ✅ Implement all abstract methods
3. ✅ Save models with metadata (metrics, config, feature_mask)
4. ✅ Document ROI selection rationale
5. ✅ Use early stopping to prevent overfitting
6. ✅ Report accuracy, AUC, confusion matrix
7. ✅ Version control experiment configurations

## Running Experiments

```bash
# Schizophrenia v2.0
python src/train/experiments/schizophrenia_fmri/v2_feature_selection.py

# Parkinson's FC
python src/train/experiments/parkinson_fmri/train_parkinson_fc.py
```

## Model Deployment

When experiment achieves target accuracy:
1. Model saved to `models/{task}/`
2. Config file generated
3. Task status updated to `production` in registry
4. Frontend automatically shows task
5. API endpoint `/api/upload?task={task}` enabled
