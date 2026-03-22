"""
Parkinson's Disease K-Fold Cross-Validation Experiment
Fixes evaluation methodology for the Parkinson's model.

Key improvements over train_parkinson_fc.py:
  1. Stratified 5-fold CV instead of single train/val/test split
  2. StandardScaler fit on train fold only (no leakage)
  3. Smaller model [128, 64] to reduce overfitting on n=83
  4. Deterministic seeding for full reproducibility
  5. Reports mean ± std across folds for all metrics
  6. Honest evaluation of the 100% accuracy claim

Note: The previous 100% accuracy was likely driven by:
  - Tiny test set (~12 subjects) with high variance
  - Possible scanner/acquisition confound between the two source datasets
  This experiment provides a more honest cross-validated estimate.
"""

import sys
from pathlib import Path
from datetime import datetime
import time
import json

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from typing import Dict, Tuple, Optional
from nilearn import datasets

# Import reusable components
from src.train.data_loading import (
    load_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects
)
from src.train.training_utils import (
    create_dataloaders,
    set_all_seeds,
    scale_features,
    train_single_fold,
    evaluate_model,
)
from src.train.components.feature_selectors import ROIImportanceAnalyzer
from src.models.fc_mlp import FCMLP


class ParkinsonCVExperiment:
    """
    Parkinson's Disease Detection with proper k-fold cross-validation.

    - 5-fold stratified CV for robust accuracy estimates
    - StandardScaler fit on each training fold only
    - Literature-based Parkinson's ROI feature selection (deterministic)
    - Smaller model [128, 64] to reduce overfitting
    - Full reproducibility via deterministic seeding
    """

    def __init__(self, config: Dict):
        self.config = config

    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """
        Load and preprocess Parkinson's fMRI data.
        Combines HC from schizophrenia dataset + PD patients from Parkinson's dataset.
        """
        print("  Strategy: Combining HC from ds004302 + PD from ds004392")
        print("  " + "=" * 60)

        # Load Healthy Controls from schizophrenia dataset
        schizo_data_dir = Path(self.config.get('dataset', {}).get(
            'schizo_data_dir', PROJECT_ROOT / "ds004302-1.0.1"
        ))

        if not schizo_data_dir.exists():
            raise FileNotFoundError(
                f"Schizophrenia dataset not found at {schizo_data_dir}\n"
                f"Need healthy controls from this dataset."
            )

        print(f"  Loading HC from: {schizo_data_dir}")
        schizo_labels_df = load_dataset_labels(schizo_data_dir, dataset_type='schizophrenia')
        hc_labels_df = schizo_labels_df[schizo_labels_df['label'] == 0].copy()
        print(f"    Found {len(hc_labels_df)} Healthy Controls")
        hc_entries = discover_functional_data(schizo_data_dir, hc_labels_df)
        print(f"    {len(hc_entries)} HC subjects with fMRI data")

        # Load Parkinson's Patients
        pd_data_dir = Path(self.config.get('dataset', {}).get(
            'data_dir', PROJECT_ROOT / "data" / "parkinson_fmri"
        ))

        if not pd_data_dir.exists():
            raise FileNotFoundError(
                f"Parkinson's dataset not found at {pd_data_dir}\n"
                f"Please download: bash scripts/download_parkinson_fmri.sh"
            )

        print(f"\n  Loading PD from: {pd_data_dir}")
        pd_participants_file = pd_data_dir / "participants.tsv"
        pd_participants_df = pd.read_csv(pd_participants_file, sep='\t')
        pd_labels_df = pd.DataFrame({
            'subject_id': pd_participants_df['participant_id'],
            'label': 1,
            'group': 'PD'
        })
        print(f"    Found {len(pd_labels_df)} Parkinson's patients")
        pd_entries = discover_functional_data(pd_data_dir, pd_labels_df)
        print(f"    {len(pd_entries)} PD subjects with fMRI data")

        # Combine
        combined_entries = hc_entries + pd_entries
        print(f"\n  Combined: {len(hc_entries)} HC + {len(pd_entries)} PD = {len(combined_entries)} total")

        # Preprocess
        print("  Preprocessing combined fMRI data...")
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            combined_entries,
            force_preprocess=False,
            cache_dir=PROJECT_ROOT / "data" / "cache" / "parkinson_combined"
        )

        print(f"\n  Final dataset: {len(labels)} subjects")
        print(f"    HC: {np.sum(labels == 0)}, PD: {np.sum(labels == 1)}")
        print(f"    Features: {fc_features.shape[1]}")

        return fc_features, labels, subject_ids, groups

    def apply_feature_selection(
        self,
        fc_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply Parkinson's literature-based feature selection.
        Deterministic — no data leakage risk.
        """
        atlas = datasets.fetch_atlas_aal(version='SPM12')
        analyzer = ROIImportanceAnalyzer(atlas.labels)

        parkinson_rois = {
            # Motor regions
            'Precentral_L', 'Precentral_R',
            'Postcentral_L', 'Postcentral_R',
            'Paracentral_Lobule_L', 'Paracentral_Lobule_R',
            'Supp_Motor_Area_L', 'Supp_Motor_Area_R',
            # Striatum (critical in PD)
            'Putamen_L', 'Putamen_R',
            'Caudate_L', 'Caudate_R',
            'Pallidum_L', 'Pallidum_R',
            # Thalamus
            'Thalamus_L', 'Thalamus_R',
            # Frontal executive
            'Frontal_Sup_L', 'Frontal_Sup_R',
            'Frontal_Mid_L', 'Frontal_Mid_R',
            'Frontal_Inf_Oper_L', 'Frontal_Inf_Oper_R',
            'Frontal_Inf_Tri_L', 'Frontal_Inf_Tri_R',
            # Default Mode Network
            'Precuneus_L', 'Precuneus_R',
            'Cingulum_Post_L', 'Cingulum_Post_R',
            'Angular_L', 'Angular_R',
            # Cerebellum
            'Cerebelum_Crus1_L', 'Cerebelum_Crus1_R',
            'Cerebelum_Crus2_L', 'Cerebelum_Crus2_R',
            'Cerebelum_6_L', 'Cerebelum_6_R',
            'Cerebelum_4_5_L', 'Cerebelum_4_5_R',
            # Temporal / Limbic
            'Temporal_Sup_L', 'Temporal_Sup_R',
            'Temporal_Mid_L', 'Temporal_Mid_R',
            'Hippocampus_L', 'Hippocampus_R',
        }

        feature_mask = analyzer.get_roi_feature_mask(parkinson_rois)
        fc_selected = fc_features[:, feature_mask]

        print(f"  Parkinson's ROI selection: {np.sum(feature_mask)} / {fc_features.shape[1]} features")
        print(f"  Reduction: {100 * (1 - np.sum(feature_mask) / fc_features.shape[1]):.1f}%")

        return fc_selected, feature_mask

    def run(self) -> Dict:
        """Execute full k-fold cross-validation pipeline"""
        print(f"\n{'='*70}")
        print(f"PARKINSON'S DISEASE K-FOLD CV EXPERIMENT")
        print(f"{'='*70}\n")

        # Configuration
        n_folds = self.config.get('cv', {}).get('n_folds', 5)
        seed = self.config.get('dataset', {}).get('random_seed', 42)
        batch_size = self.config.get('training', {}).get('batch_size', 16)
        hidden_dims = self.config.get('model', {}).get('hidden_dims', [128, 64])
        dropout = self.config.get('model', {}).get('dropout', 0.5)

        train_config = {
            'epochs': self.config.get('training', {}).get('epochs', 150),
            'learning_rate': self.config.get('training', {}).get('learning_rate', 0.0001),
            'weight_decay': self.config.get('training', {}).get('weight_decay', 1e-4),
            'patience': self.config.get('training', {}).get('early_stopping_patience', 20),
        }

        set_all_seeds(seed)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  Device: {device}")
        print(f"  Folds: {n_folds}")
        print(f"  Model: FC-MLP {hidden_dims}")
        print()

        # Step 1: Load data
        print("Step 1: Loading Data")
        print("-" * 60)
        fc_features, labels, subject_ids, groups = self.load_data()

        # Step 2: Feature selection (deterministic)
        print("\nStep 2: Feature Selection")
        print("-" * 60)
        fc_features, feature_mask = self.apply_feature_selection(fc_features)

        # Step 3: K-fold CV
        print(f"\nStep 3: {n_folds}-Fold Stratified Cross-Validation")
        print(f"{'='*70}\n")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        fold_metrics = {
            'accuracy': [], 'auc': [], 'f1': [],
            'confusion_matrices': [], 'fold_histories': []
        }
        best_fold_acc = 0.0
        best_fold_model_state = None

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(fc_features, labels)):
            print(f"--- Fold {fold_idx + 1}/{n_folds} ---")
            set_all_seeds(seed + fold_idx)

            X_train_fold = fc_features[train_idx]
            y_train_fold = labels[train_idx]
            X_val_fold = fc_features[val_idx]
            y_val_fold = labels[val_idx]

            print(f"  Train: {len(X_train_fold)} (HC: {np.sum(y_train_fold==0)}, "
                  f"PD: {np.sum(y_train_fold==1)})")
            print(f"  Val:   {len(X_val_fold)} (HC: {np.sum(y_val_fold==0)}, "
                  f"PD: {np.sum(y_val_fold==1)})")

            # StandardScaler: fit on train only
            X_train_scaled, X_val_scaled, scaler = scale_features(
                X_train_fold, X_val=X_val_fold
            )

            # Create DataLoaders
            splits = {
                'X_train': X_train_scaled, 'y_train': y_train_fold,
                'X_val': X_val_scaled, 'y_val': y_val_fold,
                'X_test': X_val_scaled, 'y_test': y_val_fold,
            }
            train_loader, val_loader, _ = create_dataloaders(splits, batch_size=batch_size)

            # Build model
            input_dim = X_train_scaled.shape[1]
            model = FCMLP(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                n_classes=2,
                dropout=dropout
            ).to(device)

            # Train
            model, history = train_single_fold(
                model, train_loader, val_loader, device, train_config,
                fold_num=fold_idx + 1
            )

            # Evaluate on validation fold
            eval_splits = {
                'X_train': X_val_scaled, 'y_train': y_val_fold,
                'X_val': X_val_scaled, 'y_val': y_val_fold,
                'X_test': X_val_scaled, 'y_test': y_val_fold,
            }
            _, _, eval_loader = create_dataloaders(eval_splits, batch_size=batch_size)
            metrics = evaluate_model(model, eval_loader, device)

            fold_metrics['accuracy'].append(metrics['accuracy'])
            fold_metrics['auc'].append(metrics['auc'])
            fold_metrics['f1'].append(metrics['f1'])
            fold_metrics['confusion_matrices'].append(metrics['confusion_matrix'])
            fold_metrics['fold_histories'].append(history)

            print(f"  Fold {fold_idx+1} Results: "
                  f"Acc={metrics['accuracy']:.3f}, "
                  f"AUC={metrics['auc']:.3f}, "
                  f"F1={metrics['f1']:.3f}\n")

            if metrics['accuracy'] > best_fold_acc:
                best_fold_acc = metrics['accuracy']
                best_fold_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        # Aggregate results
        print(f"\n{'='*70}")
        print(f"CROSS-VALIDATION RESULTS ({n_folds}-fold)")
        print(f"{'='*70}")
        print(f"  Accuracy: {np.mean(fold_metrics['accuracy']):.3f} ± {np.std(fold_metrics['accuracy']):.3f}")
        print(f"  ROC-AUC:  {np.mean(fold_metrics['auc']):.3f} ± {np.std(fold_metrics['auc']):.3f}")
        print(f"  F1-Score: {np.mean(fold_metrics['f1']):.3f} ± {np.std(fold_metrics['f1']):.3f}")
        print()
        print(f"  Per-fold accuracies: {[f'{a:.3f}' for a in fold_metrics['accuracy']]}")
        print(f"  Best fold accuracy:  {best_fold_acc:.3f}")

        agg_cm = np.sum(fold_metrics['confusion_matrices'], axis=0)
        print(f"\n  Aggregated Confusion Matrix (all folds):")
        print(f"                    Predicted")
        print(f"                  HC      PD")
        print(f"  Actual  HC   {agg_cm[0,0]:4d}    {agg_cm[0,1]:4d}")
        print(f"          PD   {agg_cm[1,0]:4d}    {agg_cm[1,1]:4d}")

        # Save best fold model
        models_dir = PROJECT_ROOT / "models" / "parkinson_fmri"
        models_dir.mkdir(parents=True, exist_ok=True)

        version_str = f"parkinson-kfold-{int(time.time())}"
        model_path = models_dir / f"fc_mlp_cv_{version_str}.pth"

        checkpoint = {
            'model_state_dict': best_fold_model_state,
            'model_config': {
                'input_dim': input_dim,
                'hidden_dims': hidden_dims,
                'n_classes': 2,
                'dropout': dropout
            },
            'class_names': ['healthy', 'parkinson'],
            'feature_mask': feature_mask.tolist(),
            'cv_metrics': {
                'n_folds': n_folds,
                'accuracy_mean': float(np.mean(fold_metrics['accuracy'])),
                'accuracy_std': float(np.std(fold_metrics['accuracy'])),
                'auc_mean': float(np.mean(fold_metrics['auc'])),
                'auc_std': float(np.std(fold_metrics['auc'])),
                'f1_mean': float(np.mean(fold_metrics['f1'])),
                'f1_std': float(np.std(fold_metrics['f1'])),
                'per_fold_accuracy': [float(a) for a in fold_metrics['accuracy']],
                'per_fold_auc': [float(a) for a in fold_metrics['auc']],
                'aggregated_confusion_matrix': agg_cm.tolist(),
            },
            'experiment': 'parkinson_kfold_cv',
            'timestamp': datetime.now().isoformat(),
        }

        torch.save(checkpoint, model_path)
        print(f"\n  Best-fold model saved: {model_path}")

        # JSON summary
        summary_path = models_dir / f"cv_results_{version_str}.json"
        with open(summary_path, 'w') as f:
            json.dump(checkpoint['cv_metrics'], f, indent=2)
        print(f"  CV summary saved: {summary_path}")

        print(f"\n{'='*70}")
        print("EXPERIMENT COMPLETE")
        print(f"{'='*70}\n")

        return {
            'version_id': version_str,
            'cv_metrics': checkpoint['cv_metrics'],
            'fold_metrics': fold_metrics,
        }


def main():
    """Main entry point"""
    config = {
        'dataset': {
            'data_dir': str(PROJECT_ROOT / "data" / "parkinson_fmri"),
            'schizo_data_dir': str(PROJECT_ROOT / "ds004302-1.0.1"),
            'name': 'combined_hc_pd',
            'type': 'parkinson',
            'random_seed': 42,
        },
        'cv': {
            'n_folds': 5,
        },
        'model': {
            'hidden_dims': [128, 64],
            'dropout': 0.5,
        },
        'training': {
            'epochs': 150,
            'batch_size': 16,
            'learning_rate': 0.0001,
            'weight_decay': 0.0001,
            'early_stopping_patience': 20,
        },
    }

    experiment = ParkinsonCVExperiment(config)
    return experiment.run()


if __name__ == '__main__':
    main()
