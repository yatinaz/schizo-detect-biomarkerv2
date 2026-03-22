"""
V3 K-Fold Cross-Validation Experiment
Fixes data leakage, adds proper cross-validation, input scaling, and smaller model.

Key improvements over V2:
  1. Stratified 5-fold CV instead of single train/val/test split
  2. StandardScaler fit on train fold only (no leakage)
  3. Data-driven feature selection (if used) fit inside each fold on train only
  4. Smaller model [128, 64] to reduce overfitting on n=71
  5. Deterministic seeding for full reproducibility
  6. Reports mean ± std across folds for all metrics
"""

import sys
from pathlib import Path
from datetime import datetime
import time
import json

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from typing import Dict, Tuple, Optional
from nilearn import datasets

# Import reusable components
from src.train.base import BaseExperiment
from src.train.data_loading import (
    load_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects
)
from src.train.training_utils import (
    create_dataloaders,
    compute_class_weights,
    set_all_seeds,
    scale_features,
    train_single_fold,
    evaluate_model,
)
from src.train.components.feature_selectors import ROIImportanceAnalyzer
from src.models.fc_mlp import FCMLP


class V3KFoldCVExperiment(BaseExperiment):
    """
    V3: Proper k-fold cross-validation with no data leakage.

    - 5-fold stratified cross-validation for robust accuracy estimates
    - StandardScaler fit on each training fold only
    - Literature-based feature selection (deterministic, no leakage)
    - Data-driven feature selection moved inside fold if configured
    - Smaller model architecture [128, 64] to prevent overfitting
    - Full reproducibility via deterministic seeding
    """

    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """Load and preprocess fMRI data"""
        data_dir = Path(self.config.get('dataset', {}).get(
            'data_dir', PROJECT_ROOT / "ds004302-1.0.1"
        ))

        if not data_dir.exists():
            raise FileNotFoundError(
                f"Dataset not found at {data_dir}\n"
                f"Please download first: bash scripts/ds004302-1.0.1.sh"
            )

        print("  Loading dataset labels...")
        labels_df = load_dataset_labels(data_dir)
        print(f"    Found {len(labels_df)} subjects")
        print(f"      HC: {np.sum(labels_df['label'] == 0)}")
        print(f"      SZ: {np.sum(labels_df['label'] == 1)}")

        print("  Discovering functional MRI files...")
        dataset_entries = discover_functional_data(data_dir, labels_df)
        print(f"    {len(dataset_entries)} subjects with fMRI data")

        print("  Preprocessing fMRI data...")
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            dataset_entries,
            force_preprocess=False,
            cache_dir=PROJECT_ROOT / "data" / "cache"
        )

        return fc_features, labels, subject_ids, groups

    def apply_literature_feature_selection(
        self,
        fc_features: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply literature-based feature selection.
        This is deterministic (based on ROI names, not data), so no leakage risk.
        Can safely be applied before splitting.
        """
        atlas = datasets.fetch_atlas_aal(version='SPM12')
        analyzer = ROIImportanceAnalyzer(atlas.labels)

        _, feature_indices = analyzer.get_literature_based_features()
        feature_mask = np.zeros(fc_features.shape[1], dtype=bool)
        feature_mask[feature_indices] = True

        fc_selected = fc_features[:, feature_mask]
        print(f"  Literature feature selection: {fc_selected.shape[1]} / {fc_features.shape[1]} features")
        return fc_selected, feature_mask

    def apply_data_driven_feature_selection(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        n_features: int = 500,
        method: str = 'random_forest'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply data-driven feature selection FIT ON TRAINING DATA ONLY.
        This prevents leakage from validation/test data.

        Returns:
            X_train_selected, X_val_selected, feature_mask
        """
        atlas = datasets.fetch_atlas_aal(version='SPM12')
        analyzer = ROIImportanceAnalyzer(atlas.labels)

        # Fit on training data only
        feature_mask = analyzer.create_feature_selection_mask(
            X_train, y_train, n_features, method
        )

        # Apply mask to both splits
        X_train_selected = X_train[:, feature_mask]
        X_val_selected = X_val[:, feature_mask]

        return X_train_selected, X_val_selected, feature_mask

    def apply_feature_selection(self, fc_features, labels):
        """Required by BaseExperiment — delegates to literature-based."""
        return self.apply_literature_feature_selection(fc_features)

    def train(self, train_loader, val_loader):
        """Not used in k-fold mode — see run()."""
        raise NotImplementedError("Use run() for k-fold CV pipeline")

    def evaluate(self, model, test_loader):
        """Not used in k-fold mode — see run()."""
        raise NotImplementedError("Use run() for k-fold CV pipeline")

    def run(self) -> Dict:
        """Execute full k-fold cross-validation pipeline"""
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: V3 K-Fold Cross-Validation (Schizophrenia)")
        print(f"{'='*70}\n")

        # Configuration
        n_folds = self.config.get('cv', {}).get('n_folds', 5)
        seed = self.config.get('dataset', {}).get('random_seed', 42)
        batch_size = self.config.get('training', {}).get('batch_size', 16)
        hidden_dims = self.config.get('architecture', {}).get('hidden_dims', [128, 64])
        dropout = self.config.get('architecture', {}).get('dropout', 0.5)
        fs_method = self.config.get('feature_selection', {}).get('method', 'literature')

        train_config = {
            'epochs': self.config.get('training', {}).get('epochs', 100),
            'learning_rate': self.config.get('training', {}).get('learning_rate', 0.0001),
            'weight_decay': self.config.get('training', {}).get('weight_decay', 1e-4),
            'patience': self.config.get('callbacks', {}).get(
                'early_stopping', {}
            ).get('patience', 20),
        }

        set_all_seeds(seed)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  Device: {device}")
        print(f"  Folds: {n_folds}")
        print(f"  Model: FC-MLP {hidden_dims}")
        print(f"  Feature selection: {fs_method}\n")

        # Step 1: Load data
        print("Step 1: Loading data...")
        fc_features, labels, subject_ids, groups = self.load_data()
        print(f"  Loaded {len(fc_features)} subjects, {fc_features.shape[1]} features")
        print(f"  Distribution: {dict(zip(*np.unique(labels, return_counts=True)))}\n")

        # Step 2: Literature-based feature selection (deterministic, safe before split)
        if fs_method == 'literature':
            print("Step 2: Applying literature-based feature selection...")
            fc_features, feature_mask = self.apply_literature_feature_selection(fc_features)
            print()

        # Step 3: K-fold cross-validation
        print(f"Step 3: Running {n_folds}-fold stratified cross-validation...")
        print(f"{'='*70}\n")

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        fold_metrics = {
            'accuracy': [], 'auc': [], 'f1': [],
            'confusion_matrices': [], 'fold_histories': []
        }
        best_fold_acc = 0.0
        best_fold_model_state = None
        best_fold_feature_mask = feature_mask if fs_method == 'literature' else None

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(fc_features, labels)):
            print(f"--- Fold {fold_idx + 1}/{n_folds} ---")
            set_all_seeds(seed + fold_idx)

            X_train_fold = fc_features[train_idx]
            y_train_fold = labels[train_idx]
            X_val_fold = fc_features[val_idx]
            y_val_fold = labels[val_idx]

            print(f"  Train: {len(X_train_fold)} (Class 0: {np.sum(y_train_fold==0)}, "
                  f"Class 1: {np.sum(y_train_fold==1)})")
            print(f"  Val:   {len(X_val_fold)} (Class 0: {np.sum(y_val_fold==0)}, "
                  f"Class 1: {np.sum(y_val_fold==1)})")

            # Data-driven feature selection inside the fold (if configured)
            if fs_method != 'literature':
                n_feat = self.config.get('feature_selection', {}).get('n_features', 500)
                X_train_fold, X_val_fold, fold_mask = self.apply_data_driven_feature_selection(
                    X_train_fold, y_train_fold, X_val_fold,
                    n_features=n_feat, method=fs_method
                )
                print(f"  Features after {fs_method} selection: {X_train_fold.shape[1]}")

            # StandardScaler: fit on train only
            X_train_scaled, X_val_scaled, scaler = scale_features(
                X_train_fold, X_val=X_val_fold
            )

            # Create DataLoaders
            train_splits = {'X_train': X_train_scaled, 'y_train': y_train_fold,
                            'X_val': X_val_scaled, 'y_val': y_val_fold,
                            'X_test': X_val_scaled, 'y_test': y_val_fold}
            train_loader, val_loader, _ = create_dataloaders(train_splits, batch_size=batch_size)

            # Build model (smaller architecture)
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
            val_splits = {'X_train': X_val_scaled, 'y_train': y_val_fold,
                          'X_val': X_val_scaled, 'y_val': y_val_fold,
                          'X_test': X_val_scaled, 'y_test': y_val_fold}
            _, _, eval_loader = create_dataloaders(val_splits, batch_size=batch_size)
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

            # Track best fold
            if metrics['accuracy'] > best_fold_acc:
                best_fold_acc = metrics['accuracy']
                best_fold_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                if fs_method != 'literature':
                    best_fold_feature_mask = fold_mask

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

        # Aggregate confusion matrix
        agg_cm = np.sum(fold_metrics['confusion_matrices'], axis=0)
        print(f"\n  Aggregated Confusion Matrix (all folds):")
        print(f"                    Predicted")
        print(f"                  HC      SZ")
        print(f"  Actual  HC   {agg_cm[0,0]:4d}    {agg_cm[0,1]:4d}")
        print(f"          SZ   {agg_cm[1,0]:4d}    {agg_cm[1,1]:4d}")

        # Save best fold model
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(exist_ok=True)

        version_str = f"v3.0-kfold-{int(time.time())}"
        model_path = models_dir / f"fc_mlp_{version_str}.pth"

        n_features = input_dim
        checkpoint = {
            'model_state_dict': best_fold_model_state,
            'model_config': {
                'input_dim': n_features,
                'hidden_dims': hidden_dims,
                'n_classes': 2,
                'dropout': dropout
            },
            'feature_mask': best_fold_feature_mask.tolist() if best_fold_feature_mask is not None else None,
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
            'experiment': 'v3_kfold_cv',
            'timestamp': datetime.now().isoformat(),
        }

        torch.save(checkpoint, model_path)
        print(f"\n  Best-fold model saved: {model_path}")

        # Also save a JSON summary for easy reading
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
    """Entry point for running the V3 experiment directly"""
    import yaml

    config_path = PROJECT_ROOT / "configs" / "experiments" / "v3_kfold_cv.yaml"
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        # Default config
        config = {
            'experiment_name': 'v3_kfold_cv',
            'version': '3.0',
            'dataset': {
                'data_dir': str(PROJECT_ROOT / "ds004302-1.0.1"),
                'random_seed': 42,
            },
            'feature_selection': {
                'method': 'literature',
            },
            'cv': {
                'n_folds': 5,
            },
            'architecture': {
                'hidden_dims': [128, 64],
                'dropout': 0.5,
            },
            'training': {
                'epochs': 100,
                'batch_size': 16,
                'learning_rate': 0.0001,
                'weight_decay': 0.0001,
            },
            'callbacks': {
                'early_stopping': {'patience': 20},
            },
        }

    experiment = V3KFoldCVExperiment(config)
    return experiment.run()


if __name__ == '__main__':
    main()
