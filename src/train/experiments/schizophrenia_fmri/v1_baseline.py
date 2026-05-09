"""
V1 Baseline Experiment
No feature selection - uses all 6670 FC features
This is the current baseline trained in src/train.py
"""

import sys
from pathlib import Path
from datetime import datetime
import time

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from typing import Dict, Tuple, Optional

# Import reusable components
from src.train.base import BaseExperiment
from src.train.data_loading import (
    load_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects
)
from src.train.training_utils import (
    create_data_splits,
    create_dataloaders,
    compute_class_weights
)
from src.models.fc_mlp import FCMLP
from src.models.model_registry import ModelRegistry, create_preprocessing_config


class V1BaselineExperiment(BaseExperiment):
    """
    V1 Baseline: Full feature training
    
    - Uses all 6670 FC features (116 ROIs → 6670 connections)
    - No feature selection or dimensionality reduction
    - Standard train/val/test split
    - Class-weighted loss for imbalanced data
    - Early stopping with patience=20
    
    Expected accuracy: ~61% (current baseline)
    """
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """Load and preprocess fMRI data"""
        # Get dataset directory from config
        data_dir = Path(self.config.get('dataset', {}).get('data_dir', PROJECT_ROOT / "ds004302-1.0.1"))
        
        if not data_dir.exists():
            raise FileNotFoundError(
                f"Dataset not found at {data_dir}\n"
                f"Please download the dataset first:\n"
                f"  ./download_data.sh (Option 3) or ./ds004302-1.0.1.sh"
            )
        
        # Load labels
        print("  Loading dataset labels...")
        labels_df = load_dataset_labels(data_dir)
        print(f"    ✓ {len(labels_df)} subjects")
        print(f"      - HC: {np.sum(labels_df['label'] == 0)}")
        print(f"      - Schizophrenia: {np.sum(labels_df['label'] == 1)}")
        
        # Discover functional data
        print("  Discovering functional MRI files...")
        dataset_entries = discover_functional_data(data_dir, labels_df)
        print(f"    ✓ {len(dataset_entries)} subjects with fMRI data")
        
        # Preprocess (with caching)
        print("  Preprocessing fMRI data...")
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            dataset_entries,
            force_preprocess=False,  # Use cache if available
            cache_dir=PROJECT_ROOT / "data" / "cache"
        )
        
        return fc_features, labels, subject_ids, groups
    
    def apply_feature_selection(
        self, 
        fc_features: np.ndarray, 
        labels: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """No feature selection in baseline"""
        return fc_features, None
    
    def create_dataloaders(
        self, 
        splits: Dict
    ) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        """Create PyTorch DataLoaders"""
        batch_size = self.config.get('training', {}).get('batch_size', 16)
        return create_dataloaders(splits, batch_size=batch_size)
    
    def train(
        self, 
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[torch.nn.Module, Dict]:
        """Execute training loop"""
        # Initialize model
        model = FCMLP(
            input_dim=6670,
            hidden_dims=self.config['architecture']['hidden_dims'],
            n_classes=2,  # Binary classification
            dropout=self.config['architecture']['dropout']
        )
        model = model.to(self.device)
        
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Model: {n_params:,} parameters")
        print(f"  Device: {self.device}")
        
        # Training setup
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # Compute class weights from training data
        # Extract labels from train_loader
        train_labels = []
        for _, labels in train_loader:
            train_labels.extend(labels.numpy())
        class_weights = compute_class_weights(np.array(train_labels))
        print(f"  Class weights: {class_weights.numpy()}")
        
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(self.device))
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=10,
            factor=0.5,
            verbose=True
        )
        
        # Training loop
        print(f"\n  Training for {self.config['training']['epochs']} epochs...")
        print(f"  Early stopping patience: {self.config['callbacks']['early_stopping']['patience']}\n")
        
        best_val_loss = float('inf')
        best_val_acc = 0.0
        best_model_state = None
        patience_counter = 0
        train_history = []
        
        for epoch in range(self.config['training']['epochs']):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for fc_features, batch_labels in train_loader:
                fc_features = fc_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(fc_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                train_correct += (preds == batch_labels).sum().item()
                train_total += batch_labels.size(0)
            
            train_loss /= len(train_loader)
            train_acc = train_correct / train_total
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for fc_features, batch_labels in val_loader:
                    fc_features = fc_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = model(fc_features)
                    loss = criterion(outputs, batch_labels)
                    
                    val_loss += loss.item()
                    preds = torch.argmax(outputs, dim=1)
                    val_correct += (preds == batch_labels).sum().item()
                    val_total += batch_labels.size(0)
            
            val_loss /= len(val_loader)
            val_acc = val_correct / val_total
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Record history
            train_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })
            
            # Print progress
            print(f"  Epoch {epoch+1:3d}/{self.config['training']['epochs']}: "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f} | "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                print(f"    → New best model (val_acc: {val_acc:.3f})")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config['callbacks']['early_stopping']['patience']:
                print(f"\n  Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        return model, train_history
    
    def evaluate(
        self, 
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """Evaluate model on test set"""
        model.eval()
        test_preds = []
        test_probs = []
        test_labels_list = []
        
        with torch.no_grad():
            for fc_features, batch_labels in test_loader:
                fc_features = fc_features.to(self.device)
                outputs = model(fc_features)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                test_preds.extend(preds.cpu().numpy())
                test_probs.extend(probs.cpu().numpy())
                test_labels_list.extend(batch_labels.numpy())
        
        test_preds = np.array(test_preds)
        test_probs = np.array(test_probs)
        test_labels_array = np.array(test_labels_list)
        
        # Compute metrics
        test_acc = np.mean(test_preds == test_labels_array)
        test_auc = roc_auc_score(test_labels_array, test_probs[:, 1])
        cm = confusion_matrix(test_labels_array, test_preds)
        
        print("\n  Classification Report:")
        report = classification_report(
            test_labels_array, test_preds,
            target_names=['Healthy', 'Schizophrenia']
        )
        # Indent the report manually
        for line in report.split('\n'):
            print(f"    {line}")
        
        print("  Confusion Matrix:")
        print(f"    {cm}")
        print()
        print(f"  Test Accuracy: {test_acc:.3f}")
        print(f"  Test ROC-AUC: {test_auc:.3f}")
        print()
        
        return {
            'test_acc': test_acc,
            'test_auc': test_auc,
            'confusion_matrix': cm.tolist(),
            'predictions': test_preds.tolist(),
            'probabilities': test_probs.tolist(),
            'labels': test_labels_array.tolist()
        }
    
    def save_results(
        self, 
        model: torch.nn.Module,
        metrics: Dict,
        training_history: Dict,
        splits: Dict
    ) -> str:
        """Save model checkpoint and evaluation results"""
        import subprocess
        import hashlib
        from datetime import datetime, timezone
        
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(exist_ok=True)
        
        version_str = f"v1.0-baseline-{int(time.time())}"
        model_path = models_dir / f"fc_mlp_{version_str}.pth"
        
        # Get git commit hash
        try:
            git_commit = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], 
                stderr=subprocess.DEVNULL
            ).decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            git_commit = "unknown"
        
        # Compute dataset fingerprint (MD5 of sorted subject IDs)
        all_subject_ids = list(splits.get('subject_ids', []))
        if not all_subject_ids:
            all_subject_ids = [f"subject_{i}" for i in range(len(splits.get('X_train', []) or []))]
        sorted_ids = sorted(all_subject_ids)
        dataset_fingerprint = hashlib.md5(
            ','.join(sorted_ids).encode()
        ).hexdigest()
        
        # Save checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_config': {
                'input_dim': 6670,
                'hidden_dims': self.config['architecture']['hidden_dims'],
                'n_classes': 2,
                'dropout': self.config['architecture']['dropout']
            },
            'git_commit': git_commit,
            'dataset_fingerprint': dataset_fingerprint,
            'training_timestamp': datetime.now(timezone.utc).isoformat()
        }
        torch.save(checkpoint, model_path)
        print(f"  ✓ Model weights saved: {model_path}")
        
        # Register in model registry
        registry = ModelRegistry(registry_path=str(PROJECT_ROOT / "models" / "registry.json"))
        preproc_config = create_preprocessing_config()
        
        version_id = registry.register_model(
            model_path=str(model_path),
            version=version_str,
            preprocessing_config=preproc_config,
            training_metadata={
                'experiment': 'v1_baseline',
                'task': 'binary_classification',
                'classes': ['healthy', 'schizophrenia'],
                'train_acc': training_history[-1]['train_acc'],
                'val_acc': training_history[-1]['val_acc'],
                'test_acc': metrics['test_acc'],
                'test_auc': metrics['test_auc'],
                'n_train': len(splits['X_train']),
                'n_val': len(splits['X_val']),
                'n_test': len(splits['X_test']),
                'best_epoch': len(training_history),
                'dataset': 'OpenNeuro ds004302',
                'dataset_version': '1.0.1',
                'trained_at': datetime.now().isoformat(),
                'feature_selection': None  # No feature selection in baseline
            },
            description=f'V1 Baseline: Full 6670 features, {len(splits["X_train"])+len(splits["X_val"])+len(splits["X_test"])} subjects'
        )
        
        print(f"  ✓ Model registered: {version_id}")
        
        # Set as active
        registry.set_active_version(version_id)
        print(f"  ✓ Set as active model")
        print()
        
        return version_id
    
    def run(self) -> Dict:
        """Execute full experiment pipeline"""
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: {self.experiment_name} (v{self.version})")
        print(f"{'='*70}\n")
        
        # Step 1: Load data
        print("Step 1: Loading data...")
        fc_features, labels, subject_ids, groups = self.load_data()
        print(f"  ✓ Loaded {len(fc_features)} subjects")
        print(f"    Features: {fc_features.shape}")
        print(f"    Distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
        print()
        
        # Step 2: Feature selection (none for baseline)
        print("Step 2: Applying feature selection...")
        fc_features_selected, feature_mask = self.apply_feature_selection(fc_features, labels)
        print(f"  ✓ Using all {fc_features_selected.shape[1]} features (no selection)")
        print()
        
        # Step 3: Create data splits
        print("Step 3: Creating data splits...")
        splits = create_data_splits(
            fc_features_selected, labels, subject_ids, groups,
            test_size=self.config['dataset']['test_split'],
            val_size=self.config['dataset']['val_split'],
            random_seed=self.config['dataset']['random_seed']
        )
        
        # Step 4: Create dataloaders
        print("Step 4: Creating DataLoaders...")
        train_loader, val_loader, test_loader = self.create_dataloaders(splits)
        print(f"  ✓ Batch size: {self.config['training']['batch_size']}")
        print()
        
        # Step 5: Train
        print("Step 5: Training model...")
        model, training_history = self.train(train_loader, val_loader)
        print(f"\n  ✓ Training complete ({len(training_history)} epochs)")
        print()
        
        # Step 6: Evaluate
        print("Step 6: Evaluating on test set...")
        metrics = self.evaluate(model, test_loader)
        
        # Step 7: Save
        print("Step 7: Saving results...")
        version_id = self.save_results(model, metrics, training_history, splits)
        
        # Final summary
        print(f"{'='*70}")
        print("EXPERIMENT COMPLETE ✓")
        print(f"{'='*70}")
        print(f"Model: {version_id}")
        print(f"Test Accuracy: {metrics['test_acc']:.3f}")
        print(f"Test ROC-AUC: {metrics['test_auc']:.3f}")
        print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}\n")
        
        return {
            'version_id': version_id,
            'metrics': metrics,
            'history': training_history
        }
