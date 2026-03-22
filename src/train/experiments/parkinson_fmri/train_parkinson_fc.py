"""
Parkinson's Disease fMRI Feature Selection Experiment
Binary classification: Healthy vs Parkinson's Disease using resting-state fMRI

Uses literature-based feature selection focused on Parkinson's-relevant brain regions:
- Motor cortex, Striatum (Putamen, Caudate), Thalamus
- Default Mode Network (DMN), Cerebellum
- Based on Parkinson's neuroscience literature
"""

import sys
from pathlib import Path
from datetime import datetime
import time

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from typing import Dict, Tuple, Optional
from nilearn import datasets

# Import reusable components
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
from src.train.components.feature_selectors import ROIImportanceAnalyzer
from src.models.fc_mlp import FCMLP
from src.models.model_registry import ModelRegistry, create_preprocessing_config


class ParkinsonFCExperiment:
    """
    Parkinson's Disease Detection with Feature Selection
    
    - Filters features to connections involving Parkinson's-relevant ROIs
    - Based on neuroscience literature (motor cortex, striatum, thalamus, etc.)
    - Reduces 6670 features to ~500-1000 (depending on ROI selection)
    - Binary classification: Healthy (0) vs Parkinson's (1)
    
    Target: >70% accuracy (Parkinson's typically has clearer FC biomarkers than schizophrenia)
    """
    
    def __init__(self, config: Dict):
        """Initialize with config dictionary"""
        self.config = config
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """
        Load and preprocess Parkinson's fMRI data
        
        Strategy: Combine healthy controls from schizophrenia dataset with PD patients
        - HC: From ds004302 (schizophrenia dataset) - reuse healthy controls
        - PD: From ds004392 (Parkinson's dataset) - all subjects are PD patients
        """
        print("  Strategy: Combining HC from schizophrenia dataset + PD patients")
        print("  " + "="*60)
        
        # 1. Load Healthy Controls from schizophrenia dataset
        schizo_data_dir = Path(self.config.get('dataset', {}).get('schizo_data_dir', 
                                                                   PROJECT_ROOT / "ds004302-1.0.1"))
        
        if not schizo_data_dir.exists():
            raise FileNotFoundError(
                f"Schizophrenia dataset not found at {schizo_data_dir}\n"
                f"Need healthy controls from this dataset for Parkinson's classification"
            )
        
        print(f"  Loading Healthy Controls from: {schizo_data_dir}")
        schizo_labels_df = load_dataset_labels(schizo_data_dir, dataset_type='schizophrenia')
        
        # Filter only healthy controls (label=0)
        hc_labels_df = schizo_labels_df[schizo_labels_df['label'] == 0].copy()
        print(f"    ✓ Found {len(hc_labels_df)} Healthy Controls")
        
        # Discover HC functional data
        hc_entries = discover_functional_data(schizo_data_dir, hc_labels_df)
        print(f"    ✓ {len(hc_entries)} HC subjects with fMRI data")
        
        # 2. Load Parkinson's Patients
        pd_data_dir = Path(self.config.get('dataset', {}).get('data_dir', 
                                                               PROJECT_ROOT / "data" / "parkinson_fmri"))
        
        if not pd_data_dir.exists():
            raise FileNotFoundError(
                f"Parkinson's dataset not found at {pd_data_dir}\n"
                f"Please download: bash scripts/download_parkinson_fmri.sh"
            )
        
        print(f"\n  Loading Parkinson's Patients from: {pd_data_dir}")
        
        # Create labels for PD patients (all subjects in ds004392 are PD patients)
        pd_participants_file = pd_data_dir / "participants.tsv"
        pd_participants_df = pd.read_csv(pd_participants_file, sep='\t')
        
        # All are PD patients (label=1)
        pd_labels_df = pd.DataFrame({
            'subject_id': pd_participants_df['participant_id'],
            'label': 1,  # All are Parkinson's patients
            'group': 'PD'
        })
        print(f"    ✓ Found {len(pd_labels_df)} Parkinson's patients")
        
        # Discover PD functional data
        pd_entries = discover_functional_data(pd_data_dir, pd_labels_df)
        print(f"    ✓ {len(pd_entries)} PD subjects with fMRI data")
        
        # 3. Combine both datasets
        print(f"\n  Combining datasets:")
        print(f"    - HC: {len(hc_entries)} subjects")
        print(f"    - PD: {len(pd_entries)} subjects")
        print(f"    - Total: {len(hc_entries) + len(pd_entries)} subjects")
        
        combined_entries = hc_entries + pd_entries
        
        # 4. Preprocess all subjects with caching
        print(f"\n  Preprocessing combined fMRI data...")
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            combined_entries,
            force_preprocess=False,
            cache_dir=PROJECT_ROOT / "data" / "cache" / "parkinson_combined"
        )
        
        print(f"\n  Final dataset:")
        print(f"    - Total subjects: {len(labels)}")
        print(f"    - HC (label=0): {np.sum(labels == 0)}")
        print(f"    - PD (label=1): {np.sum(labels == 1)}")
        print(f"    - Features: {fc_features.shape[1]}")
        
        return fc_features, labels, subject_ids, groups
    
    def apply_feature_selection(
        self, 
        fc_features: np.ndarray, 
        labels: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply Parkinson's-specific feature selection"""
        # Get AAL atlas labels
        atlas = datasets.fetch_atlas_aal(version='SPM12')
        analyzer = ROIImportanceAnalyzer(atlas.labels)
        
        # Define Parkinson's-relevant ROIs
        # Based on literature: Motor-Striatal-Thalamic circuits, DMN, Cerebellum
        parkinson_rois = {
            # Motor regions
            'Precentral_L', 'Precentral_R',  # Primary motor cortex
            'Postcentral_L', 'Postcentral_R',  # Somatosensory
            'Paracentral_Lobule_L', 'Paracentral_Lobule_R',  # Supplementary motor
            'Supp_Motor_Area_L', 'Supp_Motor_Area_R',  # SMA
            
            # Striatum (critical in PD)
            'Putamen_L', 'Putamen_R',  # Most affected in PD
            'Caudate_L', 'Caudate_R',  # Basal ganglia
            'Pallidum_L', 'Pallidum_R',  # Globus pallidus
            
            # Thalamus (relay station)
            'Thalamus_L', 'Thalamus_R',
            
            # Frontal executive regions
            'Frontal_Sup_L', 'Frontal_Sup_R',  # Superior frontal
            'Frontal_Mid_L', 'Frontal_Mid_R',  # Middle frontal
            'Frontal_Inf_Oper_L', 'Frontal_Inf_Oper_R',  # Inferior frontal
            'Frontal_Inf_Tri_L', 'Frontal_Inf_Tri_R',
            
            # Default Mode Network (DMN) - disrupted in PD
            'Precuneus_L', 'Precuneus_R',  # Posterior DMN hub
            'Cingulum_Post_L', 'Cingulum_Post_R',  # Posterior cingulate
            'Angular_L', 'Angular_R',  # Inferior parietal
            
            # Cerebellum (compensatory changes in PD)
            'Cerebelum_Crus1_L', 'Cerebelum_Crus1_R',
            'Cerebelum_Crus2_L', 'Cerebelum_Crus2_R',
            'Cerebelum_6_L', 'Cerebelum_6_R',
            'Cerebelum_4_5_L', 'Cerebelum_4_5_R',
            
            # Temporal regions (cognitive decline in PD)
            'Temporal_Sup_L', 'Temporal_Sup_R',
            'Temporal_Mid_L', 'Temporal_Mid_R',
            'Hippocampus_L', 'Hippocampus_R',
        }
        
        print(f"  Selected {len(parkinson_rois)} Parkinson's-relevant ROIs")
        
        # Create feature mask
        feature_mask = analyzer.get_roi_feature_mask(parkinson_rois)
        n_selected = np.sum(feature_mask)
        
        print(f"    Original features: {fc_features.shape[1]}")
        print(f"    Selected features: {n_selected}")
        print(f"    Reduction: {100 * (1 - n_selected / fc_features.shape[1]):.1f}%")
        
        # Apply feature selection
        fc_selected = fc_features[:, feature_mask]
        
        return fc_selected, feature_mask
    
    def build_model(self, input_dim: int, n_classes: int = 2) -> FCMLP:
        """Build FC-MLP model"""
        model_config = self.config.get('model', {})
        
        model = FCMLP(
            input_dim=input_dim,
            hidden_dims=model_config.get('hidden_dims', [512, 256]),
            n_classes=n_classes,
            dropout=model_config.get('dropout', 0.5)
        )
        
        return model
    
    def train_model(
        self,
        model: FCMLP,
        train_loader,
        val_loader,
        device: str = 'cpu'
    ) -> Dict:
        """Train the model with early stopping"""
        # Training config
        train_config = self.config.get('training', {})
        n_epochs = train_config.get('epochs', 150)
        lr = train_config.get('learning_rate', 0.0001)
        patience = train_config.get('early_stopping_patience', 20)
        
        # Compute class weights for imbalanced data
        all_labels = []
        for _, labels in train_loader:
            all_labels.extend(labels.numpy())
        class_weights = compute_class_weights(np.array(all_labels))
        
        # Setup training
        criterion = torch.nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=10, verbose=True
        )
        
        # Training loop
        best_val_acc = 0
        best_model_state = None
        patience_counter = 0
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        print(f"\n{'='*60}")
        print(f"Training Parkinson's FC-MLP Model")
        print(f"{'='*60}")
        
        for epoch in range(n_epochs):
            # Train
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for features, labels in train_loader:
                features, labels = features.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            # Validation
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for features, labels in val_loader:
                    features, labels = features.to(device), labels.to(device)
                    outputs = model(features)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
            
            # Calculate metrics
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total
            
            history['train_loss'].append(train_loss / len(train_loader))
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss / len(val_loader))
            history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_acc)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                      f"Train Loss: {train_loss/len(train_loader):.4f} | "
                      f"Train Acc: {train_acc:.2f}% | "
                      f"Val Loss: {val_loss/len(val_loader):.4f} | "
                      f"Val Acc: {val_acc:.2f}%")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⚠️  Early stopping triggered at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        print(f"\n{'='*60}")
        print(f"✅ Training Complete - Best Val Acc: {best_val_acc:.2f}%")
        print(f"{'='*60}\n")
        
        return history
    
    def evaluate_model(
        self,
        model: FCMLP,
        test_loader,
        device: str = 'cpu'
    ) -> Dict:
        """Evaluate model on test set"""
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(device)
                outputs = model(features)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy()[:, 1])  # Probability of PD
        
        # Calculate metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = 100. * np.mean(all_preds == all_labels)
        
        # ROC-AUC
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.0
        
        # Classification report
        class_names = ['Healthy', 'Parkinson\'s']
        report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
        cm = confusion_matrix(all_labels, all_preds)
        
        print(f"\n{'='*60}")
        print("TEST SET EVALUATION")
        print(f"{'='*60}")
        print(f"\nAccuracy: {accuracy:.2f}%")
        print(f"ROC-AUC: {auc:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"               HC    PD")
        print(f"Actual  HC   {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"        PD   {cm[1,0]:4d}  {cm[1,1]:4d}")
        print(f"\n{report}")
        
        return {
            'accuracy': accuracy,
            'auc': auc,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'predictions': all_preds.tolist(),
            'labels': all_labels.tolist(),
            'probabilities': all_probs.tolist()
        }
    
    def save_model(
        self,
        model: FCMLP,
        feature_mask: Optional[np.ndarray],
        metrics: Dict,
        model_dir: Path
    ):
        """Save model with metadata"""
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate model filename
        timestamp = int(time.time())
        accuracy = metrics['accuracy']
        model_name = f"parkinson_fc_mlp_{accuracy:.1f}acc_{timestamp}.pth"
        model_path = model_dir / model_name
        
        # Prepare checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_config': {
                'input_dim': model.input_dim,
                'hidden_dims': self.config.get('model', {}).get('hidden_dims', [512, 256]),
                'n_classes': model.n_classes,
                'dropout': self.config.get('model', {}).get('dropout', 0.5)
            },
            'class_names': ['healthy', 'parkinson'],  # Task-specific class names
            'feature_mask': feature_mask.tolist() if feature_mask is not None else None,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
            'experiment': 'parkinson_fmri_feature_selection'
        }
        
        # Save checkpoint
        torch.save(checkpoint, model_path)
        print(f"\n✅ Model saved: {model_path}")
        
        # Save to production location if accuracy is good
        if accuracy >= 70.0:
            prod_path = model_dir.parent.parent.parent / "models" / "parkinson_fmri" / "fc_mlp.pth"
            prod_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, prod_path)
            print(f"✅ Production model saved: {prod_path}")
            
            # Create config file
            config_path = prod_path.parent / "config.json"
            import json
            config = {
                'model_type': 'FC-MLP',
                'task': 'parkinson_disease_detection',
                'input_type': 'functional_connectivity',
                'atlas': 'AAL116',
                'classes': ['healthy', 'parkinson'],
                'accuracy': accuracy,
                'auc': metrics['auc'],
                'trained_date': datetime.now().isoformat()
            }
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"✅ Config saved: {config_path}")
    
    def run(self):
        """Run complete experiment"""
        print(f"\n{'='*60}")
        print("PARKINSON'S DISEASE fMRI CLASSIFICATION EXPERIMENT")
        print(f"{'='*60}\n")
        
        # Load data
        print("Step 1: Loading Data")
        print("-" * 60)
        fc_features, labels, subject_ids, groups = self.load_data()
        
        # Feature selection
        print("\nStep 2: Feature Selection")
        print("-" * 60)
        fc_selected, feature_mask = self.apply_feature_selection(fc_features, labels)
        
        # Split data
        print("\nStep 3: Creating Data Splits")
        print("-" * 60)
        splits = create_data_splits(
            fc_selected, labels, subject_ids, groups,
            test_size=0.15,
            val_size=0.15,
            random_seed=42
        )
        
        # Create dataloaders
        batch_size = self.config.get('training', {}).get('batch_size', 16)
        train_loader, val_loader, test_loader = create_dataloaders(splits, batch_size=batch_size)
        
        # Build model
        print("\nStep 4: Building Model")
        print("-" * 60)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = self.build_model(input_dim=fc_selected.shape[1], n_classes=2)
        model = model.to(device)
        print(f"  Model: FC-MLP")
        print(f"  Input dim: {fc_selected.shape[1]}")
        print(f"  Device: {device}")
        
        # Train
        print("\nStep 5: Training")
        print("-" * 60)
        history = self.train_model(model, train_loader, val_loader, device)
        
        # Evaluate
        print("\nStep 6: Evaluation")
        print("-" * 60)
        metrics = self.evaluate_model(model, test_loader, device)
        
        # Save
        print("\nStep 7: Saving Model")
        print("-" * 60)
        model_dir = PROJECT_ROOT / "models" / "experiments" / "parkinson_fmri"
        self.save_model(model, feature_mask, metrics, model_dir)
        
        print(f"\n{'='*60}")
        print("EXPERIMENT COMPLETE")
        print(f"{'='*60}\n")
        
        return {
            'history': history,
            'metrics': metrics,
            'feature_mask': feature_mask
        }


def main():
    """Main entry point"""
    # Configuration
    config = {
        'dataset': {
            'data_dir': PROJECT_ROOT / "data" / "parkinson_fmri",  # PD patients
            'schizo_data_dir': PROJECT_ROOT / "ds004302-1.0.1",    # HC from here
            'name': 'combined_hc_pd',
            'type': 'parkinson'
        },
        'model': {
            'hidden_dims': [512, 256],
            'dropout': 0.5
        },
        'training': {
            'epochs': 150,
            'batch_size': 16,
            'learning_rate': 0.0001,
            'early_stopping_patience': 20
        }
    }
    
    # Run experiment
    experiment = ParkinsonFCExperiment(config)
    results = experiment.run()
    
    return results


if __name__ == '__main__':
    main()
