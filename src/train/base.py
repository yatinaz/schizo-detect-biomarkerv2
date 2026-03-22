"""
Base Experiment Infrastructure
Defines abstract interface for all training experiments
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple, Any, Optional
from pathlib import Path
import yaml
import torch
import numpy as np


class BaseExperiment(ABC):
    """
    Abstract base class for training experiments
    
    All experiment versions (v1_baseline, v2_feature_selection, etc.) must implement this interface.
    This ensures consistent structure and enables the universal experiment runner.
    
    Design Principles:
    - Composability: Experiments combine reusable components (data loaders, feature selectors, etc.)
    - Reproducibility: All configuration comes from YAML files
    - Extensibility: Easy to add new experiment versions without modifying existing code
    
    Workflow:
        1. load_config() - Parse YAML configuration
        2. load_data() - Load and preprocess fMRI data
        3. apply_feature_selection() - Optional: Filter/select features
        4. create_dataloaders() - Create train/val/test DataLoaders
        5. train() - Execute training loop
        6. evaluate() - Evaluate on test set
        7. save_results() - Persist model + metrics
    """
    
    def __init__(self, config_path: Path):
        """
        Initialize experiment with configuration
        
        Args:
            config_path: Path to experiment YAML config (e.g., configs/experiments/v1_baseline.yaml)
        """
        self.config_path = config_path
        self.config = self.load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Experiment metadata (populated by subclasses)
        self.experiment_name = self.config.get('experiment', {}).get('name', 'unknown')
        self.version = self.config.get('experiment', {}).get('version', 'v1.0')
        
    def load_config(self, config_path: Path) -> Dict:
        """
        Load experiment configuration from YAML
        
        Args:
            config_path: Path to YAML config file
            
        Returns:
            Configuration dictionary
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    @abstractmethod
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, list, list]:
        """
        Load and preprocess fMRI data
        
        Returns:
            fc_features: Feature matrix (n_subjects, n_features)
            labels: Label array (n_subjects,)
            subject_ids: List of subject IDs
            groups: List of group names (HC, AVH-, AVH+)
        """
        pass
    
    @abstractmethod
    def apply_feature_selection(
        self, 
        fc_features: np.ndarray, 
        labels: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply feature selection strategy (optional for baseline)
        
        Args:
            fc_features: Original features (n_subjects, n_features)
            labels: Labels for supervised selection
            
        Returns:
            fc_features_selected: Selected features (n_subjects, n_selected_features)
            feature_mask: Boolean mask of selected features (or None for no selection)
        """
        pass
    
    @abstractmethod
    def create_dataloaders(
        self, 
        splits: Dict
    ) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        """
        Create PyTorch DataLoaders for train/val/test
        
        Args:
            splits: Dictionary with train/val/test data splits
            
        Returns:
            train_loader, val_loader, test_loader
        """
        pass
    
    @abstractmethod
    def train(
        self, 
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[torch.nn.Module, Dict]:
        """
        Execute training loop
        
        Args:
            train_loader: Training data
            val_loader: Validation data
            
        Returns:
            trained_model: Best model checkpoint
            training_history: Dict with loss/accuracy curves
        """
        pass
    
    @abstractmethod
    def evaluate(
        self, 
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """
        Evaluate model on test set
        
        Args:
            model: Trained model
            test_loader: Test data
            
        Returns:
            metrics: Dict with accuracy, AUC, confusion matrix, etc.
        """
        pass
    
    @abstractmethod
    def save_results(
        self, 
        model: torch.nn.Module,
        metrics: Dict,
        training_history: Dict
    ) -> str:
        """
        Save model checkpoint and evaluation results
        
        Args:
            model: Trained model
            metrics: Evaluation metrics
            training_history: Training curves
            
        Returns:
            version_id: Registered model version string
        """
        pass
    
    def run(self) -> Dict:
        """
        Execute full experiment pipeline
        
        Returns:
            results: Dict with version_id, metrics, and metadata
        """
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: {self.experiment_name} (v{self.version})")
        print(f"{'='*70}\n")
        
        # Step 1: Load data
        print("Step 1: Loading data...")
        fc_features, labels, subject_ids, groups = self.load_data()
        print(f"  ✓ Loaded {len(fc_features)} subjects")
        print(f"    Features: {fc_features.shape}")
        print(f"    Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
        print()
        
        # Step 2: Feature selection
        print("Step 2: Applying feature selection...")
        fc_features_selected, feature_mask = self.apply_feature_selection(fc_features, labels)
        if feature_mask is not None:
            print(f"  ✓ Selected {fc_features_selected.shape[1]} / {fc_features.shape[1]} features")
        else:
            print(f"  ✓ No feature selection (using all {fc_features.shape[1]} features)")
        print()
        
        # Step 3: Create data splits
        print("Step 3: Creating data splits...")
        # This will be handled by create_dataloaders() in subclasses
        # to maintain compatibility with existing utilities
        
        # Step 4: Train
        print("Step 4: Training model...")
        # Handled by train() method in subclasses
        
        # Step 5: Evaluate
        print("Step 5: Evaluating on test set...")
        # Handled by evaluate() method in subclasses
        
        # Step 6: Save
        print("Step 6: Saving results...")
        # Handled by save_results() method in subclasses
        
        # Note: Actual implementation deferred to concrete experiment classes
        # This method serves as documentation of the expected workflow
        raise NotImplementedError(
            "Subclasses should implement their own run() method "
            "or call this parent method at the beginning for logging only"
        )
