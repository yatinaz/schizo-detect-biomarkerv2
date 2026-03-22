"""
Model Registry: Version management with preprocessing config coupling
Ensures preprocessing-model alignment across training and inference
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime
import hashlib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Manages model versions with tied preprocessing configurations
    Prevents preprocessing drift between training and inference
    """
    
    def __init__(self, registry_path: str = "models/registry.json"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {'models': {}, 'active_version': None}
            self._save_registry()
        
        logger.info(f"Model registry loaded: {len(self.registry['models'])} versions")
    
    def register_model(self,
                      model_path: str,
                      version: str,
                      preprocessing_config: Dict,
                      training_metadata: Dict = None,
                      description: str = "") -> str:
        """
        Register a new model version with its preprocessing config
        
        Args:
            model_path: Path to saved model weights
            version: Version string (e.g., 'v1.0.0-speech-aal116')
            preprocessing_config: Full preprocessing configuration
            training_metadata: Optional training info (accuracy, dataset, etc.)
            description: Human-readable description
        
        Returns:
            Model version ID
        """
        # Compute preprocessing config hash for validation
        config_hash = self._hash_config(preprocessing_config)
        
        model_entry = {
            'version': version,
            'model_path': model_path,
            'preprocessing_config': preprocessing_config,
            'config_hash': config_hash,
            'description': description,
            'registered_at': datetime.now().isoformat(),
            'training_metadata': training_metadata or {}
        }
        
        self.registry['models'][version] = model_entry
        
        # Set as active if first model
        if self.registry['active_version'] is None:
            self.registry['active_version'] = version
        
        self._save_registry()
        logger.info(f"Registered model: {version}")
        
        return version
    
    def get_model(self, version: Optional[str] = None) -> Dict:
        """
        Retrieve model entry by version (or active version if None)
        
        Args:
            version: Model version string, or None for active version
        
        Returns:
            Model entry dict
        """
        if version is None:
            version = self.registry['active_version']
        
        if version not in self.registry['models']:
            raise ValueError(f"Model version '{version}' not found in registry")
        
        return self.registry['models'][version]
    
    def set_active_version(self, version: str):
        """Set the active model version"""
        if version not in self.registry['models']:
            raise ValueError(f"Model version '{version}' not found")
        
        self.registry['active_version'] = version
        self._save_registry()
        logger.info(f"Active model version set to: {version}")
    
    def get_preprocessing_config(self, version: Optional[str] = None) -> Dict:
        """Get preprocessing config for a model version"""
        model_entry = self.get_model(version)
        return model_entry['preprocessing_config']
    
    def validate_preprocessing(self, 
                              preprocessing_config: Dict,
                              version: Optional[str] = None) -> bool:
        """
        Validate that preprocessing config matches registered model
        
        Args:
            preprocessing_config: Config to validate
            version: Model version to check against
        
        Returns:
            True if configs match
        """
        model_entry = self.get_model(version)
        current_hash = self._hash_config(preprocessing_config)
        registered_hash = model_entry['config_hash']
        
        if current_hash != registered_hash:
            logger.warning(
                f"Preprocessing config mismatch!\n"
                f"Expected: {registered_hash}\n"
                f"Got: {current_hash}"
            )
            return False
        
        return True
    
    def list_models(self) -> Dict:
        """List all registered models"""
        return {
            'models': list(self.registry['models'].keys()),
            'active_version': self.registry['active_version']
        }
    
    def _hash_config(self, config: Dict) -> str:
        """Generate deterministic hash of preprocessing config"""
        # Sort keys for deterministic hashing
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def _save_registry(self):
        """Save registry to disk"""
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2)


def create_preprocessing_config(
    atlas: str = 'AAL116',
    target_affine: list = None,
    high_pass: float = 0.01,
    low_pass: float = 0.1,
    t_r: float = 2.0,
    standardize: bool = True
) -> Dict:
    """
    Create standardized preprocessing configuration
    
    This config is saved with model to ensure reproducibility
    """
    if target_affine is None:
        target_affine = [[4, 0, 0, 0],
                        [0, 4, 0, 0],
                        [0, 0, 4, 0],
                        [0, 0, 0, 1]]
    
    config = {
        'atlas': atlas,
        'n_rois': 116 if atlas == 'AAL116' else None,
        'target_affine': target_affine,
        'filters': {
            'high_pass': high_pass,
            'low_pass': low_pass,
            't_r': t_r
        },
        'standardize': standardize,
        'detrend': True,
        'motion_correction': 'resampling',  # Upgrade to SPM/FSL for production
    }
    
    return config


if __name__ == "__main__":
    # Example: Register a model
    registry = ModelRegistry()
    
    # Create preprocessing config
    preproc_config = create_preprocessing_config()
    
    # Register model
    version = registry.register_model(
        model_path="models/saved_models/fc_mlp_v1.0.0.pt",
        version="v1.0.0-speech-aal116",
        preprocessing_config=preproc_config,
        training_metadata={
            'dataset': 'OpenNeuro ds004302',
            'n_subjects': 77,
            'task': 'speech',
            'accuracy': 0.72,  # Placeholder
            'trained_at': datetime.now().isoformat()
        },
        description="FC-MLP trained on speech task fMRI with AAL116 atlas"
    )
    
    print(f"Registered model version: {version}")
    print(f"Active models: {registry.list_models()}")
    
    # Test validation
    is_valid = registry.validate_preprocessing(preproc_config)
    print(f"Config validation: {is_valid}")
