"""
Centralized Task Registry for Multi-Modal Neuro-Biomarker Detection System.

This module defines all available tasks (schizophrenia fMRI, Parkinson's fMRI, Parkinson's MRI)
and their associated components (preprocessor, model, explainer).
"""

from pathlib import Path
from typing import Dict, Any
import json


# Task registry mapping task names to their configurations
TASK_REGISTRY = {
    'schizophrenia_fmri': {
        'name': 'Schizophrenia Detection (fMRI)',
        'description': 'Binary classification: Healthy vs Schizophrenia using resting-state fMRI',
        'modality': 'fmri',
        'pipeline_type': 'functional_connectivity',
        'preprocessor_class': 'AALPreprocessor',
        'preprocessor_module': 'preprocessing.aal_preprocessor',
        'model_class': 'FCMLP',
        'model_module': 'models.fc_mlp',
        'model_path': 'models/fc_mlp_v2.0-featsel-1766559787.pth',
        'config_path': 'models/schizophrenia_fmri/config.json',
        'explainer_class': 'SchizophreniaFCExplainer',
        'explainer_module': 'inference.schizophrenia_explainer',
        'classes': ['healthy', 'schizophrenia'],
        'status': 'production',
        'enabled': True
    },
    
    'parkinson_fmri': {
        'name': 'Parkinson\'s Detection (fMRI)',
        'description': 'Binary classification: Healthy vs Parkinson\'s using resting-state fMRI',
        'modality': 'fmri',
        'pipeline_type': 'functional_connectivity',
        'preprocessor_class': 'AALPreprocessor',
        'preprocessor_module': 'preprocessing.aal_preprocessor',
        'model_class': 'FCMLP',
        'model_module': 'models.fc_mlp',
        'model_path': 'models/parkinson_fmri/fc_mlp.pth',
        'config_path': 'models/parkinson_fmri/config.json',
        'explainer_class': 'ParkinsonFCExplainer',
        'explainer_module': 'inference.parkinson_fc_explainer',
        'classes': ['healthy', 'parkinson'],
        'status': 'production',  # Model trained: 100% test accuracy, 1.0 AUC (Jan 19, 2026)
        'enabled': True,
        'warnings': [
            "HC training data includes task-fMRI subjects (ds004302); model performance may be inflated. Treat Parkinson's predictions as preliminary only."
        ]
    },
    
    'parkinson_mri': {
        'name': 'Parkinson\'s Detection (Structural MRI)',
        'description': 'Binary classification: Healthy vs Parkinson\'s using T1w structural MRI',
        'modality': 'structural_mri',
        'pipeline_type': 'volumetric',
        'preprocessor_class': 'StructuralPreprocessor',
        'preprocessor_module': 'preprocessing.structural_preprocessor',
        'model_class': 'StructuralCNN',
        'model_module': 'models.structural_cnn',
        'model_path': 'models/parkinson_mri/structural_cnn.pth',
        'config_path': 'models/parkinson_mri/config.json',
        'explainer_class': 'ParkinsonStructExplainer',
        'explainer_module': 'inference.parkinson_struct_explainer',
        'classes': ['healthy', 'parkinson'],
        'status': 'not_implemented',  # Future feature
        'enabled': False  # Disabled until implemented
    }
}


def get_task_config(task_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific task.
    
    Args:
        task_name: Task identifier (e.g., 'schizophrenia_fmri')
        
    Returns:
        Task configuration dictionary
        
    Raises:
        ValueError: If task not found
    """
    if task_name not in TASK_REGISTRY:
        available_tasks = list(TASK_REGISTRY.keys())
        raise ValueError(
            f"Task '{task_name}' not found. Available tasks: {available_tasks}"
        )
    
    config = TASK_REGISTRY[task_name].copy()
    
    # Load model-specific config if available
    config_path = Path(config['config_path'])
    if config_path.exists():
        with open(config_path, 'r') as f:
            model_config = json.load(f)
            config['model_config'] = model_config
    else:
        config['model_config'] = None
    
    return config


def list_available_tasks(enabled_only: bool = True) -> list:
    """
    List all available tasks.
    
    Args:
        enabled_only: If True, only return enabled tasks
        
    Returns:
        List of task names
    """
    if enabled_only:
        return [
            name for name, config in TASK_REGISTRY.items()
            if config.get('enabled', False)
        ]
    else:
        return list(TASK_REGISTRY.keys())


def get_task_status(task_name: str) -> str:
    """
    Get status of a task.
    
    Args:
        task_name: Task identifier
        
    Returns:
        Status string ('production', 'development', 'not_implemented')
    """
    config = get_task_config(task_name)
    return config['status']


def is_task_ready(task_name: str) -> bool:
    """
    Check if a task is ready for use.
    
    Args:
        task_name: Task identifier
        
    Returns:
        True if task has trained model and is enabled
    """
    try:
        config = get_task_config(task_name)
        
        # Check if enabled
        if not config.get('enabled', False):
            return False
        
        # Check if model file exists (for non-development tasks)
        if config['status'] == 'production':
            model_path = Path(config['model_path'])
            return model_path.exists()
        
        return config['status'] in ['production', 'development']
        
    except (ValueError, KeyError):
        return False


if __name__ == "__main__":
    # Test task registry
    print("Available Tasks:")
    for task in list_available_tasks():
        config = get_task_config(task)
        print(f"\n{task}:")
        print(f"  Name: {config['name']}")
        print(f"  Status: {config['status']}")
        print(f"  Ready: {is_task_ready(task)}")
        print(f"  Classes: {config['classes']}")
