"""
Neural network models for fMRI classification.
"""
from .fc_mlp import FCMLP, FCMLPInference
from .model_registry import ModelRegistry

__all__ = ['FCMLP', 'FCMLPInference', 'ModelRegistry']
