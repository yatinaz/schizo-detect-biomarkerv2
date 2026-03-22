"""
Abstract base class for all preprocessing pipelines.

This defines the interface that all preprocessors must implement,
enabling modular and extensible preprocessing for different modalities.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import numpy as np


class BasePreprocessor(ABC):
    """
    Abstract base class for fMRI/MRI preprocessing pipelines.
    
    All preprocessors must implement:
    - preprocess(): Main preprocessing method
    - get_feature_dim(): Return feature dimensionality
    """
    
    def __init__(self):
        self.is_fitted = False
        
    @abstractmethod
    def preprocess(self, input_path: str) -> Dict[str, Any]:
        """
        Preprocess input data and extract features.
        
        Args:
            input_path: Path to input file (NIfTI, DICOM, etc.)
            
        Returns:
            Dictionary containing:
                - 'features': Extracted features (numpy array)
                - 'metadata': Any preprocessing metadata
                - 'status': Success/error status
        """
        pass
    
    @abstractmethod
    def get_feature_dim(self) -> int:
        """
        Return the dimensionality of extracted features.
        
        Returns:
            Integer feature dimension
        """
        pass
    
    def validate_input(self, input_path: str) -> bool:
        """
        Validate input file format and structure.
        
        Args:
            input_path: Path to input file
            
        Returns:
            True if valid, False otherwise
        """
        import os
        return os.path.exists(input_path)
