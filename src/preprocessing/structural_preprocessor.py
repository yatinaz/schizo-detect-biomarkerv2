"""
Structural MRI Preprocessing Pipeline (T1-weighted)
Placeholder for future Parkinson's MRI analysis
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.base_preprocessor import BasePreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StructuralPreprocessor(BasePreprocessor):
    """
    Structural T1w MRI preprocessing pipeline (placeholder).
    
    Future implementation will include:
    - Skull stripping
    - Brain segmentation (gray/white matter)
    - Volumetric feature extraction (subcortical structures)
    - Cortical thickness measurement
    """
    
    def __init__(self):
        """Initialize structural preprocessor"""
        super().__init__()
        logger.warning("StructuralPreprocessor is not yet implemented. Placeholder only.")
        
    def preprocess(self, input_path: str) -> Dict[str, Any]:
        """
        Preprocess structural MRI (NOT IMPLEMENTED).
        
        Args:
            input_path: Path to T1w NIfTI file
            
        Returns:
            Error dict indicating not implemented
        """
        raise NotImplementedError(
            "Structural MRI preprocessing is not yet implemented. "
            "This is a placeholder for future Parkinson's MRI analysis. "
            "Use fMRI-based tasks for now."
        )
    
    def get_feature_dim(self) -> int:
        """
        Return feature dimensionality (placeholder).
        
        Future: Will return number of volumetric/morphometric features
        """
        return 0  # Placeholder
