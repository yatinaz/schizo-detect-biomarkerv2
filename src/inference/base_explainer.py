"""
Abstract base class for clinical interpretation/explanation.

Defines interface for literature-based pattern detection and risk assessment.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any
import numpy as np


class BaseExplainer(ABC):
    """
    Abstract base class for clinical explainers.
    
    All explainers must implement:
    - interpret(): Main interpretation method
    - get_patterns(): Return literature-based patterns
    """
    
    def __init__(self):
        self.patterns = []
        
    @abstractmethod
    def interpret(self, fc_matrix: np.ndarray) -> Dict[str, Any]:
        """
        Interpret FC matrix using literature-based patterns.
        
        Args:
            fc_matrix: Functional connectivity matrix (n_rois x n_rois)
            
        Returns:
            Dictionary containing:
                - 'detected_patterns': List of detected patterns
                - 'risk_scores': Risk assessment
                - 'clinical_summary': Human-readable summary
                - 'recommendation': Clinical recommendation
        """
        pass
    
    @abstractmethod
    def get_patterns(self) -> List[Dict[str, Any]]:
        """
        Return list of literature-based FC patterns.
        
        Returns:
            List of pattern definitions
        """
        pass
    
    def _calculate_z_score(self, 
                           fc_matrix: np.ndarray, 
                           roi_i: int, 
                           roi_j: int) -> float:
        """
        Calculate z-score for specific ROI pair connectivity.
        
        Args:
            fc_matrix: FC matrix
            roi_i: First ROI index
            roi_j: Second ROI index
            
        Returns:
            Z-score relative to whole-brain distribution
        """
        # Get all upper triangular values (exclude diagonal)
        triu_indices = np.triu_indices_from(fc_matrix, k=1)
        all_fc_values = fc_matrix[triu_indices]
        
        # Calculate z-score for this specific connection
        target_value = fc_matrix[roi_i, roi_j]
        mean = np.mean(all_fc_values)
        std = np.std(all_fc_values)
        
        if std == 0:
            return 0.0
        
        return (target_value - mean) / std
    
    def _generate_clinical_summary(self, 
                                   detected_patterns: Dict, 
                                   risk_scores: Dict) -> str:
        """
        Generate human-readable clinical summary (to be implemented by subclass).
        
        Args:
            detected_patterns: Dictionary of detected patterns
            risk_scores: Risk assessment scores
            
        Returns:
            Clinical summary string
        """
        return "Clinical summary generation must be implemented by subclass."
    
    def _generate_recommendation(self, risk_scores: Dict) -> str:
        """
        Generate clinical recommendation (to be implemented by subclass).
        
        Args:
            risk_scores: Risk assessment scores
            
        Returns:
            Clinical recommendation string
        """
        return "Recommendation generation must be implemented by subclass."
