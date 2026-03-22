"""
Clinical Explainer: Literature-based FC Dysconnectivity Pattern Detector
Hardcoded rules from neuroscience literature - NO LLM
Binary classification: Healthy Controls vs Schizophrenia

Enhanced with gradient-based feature importance analysis.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from inference.base_explainer import BaseExplainer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FCPattern:
    """Represents a known functional connectivity pattern from literature"""
    name: str
    roi_pair: Tuple[str, str]
    roi_indices: Tuple[int, int]
    expected_change: str  # 'decreased', 'increased', 'variable'
    disorder: str  # 'schizophrenia' (removed bipolar)
    reference: str
    clinical_relevance: str
    threshold_zscore: float = 2.0  # Z-score threshold for flagging


class SchizophreniaFCExplainer(BaseExplainer):
    """
    Interpret functional connectivity patterns for schizophrenia based on literature.
    
    Two modes of explanation:
    1. Literature-based: Checks ~10 well-established ROI pair dysconnectivities
    2. Model-driven: Uses gradient-based importance to show what the model actually uses
    """
    
    def __init__(self, atlas_labels: Optional[List[str]] = None):
        """
        Initialize Schizophrenia explainer.
        
        Args:
            atlas_labels: List of ROI names (for feature mapping). If None, will load AAL.
        """
        super().__init__()  # Call base class constructor
        self.patterns = self._load_literature_patterns()
        self.aal_roi_names = self._get_aal_roi_map()
        
        # Load atlas labels for feature mapping
        if atlas_labels is not None:
            self.atlas_labels = atlas_labels
            logger.info(f"Initialized with {len(atlas_labels)} ROIs")
        else:
            # Try to load AAL labels (bundled data or download)
            try:
                from nilearn import datasets
                import os
                
                # Try bundled atlas first (Docker/CI), fallback to default
                atlas_dir = None
                if os.path.exists('/root/nilearn_data'):
                    atlas_dir = '/root/nilearn_data'
                elif os.path.exists('atlas_data'):
                    # CI environment - set NILEARN_DATA to local atlas
                    atlas_dir = os.path.abspath('atlas_data')
                    os.environ['NILEARN_DATA'] = atlas_dir
                
                atlas = datasets.fetch_atlas_aal(version='SPM12', data_dir=atlas_dir)
                self.atlas_labels = atlas.labels
                logger.info("Initialized with AAL atlas")
            except Exception as e:
                logger.warning(f"Could not load atlas: {e}, using fallback ROI names")
                # Fallback: use hardcoded ROI names from AAL map
                self.atlas_labels = list(self.aal_roi_names.values())
        
        # Build feature mapping
        if self.atlas_labels:
            self.feature_to_connection = self._build_feature_mapping()
            logger.info(f"Built feature mapping for {len(self.feature_to_connection)} connections")
        else:
            self.feature_to_connection = {}
        
        logger.info(f"Loaded {len(self.patterns)} schizophrenia FC patterns")
    
    def _build_feature_mapping(self) -> Dict[int, Tuple[str, str, int, int]]:
        """
        Build mapping from feature index to (ROI_i_name, ROI_j_name, ROI_i_idx, ROI_j_idx).
        
        For AAL 116 ROIs, FC matrix is 116x116 = 13,456 connections (upper triangle).
        Feature vector has 6670 connections (upper triangle excluding diagonal).
        
        Returns:
            Dictionary mapping feature_index -> (roi_i_name, roi_j_name, roi_i_idx, roi_j_idx)
        """
        n_rois = len(self.atlas_labels)
        feature_map = {}
        feature_idx = 0
        
        for i in range(n_rois):
            for j in range(i + 1, n_rois):  # Upper triangle, excluding diagonal
                roi_i_name = self.atlas_labels[i]
                roi_j_name = self.atlas_labels[j]
                feature_map[feature_idx] = (roi_i_name, roi_j_name, i, j)
                feature_idx += 1
        
        logger.info(f"Built feature mapping for {len(feature_map)} connections")
        return feature_map
    
    def get_connection_name(self, feature_index: int) -> Optional[Tuple[str, str, int, int]]:
        """
        Get brain region names for a feature index.
        
        Args:
            feature_index: Index of the feature (0 to 6669)
            
        Returns:
            Tuple of (ROI_i_name, ROI_j_name, ROI_i_idx, ROI_j_idx) or None
        """
        return self.feature_to_connection.get(feature_index)
    
    def _get_aal_roi_map(self) -> Dict[str, int]:
        """
        Map AAL ROI names to indices (0-115)
        Simplified mapping - full version would use nilearn atlas labels
        """
        # Key ROIs for psychiatric disorders (subset of 116)
        roi_map = {
            # Prefrontal regions
            'Frontal_Sup_L': 3, 'Frontal_Sup_R': 4,
            'Frontal_Mid_L': 7, 'Frontal_Mid_R': 8,
            'Frontal_Inf_Oper_L': 11, 'Frontal_Inf_Oper_R': 12,
            'Frontal_Inf_Tri_L': 13, 'Frontal_Inf_Tri_R': 14,
            
            # Temporal regions
            'Temporal_Sup_L': 81, 'Temporal_Sup_R': 82,
            'Temporal_Mid_L': 85, 'Temporal_Mid_R': 86,
            'Temporal_Inf_L': 89, 'Temporal_Inf_R': 90,
            
            # Thalamus
            'Thalamus_L': 77, 'Thalamus_R': 78,
            
            # Hippocampus
            'Hippocampus_L': 37, 'Hippocampus_R': 38,
            
            # Amygdala
            'Amygdala_L': 41, 'Amygdala_R': 42,
            
            # Cingulate (DMN components)
            'Cingulum_Ant_L': 31, 'Cingulum_Ant_R': 32,
            'Cingulum_Post_L': 35, 'Cingulum_Post_R': 36,
            
            # Precuneus (DMN)
            'Precuneus_L': 67, 'Precuneus_R': 68,
            
            # Parietal
            'Parietal_Sup_L': 59, 'Parietal_Sup_R': 60,
            'Parietal_Inf_L': 61, 'Parietal_Inf_R': 62,
            
            # Striatum
            'Caudate_L': 71, 'Caudate_R': 72,
            'Putamen_L': 73, 'Putamen_R': 74,
        }
        return roi_map
    
    def _load_literature_patterns(self) -> List[FCPattern]:
        """
        Hardcoded literature-based FC patterns
        Based on meta-analyses and systematic reviews
        """
        patterns = [
            # SCHIZOPHRENIA PATTERNS
            FCPattern(
                name="Frontal-Thalamic Hypoconnectivity",
                roi_pair=("Frontal_Sup_L", "Thalamus_L"),
                roi_indices=(3, 77),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Woodward et al. (2012) Biol Psychiatry",
                clinical_relevance="Associated with cognitive deficits and positive symptoms",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Temporal-Hippocampal Hyperconnectivity",
                roi_pair=("Temporal_Sup_L", "Hippocampus_L"),
                roi_indices=(81, 37),
                expected_change="increased",
                disorder="schizophrenia",
                reference="Benetti et al. (2009) Brain",
                clinical_relevance="Linked to auditory hallucinations",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Prefrontal-Parietal DMN Disruption",
                roi_pair=("Frontal_Mid_L", "Precuneus_L"),
                roi_indices=(7, 67),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Garrity et al. (2007) Am J Psychiatry",
                clinical_relevance="Default mode network dysfunction, self-referential thinking",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="Frontal-Striatal Hypoconnectivity",
                roi_pair=("Frontal_Inf_Tri_L", "Caudate_L"),
                roi_indices=(13, 71),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Dandash et al. (2014) JAMA Psychiatry",
                clinical_relevance="Executive function and motor control deficits",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Anterior Cingulate-Thalamic Hypoconnectivity",
                roi_pair=("Cingulum_Ant_L", "Thalamus_L"),
                roi_indices=(31, 77),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Welsh et al. (2010) Schizophr Bull",
                clinical_relevance="Attention and error monitoring impairments",
                threshold_zscore=2.0
            ),
            
            # Additional high-impact schizophrenia connections
            FCPattern(
                name="Temporal-Parietal Dysconnectivity",
                roi_pair=("Temporal_Sup_L", "Parietal_Inf_L"),
                roi_indices=(81, 61),
                expected_change="variable",
                disorder="schizophrenia",
                reference="Sheffield & Barch (2016) Biol Psychiatry",
                clinical_relevance="Language and auditory processing deficits",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Frontal Interhemispheric Disconnection",
                roi_pair=("Frontal_Mid_L", "Frontal_Mid_R"),
                roi_indices=(7, 8),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Zhou et al. (2015) Schizophr Res",
                clinical_relevance="Cognitive control and executive function",
                threshold_zscore=1.8
            ),
            FCPattern(
                name="Hippocampal-Amygdala Dysconnectivity",
                roi_pair=("Hippocampus_L", "Amygdala_L"),
                roi_indices=(37, 41),
                expected_change="variable",
                disorder="schizophrenia",
                reference="Rigucci et al. (2010) Psychol Med",
                clinical_relevance="Memory encoding and emotional regulation",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Right Frontal-Thalamic Hypoconnectivity",
                roi_pair=("Frontal_Sup_R", "Thalamus_R"),
                roi_indices=(4, 78),
                expected_change="decreased",
                disorder="schizophrenia",
                reference="Woodward et al. (2012) Biol Psychiatry",
                clinical_relevance="Bilateral frontal-thalamic circuit dysfunction",
                threshold_zscore=2.0
            ),
            FCPattern(
                name="Temporal Interhemispheric Hyperconnectivity",
                roi_pair=("Temporal_Sup_L", "Temporal_Sup_R"),
                roi_indices=(81, 82),
                expected_change="increased",
                disorder="schizophrenia",
                reference="Hubl et al. (2004) Am J Psychiatry",
                clinical_relevance="Auditory verbal hallucinations",
                threshold_zscore=1.8
            ),
        ]
        
        return patterns
    
    def interpret(self, 
                  fc_matrix: np.ndarray,
                  normative_mean: np.ndarray = None,
                  normative_std: np.ndarray = None,
                  fc_features: np.ndarray = None,
                  model = None,
                  use_shap: bool = True,
                  shap_n_samples: int = 100,
                  shap_top_k: int = 10,
                  **kwargs) -> Dict:
        """
        Interpret FC matrix against literature-based patterns and model evidence.
        Binary classification: Healthy vs Schizophrenia
        
        Args:
            fc_matrix: 116x116 FC matrix for patient
            normative_mean: Optional normative mean FC matrix (from healthy controls)
            normative_std: Optional normative std FC matrix
            fc_features: Optional FC feature vector (for SHAP)
            model: Optional trained model (for SHAP)
            use_shap: Whether to compute SHAP explanations
            shap_n_samples: Number of SHAP samples
            shap_top_k: Number of top SHAP features to return
            **kwargs: Additional arguments for future extensibility
        
        Returns:
            Dict with detected_patterns, risk_scores, clinical_summary, recommendation
                  + model_evidence (SHAP features) if model provided
        """
        # Part 1: Literature-based pattern detection
        detected_patterns = {
            'schizophrenia': []
        }
        
        risk_scores = {
            'schizophrenia': 0.0,
            'healthy': 0.0
        }
        
        # If normative data provided, compute z-scores
        if normative_mean is not None and normative_std is not None:
            fc_zscore = (fc_matrix - normative_mean) / (normative_std + 1e-8)
        else:
            # Fallback: use patient's own distribution for rough z-scoring
            fc_zscore = (fc_matrix - np.mean(fc_matrix)) / (np.std(fc_matrix) + 1e-8)
        
        # Check each literature pattern
        for pattern in self.patterns:
            i, j = pattern.roi_indices
            
            # Skip if indices out of bounds
            if i >= fc_matrix.shape[0] or j >= fc_matrix.shape[0]:
                continue
            
            obs_fc = fc_matrix[i, j]
            obs_zscore = fc_zscore[i, j]
            
            # Determine if pattern is present
            is_detected = False
            severity = abs(obs_zscore)
            
            if pattern.expected_change == "decreased":
                is_detected = obs_zscore < -pattern.threshold_zscore
            elif pattern.expected_change == "increased":
                is_detected = obs_zscore > pattern.threshold_zscore
            else:  # variable
                is_detected = abs(obs_zscore) > pattern.threshold_zscore
            
            if is_detected:
                detection = {
                    'pattern_name': pattern.name,
                    'roi_pair': pattern.roi_pair,
                    'observed_fc': float(obs_fc),
                    'z_score': float(obs_zscore),
                    'severity': float(severity),
                    'reference': pattern.reference,
                    'clinical_relevance': pattern.clinical_relevance
                }
                
                # All patterns are schizophrenia-specific now
                detected_patterns['schizophrenia'].append(detection)
                risk_scores['schizophrenia'] += severity
        
        # Normalize risk scores for binary classification
        total_patterns = len(detected_patterns['schizophrenia'])
        if total_patterns > 0:
            # Normalize schizophrenia risk to 0-1 range
            if risk_scores['schizophrenia'] > 0:
                # Schizophrenia probability increases with detected patterns
                risk_scores['schizophrenia'] = min(1.0, risk_scores['schizophrenia'] / (total_patterns * 2.0))
                risk_scores['healthy'] = 1.0 - risk_scores['schizophrenia']
        else:
            # No patterns detected - likely healthy
            risk_scores['healthy'] = 0.8
            risk_scores['schizophrenia'] = 0.2
        
        # Part 2: Model-based feature importance (if model and features provided)
        model_evidence = None
        if use_shap and model is not None and fc_features is not None:
            try:
                logger.info("Computing model-based feature importance...")
                
                # Get model's feature importance via input gradient
                model_evidence = self._compute_model_importance(
                    model,
                    fc_features,
                    n_top=shap_top_k
                )
                
                # Cross-validate with literature patterns
                if model_evidence and 'top_connections' in model_evidence:
                    model_evidence['literature_validation'] = self._cross_validate_with_literature(
                        model_evidence['top_connections'],
                        detected_patterns['schizophrenia']
                    )
                
                logger.info(f"Model importance analysis complete")
                
            except Exception as e:
                logger.error(f"Model importance computation failed: {e}")
                import traceback
                logger.error(traceback.format_exc())
                model_evidence = {
                    'error': str(e),
                    'message': 'SHAP analysis failed, showing literature patterns only'
                }
        
        # Generate clinical summary
        summary = self._generate_clinical_summary(detected_patterns, risk_scores)
        
        result = {
            'detected_patterns': detected_patterns,
            'risk_scores': risk_scores,
            'total_patterns_detected': total_patterns,
            'clinical_summary': summary,
            'recommendation': self._generate_recommendation(risk_scores)
        }
        
        # Add model evidence if available
        if model_evidence is not None:
            result['model_evidence'] = model_evidence
        
        return result
    
    def _cross_validate_with_literature(
        self,
        shap_features: List[Dict],
        literature_patterns: List[Dict]
    ) -> List[Dict]:
        """
        Cross-validate SHAP features with literature patterns.
        
        Checks if connections identified by the model match known literature patterns.
        
        Args:
            shap_features: Top features from SHAP
            literature_patterns: Detected literature patterns
            
        Returns:
            List of cross-validation results
        """
        validation = []
        
        # Create set of literature connections
        lit_connections = set()
        for pattern in literature_patterns:
            roi_i, roi_j = pattern['roi_pair']
            lit_connections.add((roi_i, roi_j))
            lit_connections.add((roi_j, roi_i))  # Both orders
        
        # Check each SHAP feature
        for shap_feat in shap_features:
            roi_i, roi_j = shap_feat['roi_pair']
            
            is_in_literature = (
                (roi_i, roi_j) in lit_connections or
                (roi_j, roi_i) in lit_connections
            )
            
            validation.append({
                'connection': shap_feat['connection'],
                'shap_importance': shap_feat['importance'],
                'in_literature': is_in_literature,
                'status': 'Validated by literature' if is_in_literature else 'Novel finding (not in current literature)'
            })
        
        return validation
    
    def _compute_model_importance(
        self,
        model,
        fc_features: np.ndarray,
        n_top: int = 10
    ) -> Dict:
        """
        Compute feature importance using input gradients.
        Shows which connections the model relies on most for its prediction.
        
        Args:
            model: Trained model
            fc_features: FC feature vector
            n_top: Number of top features to return
            
        Returns:
            Dictionary with top connections and interpretation
        """
        import torch
        
        # Get the actual model object
        if hasattr(model, 'model'):
            model_obj = model.model
        else:
            model_obj = model
        
        model_obj.eval()
        
        # Apply feature selection if needed
        if hasattr(model, 'feature_mask') and model.feature_mask is not None:
            feature_mask = np.array(model.feature_mask)
            fc_features_selected = fc_features[feature_mask]
        elif hasattr(model, 'selected_features') and model.selected_features is not None:
            feature_mask = np.array(model.selected_features)
            fc_features_selected = fc_features[feature_mask]
        else:
            feature_mask = None
            fc_features_selected = fc_features
        
        # Convert to tensor and enable gradients
        x_tensor = torch.FloatTensor(fc_features_selected).unsqueeze(0)
        x_tensor.requires_grad = True
        
        # Forward pass
        logits = model_obj(x_tensor)
        probs = torch.softmax(logits, dim=1)
        
        # Get prediction for disease class (class 1)
        disease_prob = probs[0, 1]
        
        # Compute gradients
        disease_prob.backward()
        
        # Get importance = gradient * input (saliency map)
        importance = (x_tensor.grad[0] * x_tensor[0]).detach().cpu().numpy()
        
        # Expand back to full feature space if masked
        if feature_mask is not None:
            full_importance = np.zeros(len(fc_features))
            full_importance[feature_mask] = importance
            importance = full_importance
        
        # Get top features by absolute importance
        top_indices = np.argsort(np.abs(importance))[::-1][:n_top]
        
        # Format results
        top_connections = []
        for rank, idx in enumerate(top_indices, 1):
            # Get ROI names
            conn_info = self.get_connection_name(int(idx))
            
            if conn_info:
                roi_i_name, roi_j_name, roi_i_idx, roi_j_idx = conn_info
                connection = f"{roi_i_name} ↔ {roi_j_name}"
                roi_pair = [roi_i_name, roi_j_name]
                roi_indices = [roi_i_idx, roi_j_idx]
            else:
                connection = f"Connection_{idx}"
                roi_pair = [f"ROI_{idx//116}", f"ROI_{idx%116}"]
                roi_indices = [idx//116, idx%116]
            
            imp_value = float(importance[idx])
            fc_value = float(fc_features[idx])
            
            top_connections.append({
                'rank': rank,
                'feature_index': int(idx),
                'connection': connection,
                'roi_pair': roi_pair,
                'roi_indices': roi_indices,
                'importance': imp_value,
                'fc_value': fc_value,
                'contribution': 'Increases Schizophrenia risk' if imp_value > 0 else 'Decreases Schizophrenia risk',
                'interpretation': 'Pro-disease' if imp_value > 0 else 'Pro-healthy'
            })
        
        # Generate interpretation
        n_positive = sum(1 for c in top_connections if c['importance'] > 0)
        n_negative = n_top - n_positive
        
        interpretation = f"Model analysis: {n_positive} connection(s) increase Schizophrenia risk, {n_negative} connection(s) suggest healthy profile. "
        interpretation += "Importance values show how much each connection influences the model's prediction."
        
        return {
            'top_connections': top_connections,
            'interpretation': interpretation,
            'total_features_analyzed': n_top,
            'method': 'Input Gradient × Feature Value (Saliency)'
        }
    
    def _generate_clinical_summary(self, 
                                   detected_patterns: Dict, 
                                   risk_scores: Dict) -> str:
        """Generate human-readable clinical summary (binary classification)"""
        total = len(detected_patterns['schizophrenia'])
        
        if total == 0:
            return "No significant FC dysconnectivity patterns detected. FC profile appears within normative range."
        
        summary_lines = [f"Detected {total} schizophrenia-associated FC dysconnectivity pattern(s):"]
        
        # Show top 3 patterns
        for p in detected_patterns['schizophrenia'][:3]:
            summary_lines.append(
                f"\n  * {p['pattern_name']}: {p['clinical_relevance']}"
            )
        
        if total > 3:
            summary_lines.append(f"\n  ... and {total - 3} more pattern(s)")
        
        return "\n".join(summary_lines)
    
    def _generate_recommendation(self, risk_scores: Dict) -> str:
        """Generate clinical recommendation based on risk scores (binary classification)"""
        schizo_risk = risk_scores['schizophrenia']
        
        if schizo_risk < 0.3:
            return "FC profile suggests low psychiatric risk. No immediate clinical concerns."
        elif schizo_risk < 0.6:
            return "FC profile shows moderate patterns associated with schizophrenia. Clinical monitoring recommended."
        else:
            return "FC profile shows patterns consistent with schizophrenia-spectrum disorders. Clinical evaluation recommended."
    
    def get_patterns(self) -> List[Dict]:
        """
        Return list of literature-based FC patterns (implements BaseExplainer.get_patterns).
        
        Returns:
            List of FCPattern objects as dictionaries
        """
        return [
            {
                'name': p.name,
                'roi_pair': p.roi_pair,
                'roi_indices': p.roi_indices,
                'expected_change': p.expected_change,
                'disorder': p.disorder,
                'reference': p.reference,
                'clinical_relevance': p.clinical_relevance,
                'threshold_zscore': p.threshold_zscore
            }
            for p in self.patterns
        ]


if __name__ == "__main__":
    # Test interpreter
    interpreter = SchizophreniaFCExplainer()
    
    # Mock FC matrix (116x116)
    fc_matrix = np.random.randn(116, 116)
    fc_matrix = (fc_matrix + fc_matrix.T) / 2  # Symmetrize
    np.fill_diagonal(fc_matrix, 1.0)
    
    # Simulate some dysconnectivity
    fc_matrix[3, 77] = -0.5  # Frontal-Thalamic reduction
    fc_matrix[77, 3] = -0.5
    fc_matrix[81, 37] = 0.8  # Temporal-Hippocampal increase
    fc_matrix[37, 81] = 0.8
    
    result = interpreter.interpret(fc_matrix)
    
    print("Clinical Interpretation Results:")
    print(f"Total patterns detected: {result['total_patterns_detected']}")
    print(f"Risk scores: {result['risk_scores']}")
    print(f"\n{result['clinical_summary']}")
    print(f"\nRecommendation: {result['recommendation']}")

