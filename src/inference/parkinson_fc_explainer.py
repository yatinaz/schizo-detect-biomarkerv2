"""
Clinical Explainer: Parkinson's Disease FC Dysconnectivity Pattern Detector
Literature-based patterns specific to Parkinson's Disease
Binary classification: Healthy Controls vs Parkinson's Disease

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
    disorder: str  # 'parkinson'
    reference: str
    clinical_relevance: str
    threshold_zscore: float = 2.0


class ParkinsonFCExplainer(BaseExplainer):
    """
    Interpret functional connectivity patterns for Parkinson's Disease.
    
    Two modes of explanation:
    1. Literature-based: Checks ~8 well-established ROI pair dysconnectivities
    2. Model-driven: Uses gradient-based importance to show what the model actually uses
    """
    
    def __init__(self, atlas_labels: Optional[List[str]] = None):
        """
        Initialize Parkinson's explainer.
        
        Args:
            atlas_labels: List of ROI names (for feature mapping). If None, will load AAL.
        """
        super().__init__()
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
        
        logger.info(f"Loaded {len(self.patterns)} Parkinson's FC patterns")
    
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
        """Map AAL ROI names to indices (0-115)"""
        roi_map = {
            # Motor regions
            'Precentral_L': 1, 'Precentral_R': 2,
            'Paracentral_Lobule_L': 69, 'Paracentral_Lobule_R': 70,
            'Postcentral_L': 57, 'Postcentral_R': 58,
            
            # Frontal (executive function)
            'Frontal_Sup_L': 3, 'Frontal_Sup_R': 4,
            'Frontal_Mid_L': 7, 'Frontal_Mid_R': 8,
            
            # Basal ganglia (subcortical)
            'Putamen_L': 73, 'Putamen_R': 74,
            'Caudate_L': 71, 'Caudate_R': 72,
            'Pallidum_L': 75, 'Pallidum_R': 76,
            
            # Thalamus
            'Thalamus_L': 77, 'Thalamus_R': 78,
            
            # Temporal (cognition)
            'Temporal_Sup_L': 81, 'Temporal_Sup_R': 82,
            'Temporal_Mid_L': 85, 'Temporal_Mid_R': 86,
            
            # Parietal
            'Parietal_Inf_L': 61, 'Parietal_Inf_R': 62,
            'Parietal_Sup_L': 59, 'Parietal_Sup_R': 60,
            
            # Cerebellum (motor coordination)
            'Cerebelum_Crus1_L': 91, 'Cerebelum_Crus1_R': 92,
            'Cerebelum_6_L': 101, 'Cerebelum_6_R': 102,
            
            # Cingulate (DMN)
            'Cingulum_Ant_L': 31, 'Cingulum_Ant_R': 32,
            'Cingulum_Post_L': 35, 'Cingulum_Post_R': 36,
        }
        return roi_map
    
    def _load_literature_patterns(self) -> List[FCPattern]:
        """
        Load Parkinson's-specific FC dysconnectivity patterns from literature.
        
        Key PD FC alterations:
        1. Motor-Striatal disconnection (hallmark of PD)
        2. Basal ganglia-thalamic disruption
        3. DMN alterations (PD-MCI)
        4. Cerebellar-motor disconnection
        5. Frontal-striatal executive dysfunction
        """
        patterns = [
            # Pattern 1: Motor Cortex - Striatum Dysconnectivity
            FCPattern(
                name="Motor-Striatal Dysconnectivity",
                roi_pair=('Precentral_L', 'Putamen_L'),
                roi_indices=(1, 73),
                expected_change='decreased',
                disorder='parkinson',
                reference="Wu et al. 2012, Neuroimage",
                clinical_relevance="Reduced motor cortex-basal ganglia connectivity is a hallmark of PD motor symptoms",
                threshold_zscore=2.0
            ),
            
            # Pattern 2: Striatal-Thalamic Disruption
            FCPattern(
                name="Striatal-Thalamic Disconnection",
                roi_pair=('Putamen_R', 'Thalamus_R'),
                roi_indices=(74, 78),
                expected_change='decreased',
                disorder='parkinson',
                reference="Hacker et al. 2012, Brain",
                clinical_relevance="Disrupted basal ganglia-thalamic loops impair motor control",
                threshold_zscore=2.0
            ),
            
            # Pattern 3: DMN Posterior Cingulate Hypoconnectivity (PD-MCI)
            FCPattern(
                name="DMN Posterior Cingulate Disruption",
                roi_pair=('Cingulum_Post_L', 'Parietal_Inf_L'),
                roi_indices=(35, 61),
                expected_change='decreased',
                disorder='parkinson',
                clinical_relevance="DMN disruption associated with cognitive decline in PD-MCI",
                reference="Tessitore et al. 2012, Mov Disord",
                threshold_zscore=1.8
            ),
            
            # Pattern 4: Frontal-Striatal Executive Dysfunction
            FCPattern(
                name="Frontal-Striatal Executive Disconnection",
                roi_pair=('Frontal_Sup_L', 'Caudate_L'),
                roi_indices=(3, 71),
                expected_change='decreased',
                disorder='parkinson',
                reference="Christopher et al. 2014, Brain Imaging Behav",
                clinical_relevance="Frontal-striatal disconnection underlies executive deficits in PD",
                threshold_zscore=2.0
            ),
            
            # Pattern 5: Cerebellar-Motor Disconnection
            FCPattern(
                name="Cerebellar-Motor Dysconnectivity",
                roi_pair=('Cerebelum_6_L', 'Precentral_L'),
                roi_indices=(101, 1),
                expected_change='decreased',
                disorder='parkinson',
                reference="Wu & Hallett 2013, Brain",
                clinical_relevance="Impaired cerebello-cortical loops contribute to bradykinesia and tremor",
                threshold_zscore=1.8
            ),
            
            # Pattern 6: Bilateral Putamen Disconnection
            FCPattern(
                name="Bilateral Putamen Dysconnectivity",
                roi_pair=('Putamen_L', 'Putamen_R'),
                roi_indices=(73, 74),
                expected_change='decreased',
                disorder='parkinson',
                reference="Kwak et al. 2010, Neuroimage",
                clinical_relevance="Reduced interhemispheric striatal connectivity in PD",
                threshold_zscore=2.0
            ),
            
            # Pattern 7: Motor-Parietal Sensorimotor Integration
            FCPattern(
                name="Sensorimotor Integration Disruption",
                roi_pair=('Precentral_R', 'Postcentral_R'),
                roi_indices=(2, 58),
                expected_change='decreased',
                disorder='parkinson',
                reference="Baudrexel et al. 2011, Neuroimage",
                clinical_relevance="Impaired sensorimotor integration affects motor planning",
                threshold_zscore=1.8
            ),
            
            # Pattern 8: Thalamo-Cortical Motor Loop
            FCPattern(
                name="Thalamo-Cortical Motor Disruption",
                roi_pair=('Thalamus_L', 'Precentral_L'),
                roi_indices=(77, 1),
                expected_change='decreased',
                disorder='parkinson',
                reference="Helmich et al. 2010, Brain",
                clinical_relevance="Thalamo-cortical disconnection contributes to motor symptoms",
                threshold_zscore=2.0
            ),
        ]
        
        return patterns
    
    def interpret(self, 
                  fc_matrix: np.ndarray,
                  normative_mean: np.ndarray = None,
                  normative_std: np.ndarray = None,
                  fc_features: Optional[np.ndarray] = None,
                  model: Optional[any] = None,
                  use_shap: bool = True,
                  shap_n_samples: int = 100,
                  shap_top_k: int = 10) -> Dict:
        """
        Interpret FC matrix for Parkinson's patterns.
        Binary classification: Healthy vs Parkinson's
        
        Args:
            fc_matrix: 116x116 FC matrix
            normative_mean: Optional normative mean
            normative_std: Optional normative std
            fc_features: Optional FC feature vector (for SHAP)
            model: Optional trained model (for SHAP)
            use_shap: Whether to compute SHAP explanations
            shap_n_samples: Number of SHAP samples
            shap_top_k: Number of top SHAP features to return
        
        Returns:
            Dict with detected_patterns, risk_scores, clinical_summary, recommendation
                  + model_evidence (SHAP features) if model provided
        """
        # Part 1: Literature-based pattern detection
        detected_patterns = {
            'parkinson': []
        }
        
        risk_scores = {
            'parkinson': 0.0,
            'healthy': 0.0
        }
        
        # Compute z-scores if normative data provided
        if normative_mean is not None and normative_std is not None:
            fc_zscore = (fc_matrix - normative_mean) / (normative_std + 1e-8)
        else:
            fc_zscore = None
        
        # Check each literature pattern
        for pattern in self.patterns:
            i, j = pattern.roi_indices
            
            # Calculate z-score for this connection
            if fc_zscore is not None:
                z_score = fc_zscore[i, j]
            else:
                z_score = self._calculate_z_score(fc_matrix, i, j)
            
            # Check if pattern is detected (based on expected change direction)
            is_detected = False
            if pattern.expected_change == 'decreased' and z_score < -pattern.threshold_zscore:
                is_detected = True
            elif pattern.expected_change == 'increased' and z_score > pattern.threshold_zscore:
                is_detected = True
            
            if is_detected:
                detected_patterns['parkinson'].append({
                    'pattern_name': pattern.name,
                    'roi_pair': pattern.roi_pair,
                    'z_score': float(z_score),
                    'clinical_relevance': pattern.clinical_relevance,
                    'reference': pattern.reference
                })
                
                # Increase risk score
                risk_scores['parkinson'] += abs(z_score)
        
        # Normalize risk scores
        total_patterns = len(detected_patterns['parkinson'])
        if total_patterns > 0:
            risk_scores['parkinson'] = min(1.0, risk_scores['parkinson'] / (total_patterns * 2.0))
            risk_scores['healthy'] = 1.0 - risk_scores['parkinson']
        else:
            risk_scores['healthy'] = 1.0
        
        # Part 2: Model-based feature importance (if model and features provided)
        model_evidence = None
        if use_shap and model is not None and fc_features is not None:
            try:
                logger.info("Computing model-based feature importance...")
                
                # Get model's feature importance via input gradient or weights
                model_evidence = self._compute_model_importance(
                    model,
                    fc_features,
                    n_top=shap_top_k
                )
                
                # Cross-validate with literature patterns
                if model_evidence and 'top_connections' in model_evidence:
                    model_evidence['literature_validation'] = self._cross_validate_with_literature(
                        model_evidence['top_connections'],
                        detected_patterns['parkinson']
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
        
        # Generate clinical summary and recommendation
        summary = self._generate_clinical_summary(detected_patterns, risk_scores)
        recommendation = self._generate_recommendation(risk_scores)
        
        result = {
            'detected_patterns': detected_patterns,
            'risk_scores': risk_scores,
            'total_patterns_detected': total_patterns,
            'clinical_summary': summary,
            'recommendation': recommendation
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
                'contribution': 'Increases Parkinson risk' if imp_value > 0 else 'Decreases Parkinson risk',
                'interpretation': 'Pro-disease' if imp_value > 0 else 'Pro-healthy'
            })
        
        # Generate interpretation
        n_positive = sum(1 for c in top_connections if c['importance'] > 0)
        n_negative = n_top - n_positive
        
        interpretation = f"Model analysis: {n_positive} connection(s) increase Parkinson's risk, {n_negative} connection(s) suggest healthy profile. "
        interpretation += "Importance values show how much each connection influences the model's prediction."
        
        return {
            'top_connections': top_connections,
            'interpretation': interpretation,
            'total_features_analyzed': n_top,
            'method': 'Input Gradient × Feature Value (Saliency)'
        }
    
    def _generate_clinical_summary(self, detected_patterns: Dict, risk_scores: Dict) -> str:
        """Generate clinical summary for Parkinson's"""
        total = len(detected_patterns['parkinson'])
        
        if total == 0:
            return "No significant PD-related FC dysconnectivity patterns detected. FC profile appears within normative range."
        
        summary_lines = [f"Detected {total} Parkinson's-associated FC dysconnectivity pattern(s):"]
        
        # Show top 3 patterns
        for p in detected_patterns['parkinson'][:3]:
            summary_lines.append(
                f"\n  * {p['pattern_name']}: {p['clinical_relevance']}"
            )
        
        if total > 3:
            summary_lines.append(f"\n  ... and {total - 3} more pattern(s)")
        
        return "\n".join(summary_lines)
    
    def _generate_recommendation(self, risk_scores: Dict) -> str:
        """Generate clinical recommendation for Parkinson's"""
        pd_risk = risk_scores['parkinson']
        
        if pd_risk < 0.3:
            return "FC profile suggests low Parkinson's risk. No immediate clinical concerns."
        elif pd_risk < 0.6:
            return "FC profile shows moderate patterns associated with Parkinson's. Neurological evaluation recommended."
        else:
            return "FC profile shows patterns consistent with Parkinson's Disease. Comprehensive neurological assessment recommended."
    
    def get_patterns(self) -> List[Dict]:
        """Return list of Parkinson's FC patterns"""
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
    # Test Parkinson's interpreter
    interpreter = ParkinsonFCExplainer()
    
    # Mock FC matrix
    fc_matrix = np.random.randn(116, 116)
    fc_matrix = (fc_matrix + fc_matrix.T) / 2
    np.fill_diagonal(fc_matrix, 1.0)
    
    # Simulate PD dysconnectivity
    fc_matrix[1, 73] = -0.6  # Motor-Striatal reduced
    fc_matrix[73, 1] = -0.6
    fc_matrix[74, 78] = -0.5  # Striatal-Thalamic reduced
    fc_matrix[78, 74] = -0.5
    
    result = interpreter.interpret(fc_matrix)
    
    print("Parkinson's FC Interpretation Results:")
    print(f"Total patterns detected: {result['total_patterns_detected']}")
    print(f"Risk scores: {result['risk_scores']}")
    print(f"\n{result['clinical_summary']}")
    print(f"\nRecommendation: {result['recommendation']}")
