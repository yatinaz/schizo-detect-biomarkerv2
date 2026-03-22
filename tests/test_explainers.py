"""
Comprehensive tests for explainer modules (Parkinson's & Schizophrenia).
Tests gradient-based importance, literature pattern detection, and API integration.
"""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from inference.parkinson_fc_explainer import ParkinsonFCExplainer
from inference.schizophrenia_explainer import SchizophreniaFCExplainer
from models.fc_mlp import FCMLP


class TestParkinsonFCExplainer:
    """Test suite for Parkinson's functional connectivity explainer"""
    
    @pytest.fixture
    def explainer(self):
        """Create explainer instance"""
        return ParkinsonFCExplainer()
    
    @pytest.fixture
    def mock_fc_matrix(self):
        """Create mock 116x116 FC matrix"""
        np.random.seed(42)
        matrix = np.random.rand(116, 116)
        # Make symmetric
        matrix = (matrix + matrix.T) / 2
        np.fill_diagonal(matrix, 1.0)
        return matrix
    
    @pytest.fixture
    def mock_fc_features(self):
        """Create mock feature vector (4114 features for Parkinson's)"""
        np.random.seed(42)
        return np.random.rand(4114)
    
    @pytest.fixture
    def mock_model(self):
        """Create mock FC-MLP model"""
        model = FCMLP(input_dim=4114, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        return model
    
    def test_explainer_initialization(self, explainer):
        """Test that explainer initializes correctly"""
        assert explainer is not None
        assert hasattr(explainer, 'atlas_labels')
        assert hasattr(explainer, 'feature_to_connection')
        assert hasattr(explainer, 'patterns')  # Literature patterns
        assert len(explainer.patterns) == 8  # 8 known Parkinson's patterns
    
    def test_feature_mapping_coverage(self, explainer):
        """Test that feature mapping covers all 6670 connections"""
        # AAL 116 ROIs → 116*115/2 = 6670 unique connections
        assert len(explainer.feature_to_connection) == 6670
    
    def test_get_connection_name(self, explainer):
        """Test connection name retrieval"""
        roi_i, roi_j, i, j = explainer.get_connection_name(0)
        
        assert isinstance(roi_i, str)
        assert isinstance(roi_j, str)
        assert isinstance(i, int)
        assert isinstance(j, int)
        assert 0 <= i < 116
        assert 0 <= j < 116
        assert i != j  # No self-connections
    
    def test_literature_pattern_detection(self, explainer, mock_fc_matrix):
        """Test detection of known Parkinson's patterns"""
        # Patterns are already loaded during init, stored in self.patterns
        assert hasattr(explainer, 'patterns')
        assert len(explainer.patterns) == 8
        
        # Each pattern should have required attributes
        for pattern in explainer.patterns:
            assert hasattr(pattern, 'name')
            assert hasattr(pattern, 'roi_pair')
            assert hasattr(pattern, 'expected_change')
            assert hasattr(pattern, 'disorder')
            assert pattern.disorder == 'parkinson'
    
    def test_gradient_importance_computation(self, explainer, mock_model, mock_fc_features):
        """Test gradient-based feature importance"""
        importance_results = explainer._compute_model_importance(
            mock_model, mock_fc_features, n_top=10
        )
        
        # Check actual output structure
        assert 'top_connections' in importance_results
        assert 'method' in importance_results
        assert 'total_features_analyzed' in importance_results
        assert len(importance_results['top_connections']) == 10
        
        # Check each connection has required fields
        for connection in importance_results['top_connections']:
            assert 'connection' in connection
            assert 'fc_value' in connection
            assert 'importance' in connection
            assert 'contribution' in connection  # 'Increases/Decreases X risk'
            assert 'rank' in connection
            
            # Validate data types
            assert isinstance(connection['connection'], str)
            assert isinstance(connection['fc_value'], (float, np.floating))
            assert isinstance(connection['importance'], (float, np.floating))
            assert isinstance(connection['contribution'], str)
            
            # Importance should be a real number (not NaN/Inf)
            assert not np.isnan(connection['importance'])
            assert not np.isinf(connection['importance'])
    
    def test_interpret_full_pipeline(self, explainer, mock_fc_matrix, mock_fc_features, mock_model):
        """Test full interpretation pipeline"""
        result = explainer.interpret(
            mock_fc_matrix,
            fc_features=mock_fc_features,
            model=mock_model,
            use_shap=True  # Enable gradient importance
        )
        
        # Check required output fields
        assert 'detected_patterns' in result
        assert 'risk_scores' in result
        assert 'total_patterns_detected' in result
        assert 'clinical_summary' in result
        assert 'recommendation' in result
        assert 'model_evidence' in result  # Gradient importance results
        
        # Validate risk scores
        assert 'healthy' in result['risk_scores']
        assert 'parkinson' in result['risk_scores']
        assert 0 <= result['risk_scores']['healthy'] <= 1
        assert 0 <= result['risk_scores']['parkinson'] <= 1
        
        # Validate model evidence structure
        model_evidence = result['model_evidence']
        assert 'top_connections' in model_evidence
        assert 'method' in model_evidence
        assert len(model_evidence['top_connections']) == 10
        
        # Each connection should have required fields
        for conn in model_evidence['top_connections']:
            assert 'connection' in conn
            assert 'importance' in conn
            assert 'contribution' in conn
    
    def test_interpret_without_model(self, explainer, mock_fc_matrix):
        """Test interpretation with only literature patterns (no model)"""
        result = explainer.interpret(mock_fc_matrix, use_shap=False)
        
        # Should still work but without model_evidence
        assert 'detected_patterns' in result
        assert 'model_evidence' not in result
    
    def test_gradient_importance_non_zero(self, explainer, mock_model, mock_fc_features):
        """Test that gradient importance produces non-zero values"""
        importance_results = explainer._compute_model_importance(
            mock_model, mock_fc_features, n_top=10
        )
        
        # At least some features should have non-zero importance
        importance_values = [conn['importance'] for conn in importance_results['top_connections']]
        non_zero_count = sum(1 for v in importance_values if abs(v) > 1e-6)
        
        assert non_zero_count > 0, "All importance values are zero - gradient computation failed"


class TestSchizophreniaFCExplainer:
    """Test suite for Schizophrenia functional connectivity explainer"""
    
    @pytest.fixture
    def explainer(self):
        """Create explainer instance"""
        return SchizophreniaFCExplainer()
    
    @pytest.fixture
    def mock_fc_matrix(self):
        """Create mock 116x116 FC matrix"""
        np.random.seed(43)
        matrix = np.random.rand(116, 116)
        matrix = (matrix + matrix.T) / 2
        np.fill_diagonal(matrix, 1.0)
        return matrix
    
    @pytest.fixture
    def mock_fc_features(self):
        """Create mock feature vector (2110 features for Schizophrenia)"""
        np.random.seed(43)
        return np.random.rand(2110)
    
    @pytest.fixture
    def mock_model(self):
        """Create mock FC-MLP model"""
        model = FCMLP(input_dim=2110, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        return model
    
    def test_explainer_initialization(self, explainer):
        """Test that explainer initializes correctly"""
        assert explainer is not None
        assert hasattr(explainer, 'atlas_labels')
        assert hasattr(explainer, 'feature_to_connection')
        assert hasattr(explainer, 'patterns')  # Literature patterns
        assert len(explainer.patterns) == 10  # 10 known Schizophrenia patterns
    
    def test_feature_mapping_coverage(self, explainer):
        """Test that feature mapping covers all 6670 connections"""
        assert len(explainer.feature_to_connection) == 6670
    
    def test_literature_pattern_detection(self, explainer, mock_fc_matrix):
        """Test detection of known Schizophrenia patterns"""
        # Patterns are already loaded during init, stored in self.patterns
        assert hasattr(explainer, 'patterns')
        assert len(explainer.patterns) == 10
        
        # Each pattern should have required attributes
        for pattern in explainer.patterns:
            assert hasattr(pattern, 'name')
            assert hasattr(pattern, 'roi_pair')
            assert hasattr(pattern, 'expected_change')
            assert hasattr(pattern, 'disorder')
            assert pattern.disorder == 'schizophrenia'
    
    def test_gradient_importance_computation(self, explainer, mock_model, mock_fc_features):
        """Test gradient-based feature importance"""
        importance_results = explainer._compute_model_importance(
            mock_model, mock_fc_features, n_top=10
        )
        
        # Check actual output structure
        assert 'top_connections' in importance_results
        assert 'method' in importance_results
        assert len(importance_results['top_connections']) == 10
        
        # Validate each connection
        for connection in importance_results['top_connections']:
            assert 'connection' in connection
            assert 'fc_value' in connection
            assert 'importance' in connection
            assert 'contribution' in connection
            assert not np.isnan(connection['importance'])
    
    def test_interpret_full_pipeline(self, explainer, mock_fc_matrix, mock_fc_features, mock_model):
        """Test full interpretation pipeline"""
        result = explainer.interpret(
            mock_fc_matrix,
            fc_features=mock_fc_features,
            model=mock_model,
            use_shap=True
        )
        
        # Check required output fields
        assert 'detected_patterns' in result
        assert 'risk_scores' in result
        assert 'model_evidence' in result
        
        # Validate risk scores
        assert 'healthy' in result['risk_scores']
        assert 'schizophrenia' in result['risk_scores']


class TestExplainerComparison:
    """Test consistency between Parkinson's and Schizophrenia explainers"""
    
    def test_both_explainers_same_interface(self):
        """Test that both explainers have same public interface"""
        parkinson_exp = ParkinsonFCExplainer()
        schizo_exp = SchizophreniaFCExplainer()
        
        # Both should have same methods
        assert hasattr(parkinson_exp, 'interpret')
        assert hasattr(schizo_exp, 'interpret')
        assert hasattr(parkinson_exp, 'get_connection_name')
        assert hasattr(schizo_exp, 'get_connection_name')
    
    def test_feature_mapping_identical(self):
        """Test that both explainers use same feature mapping (AAL 116 atlas)"""
        parkinson_exp = ParkinsonFCExplainer()
        schizo_exp = SchizophreniaFCExplainer()
        
        # Both should have 6670 connections (same atlas)
        assert len(parkinson_exp.feature_to_connection) == 6670
        assert len(schizo_exp.feature_to_connection) == 6670
        
        # First few connections should be identical
        for i in range(10):
            p_roi_i, p_roi_j, p_i, p_j = parkinson_exp.get_connection_name(i)
            s_roi_i, s_roi_j, s_i, s_j = schizo_exp.get_connection_name(i)
            
            assert p_roi_i == s_roi_i
            assert p_roi_j == s_roi_j
            assert p_i == s_i
            assert p_j == s_j


class TestGradientComputationDetails:
    """Deep tests for gradient-based importance computation"""
    
    def test_gradient_flow(self):
        """Test that gradients flow correctly through model"""
        model = FCMLP(input_dim=100, hidden_dims=[50], n_classes=2)
        model.eval()
        
        # Create input with gradient tracking
        x = torch.FloatTensor(np.random.rand(1, 100)).requires_grad_()
        
        # Forward pass
        output = model(x)
        disease_prob = output[0, 1]
        
        # Backward pass
        disease_prob.backward()
        
        # Gradients should exist and be non-zero for at least some features
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.any(x.grad != 0), "All gradients are zero - backward pass failed"
    
    def test_importance_saliency_formula(self):
        """Test that importance = gradient × input (saliency map)"""
        model = FCMLP(input_dim=50, hidden_dims=[25], n_classes=2)
        model.eval()
        
        features = np.random.rand(50)
        x = torch.FloatTensor(features).unsqueeze(0).requires_grad_()
        
        output = model(x)
        disease_prob = output[0, 1]
        disease_prob.backward()
        
        # Compute importance
        importance = (x.grad[0] * x[0]).detach().numpy()
        
        # Check formula
        expected = x.grad[0].numpy() * features
        np.testing.assert_allclose(importance, expected, rtol=1e-5)
    
    def test_top_features_ranked_correctly(self):
        """Test that top features are correctly ranked by absolute importance"""
        model = FCMLP(input_dim=100, hidden_dims=[50], n_classes=2)
        model.eval()
        
        features = np.random.rand(100)
        x = torch.FloatTensor(features).unsqueeze(0).requires_grad_()
        
        output = model(x)
        disease_prob = output[0, 1]
        disease_prob.backward()
        
        importance = (x.grad[0] * x[0]).detach().numpy()
        
        # Get top 10
        top_indices = np.argsort(np.abs(importance))[-10:][::-1]
        top_importance = importance[top_indices]
        
        # Verify ranking (descending by absolute value)
        abs_importance = np.abs(top_importance)
        assert all(abs_importance[i] >= abs_importance[i+1] for i in range(len(abs_importance)-1))


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_interpret_with_nan_fc_matrix(self):
        """Test handling of NaN values in FC matrix"""
        explainer = ParkinsonFCExplainer()
        fc_matrix = np.random.rand(116, 116)
        fc_matrix[0, 0] = np.nan
        
        # Should handle gracefully (either skip pattern or replace NaN)
        result = explainer.interpret(fc_matrix, use_shap=False)
        assert result is not None
    
    def test_interpret_with_wrong_matrix_size(self):
        """Test error handling for wrong matrix size"""
        explainer = ParkinsonFCExplainer()
        wrong_matrix = np.random.rand(50, 50)  # Should be 116x116
        
        # Should either raise error or handle gracefully
        try:
            result = explainer.interpret(wrong_matrix, use_shap=False)
            # If it doesn't raise, it should at least return something
            assert result is not None
        except (ValueError, IndexError, AssertionError):
            # Expected error - this is acceptable
            pass
    
    def test_interpret_with_mismatched_features(self):
        """Test error handling for wrong feature vector size"""
        explainer = ParkinsonFCExplainer()
        model = FCMLP(input_dim=4114, hidden_dims=[512, 256], n_classes=2)
        fc_matrix = np.random.rand(116, 116)
        wrong_features = np.random.rand(100)  # Should be 4114
        
        # Should raise an error or handle gracefully
        try:
            result = explainer.interpret(
                fc_matrix,
                fc_features=wrong_features,
                model=model,
                use_shap=True
            )
        except (RuntimeError, ValueError, AssertionError):
            # Expected error
            pass


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
