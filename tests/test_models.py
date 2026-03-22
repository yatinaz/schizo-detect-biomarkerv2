"""
Unit tests for model architecture and inference
Tests: FCMLP, FCMLPInference, model loading
"""

import pytest
import numpy as np
import torch
import sys
from pathlib import Path
import tempfile

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models.fc_mlp import FCMLP, FCMLPInference


class TestFCMLP:
    """Test FCMLP model architecture"""
    
    def test_initialization_binary(self):
        """Test model initializes with correct architecture for binary classification"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        # Check number of parameters
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 0, "Model should have parameters"
        
        # Expected architecture (with BatchNorm)
        # fc1: 6670 * 512 + 512 (bias) = 3,415,552
        # bn1: 512 (gamma) + 512 (beta) = 1,024
        # fc2: 512 * 256 + 256 (bias) = 131,328
        # bn2: 256 (gamma) + 256 (beta) = 512
        # fc3: 256 * 2 + 2 (bias) = 514
        # Total: 3,548,930
        expected_params = (6670 * 512 + 512) + (512 * 2) + (512 * 256 + 256) + (256 * 2) + (256 * 2 + 2)
        assert n_params == expected_params, f"Expected {expected_params} params (with BatchNorm), got {n_params}"
    
    def test_forward_pass(self):
        """Test forward pass produces correct output shape"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        # Mock batch
        batch_size = 4
        mock_input = torch.randn(batch_size, 6670)
        
        with torch.no_grad():
            output = model(mock_input)
        
        assert output.shape == (batch_size, 2), f"Expected (4, 2), got {output.shape}"
    
    def test_predict_proba(self):
        """Test probability predictions"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        batch_size = 4
        mock_input = torch.randn(batch_size, 6670)
        
        with torch.no_grad():
            probs = model.predict_proba(mock_input)
        
        assert probs.shape == (batch_size, 2), f"Expected (4, 2), got {probs.shape}"
        
        # Probabilities should sum to 1
        prob_sums = probs.sum(dim=1)
        assert torch.allclose(prob_sums, torch.ones(batch_size), atol=1e-5), \
            "Probabilities should sum to 1"
        
        # Probabilities should be between 0 and 1
        assert torch.all(probs >= 0), "Probabilities should be >= 0"
        assert torch.all(probs <= 1), "Probabilities should be <= 1"
    
    def test_predict(self):
        """Test class predictions"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        batch_size = 4
        mock_input = torch.randn(batch_size, 6670)
        
        with torch.no_grad():
            predictions = model.predict(mock_input)
        
        assert predictions.shape == (batch_size,), f"Expected (4,), got {predictions.shape}"
        
        # Predictions should be 0 or 1 for binary classification
        assert torch.all((predictions == 0) | (predictions == 1)), \
            "Predictions should be 0 or 1"
    
    def test_model_determinism(self):
        """Test that model produces deterministic outputs with same seed"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        model.eval()
        
        torch.manual_seed(42)
        mock_input = torch.randn(2, 6670)
        
        with torch.no_grad():
            output1 = model(mock_input)
        
        # Reset input with same seed
        torch.manual_seed(42)
        mock_input = torch.randn(2, 6670)
        
        with torch.no_grad():
            output2 = model(mock_input)
        
        assert torch.allclose(output1, output2), \
            "Model should produce deterministic outputs"
    
    def test_dropout_behavior(self):
        """Test dropout is active in train mode, inactive in eval mode"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2, dropout=0.5)
        
        torch.manual_seed(42)
        # Use batch_size > 1 because BatchNorm requires it in training mode
        mock_input = torch.randn(2, 6670)
        
        # Train mode - dropout active
        model.train()
        output_train1 = model(mock_input)
        output_train2 = model(mock_input)
        
        # Outputs should differ due to dropout randomness
        # (BatchNorm in train mode also adds randomness, which is expected)
        assert not torch.allclose(output_train1, output_train2, atol=1e-4), \
            "Train mode outputs should differ due to dropout"
        
        # Eval mode - dropout inactive
        model.eval()
        with torch.no_grad():
            output_eval1 = model(mock_input)
            output_eval2 = model(mock_input)
        
        # Outputs should be identical
        assert torch.allclose(output_eval1, output_eval2), \
            "Eval mode outputs should be identical"


class TestFCMLPInference:
    """Test inference wrapper"""
    
    def test_initialization(self):
        """Test inference wrapper initializes"""
        # Create dummy model
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pth"
            torch.save(model.state_dict(), model_path)
            
            # Load with inference wrapper
            inference = FCMLPInference(str(model_path), n_classes=2)
            
            assert inference.model is not None
            assert inference.n_classes == 2
    
    def test_predict_from_features(self):
        """Test prediction from FC features"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pth"
            torch.save(model.state_dict(), model_path)
            
            inference = FCMLPInference(str(model_path), n_classes=2)
            
            # Mock features
            fc_features = np.random.randn(6670).astype(np.float32)
            
            result = inference.predict(fc_features)
            
            assert 'predicted_class' in result
            assert 'probabilities' in result
            assert 'confidence' in result
            
            # Check values
            assert result['predicted_class'] in [0, 1]
            assert 0 <= result['confidence'] <= 1
            assert len(result['probabilities']) == 2
            assert abs(sum(result['probabilities'].values()) - 1.0) < 1e-5
    
    def test_batch_prediction(self):
        """Test batch prediction"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pth"
            torch.save(model.state_dict(), model_path)
            
            inference = FCMLPInference(str(model_path), n_classes=2)
            
            # Mock batch
            batch_features = np.random.randn(5, 6670).astype(np.float32)
            
            results = [inference.predict(feat) for feat in batch_features]
            
            assert len(results) == 5
            for result in results:
                assert 'predicted_class' in result
                assert result['predicted_class'] in [0, 1]


class TestModelSaveLoad:
    """Test model saving and loading"""
    
    def test_save_and_load_state_dict(self):
        """Test model state dict save/load preserves weights"""
        model = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
        
        # Get original output
        torch.manual_seed(42)
        mock_input = torch.randn(2, 6670)
        
        model.eval()
        with torch.no_grad():
            original_output = model(mock_input)
        
        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.pth"
            torch.save(model.state_dict(), model_path)
            
            # Create new model and load weights
            model_loaded = FCMLP(input_dim=6670, hidden_dims=[512, 256], n_classes=2)
            model_loaded.load_state_dict(torch.load(model_path))
            model_loaded.eval()
            
            with torch.no_grad():
                loaded_output = model_loaded(mock_input)
        
        # Outputs should be identical
        assert torch.allclose(original_output, loaded_output), \
            "Loaded model should produce identical outputs"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
