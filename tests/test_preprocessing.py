"""
Unit tests for preprocessing module
Tests: AALPreprocessor, caching system, BIDS validation
"""

import pytest
import numpy as np
import sys
import os
from pathlib import Path
import tempfile
import shutil
import hashlib
import json

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.preprocessing import AALPreprocessor, PreprocessingDetector, validate_bids_structure


# Skip atlas download tests in CI if bundled atlas not available
skip_if_no_atlas = pytest.mark.skipif(
    os.getenv('CI') == 'true' and not os.path.exists('atlas_data'),
    reason="Skipping atlas download in CI without bundled data"
)


class TestAALPreprocessor:
    """Test AAL preprocessing functionality"""
    
    @skip_if_no_atlas
    def test_initialization(self):
        """Test preprocessor initializes correctly"""
        preprocessor = AALPreprocessor()
        assert preprocessor.n_rois == 116
        assert preprocessor.aal_atlas is not None
    
    @skip_if_no_atlas
    def test_fc_matrix_computation(self):
        """Test FC matrix computation from timeseries"""
        preprocessor = AALPreprocessor()
        
        # Mock ROI timeseries (100 timepoints, 116 ROIs)
        mock_timeseries = np.random.randn(100, 116)
        
        fc_features = preprocessor.compute_fc_matrix(mock_timeseries)
        
        # Should have 116*115/2 = 6670 features
        assert fc_features.shape == (6670,), f"Expected (6670,), got {fc_features.shape}"
        
        # All correlations should be between -1 and 1
        assert np.all(fc_features >= -1.0), "FC values should be >= -1"
        assert np.all(fc_features <= 1.0), "FC values should be <= 1"
    
    @skip_if_no_atlas
    def test_fc_matrix_symmetry(self):
        """Test that FC matrix is symmetric"""
        preprocessor = AALPreprocessor()
        
        # Create deterministic timeseries
        np.random.seed(42)
        mock_timeseries = np.random.randn(100, 116)
        
        fc_features = preprocessor.compute_fc_matrix(mock_timeseries)
        fc_matrix = preprocessor._features_to_matrix(fc_features)
        
        # Should be symmetric
        assert np.allclose(fc_matrix, fc_matrix.T), "FC matrix should be symmetric"
        
        # Diagonal should be 1 (self-correlation)
        assert np.allclose(np.diag(fc_matrix), 1.0), "Diagonal should be 1"
    
    @skip_if_no_atlas
    def test_features_to_matrix_conversion(self):
        """Test conversion between features vector and matrix"""
        preprocessor = AALPreprocessor()
        
        # Create mock features
        fc_features = np.random.randn(6670)
        
        # Convert to matrix
        fc_matrix = preprocessor._features_to_matrix(fc_features)
        
        assert fc_matrix.shape == (116, 116), f"Expected (116, 116), got {fc_matrix.shape}"
        
        # Should be symmetric
        assert np.allclose(fc_matrix, fc_matrix.T), "Matrix should be symmetric"
        
        # Diagonal should be 1
        assert np.allclose(np.diag(fc_matrix), 1.0), "Diagonal should be 1"
    
    @skip_if_no_atlas
    def test_matrix_to_features_roundtrip(self):
        """Test that matrix <-> features conversion is reversible"""
        preprocessor = AALPreprocessor()
        
        # Create original features
        np.random.seed(123)
        original_features = np.random.randn(6670)
        
        # Convert to matrix and back
        fc_matrix = preprocessor._features_to_matrix(original_features)
        
        # Extract upper triangle (excluding diagonal)
        recovered_features = fc_matrix[np.triu_indices(116, k=1)]
        
        assert np.allclose(original_features, recovered_features), \
            "Roundtrip conversion should preserve features"
    
    @skip_if_no_atlas
    def test_roi_names(self):
        """Test that ROI names can be retrieved"""
        preprocessor = AALPreprocessor()
        roi_names = preprocessor.get_roi_names()
        
        assert len(roi_names) == 116, "Should have 116 ROI names"
        assert all(isinstance(name, str) for name in roi_names), "All names should be strings"


class TestPreprocessingDetector:
    """Test preprocessing detection logic"""
    
    def test_initialization(self):
        """Test detector initializes"""
        detector = PreprocessingDetector()
        assert detector is not None
    
    def test_is_likely_preprocessed_with_small_values(self):
        """Test detection of preprocessed data (z-scored values)"""
        from nibabel import Nifti1Image
        
        # Create preprocessed-like data (z-scored, small values)
        preprocessed_data = np.random.randn(64, 64, 30, 100) * 2  # Mean 0, std 2
        img = Nifti1Image(preprocessed_data, np.eye(4))
        
        is_preprocessed, reason = PreprocessingDetector.is_likely_preprocessed(img)
        
        # Should detect as preprocessed
        assert is_preprocessed, f"Should detect preprocessed data, got: {reason}"
    
    def test_is_likely_preprocessed_with_raw_bold(self):
        """Test detection of raw BOLD data (large values)"""
        from nibabel import Nifti1Image
        
        # Create raw BOLD-like data (typical range 1000-2000)
        raw_data = np.random.randn(64, 64, 30, 100) * 200 + 1500
        img = Nifti1Image(raw_data, np.eye(4))
        
        is_preprocessed, reason = PreprocessingDetector.is_likely_preprocessed(img)
        
        # Should detect as raw
        assert not is_preprocessed, f"Should detect raw data, got: {reason}"


class TestBIDSValidation:
    """Test BIDS structure validation"""
    
    def test_validate_bids_returns_tuple(self):
        """Test that validation returns proper tuple"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Test with non-existent path
            is_valid, message = validate_bids_structure(str(tmpdir / "nonexistent.nii.gz"))
            
            assert isinstance(is_valid, bool), "First element should be bool"
            assert isinstance(message, str), "Second element should be str"
            assert not is_valid, "Should return False for non-existent file"
            assert "not found" in message.lower()
    
    def test_validate_bids_with_invalid_extension(self):
        """Test validation rejects non-NIfTI files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            
            # Create non-NIfTI file
            invalid_file = tmpdir / "data.txt"
            invalid_file.touch()
            
            is_valid, message = validate_bids_structure(str(invalid_file))
            
            assert not is_valid, "Should reject non-NIfTI files"
            assert "nifti" in message.lower() or ".nii" in message.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
