"""
fMRI Preprocessing Pipeline with AAL Atlas ROI Extraction
Implements anatomically-grounded functional connectivity computation
"""

import numpy as np
import nibabel as nib
from nilearn import image, masking
from nilearn.maskers import NiftiLabelsMasker
from scipy import signal
from scipy.stats import pearsonr
import warnings
from typing import Dict, Tuple, Optional
import logging
from pathlib import Path
import os
import sys

# ---------------------------------------------------------------------------
# Local AAL atlas files — avoids any network/SSL calls
# ---------------------------------------------------------------------------
_ATLAS_DIR = Path(__file__).parent.parent.parent / "atlas_data" / "aal_SPM12" / "aal"
_ATLAS_NII = _ATLAS_DIR / "ROI_MNI_V4.nii"
_ATLAS_TXT = _ATLAS_DIR / "ROI_MNI_V4.txt"


def _load_aal_labels(txt_path: Path) -> list:
    """
    Parse ROI_MNI_V4.txt (tab-separated: ABBREV  ROI_NAME  LABEL_INT).
    Returns list of 116 ROI name strings in label-index order.
    """
    rows = []
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            # columns: abbrev  roi_name  label_int
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))   # (label_int, name)
    # sort by the integer label value so index order matches the NIfTI
    rows.sort(key=lambda x: x[0])
    return [name for _, name in rows]

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from preprocessing.base_preprocessor import BasePreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PreprocessingDetector:
    """Detect if uploaded fMRI data is already preprocessed (reject if so)"""
    
    @staticmethod
    def is_likely_preprocessed(bold_img: nib.Nifti1Image) -> Tuple[bool, str]:
        """
        Check if BOLD data appears preprocessed
        Returns: (is_preprocessed, reason)
        """
        data = bold_img.get_fdata()
        affine = bold_img.affine
        
        # Check 1: Data in MNI space (affine close to MNI template)
        voxel_sizes = np.abs(np.diag(affine)[:3])
        if np.allclose(voxel_sizes, [2.0, 2.0, 2.0], atol=0.5):
            # Common MNI resolutions
            return True, "Data appears in MNI space (2mm isotropic)"
        
        # Check 2: Mean-centered data (preprocessed timeseries)
        mean_vals = np.mean(data, axis=(0, 1, 2))
        if np.abs(np.mean(mean_vals)) < 10:  # Raw BOLD has mean ~500-2000
            return True, "Data appears mean-centered (likely preprocessed)"
        
        # Check 3: Z-scored data
        std_vals = np.std(data)
        mean_val = np.mean(data)
        if np.abs(mean_val) < 1 and np.abs(std_vals - 1.0) < 0.3:
            return True, "Data appears z-scored (likely preprocessed)"
        
        # Check 4: Shape suggests template space
        if data.shape[:3] == (91, 109, 91):  # MNI152 2mm
            return True, "Data dimensions match MNI152 template"
        
        return False, "Data appears raw (good for upload)"


class AALPreprocessor(BasePreprocessor):
    """
    AAL Atlas-based fMRI preprocessing pipeline
    Extracts 116 anatomical ROIs and computes functional connectivity
    """
    
    def __init__(self, 
                 target_affine: np.ndarray = np.diag([4, 4, 4]),
                 low_pass: float = 0.1,
                 high_pass: float = 0.01,
                 t_r: float = 2.0,
                 standardize: bool = True):
        """
        Initialize preprocessor
        
        Args:
            target_affine: Resampling target (4mm isotropic by default)
            low_pass: Low-pass filter cutoff (Hz)
            high_pass: High-pass filter cutoff (Hz) 
            t_r: Repetition time in seconds
            standardize: Whether to z-score timeseries
        """
        super().__init__()  # Call base class constructor
        self.target_affine = target_affine
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.t_r = t_r
        self.standardize = standardize
        
        # Load AAL atlas from local files — no network/SSL calls
        if not _ATLAS_NII.exists():
            raise FileNotFoundError(
                f"AAL atlas NIfTI not found: {_ATLAS_NII}\n"
                f"Expected at: atlas_data/aal_SPM12/aal/ROI_MNI_V4.nii"
            )
        if not _ATLAS_TXT.exists():
            raise FileNotFoundError(
                f"AAL label file not found: {_ATLAS_TXT}\n"
                f"Expected at: atlas_data/aal_SPM12/aal/ROI_MNI_V4.txt"
            )

        logger.info(f"Loading AAL atlas from local files: {_ATLAS_NII}")
        self.labels = _load_aal_labels(_ATLAS_TXT)
        self.n_rois = len(self.labels)   # 116

        # Track cache size for cleanup
        self.cache_dir = Path('nilearn_cache')
        self._analysis_count = 0
        self._cache_cleanup_interval = 10  # Clean cache every 10 analyses

        # Initialize masker for ROI extraction
        # Use resampling_target='labels' to preserve all 116 ROIs
        # This resamples BOLD to atlas space instead of atlas to BOLD space
        self.masker = NiftiLabelsMasker(
            labels_img=str(_ATLAS_NII),
            standardize=self.standardize,
            resampling_target='labels',  # CRITICAL: preserves all ROIs
            memory='nilearn_cache',
            verbose=0
        )

        logger.info(f"AAL Preprocessor initialized with {self.n_rois} ROIs")
    
    def get_feature_dim(self) -> int:
        """Return FC feature dimensionality (upper triangular of 116x116)"""
        return (self.n_rois * (self.n_rois - 1)) // 2  # 6670
    
    def _cleanup_cache(self):
        """
        Clean up nilearn cache to prevent memory/disk bloat.
        Called periodically after N analyses.
        """
        try:
            if not self.cache_dir.exists():
                return
            
            # Get cache size
            cache_size_mb = sum(f.stat().st_size for f in self.cache_dir.rglob('*') if f.is_file()) / (1024 * 1024)
            
            if cache_size_mb > 500:  # If cache > 500MB, clean it
                logger.info(f"Cache size: {cache_size_mb:.1f}MB - cleaning up...")
                import shutil
                shutil.rmtree(self.cache_dir, ignore_errors=True)
                self.cache_dir.mkdir(exist_ok=True)
                logger.info("✓ Cache cleaned successfully")
            else:
                logger.info(f"Cache size: {cache_size_mb:.1f}MB - no cleanup needed")
        except Exception as e:
            logger.warning(f"Cache cleanup failed: {e}")
    
    def _check_and_cleanup_cache(self):
        """
        Check if cache cleanup is needed based on analysis count.
        """
        self._analysis_count += 1
        if self._analysis_count % self._cache_cleanup_interval == 0:
            logger.info(f"Analysis #{self._analysis_count} - triggering cache check")
            self._cleanup_cache()
    
    def motion_correction(self, bold_img: nib.Nifti1Image) -> nib.Nifti1Image:
        """
        Basic motion correction via resampling to template space
        For production, integrate SPM/FSL realignment
        """
        logger.info("Applying spatial resampling...")
        resampled = image.resample_img(
            bold_img,
            target_affine=self.target_affine,
            interpolation='continuous'
        )
        return resampled
    
    def temporal_filtering(self, data: np.ndarray) -> np.ndarray:
        """
        Bandpass filter: remove drift (high-pass) and physiological noise (low-pass)
        
        Args:
            data: Timeseries array (n_timepoints, n_voxels)
        Returns:
            Filtered data
        """
        logger.info(f"Applying bandpass filter [{self.high_pass}-{self.low_pass}] Hz...")
        
        nyquist = 0.5 / self.t_r
        low = self.high_pass / nyquist
        high = self.low_pass / nyquist
        
        # Butterworth bandpass filter
        b, a = signal.butter(5, [low, high], btype='band')
        
        # Filter each voxel timeseries
        filtered = signal.filtfilt(b, a, data, axis=0)
        return filtered
    
    def detrend_timeseries(self, data: np.ndarray) -> np.ndarray:
        """Remove linear trend from timeseries"""
        logger.info("Detrending timeseries...")
        return signal.detrend(data, axis=0, type='linear')
    
    def extract_roi_timeseries(self, bold_img: nib.Nifti1Image) -> np.ndarray:
        """
        Extract mean timeseries from 116 AAL ROIs
        
        Args:
            bold_img: 4D BOLD image
        Returns:
            Array of shape (n_timepoints, 116)
        """
        logger.info("Extracting ROI timeseries with AAL atlas...")
        
        # Apply masker to extract ROI signals
        roi_timeseries = self.masker.fit_transform(bold_img)
        
        logger.info(f"Extracted timeseries: {roi_timeseries.shape}")
        return roi_timeseries
    
    def compute_fc_matrix(self, roi_timeseries: np.ndarray) -> np.ndarray:
        """
        Compute functional connectivity matrix using Pearson correlation
        
        Args:
            roi_timeseries: Shape (n_timepoints, 116)
        Returns:
            Upper triangular FC matrix flattened (6670 features)
        """
        logger.info("Computing functional connectivity matrix...")
        
        n_rois = roi_timeseries.shape[1]
        fc_matrix = np.zeros((n_rois, n_rois))
        
        # Check for constant ROIs (std = 0)
        stds = np.std(roi_timeseries, axis=0)
        constant_rois = np.where(stds == 0)[0]
        if len(constant_rois) > 0:
            logger.warning(f"Found {len(constant_rois)} constant ROIs (likely outside scan coverage). "
                         f"Setting their correlations to 0.")
        
        # Compute pairwise Pearson correlations
        for i in range(n_rois):
            for j in range(i, n_rois):
                if i == j:
                    fc_matrix[i, j] = 1.0
                else:
                    # Skip if either ROI is constant
                    if i in constant_rois or j in constant_rois:
                        fc_matrix[i, j] = 0.0
                        fc_matrix[j, i] = 0.0
                    else:
                        corr, _ = pearsonr(roi_timeseries[:, i], roi_timeseries[:, j])
                        # Handle NaN from pearsonr (shouldn't happen now, but be safe)
                        if np.isnan(corr):
                            corr = 0.0
                        fc_matrix[i, j] = corr
                        fc_matrix[j, i] = corr
        
        # Extract upper triangular (excluding diagonal)
        triu_indices = np.triu_indices(n_rois, k=1)
        fc_features = fc_matrix[triu_indices]
        
        logger.info(f"FC features: {len(fc_features)} connections")
        return fc_features
    
    def preprocess(self, bold_path: str) -> Dict:
        """
        Full preprocessing pipeline
        
        Args:
            bold_path: Path to raw BOLD NIfTI file
        Returns:
            Dict with fc_features, roi_timeseries, metadata
        """
        logger.info(f"Starting preprocessing: {bold_path}")
        
        # Check and cleanup cache if needed (every N analyses)
        self._check_and_cleanup_cache()
        
        # Load BOLD image
        bold_img = nib.load(bold_path)
        logger.info(f"Loaded BOLD: shape={bold_img.shape}, affine=\n{bold_img.affine}")
        
        # Check if preprocessed (reject if so)
        is_preprocessed, reason = PreprocessingDetector.is_likely_preprocessed(bold_img)
        if is_preprocessed:
            raise ValueError(f"Upload rejected: {reason}. Please provide raw fMRI data.")
        
        # Step 1: Motion correction & resampling
        bold_img = self.motion_correction(bold_img)
        
        # Step 2: Extract ROI timeseries (masker handles standardization)
        roi_timeseries = self.extract_roi_timeseries(bold_img)
        
        # Step 3: Detrending
        roi_timeseries = self.detrend_timeseries(roi_timeseries)
        
        # Step 4: Temporal filtering
        roi_timeseries = self.temporal_filtering(roi_timeseries)
        
        # Step 5: Compute FC matrix
        fc_features = self.compute_fc_matrix(roi_timeseries)
        
        # Package results
        result = {
            'fc_features': fc_features,  # (6670,)
            'roi_timeseries': roi_timeseries,  # (n_timepoints, 116)
            'fc_matrix_full': self._features_to_matrix(fc_features),  # (116, 116)
            'metadata': {
                'n_rois': self.n_rois,
                'n_connections': len(fc_features),
                'atlas': 'AAL116',
                'preprocessing_version': '1.0.0',
                'target_affine': self.target_affine.tolist(),
                'filters': {
                    'high_pass': self.high_pass,
                    'low_pass': self.low_pass,
                    't_r': self.t_r
                }
            }
        }
        
        logger.info("Preprocessing complete!")
        return result
    
    def _features_to_matrix(self, fc_features: np.ndarray) -> np.ndarray:
        """Reconstruct full symmetric FC matrix from upper triangular features"""
        n_rois = self.n_rois
        fc_matrix = np.zeros((n_rois, n_rois))
        
        # Fill upper triangular
        triu_indices = np.triu_indices(n_rois, k=1)
        fc_matrix[triu_indices] = fc_features
        
        # Mirror to lower triangular
        fc_matrix = fc_matrix + fc_matrix.T
        
        # Set diagonal to 1
        np.fill_diagonal(fc_matrix, 1.0)
        
        return fc_matrix
    
    def get_roi_names(self) -> list:
        """Get list of 116 AAL ROI names"""
        return self.labels


def validate_bids_structure(data_path: str) -> Tuple[bool, str]:
    """
    Validate that uploaded data follows minimal BIDS structure
    For prototype: just check file exists and is NIfTI
    
    Returns:
        Tuple[bool, str]: (is_valid, message)
    """
    import os
    
    if not os.path.exists(data_path):
        return False, f"File not found: {data_path}"
    
    if not data_path.endswith(('.nii', '.nii.gz')):
        return False, "File must be NIfTI format (.nii or .nii.gz)"
    
    return True, "Valid BIDS structure"


if __name__ == "__main__":
    # Test preprocessing on sample data
    preprocessor = AALPreprocessor()
    
    # Example usage
    sample_bold = "/path/to/sub-01_task-speech_bold.nii.gz"
    # result = preprocessor.preprocess(sample_bold)
    # print(f"FC features shape: {result['fc_features'].shape}")
    
    print("Preprocessor initialized successfully!")
    print(f"ROI names: {preprocessor.get_roi_names()[:5]}...")  # First 5 ROIs
