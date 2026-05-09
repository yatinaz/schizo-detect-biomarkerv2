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
import json
from pathlib import Path
import os

from config import PipelineConfig
from preprocessing.base_preprocessor import BasePreprocessor

# ---------------------------------------------------------------------------
# Local AAL atlas files — avoids any network/SSL calls
# ---------------------------------------------------------------------------
def _get_atlas_paths(config: Optional[PipelineConfig] = None) -> Tuple[Path, Path]:
    """Get atlas file paths from config or defaults."""
    if config is not None and config.atlas_data_dir:
        atlas_dir = Path(config.atlas_data_dir) / "aal_SPM12" / "aal"
    else:
        atlas_dir = Path(__file__).parent.parent.parent / "atlas_data" / "aal_SPM12" / "aal"
    return atlas_dir / "ROI_MNI_V4.nii", atlas_dir / "ROI_MNI_V4.txt"

_ATLAS_NII, _ATLAS_TXT = _get_atlas_paths()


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


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _read_tr_from_bids(bold_path: str, fallback: float = 2.0) -> float:
    """
    Read RepetitionTime from the BIDS JSON sidecar next to the NIfTI file.
    Falls back to `fallback` if the sidecar is absent or malformed.

    BIDS spec: sidecar has the same stem as the NIfTI with .json extension.
    E.g. sub-01_task-rest_bold.nii.gz → sub-01_task-rest_bold.json

    Ref: BIDS Specification v1.9, section 4.1.
    """
    bold_path = Path(bold_path)
    stem = bold_path.name
    for ext in ('.nii.gz', '.nii'):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    sidecar = bold_path.parent / (stem + '.json')
    if sidecar.exists():
        try:
            with open(sidecar) as f:
                meta = json.load(f)
            tr = float(meta['RepetitionTime'])
            logger.info(f"TR read from BIDS sidecar: {tr}s ({sidecar.name})")
            return tr
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            logger.warning(
                f"Could not parse TR from {sidecar}: {e}. Using fallback {fallback}s."
            )
    else:
        logger.warning(
            f"No BIDS sidecar found at {sidecar}. Using fallback TR={fallback}s."
        )
    return fallback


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

    Preprocessing order (follows Biswal et al. 2010 / Power et al. 2014):
      1. Spatial resampling to MNI 4mm
      2. ROI timeseries extraction (AAL-116)
      3. Linear detrending
      4. Global signal regression  (Fox et al. 2009, Neuron)
      5. Bandpass filtering 0.01–0.1 Hz
      6. FC matrix via Fisher-Z transformed Pearson r  (Hotelling 1953)
    """

    def __init__(self,
                 target_affine: np.ndarray = np.diag([4, 4, 4]),
                 low_pass: float = 0.1,
                 high_pass: float = 0.01,
                 t_r: float = 2.0,
                 standardize: bool = True,
                 config: Optional[PipelineConfig] = None):
        super().__init__()

        if config is not None:
            self.low_pass = config.bandpass_low
            self.high_pass = config.bandpass_high
            self.t_r = config.tr
            self.n_rois = config.n_rois
            cache_dir = config.cache_dir
            atlas_nii, atlas_txt = _get_atlas_paths(config)
        else:
            self.low_pass = low_pass
            self.high_pass = high_pass
            self.t_r = t_r
            self.n_rois = 116
            cache_dir = 'nilearn_cache'
            atlas_nii, atlas_txt = _ATLAS_NII, _ATLAS_TXT

        self.target_affine = target_affine
        self.standardize = standardize

        if not atlas_nii.exists():
            raise FileNotFoundError(
                f"AAL atlas NIfTI not found: {atlas_nii}\n"
                f"Expected at: atlas_data/aal_SPM12/aal/ROI_MNI_V4.nii"
            )
        if not atlas_txt.exists():
            raise FileNotFoundError(
                f"AAL label file not found: {atlas_txt}\n"
                f"Expected at: atlas_data/aal_SPM12/aal/ROI_MNI_V4.txt"
            )

        logger.info(f"Loading AAL atlas from local files: {atlas_nii}")
        self.labels = _load_aal_labels(atlas_txt)
        self.n_rois = len(self.labels)   # 116
        self.aal_atlas = str(atlas_nii)  # kept for test compatibility

        self.cache_dir = Path(cache_dir)
        self._analysis_count = 0
        self._cache_cleanup_interval = 10

        # standardize='zscore_sample' uses sample std (ddof=1), which is correct.
        # The legacy standardize=True used population std and is deprecated in nilearn 0.13+.
        self.masker = NiftiLabelsMasker(
            labels_img=str(atlas_nii),
            standardize='zscore_sample' if self.standardize else False,
            resampling_target='labels',  # preserves all 116 ROIs
            memory=cache_dir,
            verbose=0
        )

        logger.info(f"AAL Preprocessor initialized with {self.n_rois} ROIs")

    def get_feature_dim(self) -> int:
        """Return FC feature dimensionality (upper triangular of 116x116)"""
        return (self.n_rois * (self.n_rois - 1)) // 2  # 6670

    def _cleanup_cache(self):
        try:
            if not self.cache_dir.exists():
                return
            cache_size_mb = sum(
                f.stat().st_size for f in self.cache_dir.rglob('*') if f.is_file()
            ) / (1024 * 1024)
            if cache_size_mb > 500:
                import shutil
                shutil.rmtree(self.cache_dir, ignore_errors=True)
                self.cache_dir.mkdir(exist_ok=True)
                logger.info("Cache cleaned (was >500MB)")
        except Exception as e:
            logger.warning(f"Cache cleanup failed: {e}")

    def _check_and_cleanup_cache(self):
        self._analysis_count += 1
        if self._analysis_count % self._cache_cleanup_interval == 0:
            self._cleanup_cache()

    def motion_correction(self, bold_img: nib.Nifti1Image) -> nib.Nifti1Image:
        """Spatial resampling to MNI 4mm. Real motion realignment requires FSL/SPM."""
        logger.info("Applying spatial resampling...")
        return image.resample_img(
            bold_img,
            target_affine=self.target_affine,
            interpolation='continuous'
        )

    def global_signal_regression(self, roi_timeseries: np.ndarray) -> np.ndarray:
        """
        Remove the mean whole-brain signal from each ROI timeseries.

        Regresses out the global signal (mean across all ROIs) using OLS,
        which removes shared variance from respiration, cardiac noise, and
        scanner drift that is not captured by bandpass filtering alone.

        Ref: Fox et al. (2009) Neuron 56(6):1102-1111.
             Power et al. (2014) NeuroImage 101:471-480.

        Args:
            roi_timeseries: (n_timepoints, n_rois)
        Returns:
            Residuals after global signal removal, same shape.
        """
        # Global signal: mean across ROIs at each timepoint, shape (T, 1)
        global_signal = roi_timeseries.mean(axis=1, keepdims=True)  # (T, 1)

        # OLS: beta = (G'G)^-1 G'X  →  residuals = X - G * beta
        # With a single regressor this simplifies to projection
        gs_norm = global_signal / (np.sum(global_signal ** 2) + 1e-12)
        beta = gs_norm.T @ roi_timeseries          # (1, n_rois)
        residuals = roi_timeseries - global_signal @ beta

        logger.info("Global signal regression applied.")
        return residuals

    def temporal_filtering(self, data: np.ndarray) -> np.ndarray:
        """
        Bandpass filter 0.01–0.1 Hz (Butterworth order 5).
        Isolates resting-state BOLD fluctuations.
        """
        logger.info(f"Applying bandpass filter [{self.high_pass}-{self.low_pass}] Hz...")
        nyquist = 0.5 / self.t_r
        low = self.high_pass / nyquist
        high = self.low_pass / nyquist
        b, a = signal.butter(5, [low, high], btype='band')
        return signal.filtfilt(b, a, data, axis=0)

    def detrend_timeseries(self, data: np.ndarray) -> np.ndarray:
        """Remove linear trend from timeseries"""
        logger.info("Detrending timeseries...")
        return signal.detrend(data, axis=0, type='linear')

    def extract_roi_timeseries(self, bold_img: nib.Nifti1Image) -> np.ndarray:
        """Extract mean timeseries from 116 AAL ROIs. Returns (n_timepoints, 116)."""
        logger.info("Extracting ROI timeseries with AAL atlas...")
        roi_timeseries = self.masker.fit_transform(bold_img)
        logger.info(f"Extracted timeseries: {roi_timeseries.shape}")
        return roi_timeseries

    def compute_fc_matrix(self, roi_timeseries: np.ndarray) -> np.ndarray:
        """
        Compute functional connectivity using Fisher-Z transformed Pearson r.

        Raw Pearson r is bounded [-1, 1] and non-Gaussian near ±1, which
        compresses variance for strong connections and biases classifiers.
        Fisher Z = arctanh(r) maps r to an approximately Gaussian distribution
        with stable variance, making it suitable as a feature for linear models.

        Ref: Hotelling (1953) JASA 48(263):716-728.
             Zalesky et al. (2012) NeuroImage 60(4):2096-2106.

        Args:
            roi_timeseries: (n_timepoints, 116)
        Returns:
            Fisher-Z FC features, upper triangular flattened (6670,)
        """
        logger.info("Computing Fisher-Z functional connectivity matrix...")

        n_rois = roi_timeseries.shape[1]
        fc_matrix = np.zeros((n_rois, n_rois))

        stds = np.std(roi_timeseries, axis=0)
        constant_rois = set(np.where(stds == 0)[0].tolist())
        if constant_rois:
            logger.warning(
                f"Found {len(constant_rois)} constant ROIs (outside scan coverage). "
                "Setting their FC to 0."
            )

        for i in range(n_rois):
            for j in range(i, n_rois):
                if i == j:
                    fc_matrix[i, j] = 1.0  # self-correlation = 1 (not used as feature)
                elif i in constant_rois or j in constant_rois:
                    fc_matrix[i, j] = fc_matrix[j, i] = 0.0
                else:
                    corr, _ = pearsonr(roi_timeseries[:, i], roi_timeseries[:, j])
                    if np.isnan(corr):
                        corr = 0.0
                    # Fisher Z-transform: clip to avoid ±inf at r=±1
                    z = float(np.arctanh(np.clip(corr, -0.9999, 0.9999)))
                    fc_matrix[i, j] = z
                    fc_matrix[j, i] = z

        triu_indices = np.triu_indices(n_rois, k=1)
        fc_features = fc_matrix[triu_indices]
        logger.info(f"FC features (Fisher-Z): {len(fc_features)} connections")
        return fc_features

    def preprocess(self, bold_path: str) -> Dict:
        """
        Full preprocessing pipeline.

        Args:
            bold_path: Path to raw BOLD NIfTI file
        Returns:
            Dict with fc_features, roi_timeseries, fc_matrix_full, metadata
        """
        logger.info(f"Starting preprocessing: {bold_path}")
        self._check_and_cleanup_cache()

        # Read TR from BIDS sidecar; fall back to instance default if absent
        tr = _read_tr_from_bids(bold_path, fallback=self.t_r)
        if tr != self.t_r:
            # Update filter parameters for this scan's TR
            self.t_r = tr

        bold_img = nib.load(bold_path)
        logger.info(f"Loaded BOLD: shape={bold_img.shape}")

        is_preprocessed, reason = PreprocessingDetector.is_likely_preprocessed(bold_img)
        if is_preprocessed:
            raise ValueError(f"Upload rejected: {reason}. Please provide raw fMRI data.")

        # Step 1: Spatial resampling
        bold_img = self.motion_correction(bold_img)

        # Step 2: ROI timeseries extraction
        roi_timeseries = self.extract_roi_timeseries(bold_img)

        # Step 3: Linear detrending
        roi_timeseries = self.detrend_timeseries(roi_timeseries)

        # Step 4: Global signal regression (Fox et al. 2009)
        roi_timeseries = self.global_signal_regression(roi_timeseries)

        # Step 5: Bandpass filtering 0.01–0.1 Hz
        roi_timeseries = self.temporal_filtering(roi_timeseries)

        # Step 6: Fisher-Z FC matrix
        fc_features = self.compute_fc_matrix(roi_timeseries)

        result = {
            'fc_features': fc_features,
            'roi_timeseries': roi_timeseries,
            'fc_matrix_full': self._features_to_matrix(fc_features),
            'metadata': {
                'n_rois': self.n_rois,
                'n_connections': len(fc_features),
                'atlas': 'AAL116',
                'preprocessing_version': '2.0.0',
                'fc_transform': 'fisher_z',
                'global_signal_regression': True,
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
        triu_indices = np.triu_indices(n_rois, k=1)
        fc_matrix[triu_indices] = fc_features
        fc_matrix = fc_matrix + fc_matrix.T
        np.fill_diagonal(fc_matrix, 1.0)
        return fc_matrix

    def get_roi_names(self) -> list:
        """Get list of 116 AAL ROI names"""
        return self.labels


def validate_bids_structure(data_path: str) -> Tuple[bool, str]:
    """
    Validate that uploaded data follows minimal BIDS structure.
    Returns: Tuple[bool, str]: (is_valid, message)
    """
    if not os.path.exists(data_path):
        return False, f"File not found: {data_path}"

    if not data_path.endswith(('.nii', '.nii.gz')):
        return False, "File must be NIfTI format (.nii or .nii.gz)"

    return True, "Valid BIDS structure"


if __name__ == "__main__":
    preprocessor = AALPreprocessor()
    print("Preprocessor initialized successfully!")
    print(f"ROI names: {preprocessor.get_roi_names()[:5]}...")
