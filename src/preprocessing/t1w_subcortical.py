"""
T1w Subcortical Feature Extractor
===================================
Extracts 12 bilateral subcortical volumes from T1w MRI using the
Harvard-Oxford (FSL-style) subcortical atlas via nilearn.

Method
------
1. Load T1w NIfTI (native space).
2. Estimate TIV (Total Intracranial Volume proxy) from a brain mask
   derived by thresholding at 15% of the maximum intensity.
3. Resample T1w to MNI152 2mm space (required for atlas alignment).
   NOTE: This is a simple resampling, not a full affine registration.
   It works well for datasets where images are already approximately
   in MNI orientation (most modern OpenNeuro datasets).
4. Apply Harvard-Oxford subcortical atlas (max-prob, thr=25, 2mm).
5. For each of 12 bilateral ROIs, compute mean T1w signal within the
   atlas parcel (proxy for tissue density — lower in atrophied regions).
6. Normalise all 12 values by TIV (in mm³) to remove head-size effects.

Output: 12-element feature vector.  Ordering: 6 left, then 6 right.
  Index  ROI
  ─────  ───────────────────
   0     Caudate     Left
   1     Putamen     Left
   2     Pallidum    Left
   3     Thalamus    Left
   4     Hippocampus Left
   5     Amygdala    Left
   6     Caudate     Right
   7     Putamen     Right
   8     Pallidum    Right
   9     Thalamus    Right
   10    Hippocampus Right
   11    Amygdala    Right

Caching
-------
Processed features are cached to NPZ files in `cache_dir` keyed by
an MD5 hash of (file_path, file_mtime, voxel_size).  Re-runs skip
subjects whose cache entry is valid.
"""

import sys
import json
import hashlib
import logging
import warnings
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import nibabel as nib

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).parent.parent.parent
NILEARN_CACHE  = PROJECT_ROOT / 'nilearn_cache'
NILEARN_CACHE.mkdir(exist_ok=True)

# ── Subcortical ROI definitions ────────────────────────────────────────────────
# Subset of Harvard-Oxford subcortical atlas labels that we care about.
# Labels are taken from the bilateral (symmetric_split=True) fetch.
# These strings must match what nilearn returns.

SUBCORTICAL_ROI_NAMES = [
    # Left hemisphere
    'Left Caudate',
    'Left Putamen',
    'Left Pallidum',
    'Left Thalamus',
    'Left Hippocampus',
    'Left Amygdala',
    # Right hemisphere
    'Right Caudate',
    'Right Putamen',
    'Right Pallidum',
    'Right Thalamus',
    'Right Hippocampus',
    'Right Amygdala',
]

N_FEATURES = len(SUBCORTICAL_ROI_NAMES)  # 12

# Short names for plotting
SUBCORTICAL_SHORT = [
    'Caudate L', 'Putamen L', 'Pallidum L',
    'Thalamus L', 'Hippocampus L', 'Amygdala L',
    'Caudate R', 'Putamen R', 'Pallidum R',
    'Thalamus R', 'Hippocampus R', 'Amygdala R',
]


# ══════════════════════════════════════════════════════════════════════════════
class T1wSubcorticalExtractor:
    """
    Extract 12 bilateral subcortical T1w features per subject.

    Parameters
    ----------
    cache_dir : Path | None
        If provided, cached NPZ files are written/read here.
    mni_target_voxel_size : tuple(float, float, float)
        Voxel size to resample the T1w before atlas application.
        Default (2, 2, 2) matches the 2mm Harvard-Oxford atlas.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        mni_target_voxel_size: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    ):
        self.cache_dir           = Path(cache_dir) if cache_dir else None
        self.mni_target_voxel_size = mni_target_voxel_size
        self._atlas_maps         = None   # list of (n_rois,) binary masks in atlas space
        self._atlas_affine       = None
        self._atlas_shape        = None

    # ── Atlas loading (lazy, cached in memory) ────────────────────────────────

    def _ensure_atlas(self):
        """Download / cache the Harvard-Oxford subcortical atlas via nilearn."""
        if self._atlas_maps is not None:
            return

        from nilearn import datasets, image

        logger.info('Loading Harvard-Oxford subcortical atlas...')
        atlas = datasets.fetch_atlas_harvard_oxford(
            'sub-maxprob-thr25-2mm',
            data_dir=str(NILEARN_CACHE),
            symmetric_split=True,
        )

        # nilearn ≥ 0.10 may return a Nifti1Image directly; older versions return a path
        if isinstance(atlas.maps, nib.Nifti1Image):
            atlas_img = atlas.maps
        else:
            atlas_img = nib.load(str(atlas.maps))
        atlas_data = np.asarray(atlas_img.get_fdata(), dtype=np.int16)

        self._atlas_affine = atlas_img.affine
        self._atlas_shape  = atlas_img.shape

        # Map each requested ROI name to its integer label in the atlas
        self._roi_label_map = {}   # roi_name -> int_label
        for name in SUBCORTICAL_ROI_NAMES:
            # atlas.labels is 0-indexed; label i+1 corresponds to labels[i]
            for idx, label_name in enumerate(atlas.labels):
                if label_name.strip() == name:
                    self._roi_label_map[name] = idx + 1   # 1-indexed in atlas data
                    break
            if name not in self._roi_label_map:
                # Fallback: case-insensitive partial match
                for idx, label_name in enumerate(atlas.labels):
                    if name.lower() in label_name.lower():
                        self._roi_label_map[name] = idx + 1
                        break
            if name not in self._roi_label_map:
                logger.warning(f'ROI not found in atlas: {name}')
                self._roi_label_map[name] = None

        found = sum(v is not None for v in self._roi_label_map.values())
        logger.info(f'  Matched {found}/{N_FEATURES} ROIs in atlas.')

        self._atlas_data = atlas_data

    # ── TIV estimation ────────────────────────────────────────────────────────

    @staticmethod
    def _estimate_tiv(t1w_data: np.ndarray, voxel_vol_mm3: float) -> float:
        """
        Estimate TIV as the volume of voxels with intensity above 15% of max.
        Returns TIV in mm³.
        """
        threshold  = np.percentile(t1w_data[t1w_data > 0], 15) \
                     if np.any(t1w_data > 0) else 0.01
        brain_mask = t1w_data > threshold
        return float(brain_mask.sum()) * voxel_vol_mm3

    # ── Per-subject extraction ────────────────────────────────────────────────

    def _extract_one(self, t1w_path: Path) -> np.ndarray:
        """
        Core extraction logic for one subject.
        Returns (12,) float array of TIV-normalized mean signals.
        """
        from nilearn import image as nimage

        # ── Load T1w ──────────────────────────────────────────────────────────
        t1w_img  = nib.load(str(t1w_path))
        t1w_data = np.asarray(t1w_img.get_fdata(), dtype=np.float32)
        if t1w_data.ndim == 4:                # take first volume if 4D
            t1w_data = t1w_data[..., 0]
            t1w_img  = nib.Nifti1Image(t1w_data, t1w_img.affine, t1w_img.header)

        # ── TIV estimate (before resampling — native resolution) ──────────────
        vox = np.abs(np.linalg.det(t1w_img.affine[:3, :3]))
        tiv_mm3 = self._estimate_tiv(t1w_data, vox)
        if tiv_mm3 < 500_000:                 # sanity: < 500 cm³ is suspicious
            logger.warning(f'  Low TIV estimate {tiv_mm3/1000:.0f} cm³ for {t1w_path.name}')

        # ── Resample T1w to atlas voxel size ──────────────────────────────────
        target_affine = np.diag(
            list(self.mni_target_voxel_size) + [1.0]
        )
        t1w_resampled = nimage.resample_img(
            t1w_img,
            target_affine=target_affine,
            interpolation='continuous',
        )
        t1w_res_data = np.asarray(t1w_resampled.get_fdata(), dtype=np.float32)

        # ── Ensure shape compatibility with atlas ─────────────────────────────
        # Resample t1w to exactly match atlas shape
        atlas_template = nib.Nifti1Image(
            np.zeros(self._atlas_shape, dtype=np.float32),
            self._atlas_affine,
        )
        t1w_matched = nimage.resample_to_img(
            t1w_resampled,
            atlas_template,
            interpolation='continuous',
        )
        t1w_matched_data = np.asarray(t1w_matched.get_fdata(), dtype=np.float32)

        # ── Extract mean signal per ROI ───────────────────────────────────────
        features = np.zeros(N_FEATURES, dtype=np.float64)
        for feat_i, roi_name in enumerate(SUBCORTICAL_ROI_NAMES):
            label_id = self._roi_label_map.get(roi_name)
            if label_id is None:
                features[feat_i] = 0.0
                continue
            mask = self._atlas_data == label_id
            vals = t1w_matched_data[mask]
            features[feat_i] = float(vals.mean()) if vals.size > 0 else 0.0

        # ── Normalise by TIV ──────────────────────────────────────────────────
        if tiv_mm3 > 0:
            features = features / (tiv_mm3 / 1e6)   # per cm³ of TIV

        return features

    # ── Cache helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _cache_key(t1w_path: Path) -> str:
        stat = t1w_path.stat()
        raw  = f'{t1w_path}_{stat.st_size}_{stat.st_mtime}'
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    def _load_cache(self, t1w_path: Path) -> Optional[np.ndarray]:
        if self.cache_dir is None:
            return None
        key  = self._cache_key(t1w_path)
        path = self.cache_dir / f't1w_{key}.npy'
        if path.exists():
            return np.load(str(path))
        return None

    def _save_cache(self, t1w_path: Path, features: np.ndarray):
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key  = self._cache_key(t1w_path)
        path = self.cache_dir / f't1w_{key}.npy'
        np.save(str(path), features)

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(self, t1w_path: Path) -> np.ndarray:
        """
        Extract 12 subcortical features from one T1w scan.

        Args:
            t1w_path: Path to *T1w.nii.gz

        Returns:
            (12,) float array — TIV-normalised mean ROI signals
        """
        cached = self._load_cache(t1w_path)
        if cached is not None:
            return cached

        self._ensure_atlas()
        features = self._extract_one(t1w_path)
        self._save_cache(t1w_path, features)
        return features

    def extract_all(
        self,
        entries: List[Tuple],         # list of (t1w_path, label, subject_id, group, site)
        force: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], List[str]]:
        """
        Extract features for all subjects, with per-subject caching.

        Args:
            entries: list of 5-tuples (t1w_path, label, subject_id, group, site)
            force:   if True, ignore cached results and recompute

        Returns:
            features   : (n, 12) float array
            labels     : (n,) int array
            subject_ids: list[str]
            groups     : list[str]
            sites      : list[str]
        """
        self._ensure_atlas()

        all_features   = []
        all_labels     = []
        all_subject_ids = []
        all_groups     = []
        all_sites      = []

        n_cached   = 0
        n_computed = 0

        for t1w_path, label, subject_id, group, site in entries:
            t1w_path = Path(t1w_path)
            if not t1w_path.exists():
                logger.warning(f'  T1w not found: {t1w_path}  — skipping')
                continue

            cached = None if force else self._load_cache(t1w_path)
            if cached is not None:
                feats = cached
                n_cached += 1
            else:
                try:
                    feats = self._extract_one(t1w_path)
                    self._save_cache(t1w_path, feats)
                    n_computed += 1
                except Exception as e:
                    logger.error(f'  Error extracting {subject_id}: {e}')
                    continue

            all_features.append(feats)
            all_labels.append(int(label))
            all_subject_ids.append(str(subject_id))
            all_groups.append(str(group))
            all_sites.append(str(site))

        print(f'  T1w extraction: {n_cached} cached, {n_computed} computed, '
              f'{len(all_features)} total')

        return (
            np.array(all_features, dtype=np.float32),
            np.array(all_labels,   dtype=np.int32),
            all_subject_ids,
            all_groups,
            all_sites,
        )


# ══════════════════════════════════════════════════════════════════════════════
def discover_t1w_data(dataset_dir: Path, labels_df) -> List[Tuple]:
    """
    Find T1w files for each subject in labels_df.

    Supports:
      - sub-XX/anat/sub-XX_T1w.nii.gz
      - sub-XX/ses-01/anat/sub-XX_ses-01_T1w.nii.gz

    Args:
        dataset_dir: BIDS dataset root
        labels_df:   DataFrame with subject_id, label, group, site

    Returns:
        list of (t1w_path, label, subject_id, group, site)
    """
    import pandas as pd

    multi_dir = 'dataset_dir' in labels_df.columns
    has_site  = 'site' in labels_df.columns
    entries   = []

    for _, row in labels_df.iterrows():
        subject_id = row['subject_id']
        label      = row['label']
        group      = row['group']
        site       = row['site'] if has_site else ''
        base_dir   = Path(row['dataset_dir']) if multi_dir else dataset_dir

        t1w_file = None

        # Pattern 1: no session
        p = base_dir / subject_id / 'anat' / f'{subject_id}_T1w.nii.gz'
        if p.exists():
            t1w_file = p

        # Pattern 2: with session
        if t1w_file is None:
            p = base_dir / subject_id / 'ses-01' / 'anat' / \
                f'{subject_id}_ses-01_T1w.nii.gz'
            if p.exists():
                t1w_file = p

        # Pattern 3: glob fallback
        if t1w_file is None:
            for anat_dir in [
                base_dir / subject_id / 'anat',
                base_dir / subject_id / 'ses-01' / 'anat',
            ]:
                if anat_dir.exists():
                    found = list(anat_dir.glob('*_T1w.nii.gz'))
                    if found:
                        t1w_file = found[0]
                        break

        if t1w_file:
            entries.append((t1w_file, label, subject_id, group, site))
        else:
            pass  # silently skip — not all subjects have T1w (ds004392 has none)

    return entries
