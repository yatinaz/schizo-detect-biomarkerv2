"""
Data Loading Utilities
Shared functions for loading, discovering, and preprocessing fMRI data
"""

import sys
import io
from pathlib import Path
from datetime import datetime

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError with emoji)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import hashlib
import json
from tqdm import tqdm

from src.preprocessing.aal_preprocessor import AALPreprocessor


def load_dataset_labels(
    dataset_dir: Path,
    dataset_type: str = 'schizophrenia',
    label_col: str = None,
    label_map: dict = None,
    site: str = None,
):
    """
    Load clinical labels from participants.tsv for a single BIDS dataset.

    Args:
        dataset_dir: Path to dataset directory
        dataset_type: 'schizophrenia' or 'parkinson' — used only when
                      label_col/label_map are not provided explicitly
        label_col: Column name containing group/diagnosis labels.
                   If None, inferred from dataset_type.
        label_map: Dict mapping raw column values to binary int labels {str: int}.
                   Rows whose value is not in label_map are dropped.
                   If None, inferred from dataset_type.
        site: Site/dataset identifier added as a 'site' column.
              Defaults to dataset_dir.name.

    Returns:
        DataFrame with columns: subject_id, label, group, site
    """
    participants_file = dataset_dir / "participants.tsv"

    if not participants_file.exists():
        raise FileNotFoundError(
            f"participants.tsv not found at {participants_file}\n"
            f"Please download the dataset first."
        )

    df = pd.read_csv(participants_file, sep='\t')

    # ── Resolve label_col ──────────────────────────────────────────────────
    if label_col is None:
        if dataset_type == 'schizophrenia':
            label_col = 'group'
        elif dataset_type == 'parkinson':
            for candidate in ['group', 'diagnosis', 'condition', 'status']:
                if candidate in df.columns:
                    label_col = candidate
                    break
            if label_col is None:
                raise ValueError(
                    f"Could not find a label column in {participants_file}. "
                    f"Columns present: {list(df.columns)}"
                )
        else:
            # Generic: try common names
            for candidate in ['group', 'diagnosis', 'condition', 'status']:
                if candidate in df.columns:
                    label_col = candidate
                    break
            if label_col is None:
                raise ValueError(
                    f"Could not infer label column. "
                    f"Pass label_col explicitly. Columns: {list(df.columns)}"
                )

    if label_col not in df.columns:
        raise ValueError(
            f"Column '{label_col}' not found in {participants_file}. "
            f"Available columns: {list(df.columns)}"
        )

    # ── Resolve label_map ──────────────────────────────────────────────────
    if label_map is None:
        if dataset_type == 'schizophrenia':
            label_map = {
                'HC':   0,
                'AVH-': 1,
                'AVH+': 1,
            }
        elif dataset_type == 'parkinson':
            label_map = {
                'control':   0, 'Control':   0,
                'HC':        0, 'healthy':   0,
                'patient':   1, 'Patient':   1,
                'PD':        1, 'parkinson': 1, 'Parkinson': 1,
            }
        else:
            raise ValueError(
                "label_map must be provided when dataset_type is not "
                "'schizophrenia' or 'parkinson'."
            )

    # ── Apply mapping ──────────────────────────────────────────────────────
    df['label'] = df[label_col].map(label_map)

    # Drop rows whose label value was not in the map (e.g. BIPOLAR, ADHD)
    n_before = len(df)
    df = df.dropna(subset=['label']).copy()
    df['label'] = df['label'].astype(int)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        print(f"  [load_dataset_labels] {dataset_dir.name}: dropped {n_dropped} "
              f"subjects with unmapped labels")

    df['subject_id'] = df['participant_id']
    df['group'] = df[label_col]
    df['site'] = site if site is not None else dataset_dir.name

    return df[['subject_id', 'label', 'group', 'site']]


# ── Dataset config schema ──────────────────────────────────────────────────────
#
# Each element of dataset_configs is a dict:
#   dir         (Path | str, required)  – path to BIDS dataset root
#   label_col   (str,  optional)        – column name in participants.tsv
#   label_map   (dict, optional)        – {raw_value: int_label}
#   site        (str,  optional)        – identifier; defaults to dir.name
#   dataset_type (str, optional)        – 'schizophrenia' | 'parkinson'
#                                         used only when label_col/label_map absent
#
# Example:
#   [
#     {'dir': PROJECT_ROOT / 'ds004302-1.0.1',
#      'label_col': 'group',
#      'label_map': {'HC': 0, 'AVH-': 1, 'AVH+': 1}},
#     {'dir': PROJECT_ROOT / 'ds000030',
#      'label_col': 'diagnosis',
#      'label_map': {'CONTROL': 0, 'SCHZ': 1}},  # BIPOLAR/ADHD auto-dropped
#     {'dir': PROJECT_ROOT / 'ds000115',
#      'label_col': 'diagnosis',
#      'label_map': {'CONTROL': 0, 'SCHZ': 1}},
#   ]

def load_multi_dataset_labels(dataset_configs: list) -> pd.DataFrame:
    """
    Load and merge labels from multiple BIDS datasets.

    Each dataset's subjects get a 'site' tag (for ComBat harmonization).
    A 'dataset_dir' column is added so discover_functional_data() knows
    where to look for each subject's NIfTI file.

    Args:
        dataset_configs: List of config dicts — see schema above.

    Returns:
        Merged DataFrame with columns:
            subject_id, label, group, site, dataset_dir
    """
    frames = []
    for cfg in dataset_configs:
        d = Path(cfg['dir'])
        site = cfg.get('site', d.name)
        df = load_dataset_labels(
            dataset_dir=d,
            dataset_type=cfg.get('dataset_type', 'schizophrenia'),
            label_col=cfg.get('label_col'),
            label_map=cfg.get('label_map'),
            site=site,
        )
        df['dataset_dir'] = str(d)  # stored as str for DataFrame compatibility
        n_hc = int((df['label'] == 0).sum())
        n_sz = int((df['label'] == 1).sum())
        print(f"  {site}: {len(df)} subjects  (HC={n_hc}, SZ={n_sz})")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    total_hc = int((merged['label'] == 0).sum())
    total_sz = int((merged['label'] == 1).sum())
    print(f"  ─── Total: {len(merged)} subjects  (HC={total_hc}, SZ={total_sz}) "
          f"across {len(dataset_configs)} sites")
    return merged


def discover_functional_data(dataset_dir: Path, labels_df: pd.DataFrame):
    """
    Find functional MRI files for each subject and match with labels.

    Supports multiple BIDS structures:
      - sub-XX/func/sub-XX_task-*_bold.nii.gz
      - sub-XX/ses-01/func/sub-XX_ses-01_task-*_bold.nii.gz

    When labels_df contains a 'dataset_dir' column (from load_multi_dataset_labels),
    the per-row dataset directory is used instead of the shared dataset_dir argument,
    allowing subjects from different datasets to be resolved in one call.

    Args:
        dataset_dir: Fallback BIDS dataset root (used when labels_df has no
                     'dataset_dir' column, i.e. single-dataset mode).
        labels_df:   DataFrame with at minimum: subject_id, label, group.
                     Optional columns: site, dataset_dir.

    Returns:
        List of 5-tuples: (file_path, label, subject_id, group, site)
    """
    multi_dir_mode = 'dataset_dir' in labels_df.columns
    has_site = 'site' in labels_df.columns

    dataset_entries = []

    for _, row in labels_df.iterrows():
        subject_id = row['subject_id']
        label = row['label']
        group = row['group']
        site = row['site'] if has_site else ''
        base_dir = Path(row['dataset_dir']) if multi_dir_mode else dataset_dir

        func_file = None

        # Pattern 1: no session — task-speech (ds004302 style)
        p = base_dir / subject_id / "func" / f"{subject_id}_task-speech_bold.nii.gz"
        if p.exists():
            func_file = p

        # Pattern 2: no session — task-rest (common resting-state style)
        if func_file is None:
            p = base_dir / subject_id / "func" / f"{subject_id}_task-rest_bold.nii.gz"
            if p.exists():
                func_file = p

        # Pattern 3: with session — task-rest
        if func_file is None:
            p = base_dir / subject_id / "ses-01" / "func" / \
                f"{subject_id}_ses-01_task-rest_bold.nii.gz"
            if p.exists():
                func_file = p

        # Pattern 4: generic glob — first *_bold.nii.gz found
        if func_file is None:
            for func_dir in [
                base_dir / subject_id / "func",
                base_dir / subject_id / "ses-01" / "func",
            ]:
                if func_dir.exists():
                    bold_files = list(func_dir.glob("*_bold.nii.gz"))
                    if bold_files:
                        func_file = bold_files[0]
                        break

        if func_file:
            dataset_entries.append((func_file, label, subject_id, group, site))
        else:
            print(f"  Warning: No functional data found for {subject_id} "
                  f"(site={site}, dir={base_dir})")

    return dataset_entries


def compute_cache_key(dataset_entries):
    """
    Compute a hash key for the dataset to detect changes.

    Accepts both 4-tuples (legacy) and 5-tuples (with site).

    Args:
        dataset_entries: List of (file_path, label, subject_id, group[, site])

    Returns:
        str: MD5 hash of dataset configuration
    """
    sorted_entries = sorted(dataset_entries, key=lambda x: x[2])  # by subject_id

    rows = []
    for entry in sorted_entries:
        path, label, subj_id, group = entry[0], entry[1], entry[2], entry[3]
        site = entry[4] if len(entry) > 4 else ''
        rows.append((str(path), label, subj_id, group, site))

    cache_str = json.dumps(rows, sort_keys=True)
    return hashlib.md5(cache_str.encode()).hexdigest()


def load_preprocessed_cache(cache_dir: Path):
    """
    Load preprocessed features from cache.

    Args:
        cache_dir: Directory containing cache files

    Returns:
        dict with keys: fc_features, labels, subject_ids, groups, sites,
                        cache_key, timestamp, n_subjects
        or None if cache is missing / invalid.
    """
    cache_file = cache_dir / "preprocessed_fc_features.npz"
    metadata_file = cache_dir / "preprocessing_metadata.json"

    if not cache_file.exists() or not metadata_file.exists():
        return None

    try:
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        cached_data = np.load(cache_file, allow_pickle=True)

        # 'sites' may be absent in caches built before multi-dataset support
        if 'sites' in cached_data:
            sites = cached_data['sites'].tolist()
        else:
            sites = [''] * int(metadata['n_subjects'])

        return {
            'fc_features': cached_data['fc_features'],
            'labels':      cached_data['labels'],
            'subject_ids': cached_data['subject_ids'].tolist(),
            'groups':      cached_data['groups'].tolist(),
            'sites':       sites,
            'cache_key':   metadata['cache_key'],
            'timestamp':   metadata['timestamp'],
            'n_subjects':  metadata['n_subjects'],
        }
    except Exception as e:
        print(f"  Warning: Failed to load cache: {e}")
        return None


def save_preprocessed_cache(
    cache_dir: Path,
    fc_features,
    labels,
    subject_ids,
    groups,
    cache_key,
    sites=None,
):
    """
    Save preprocessed features to cache.

    Args:
        cache_dir:   Directory to save cache files
        fc_features: Array (n_subjects, n_features)
        labels:      Array (n_subjects,)
        subject_ids: List of subject ID strings
        groups:      List of group name strings
        cache_key:   MD5 hash of dataset configuration
        sites:       List of site/dataset identifier strings (optional).
                     Stored for ComBat harmonization. Defaults to list of ''.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    if sites is None:
        sites = [''] * len(fc_features)

    cache_file = cache_dir / "preprocessed_fc_features.npz"
    metadata_file = cache_dir / "preprocessing_metadata.json"

    np.savez_compressed(
        cache_file,
        fc_features=fc_features,
        labels=labels,
        subject_ids=np.array(subject_ids),
        groups=np.array(groups),
        sites=np.array(sites),
    )

    metadata = {
        'cache_key':   cache_key,
        'timestamp':   datetime.now().isoformat(),
        'n_subjects':  len(fc_features),
        'feature_shape': list(fc_features.shape),
        'label_distribution': {
            'class_0': int(np.sum(labels == 0)),
            'class_1': int(np.sum(labels == 1)),
        },
        'sites': sorted(set(sites)),
    }

    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✓ Preprocessing cache saved to {cache_dir}")


def preprocess_all_subjects(
    dataset_entries,
    max_subjects=None,
    force_preprocess=False,
    cache_dir=None,
):
    """
    Preprocess all subjects and extract FC features (with caching).

    Accepts 4-tuples (legacy single-dataset) or 5-tuples (multi-dataset):
      4-tuple: (file_path, label, subject_id, group)
      5-tuple: (file_path, label, subject_id, group, site)

    Args:
        dataset_entries:  List of tuples as above
        max_subjects:     Optional cap for quick testing (None = all)
        force_preprocess: If True, ignore cache and reprocess
        cache_dir:        Directory for caching (default: PROJECT_ROOT/data/cache)

    Returns:
        fc_features:  np.ndarray (n_subjects, n_features)
        labels:       np.ndarray (n_subjects,)
        subject_ids:  list[str]
        groups:       list[str]
        sites:        list[str]  — empty string per subject when not provided
    """
    if cache_dir is None:
        cache_dir = PROJECT_ROOT / "data" / "cache"

    if max_subjects:
        dataset_entries = dataset_entries[:max_subjects]

    cache_key = compute_cache_key(dataset_entries)

    if not force_preprocess:
        print(f"\nChecking for preprocessing cache...")
        cached_data = load_preprocessed_cache(cache_dir)

        if cached_data is not None:
            if cached_data['cache_key'] == cache_key:
                print(f"  ✓ Valid cache found! (saved: {cached_data['timestamp']})")
                print(f"  ✓ Loaded {cached_data['n_subjects']} preprocessed subjects")
                print(f"  ⚡ Skipping preprocessing step!\n")
                return (
                    cached_data['fc_features'],
                    cached_data['labels'],
                    cached_data['subject_ids'],
                    cached_data['groups'],
                    cached_data['sites'],
                )
            else:
                print(f"  Warning: Cache key mismatch — dataset has changed, reprocessing\n")
        else:
            print(f"  No cache found — will preprocess all subjects\n")
    else:
        print(f"\nForce preprocessing enabled — ignoring cache\n")

    preprocessor = AALPreprocessor()

    fc_features_list = []
    labels_list      = []
    subject_ids_list = []
    groups_list      = []
    sites_list       = []

    print(f"\n{'='*70}")
    print(f"PREPROCESSING {len(dataset_entries)} SUBJECTS")
    print(f"{'='*70}\n")

    for entry in tqdm(dataset_entries, desc="Processing"):
        file_path, label, subject_id, group = entry[0], entry[1], entry[2], entry[3]
        site = entry[4] if len(entry) > 4 else ''

        try:
            result = preprocessor.preprocess(str(file_path))
            fc_features = result['fc_features']

            if np.any(np.isnan(fc_features)) or np.any(np.isinf(fc_features)):
                print(f"  Warning: Skipping {subject_id} — contains NaN/Inf values")
                continue

            fc_features_list.append(fc_features)
            labels_list.append(label)
            subject_ids_list.append(subject_id)
            groups_list.append(group)
            sites_list.append(site)

        except Exception as e:
            print(f"  Error processing {subject_id}: {e}")
            continue

    fc_features = np.array(fc_features_list)
    labels      = np.array(labels_list)

    print(f"\n{'='*70}")
    print(f"PREPROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Successfully processed: {len(fc_features)} subjects")
    print(f"Feature shape: {fc_features.shape}")
    for site_name in sorted(set(sites_list)):
        mask = np.array([s == site_name for s in sites_list])
        n_hc = int(np.sum(labels[mask] == 0))
        n_sz = int(np.sum(labels[mask] == 1))
        tag = site_name if site_name else '(no site)'
        print(f"  {tag}: HC={n_hc}, SZ={n_sz}")
    print()

    save_preprocessed_cache(
        cache_dir, fc_features, labels,
        subject_ids_list, groups_list, cache_key, sites_list,
    )

    return fc_features, labels, subject_ids_list, groups_list, sites_list
