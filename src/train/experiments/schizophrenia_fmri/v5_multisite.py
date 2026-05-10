"""
Schizophrenia fMRI — v5 (Multi-site: ds004302 + ds000030)
==========================================================

Motivation
----------
v2.2 achieved 0.614 AUC on 71 subjects (ds004302 only).
The bottleneck was sample size: nested CV collapses at n<100.

This experiment pools two open-access datasets:
  ds004302-1.0.1 : 71 subjects  (HC=46, SZ=25) — auditory hallucination cohort
  ds000030       : 177 subjects (HC=127, SZ=50) — LA5c multi-disorder cohort

Combined: ~248 subjects (HC≈173, SZ≈75), a 3.5× increase over v2.2.

Design
------
1. Load both datasets via load_multi_dataset_labels(), label normalisation:
     CONTROL / HC  → 0
     SCHZ / AVH+/AVH- → 1
     BIPOLAR / ADHD → dropped

2. ComBat-style site harmonization (self-contained, no external library):
     Fit location/scale parameters on each fold's TRAINING data only.
     Apply to train and val using their respective site tags.

3. Top-15 literature FC pairs (same as v2.2 — deterministic, pre-split).

4. StratifiedKFold(n_splits=5) stratified on compound stratum:
     stratum = label * n_sites + site_index
   This ensures every fold has representatives from both sites AND both classes.

5. Model comparison: LR+ElasticNet (v2.2 best) and SVM(RBF).
   Fixed hyperparameters — GridSearchCV was shown to degrade performance
   at small N (v2.2 negative result). Will revisit with n>300.

6. Per-site accuracy breakdown after each fold.

Hard constraint
---------------
FCMLPInference interface unchanged:
  input  → FC feature vector (6670 dims)
  output → {predicted_class, predicted_label, probabilities, confidence}
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import pickle
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path

import numpy as np
import torch
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, accuracy_score
)
import xgboost as xgb
import lightgbm as lgb
from src.train.components.feature_selectors import ROIImportanceAnalyzer

from src.train.data_loading import (
    load_multi_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects,
    load_preprocessed_cache,
)
from src.train.training_utils import set_all_seeds, compute_class_weights

# Project root: src/train/experiments/schizophrenia_fmri/v5_multisite.py → 5 levels up
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent


# ---------------------------------------------------------------------------
# Dataset configs
# ---------------------------------------------------------------------------

DATASET_CONFIGS = [
    # ds004302: task-fMRI (speech). Included for completeness but note it is
    # NOT resting-state — the domain mismatch hurt v5 AUC. Consider removing
    # this when you have >= 3 resting-state sites and don't need the extra
    # 71 subjects. See v5 post-mortem notes in session history.
    {
        'dir':       PROJECT_ROOT / 'ds004302-1.0.1',
        'label_col': 'group',
        'label_map': {'HC': 0, 'AVH-': 1, 'AVH+': 1},
        'site':      'ds004302',
    },
    # ds000030: resting-state, multi-disorder, LA5c. BIPOLAR/ADHD auto-dropped.
    {
        'dir':       PROJECT_ROOT / 'ds000030',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'ds000030',
    },
    # COBRE: resting-state, 72 SCZ + 75 HC, 3T Siemens Trio, TR=2s.
    # Convert to BIDS first:
    #   python scripts/convert_cobre_to_bids.py \
    #       --cobre_dir /path/to/cobre_raw \
    #       --pheno_csv /path/to/cobre_model_group.csv \
    #       --out_dir   cobre_bids
    # Then uncomment the block below.
    #
    # {
    #     'dir':       PROJECT_ROOT / 'cobre_bids',
    #     'label_col': 'diagnosis',
    #     'label_map': {'CONTROL': 0, 'SCHZ': 1},
    #     'site':      'cobre',
    # },
]

# REST-ONLY config: swap to this when ds004302 is excluded to avoid task/rest
# domain mismatch. Expected: ds000030 (n~177) + cobre_bids (n~147) = ~324 subjects.
DATASET_CONFIGS_REST_ONLY = [
    {
        'dir':       PROJECT_ROOT / 'ds000030',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'ds000030',
    },
    {
        'dir':       PROJECT_ROOT / 'cobre_bids',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'cobre',
    },
]

# Cache path for the merged multi-site preprocessing output
# Separate from v1-v4 single-site cache to avoid key collisions
MULTISITE_CACHE_DIR = PROJECT_ROOT / 'data' / 'cache_multisite'

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_FOLDS = 5
SEED    = 42


# ---------------------------------------------------------------------------
# Self-contained ComBat harmonization
# (location + scale adjustment, fit on training fold only)
# ---------------------------------------------------------------------------

def combat_fit(X: np.ndarray, sites: list) -> dict:
    """
    Estimate per-site additive (mean) and multiplicative (std) batch effects.

    Parameters fitted on training data only to prevent leakage.

    Args:
        X:     (n_samples, n_features) array
        sites: list of site labels, length n_samples

    Returns:
        dict with keys:
          'grand_mean':  (n_features,) grand mean across all training samples
          'grand_std':   (n_features,) pooled std  across all training samples
          'site_params': {site_name: {'mean': ..., 'std': ...}}
    """
    grand_mean = X.mean(axis=0)
    grand_std  = X.std(axis=0) + 1e-8

    site_params = {}
    for s in sorted(set(sites)):
        mask = np.array([si == s for si in sites])
        site_X = X[mask]
        site_params[s] = {
            'mean': site_X.mean(axis=0),
            'std':  site_X.std(axis=0) + 1e-8,
        }

    return {
        'grand_mean':  grand_mean,
        'grand_std':   grand_std,
        'site_params': site_params,
    }


def combat_transform(X: np.ndarray, sites: list, params: dict) -> np.ndarray:
    """
    Remove site effects using parameters fitted on training data.

    For sample i with site s:
        X_harmonized[i] = (X[i] - site_mean[s]) / site_std[s]
                          * grand_std + grand_mean

    If a site was not seen during fitting (edge case in small datasets),
    the sample is left unchanged.

    Args:
        X:      (n_samples, n_features) array
        sites:  list of site labels, length n_samples
        params: dict returned by combat_fit()

    Returns:
        (n_samples, n_features) harmonized array
    """
    X_out = X.copy().astype(np.float64)
    gm   = params['grand_mean']
    gs   = params['grand_std']
    sp   = params['site_params']

    for i, s in enumerate(sites):
        if s in sp:
            sm  = sp[s]['mean']
            ss  = sp[s]['std']
            X_out[i] = (X[i] - sm) / ss * gs + gm
        # unknown site: leave as-is (shouldn't happen in CV)

    return X_out


# ---------------------------------------------------------------------------
# Literature feature selection (identical to v4 — deterministic pre-split)
# ---------------------------------------------------------------------------

def apply_literature_selection(fc_features: np.ndarray):
    """
    Select the 15 most-cited schizophrenia FC pairs from meta-analyses.
    Applied BEFORE the train/val split — it is a deterministic, label-free
    index selection, so it introduces no data leakage.

    Returns:
        fc_lit:   (n_subjects, 15) selected features
        lit_mask: (n_all_features,) boolean mask
    """
    _atlas_txt = (
        PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'
    )
    rows = []
    with open(_atlas_txt, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))
    rows.sort(key=lambda x: x[0])
    local_labels = [name for _, name in rows]
    n_rois = len(local_labels)

    TOP15_PAIRS = [
        # DMN / prefrontal dysconnection
        ('Frontal_Sup_L',  'Frontal_Sup_R',   'bilateral DLPFC hypoconnectivity'),
        ('Cingulum_Ant_L', 'Cingulum_Ant_R',  'bilateral ACC / DMN hub'),
        ('Cingulum_Ant_L', 'Frontal_Mid_L',   'ACC-DLPFC left (cognitive control)'),
        ('Cingulum_Ant_R', 'Frontal_Mid_R',   'ACC-DLPFC right'),
        # Thalamo-cortical (most replicated)
        ('Thalamus_L',     'Frontal_Sup_L',   'thalamo-prefrontal left'),
        ('Thalamus_R',     'Frontal_Sup_R',   'thalamo-prefrontal right'),
        ('Thalamus_L',     'Temporal_Sup_L',  'thalamo-temporal left (AH pathway)'),
        ('Thalamus_R',     'Temporal_Sup_R',  'thalamo-temporal right'),
        # Fronto-temporal disconnection
        ('Frontal_Sup_L',  'Temporal_Sup_L',  'left fronto-temporal'),
        ('Frontal_Sup_R',  'Temporal_Sup_R',  'right fronto-temporal'),
        ('Frontal_Mid_L',  'Temporal_Sup_L',  'DLPFC-STG left (language/AH)'),
        # Hippocampal-prefrontal
        ('Hippocampus_L',  'Frontal_Mid_L',   'hippo-DLPFC left'),
        ('Hippocampus_R',  'Frontal_Mid_R',   'hippo-DLPFC right'),
        # Salience network
        ('Insula_L',       'Cingulum_Ant_L',  'insula-ACC left (salience)'),
        # Bilateral STG
        ('Temporal_Sup_L', 'Temporal_Sup_R',  'bilateral STG'),
    ]

    def _pair_idx(name_a, name_b):
        i = local_labels.index(name_a)
        j = local_labels.index(name_b)
        if i > j:
            i, j = j, i
        return i * n_rois - i * (i + 1) // 2 + j - i - 1

    feature_indices = []
    resolved_pairs  = []
    for a, b, note in TOP15_PAIRS:
        try:
            feature_indices.append(_pair_idx(a, b))
            resolved_pairs.append((a, b, note))
        except ValueError as exc:
            print(f'  Warning: ROI not found — {exc}')

    print(f'  Top-15 FC pairs selected ({len(feature_indices)} features):')
    for a, b, note in resolved_pairs:
        print(f'    {a} -- {b}  [{note}]')

    lit_mask = np.zeros(fc_features.shape[1], dtype=bool)
    lit_mask[feature_indices] = True
    fc_lit = fc_features[:, lit_mask]
    return fc_lit, lit_mask


# ---------------------------------------------------------------------------
# Literature feature selection — 2110 features
# All FC connections involving the 20 schizophrenia-relevant AAL ROIs.
# Used by XGBoost / LightGBM (tree methods benefit from a broader feature set
# than the 15-pair LR selection).
# ---------------------------------------------------------------------------

def apply_literature_selection_2110(fc_features: np.ndarray):
    """
    Select ~2110 features: every FC pair where at least one node is one of the
    20 schizophrenia-relevant ROIs defined in ROIImportanceAnalyzer.

    Applied PRE-SPLIT (deterministic, label-free) — no leakage.

    Returns:
        fc_2110 : (n_subjects, ~2110) array
        mask    : (6670,) boolean mask
    """
    _atlas_txt = (
        PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'
    )
    rows = []
    with open(_atlas_txt, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))
    rows.sort(key=lambda x: x[0])
    atlas_labels = [name for _, name in rows]

    analyzer = ROIImportanceAnalyzer(atlas_labels)
    _, feature_indices = analyzer.get_literature_based_features()

    mask = np.zeros(fc_features.shape[1], dtype=bool)
    mask[feature_indices] = True
    return fc_features[:, mask], mask


# ---------------------------------------------------------------------------
# Youden's J threshold selection
# ---------------------------------------------------------------------------

def _youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Find the decision threshold that maximises Youden's J statistic:
        J = sensitivity + specificity - 1  (= TPR - FPR)

    Fitted on the training fold only and applied to validation, so there
    is no leakage. This corrects the 0.5 bias toward the majority class
    that is common with imbalanced datasets.

    Ref: Youden WJ (1950) Cancer 3(1):32-35.
         Fluss et al. (2005) Biometrical Journal 47(4):458-472.

    Args:
        y_true: binary labels for the training fold
        y_prob: predicted probabilities for class 1 on the training fold

    Returns:
        Optimal threshold in [0, 1]
    """
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


# ---------------------------------------------------------------------------
# Per-fold pipeline
# ---------------------------------------------------------------------------

def _run_one_fold(
    X_tr: np.ndarray, y_tr: np.ndarray, sites_tr: list,
    X_va: np.ndarray, y_va: np.ndarray, sites_va: list,
    fold_i: int,
    X_tr_2110: np.ndarray = None,
    X_va_2110: np.ndarray = None,
) -> dict:
    """
    Full per-fold pipeline. All transforms (ComBat, scaler) fitted on X_tr only.

    X_tr / X_va          : 15-feature literature selection for LR + SVM.
    X_tr_2110 / X_va_2110: 2110-feature selection for XGBoost + LightGBM.
      If provided, a separate ComBat+scaler pipeline is applied.

    Returns a metrics dict for LR, SVM, XGB, LGBM.
    """
    set_all_seeds(SEED + fold_i)

    # ── ComBat harmonization ──────────────────────────────────────────────
    combat_params = combat_fit(X_tr, sites_tr)
    X_tr_h = combat_transform(X_tr, sites_tr, combat_params)
    X_va_h = combat_transform(X_va, sites_va, combat_params)

    # ── StandardScaler ───────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr_h)
    X_va_s  = scaler.transform(X_va_h)

    print(f'    Fold {fold_i+1}: '
          f'n_train={len(X_tr_s)}, n_val={len(X_va_s)}, '
          f'n_features={X_tr_s.shape[1]}')

    # ── Print class distribution in train fold ────────────────────────────
    classes, cnts = np.unique(y_tr, return_counts=True)
    print(f'    Train dist: {dict(zip(classes.tolist(), cnts.tolist()))}  '
          f'(sites: {Counter(sites_tr)})')

    fold_out = {
        'combat_params': combat_params,
        'scaler':        scaler,
    }

    # ── Model A: LR + ElasticNet (fixed params — GridSearchCV shown to hurt at n<150)
    lr = LogisticRegression(
        penalty='elasticnet', solver='saga',
        C=1.0, l1_ratio=0.5,
        max_iter=2000, class_weight='balanced',
        random_state=SEED,
    )
    lr.fit(X_tr_s, y_tr)
    lr_probs = lr.predict_proba(X_va_s)[:, 1]
    lr_auc   = roc_auc_score(y_va, lr_probs) if len(np.unique(y_va)) > 1 else 0.5
    # Youden's J: threshold that maximises sensitivity + specificity - 1
    # Ref: Youden (1950) Cancer 3(1):32-35. Avoids the 0.5 bias toward majority class.
    lr_thresh = _youden_threshold(y_tr, lr.predict_proba(X_tr_s)[:, 1])
    lr_preds  = (lr_probs >= lr_thresh).astype(int)
    fold_out['lr'] = {
        'model':     lr,
        'threshold': lr_thresh,
        'acc':   accuracy_score(y_va, lr_preds),
        'auc':   lr_auc,
        'preds': lr_preds,
        'probs': lr_probs,
        'cm':    confusion_matrix(y_va, lr_preds, labels=[0, 1]),
        'sites': sites_va,
        'true':  y_va,
    }

    # ── Model B: SVM (RBF) ────────────────────────────────────────────────
    svm = SVC(
        kernel='rbf', C=1.0, gamma='scale',
        class_weight='balanced',
        probability=True, random_state=SEED,
    )
    svm.fit(X_tr_s, y_tr)
    svm_probs = svm.predict_proba(X_va_s)[:, 1]
    svm_auc   = roc_auc_score(y_va, svm_probs) if len(np.unique(y_va)) > 1 else 0.5
    svm_thresh = _youden_threshold(y_tr, svm.predict_proba(X_tr_s)[:, 1])
    svm_preds  = (svm_probs >= svm_thresh).astype(int)
    fold_out['svm'] = {
        'model':     svm,
        'threshold': svm_thresh,
        'acc':   accuracy_score(y_va, svm_preds),
        'auc':   svm_auc,
        'preds': svm_preds,
        'probs': svm_probs,
        'cm':    confusion_matrix(y_va, svm_preds, labels=[0, 1]),
        'sites': sites_va,
        'true':  y_va,
    }

    # ── Models C & D: XGBoost + LightGBM on 2110 features ────────────────
    if X_tr_2110 is not None and X_va_2110 is not None:
        # Separate ComBat + scaler pipeline for 2110-feature data
        cb_2110  = combat_fit(X_tr_2110, sites_tr)
        X_tr_h2  = combat_transform(X_tr_2110, sites_tr, cb_2110)
        X_va_h2  = combat_transform(X_va_2110, sites_va, cb_2110)
        sc_2110  = StandardScaler()
        X_tr_s2  = sc_2110.fit_transform(X_tr_h2)
        X_va_s2  = sc_2110.transform(X_va_h2)

        hc_count = float(np.sum(y_tr == 0))
        sz_count = float(np.sum(y_tr == 1))
        spw      = hc_count / max(sz_count, 1.0)

        # ── Model C: XGBoost ─────────────────────────────────────────────
        xgb_clf = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=spw,
            early_stopping_rounds=30,
            eval_metric='auc',
            random_state=SEED,
            verbosity=0,
        )
        xgb_clf.fit(
            X_tr_s2, y_tr,
            eval_set=[(X_va_s2, y_va)],
            verbose=False,
        )
        xgb_preds = xgb_clf.predict(X_va_s2)
        xgb_probs = xgb_clf.predict_proba(X_va_s2)[:, 1]
        xgb_auc   = roc_auc_score(y_va, xgb_probs) if len(np.unique(y_va)) > 1 else 0.5
        xgb_thresh = _youden_threshold(y_tr, xgb_clf.predict_proba(X_tr_s2)[:, 1])
        xgb_preds  = (xgb_probs >= xgb_thresh).astype(int)
        fold_out['xgb'] = {
            'model':     xgb_clf,
            'threshold': xgb_thresh,
            'acc':   accuracy_score(y_va, xgb_preds),
            'auc':   xgb_auc,
            'preds': xgb_preds,
            'probs': xgb_probs,
            'cm':    confusion_matrix(y_va, xgb_preds, labels=[0, 1]),
            'sites': sites_va,
            'true':  y_va,
        }

        # ── Model D: LightGBM ─────────────────────────────────────────────
        lgbm_clf = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=SEED,
            verbosity=-1,
        )
        lgbm_clf.fit(
            X_tr_s2, y_tr,
            eval_set=[(X_va_s2, y_va)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=30, verbose=False),
                lgb.log_evaluation(-1),
            ],
        )
        lgbm_probs = lgbm_clf.predict_proba(X_va_s2)[:, 1]
        lgbm_auc   = roc_auc_score(y_va, lgbm_probs) if len(np.unique(y_va)) > 1 else 0.5
        lgbm_thresh = _youden_threshold(y_tr, lgbm_clf.predict_proba(X_tr_s2)[:, 1])
        lgbm_preds  = (lgbm_probs >= lgbm_thresh).astype(int)
        fold_out['lgbm'] = {
            'model':     lgbm_clf,
            'threshold': lgbm_thresh,
            'acc':   accuracy_score(y_va, lgbm_preds),
            'auc':   lgbm_auc,
            'preds': lgbm_preds,
            'probs': lgbm_probs,
            'cm':    confusion_matrix(y_va, lgbm_preds, labels=[0, 1]),
            'sites': sites_va,
            'true':  y_va,
        }

    return fold_out


# ---------------------------------------------------------------------------
# Main experiment class
# ---------------------------------------------------------------------------

class V5MultisiteExperiment:
    """
    V5: Multi-site (ds004302 + ds000030) with ComBat harmonization.
    LR+ElasticNet / SVM on top-15 literature FC pairs.
    """

    def __init__(self, config: dict | None = None, config_path=None):
        # config_path accepted (and ignored) for compatibility with run_experiment.py
        # All settings are embedded in DATASET_CONFIGS / script constants.
        self.config = config or {}

    # ── Data loading ───────────────────────────────────────────────────────

    def load_data(self):
        """
        Load and preprocess subjects from both datasets.

        Strategy:
          1. Check MULTISITE_CACHE_DIR for a valid preprocessed cache.
          2. If found and cache key matches, load it.
          3. Otherwise, run full preprocessing pipeline on merged subject list.

        Returns:
            fc_features:  (n_subjects, n_features) ndarray
            labels:       (n_subjects,) int ndarray
            subject_ids:  list[str]
            groups:       list[str]
            sites:        list[str]  — 'ds004302' or 'ds000030'
        """
        cache_dir = Path(
            self.config.get('cache_dir', str(MULTISITE_CACHE_DIR))
        )

        # ── Step 1: merge labels from both datasets ────────────────────────
        print('\nStep 1: Loading labels from both datasets...')
        print('-' * 60)
        dataset_configs = self.config.get('dataset_configs', DATASET_CONFIGS_REST_ONLY)
        labels_df = load_multi_dataset_labels(dataset_configs)

        # ── Step 2: discover NIfTI files (multi-dir aware) ────────────────
        print('\nStep 2: Discovering functional data...')
        print('-' * 60)
        # Pass a dummy fallback dir; per-row dataset_dir is used instead
        entries = discover_functional_data(
            dataset_dir=Path(dataset_configs[0]['dir']),
            labels_df=labels_df,
        )
        print(f'  Found {len(entries)} subjects with functional data')

        if len(entries) == 0:
            raise RuntimeError(
                'No functional data found. Check that dataset directories '
                'exist and contain sub-*/func/*_task-rest_bold.nii.gz files.'
            )

        # ── Step 3: preprocess / load cache ───────────────────────────────
        print('\nStep 3: Preprocessing (or loading cache)...')
        print('-' * 60)
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            entries,
            force_preprocess=self.config.get('force_preprocess', False),
            cache_dir=cache_dir,
        )

        return fc_features, labels, subject_ids, groups, sites

    # ── Full run ───────────────────────────────────────────────────────────

    def run(self) -> dict:
        print(f'\n{"="*70}')
        print('SCHIZOPHRENIA v5 -- Multi-site (ds004302 + ds000030)')
        print('ComBat harmonization | Top-15 FC pairs | LR + SVM')
        print(f'{"="*70}\n')

        # ── Load data ─────────────────────────────────────────────────────
        fc_features, labels, subject_ids, groups, sites = self.load_data()

        n_subj, n_feat_raw = fc_features.shape
        classes, counts = np.unique(labels, return_counts=True)
        class_dist = dict(zip(classes.tolist(), counts.tolist()))
        majority_baseline = float(max(counts) / n_subj)

        print(f'\nDataset summary:')
        print(f'  n_subjects   : {n_subj}')
        print(f'  n_features   : {n_feat_raw}')
        print(f'  class dist   : {class_dist}  (0=HC, 1=SZ)')
        print(f'  Majority-class baseline: {majority_baseline:.3f}')
        print(f'  Site breakdown:')
        site_names = sorted(set(sites))
        for s in site_names:
            mask = np.array([si == s for si in sites])
            n_hc = int(np.sum(labels[mask] == 0))
            n_sz = int(np.sum(labels[mask] == 1))
            print(f'    {s}: HC={n_hc}, SZ={n_sz}')

        # ── Literature feature selection (pre-split — no leakage) ─────────
        print('\nStep 4: Top-15 literature FC pairs (applied pre-split)...')
        print('-' * 60)
        fc_lit, lit_mask = apply_literature_selection(fc_features)
        print(f'  Features: {n_feat_raw} -> {fc_lit.shape[1]}')

        print('\nStep 4b: 2110 literature features for XGB/LGBM (applied pre-split)...')
        print('-' * 60)
        fc_2110, _ = apply_literature_selection_2110(fc_features)
        print(f'  Features: {n_feat_raw} -> {fc_2110.shape[1]}')

        # ── Build compound stratum for balanced CV splits ─────────────────
        # stratum = label * n_sites + site_index
        # Ensures every fold has subjects from both sites AND both classes
        site_to_idx = {s: i for i, s in enumerate(sorted(set(sites)))}
        n_sites     = len(site_to_idx)
        site_indices = np.array([site_to_idx[s] for s in sites])
        strata = labels * n_sites + site_indices

        print(f'\n  Stratum distribution (label*{n_sites}+site_idx):')
        for sv, cnt in sorted(Counter(strata.tolist()).items()):
            site_name = [k for k, v in site_to_idx.items() if v == sv % n_sites][0]
            lbl = sv // n_sites
            print(f'    stratum {sv} (label={lbl}, site={site_name}): {cnt}')

        # ── 5-fold CV ─────────────────────────────────────────────────────
        print(f'\nStep 5: {N_FOLDS}-fold stratified CV (stratified on label x site)...')
        print('-' * 60)

        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        sites_arr = np.array(sites)

        ENSEMBLE_WEIGHTS = {'lr': 0.5, 'svm': 0.25, 'lgbm': 0.25}

        fold_results = []
        ALL_TAGS = ('lr', 'svm', 'xgb', 'lgbm')
        agg = {t: {'acc': [], 'auc': [], 'hc_rec': [], 'sz_rec': [], 'cms': []}
               for t in ALL_TAGS}
        # Per-site accumulator: site -> {tag -> preds}
        per_site_preds = {s: {t: [] for t in ALL_TAGS} for s in site_names}
        per_site_true  = {s: [] for s in site_names}

        # Ensemble accumulator (separate — not in ALL_TAGS to avoid save-step issues)
        ens_fold_aucs   = []
        ens_fold_accs   = []
        ens_fold_hcrecs = []
        ens_fold_szrecs = []
        ens_site_probs  = {s: [] for s in site_names}
        ens_site_preds  = {s: [] for s in site_names}

        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(fc_lit, strata)):
            print(f'\n  --- Fold {fold_i+1}/{N_FOLDS} ---')
            X_tr, X_va = fc_lit[tr_idx], fc_lit[va_idx]
            y_tr, y_va = labels[tr_idx], labels[va_idx]
            sites_tr   = sites_arr[tr_idx].tolist()
            sites_va   = sites_arr[va_idx].tolist()

            fold_out = _run_one_fold(
                X_tr, y_tr, sites_tr,
                X_va, y_va, sites_va,
                fold_i,
                X_tr_2110=fc_2110[tr_idx],
                X_va_2110=fc_2110[va_idx],
            )
            fold_results.append(fold_out)

            for tag in ALL_TAGS:
                cm     = fold_out[tag]['cm']
                hc_rec = cm[0, 0] / max(cm[0].sum(), 1)
                sz_rec = cm[1, 1] / max(cm[1].sum(), 1)
                agg[tag]['acc'].append(fold_out[tag]['acc'])
                agg[tag]['auc'].append(fold_out[tag]['auc'])
                agg[tag]['hc_rec'].append(hc_rec)
                agg[tag]['sz_rec'].append(sz_rec)
                agg[tag]['cms'].append(cm)

            # Accumulate per-site predictions
            for j, s in enumerate(sites_va):
                per_site_true[s].append(y_va[j])
                for tag in ALL_TAGS:
                    per_site_preds[s][tag].append(fold_out[tag]['preds'][j])

            # ── Soft-voting ensemble (LR×0.5 + SVM×0.25 + LGBM×0.25) ────
            ens_probs = sum(
                ENSEMBLE_WEIGHTS[t] * fold_out[t]['probs']
                for t in ENSEMBLE_WEIGHTS
            )
            ens_preds = (ens_probs >= 0.5).astype(int)
            ens_auc   = roc_auc_score(y_va, ens_probs) if len(np.unique(y_va)) > 1 else 0.5
            ens_acc   = accuracy_score(y_va, ens_preds)
            ens_cm    = confusion_matrix(y_va, ens_preds, labels=[0, 1])
            ens_hcrec = ens_cm[0, 0] / max(ens_cm[0].sum(), 1)
            ens_szrec = ens_cm[1, 1] / max(ens_cm[1].sum(), 1)
            ens_fold_aucs.append(ens_auc)
            ens_fold_accs.append(ens_acc)
            ens_fold_hcrecs.append(ens_hcrec)
            ens_fold_szrecs.append(ens_szrec)
            for j, s in enumerate(sites_va):
                ens_site_probs[s].append(float(ens_probs[j]))
                ens_site_preds[s].append(int(ens_preds[j]))

            print(f'    {"Model":<8}  {"Acc":>6}  {"AUC":>6}  {"HC-rec":>7}  {"SZ-rec":>7}')
            for tag in ALL_TAGS:
                cm = fold_out[tag]['cm']
                hc_rec_val = cm[0, 0] / max(cm[0].sum(), 1)
                sz_rec_val = cm[1, 1] / max(cm[1].sum(), 1)
                print(f'    {tag.upper():<8}  '
                      f'{fold_out[tag]["acc"]:>6.3f}  '
                      f'{fold_out[tag]["auc"]:>6.3f}  '
                      f'{hc_rec_val:>7.3f}  '
                      f'{sz_rec_val:>7.3f}')
            print(f'    {"ENSEMBLE":<8}  '
                  f'{ens_acc:>6.3f}  {ens_auc:>6.3f}  '
                  f'{ens_hcrec:>7.3f}  {ens_szrec:>7.3f}')

        # ── Aggregate results ──────────────────────────────────────────────
        print(f'\n{"="*70}')
        print(f'CROSS-VALIDATION SUMMARY  ({N_FOLDS}-fold)')
        print(f'{"="*70}')
        print(f'  {"Model":<5}  {"Acc+-std":>12}  {"AUC+-std":>12}  '
              f'{"HC-rec":>7}  {"SZ-rec":>7}')
        print(f'  {"─"*52}')

        for tag in ALL_TAGS:
            r = agg[tag]
            print(f'  {tag.upper():<8}  '
                  f'{np.mean(r["acc"]):>6.3f}+-{np.std(r["acc"]):.3f}  '
                  f'{np.mean(r["auc"]):>6.3f}+-{np.std(r["auc"]):.3f}  '
                  f'{np.mean(r["hc_rec"]):>7.3f}  '
                  f'{np.mean(r["sz_rec"]):>7.3f}')
        # Ensemble row
        print(f'  {"ENSEMBLE":<8}  '
              f'{np.mean(ens_fold_accs):>6.3f}+-{np.std(ens_fold_accs):.3f}  '
              f'{np.mean(ens_fold_aucs):>6.3f}+-{np.std(ens_fold_aucs):.3f}  '
              f'{np.mean(ens_fold_hcrecs):>7.3f}  '
              f'{np.mean(ens_fold_szrecs):>7.3f}')

        ens_mean_auc = float(np.mean(ens_fold_aucs))
        delta = ens_mean_auc - 0.693
        sign  = '+' if delta >= 0 else ''
        print(f'\n  Majority-class baseline : {majority_baseline:.3f}')
        print(f'  v5 LR baseline AUC      : 0.693')
        print(f'  Ensemble vs LR baseline : {sign}{delta:.3f}')

        # ── Per-site breakdown ────────────────────────────────────────────
        print(f'\n{"="*70}')
        print('PER-SITE ACCURACY BREAKDOWN')
        print(f'{"="*70}')
        for s in site_names:
            y_true_s = np.array(per_site_true[s])
            if len(y_true_s) == 0:
                print(f'  {s}: no validation samples')
                continue
            print(f'\n  Site: {s}  (n={len(y_true_s)}, '
                  f'HC={int(np.sum(y_true_s==0))}, '
                  f'SZ={int(np.sum(y_true_s==1))})')
            print(f'    {"Model":<8}  {"Acc":>6}  {"AUC":>6}  '
                  f'{"HC-rec":>7}  {"SZ-rec":>7}')
            for tag in ALL_TAGS:
                p_s = np.array(per_site_preds[s][tag])
                acc_s = accuracy_score(y_true_s, p_s)
                cm_s  = confusion_matrix(y_true_s, p_s, labels=[0, 1])
                hc_r  = cm_s[0, 0] / max(cm_s[0].sum(), 1)
                sz_r  = cm_s[1, 1] / max(cm_s[1].sum(), 1)
                # AUC requires both classes present
                try:
                    auc_s = roc_auc_score(y_true_s, p_s)
                except ValueError:
                    auc_s = float('nan')
                print(f'    {tag.upper():<8}  '
                      f'{acc_s:>6.3f}  {auc_s:>6.3f}  '
                      f'{hc_r:>7.3f}  {sz_r:>7.3f}')
            # Ensemble per-site
            ep_s = np.array(ens_site_preds[s])
            epr_s = np.array(ens_site_probs[s])
            if len(ep_s):
                e_acc = accuracy_score(y_true_s, ep_s)
                e_cm  = confusion_matrix(y_true_s, ep_s, labels=[0, 1])
                e_hcr = e_cm[0, 0] / max(e_cm[0].sum(), 1)
                e_szr = e_cm[1, 1] / max(e_cm[1].sum(), 1)
                try:
                    e_auc = roc_auc_score(y_true_s, epr_s)
                except ValueError:
                    e_auc = float('nan')
                print(f'    {"ENSEMBLE":<8}  '
                      f'{e_acc:>6.3f}  {e_auc:>6.3f}  '
                      f'{e_hcr:>7.3f}  {e_szr:>7.3f}')

        # Aggregated CMs
        for tag in ALL_TAGS:
            agg_cm = np.sum(agg[tag]['cms'], axis=0)
            print(f'\n  Aggregated CM ({tag.upper()}, all folds):')
            print(f'             Pred HC  Pred SZ')
            print(f'  True HC     {agg_cm[0,0]:5d}    {agg_cm[0,1]:5d}')
            print(f'  True SZ     {agg_cm[1,0]:5d}    {agg_cm[1,1]:5d}')

        # Pick best model by balanced accuracy (mean of HC and SZ recall).
        # Raw AUC selects XGBoost/LGBM which collapse SZ recall to near-zero
        # by predicting HC almost always — high AUC from well-ranked probs
        # but clinically useless. Balanced accuracy penalises that behaviour.
        def balanced_acc(tag):
            return (np.mean(agg[tag]['hc_rec']) + np.mean(agg[tag]['sz_rec'])) / 2

        best_tag      = max(ALL_TAGS, key=balanced_acc)
        best_mean_auc = float(np.mean(agg[best_tag]['auc']))
        best_mean_acc = float(np.mean(agg[best_tag]['acc']))
        best_bal_acc  = float(balanced_acc(best_tag))

        print(f'\n  Best model: {best_tag.upper()} '
              f'(balanced_acc={best_bal_acc:.3f}, AUC={best_mean_auc:.3f}, '
              f'HC-rec={np.mean(agg[best_tag]["hc_rec"]):.3f}, '
              f'SZ-rec={np.mean(agg[best_tag]["sz_rec"]):.3f})')

        if best_mean_acc < majority_baseline:
            print(f'\n  WARNING: {best_tag.upper()} accuracy {best_mean_acc:.3f} '
                  f'still below majority baseline {majority_baseline:.3f}.')

        # ── Save best fold model ───────────────────────────────────────────
        # Save the fold with the best balanced accuracy for the chosen model
        best_fold_i = int(np.argmax([
            (agg['hc_rec'][i] + agg['sz_rec'][i]) / 2
            for agg in [agg[best_tag]]
            for i in range(N_FOLDS)
        ]))
        best_fold   = fold_results[best_fold_i]

        print(f'\nStep 6: Saving best fold ({best_fold_i+1}) model...')
        print('-' * 60)

        cv_summary = {t: {
            'acc_mean':      float(np.mean(agg[t]['acc'])),
            'acc_std':       float(np.std(agg[t]['acc'])),
            'auc_mean':      float(np.mean(agg[t]['auc'])),
            'auc_std':       float(np.std(agg[t]['auc'])),
            'hc_recall_mean': float(np.mean(agg[t]['hc_rec'])),
            'sz_recall_mean': float(np.mean(agg[t]['sz_rec'])),
        } for t in ALL_TAGS}

        self._save_model(
            best_fold=best_fold,
            best_tag=best_tag,
            lit_mask=lit_mask,
            cv_summary=cv_summary,
            majority_baseline=majority_baseline,
            dataset_info={
                s: {
                    'n_total': int(np.sum(np.array(sites) == s)),
                    'n_hc':    int(np.sum((np.array(sites) == s) & (labels == 0))),
                    'n_sz':    int(np.sum((np.array(sites) == s) & (labels == 1))),
                }
                for s in site_names
            },
        )

        print(f'\n{"="*70}')
        print('EXPERIMENT COMPLETE')
        print(f'{"="*70}\n')

        return {
            'best_model':        best_tag,
            'best_fold':         best_fold_i,
            'mean_acc':          best_mean_acc,
            'mean_auc':          best_mean_auc,
            'mean_balanced_acc': best_bal_acc,
            'majority_baseline': majority_baseline,
            'n_subjects':        n_subj,
            'cv_summary':        cv_summary,
            # Keys expected by run_experiment.py runner
            'version_id':  f'schizophrenia_v5_{best_tag}',
            'metrics': {
                'test_acc': best_mean_acc,
                'test_auc': best_mean_auc,
            },
        }

    # ── Save ───────────────────────────────────────────────────────────────

    def _save_model(
        self,
        best_fold: dict,
        best_tag: str,
        lit_mask: np.ndarray,
        cv_summary: dict,
        majority_baseline: float,
        dataset_info: dict,
    ):
        """Save best fold's transforms + model (FCMLPInference-compatible format)."""
        timestamp  = int(time.time())
        models_dir = PROJECT_ROOT / 'models'
        models_dir.mkdir(exist_ok=True)

        # ANOVA mask placeholder (v5 uses only literature selection — 15 features)
        # We store a trivial all-True mask so FCMLPInference second_mask path works
        n_lit = int(lit_mask.sum())
        anova_mask_trivial = np.ones(n_lit, dtype=bool)

        scaler         = best_fold['scaler']
        model          = best_fold[best_tag]['model']
        combat_params  = best_fold['combat_params']

        acc = cv_summary[best_tag]['acc_mean']
        auc = cv_summary[best_tag]['auc_mean']

        checkpoint = {
            'model_backend':  'sklearn',
            'model_type':     best_tag.upper(),
            'sklearn_model':  pickle.dumps(model),
            'scaler':         pickle.dumps(scaler),
            'pca':            None,
            'feature_mask':   lit_mask.tolist(),         # stage 1: lit selection
            'second_mask':    anova_mask_trivial.tolist(), # stage 2: trivial pass-through
            'combat_params':  pickle.dumps(combat_params), # site harmonization
            'class_names':    ['healthy', 'schizophrenia'],
            'decision_threshold': best_fold[best_tag].get('threshold', 0.5),
            'model_config': {
                'model_type': best_tag.upper(),
                'n_classes':  2,
                'input_dim':  n_lit,
            },
            'cv_summary':        cv_summary,
            'majority_baseline': majority_baseline,
            'dataset_info':      dataset_info,
            'experiment':        'schizophrenia_v5_multisite',
            'timestamp':         datetime.now().isoformat(),
        }

        # Versioned copy
        versioned_path = models_dir / f'fc_mlp_v5_{best_tag}_{timestamp}.pth'
        torch.save(checkpoint, versioned_path)
        print(f'  Versioned model saved: {versioned_path}')

        # Production copy
        prod_dir  = PROJECT_ROOT / 'models' / 'schizophrenia_fmri'
        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_path = prod_dir / 'fc_mlp.pth'
        torch.save(checkpoint, prod_path)
        print(f'  Production model saved: {prod_path}')

        # Config JSON
        config_json = {
            'model_type':   best_tag.upper(),
            'backend':      'sklearn',
            'task':         'schizophrenia_detection',
            'input_type':   'functional_connectivity',
            'atlas':        'AAL116',
            'classes':      ['healthy', 'schizophrenia'],
            'version':      'v5',
            'cv_accuracy':  acc,
            'cv_auc':       auc,
            'majority_baseline': majority_baseline,
            'trained_date': datetime.now().isoformat(),
            'datasets':     dataset_info,
            'harmonization': 'ComBat_location_scale_per_fold',
            'feature_selection': {
                'stage_1': 'top15_literature_FC_pairs',
                'stage_2': 'pass_through_at_15_features',
                'stage_3': 'none',
            },
            'notes': (
                'Multi-site model. combat_params stored in checkpoint for '
                'inference-time harmonization. Fixed LR hyperparams (C=1.0, '
                'l1_ratio=0.5) — GridSearchCV shown to degrade at n<150 in v2.2.'
            ),
        }
        config_path = prod_dir / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(config_json, f, indent=2)
        print(f'  Config saved: {config_path}')


# ---------------------------------------------------------------------------

def main():
    config = {
        'dataset_configs':  DATASET_CONFIGS_REST_ONLY,
        'cache_dir':        str(MULTISITE_CACHE_DIR),
        'force_preprocess': False,
    }
    experiment = V5MultisiteExperiment(config)
    return experiment.run()


if __name__ == '__main__':
    main()
