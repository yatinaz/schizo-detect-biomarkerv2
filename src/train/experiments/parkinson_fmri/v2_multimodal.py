"""
Parkinson's Disease — Multimodal Classification (v2)
=====================================================

Datasets
--------
  ds005892 : 22 HC, 18 PD-NC, 15 PD-MCI  (T1w + resting-state fMRI)
  ds004392 : 57 PD  (fMRI only, no HC — all subjects are PD)
             Note: ds004392 has no group/diagnosis column in participants.tsv;
             all subjects are treated as PD (label=1) per the dataset README.

Three Models
-----------
  A  fMRI only   — both datasets (22 HC + 90 PD = 112 subjects)
                   ComBat harmonization across sites
  B  T1w only    — ds005892 only (55 subjects: 22 HC, 33 PD)
                   12 bilateral subcortical Harvard-Oxford features, /TIV
  C  Multimodal  — ds005892 only (55 subjects)
                   Early fusion: concatenate T1w (12) + fMRI-FC (15) features

CV: StratifiedKFold(5) on all three models.
Ensemble: LR×0.5 + SVM×0.25 + XGB×0.25  (soft-voting).
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import pickle
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score
import xgboost as xgb

from src.train.data_loading import (
    load_multi_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects,
)
from src.train.training_utils import set_all_seeds
from src.preprocessing.t1w_subcortical import T1wSubcorticalExtractor, discover_t1w_data


# ══════════════════════════════════════════════════════════════════════════════
# Dataset configs
# ══════════════════════════════════════════════════════════════════════════════

DATASET_CONFIGS_FMRI = [
    {
        'dir':       PROJECT_ROOT / 'ds005892',
        'label_col': 'group',
        'label_map': {'Control': 0, 'PD-NC': 1, 'PD-MCI': 1},
        'site':      'ds005892',
    },
    {
        'dir':       PROJECT_ROOT / 'ds004392',
        'label_col': '__all_pd__',    # special flag — all subjects PD=1
        'label_map': {},
        'site':      'ds004392',
    },
]

DATASET_CONFIG_T1W = [
    {
        'dir':       PROJECT_ROOT / 'ds005892',
        'label_col': 'group',
        'label_map': {'Control': 0, 'PD-NC': 1, 'PD-MCI': 1},
        'site':      'ds005892',
    },
]

FMRI_CACHE_DIR = PROJECT_ROOT / 'data' / 'cache_parkinson_fmri'
T1W_CACHE_DIR  = PROJECT_ROOT / 'data' / 'cache_parkinson_t1w'

SEED    = 42
N_FOLDS = 5


# ══════════════════════════════════════════════════════════════════════════════
# Custom label loader for ds004392 (PD-only, no group column)
# ══════════════════════════════════════════════════════════════════════════════

def load_labels_pd_only(dataset_dir: Path, site: str):
    """
    Load participants from a PD-only dataset with no diagnosis column.
    All subjects are assigned label=1 (PD).
    """
    import pandas as pd
    tsv = dataset_dir / 'participants.tsv'
    if not tsv.exists():
        raise FileNotFoundError(f'participants.tsv not found: {tsv}')
    df = pd.read_csv(tsv, sep='\t')
    # Replace age column '89+' → 89 if present
    if 'age' in df.columns:
        df['age'] = df['age'].astype(str).str.replace('+', '', regex=False)
        df['age'] = pd.to_numeric(df['age'], errors='coerce')
    out = df[['participant_id']].copy()
    out['label']      = 1
    out['group']      = 'PD'
    out['site']       = site
    out['subject_id'] = out['participant_id']
    out['dataset_dir']= str(dataset_dir)
    return out[['subject_id', 'label', 'group', 'site', 'dataset_dir']]


def load_pd_dataset_labels(configs: list):
    """
    Load and merge labels from PD datasets, handling PD-only datasets.
    """
    import pandas as pd
    frames = []
    for cfg in configs:
        d    = Path(cfg['dir'])
        site = cfg.get('site', d.name)

        if cfg.get('label_col') == '__all_pd__':
            # PD-only dataset: assign all subjects label=1
            df = load_labels_pd_only(d, site)
        else:
            df = _load_single_dataset(d, cfg.get('label_col'), cfg.get('label_map', {}), site)

        n_hc = int((df['label'] == 0).sum())
        n_pd = int((df['label'] == 1).sum())
        print(f'  {site}: {len(df)} subjects  (HC={n_hc}, PD={n_pd})')
        frames.append(df)

    merged    = pd.concat(frames, ignore_index=True)
    total_hc  = int((merged['label'] == 0).sum())
    total_pd  = int((merged['label'] == 1).sum())
    print(f'  Total: {len(merged)} subjects  (HC={total_hc}, PD={total_pd})')
    return merged


def _load_single_dataset(dataset_dir: Path, label_col: str, label_map: dict, site: str):
    import pandas as pd
    tsv = dataset_dir / 'participants.tsv'
    df  = pd.read_csv(tsv, sep='\t')
    df['label'] = df[label_col].map(label_map)
    df = df.dropna(subset=['label']).copy()
    df['label']       = df['label'].astype(int)
    df['subject_id']  = df['participant_id']
    df['group']       = df[label_col]
    df['site']        = site
    df['dataset_dir'] = str(dataset_dir)
    return df[['subject_id', 'label', 'group', 'site', 'dataset_dir']]


# ══════════════════════════════════════════════════════════════════════════════
# PD-specific FC feature selection (top 15 literature pairs)
# ══════════════════════════════════════════════════════════════════════════════

ATLAS_TXT = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'

PD_TOP15_PAIRS = [
    # Corticostriatal (primary motor loop)
    ('Putamen_L',         'Precentral_L',         'Corticostriatal left'),
    ('Putamen_R',         'Precentral_R',         'Corticostriatal right'),
    # Striatal-SMA (supplementary motor)
    ('Putamen_L',         'Supp_Motor_Area_L',    'Striatal-SMA left'),
    ('Putamen_R',         'Supp_Motor_Area_R',    'Striatal-SMA right'),
    # Striato-thalamic (BG-thalamus)
    ('Caudate_L',         'Thalamus_L',           'Striato-thalamic left'),
    ('Caudate_R',         'Thalamus_R',           'Striato-thalamic right'),
    # Thalamo-motor
    ('Thalamus_L',        'Precentral_L',         'Thalamo-motor left'),
    ('Thalamus_R',        'Precentral_R',         'Thalamo-motor right'),
    # Bilateral striatum coupling
    ('Putamen_L',         'Putamen_R',            'Bilateral putamen'),
    # Cerebello-cortical
    ('Cerebelum_6_L',     'Precentral_L',         'Cerebello-motor left'),
    ('Cerebelum_6_R',     'Precentral_R',         'Cerebello-motor right'),
    # Bilateral SMA
    ('Supp_Motor_Area_L', 'Supp_Motor_Area_R',    'Bilateral SMA'),
    # Frontostriatal
    ('Frontal_Mid_L',     'Putamen_L',            'Frontostriatal left'),
    ('Frontal_Mid_R',     'Putamen_R',            'Frontostriatal right'),
    # Cerebellar-frontal
    ('Cerebelum_Crus1_L', 'Frontal_Mid_L',        'Cerebellar-frontal left'),
]


def _load_atlas_labels():
    rows = []
    with open(ATLAS_TXT, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))
    rows.sort(key=lambda x: x[0])
    return [name for _, name in rows]


def _pair_idx(local_labels, name_a, name_b):
    n = len(local_labels)
    i = local_labels.index(name_a)
    j = local_labels.index(name_b)
    if i > j:
        i, j = j, i
    return i * n - i * (i + 1) // 2 + j - i - 1


def apply_pd_fc_selection(fc_features: np.ndarray, local_labels):
    """Select top-15 PD-relevant FC pairs (deterministic, label-free)."""
    feature_indices = []
    resolved_pairs  = []
    for a, b, note in PD_TOP15_PAIRS:
        try:
            feature_indices.append(_pair_idx(local_labels, a, b))
            resolved_pairs.append((a, b, note))
        except ValueError as e:
            print(f'  Warning: {e}')

    print(f'  PD FC pairs selected: {len(feature_indices)}')
    lit_mask = np.zeros(fc_features.shape[1], dtype=bool)
    lit_mask[feature_indices] = True
    return fc_features[:, lit_mask], lit_mask, feature_indices


# ══════════════════════════════════════════════════════════════════════════════
# ComBat harmonization (self-contained, same as v5_multisite)
# ══════════════════════════════════════════════════════════════════════════════

def combat_fit(X: np.ndarray, sites: list) -> dict:
    grand_mean  = X.mean(axis=0)
    grand_std   = X.std(axis=0) + 1e-8
    site_params = {}
    for s in sorted(set(sites)):
        mask = np.array([si == s for si in sites])
        site_X = X[mask]
        site_params[s] = {
            'mean': site_X.mean(axis=0),
            'std':  site_X.std(axis=0) + 1e-8,
        }
    return {'grand_mean': grand_mean, 'grand_std': grand_std, 'site_params': site_params}


def combat_transform(X: np.ndarray, sites: list, params: dict) -> np.ndarray:
    X_out = X.copy().astype(np.float64)
    gm, gs, sp = params['grand_mean'], params['grand_std'], params['site_params']
    for i, s in enumerate(sites):
        if s in sp:
            X_out[i] = (X[i] - sp[s]['mean']) / sp[s]['std'] * gs + gm
    return X_out


# ══════════════════════════════════════════════════════════════════════════════
# Per-fold pipeline
# ══════════════════════════════════════════════════════════════════════════════

ENSEMBLE_WEIGHTS = {'lr': 0.5, 'svm': 0.25, 'xgb': 0.25}


def _run_fold(
    X_tr, y_tr, sites_tr,
    X_va, y_va, sites_va,
    fold_i: int,
    model_label: str,
    apply_combat: bool = True,
) -> dict:
    """
    One fold pipeline.  Returns dict with per-model results + ensemble.
    apply_combat=False for T1w-only (single site, no harmonization needed).
    """
    set_all_seeds(SEED + fold_i)

    # ComBat harmonization (only when multiple sites present)
    if apply_combat and len(set(sites_tr)) > 1:
        cp       = combat_fit(X_tr, sites_tr)
        X_tr_h   = combat_transform(X_tr, sites_tr, cp)
        X_va_h   = combat_transform(X_va, sites_va, cp)
    else:
        cp, X_tr_h, X_va_h = None, X_tr.copy(), X_va.copy()

    sc     = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr_h)
    X_va_s = sc.transform(X_va_h)

    fold_out = {'combat_params': cp, 'scaler': sc}

    # ── LR ────────────────────────────────────────────────────────────────────
    lr = LogisticRegression(
        penalty='elasticnet', solver='saga',
        C=1.0, l1_ratio=0.5, max_iter=2000,
        class_weight='balanced', random_state=SEED,
    )
    lr.fit(X_tr_s, y_tr)
    lr_p = lr.predict_proba(X_va_s)[:, 1]
    lr_auc = roc_auc_score(y_va, lr_p) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['lr'] = {
        'model': lr, 'probs': lr_p,
        'preds': (lr_p >= 0.5).astype(int),
        'auc':  lr_auc,
        'acc':  accuracy_score(y_va, (lr_p >= 0.5).astype(int)),
        'cm':   confusion_matrix(y_va, (lr_p >= 0.5).astype(int), labels=[0, 1]),
        'sites': sites_va, 'true': y_va,
    }

    # ── SVM ───────────────────────────────────────────────────────────────────
    svm = SVC(kernel='rbf', C=1.0, gamma='scale',
               class_weight='balanced', probability=True, random_state=SEED)
    svm.fit(X_tr_s, y_tr)
    svm_p = svm.predict_proba(X_va_s)[:, 1]
    svm_auc = roc_auc_score(y_va, svm_p) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['svm'] = {
        'model': svm, 'probs': svm_p,
        'preds': (svm_p >= 0.5).astype(int),
        'auc':  svm_auc,
        'acc':  accuracy_score(y_va, (svm_p >= 0.5).astype(int)),
        'cm':   confusion_matrix(y_va, (svm_p >= 0.5).astype(int), labels=[0, 1]),
        'sites': sites_va, 'true': y_va,
    }

    # ── XGB ───────────────────────────────────────────────────────────────────
    hc_c = float(np.sum(y_tr == 0))
    pd_c = float(np.sum(y_tr == 1))
    spw  = hc_c / max(pd_c, 1.0)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        scale_pos_weight=spw, early_stopping_rounds=20,
        eval_metric='auc', random_state=SEED, verbosity=0,
    )
    xgb_clf.fit(X_tr_s, y_tr, eval_set=[(X_va_s, y_va)], verbose=False)
    xgb_p = xgb_clf.predict_proba(X_va_s)[:, 1]
    xgb_auc = roc_auc_score(y_va, xgb_p) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['xgb'] = {
        'model': xgb_clf, 'probs': xgb_p,
        'preds': (xgb_p >= 0.5).astype(int),
        'auc':  xgb_auc,
        'acc':  accuracy_score(y_va, (xgb_p >= 0.5).astype(int)),
        'cm':   confusion_matrix(y_va, (xgb_p >= 0.5).astype(int), labels=[0, 1]),
        'sites': sites_va, 'true': y_va,
    }

    # ── Ensemble ──────────────────────────────────────────────────────────────
    ens_p   = sum(ENSEMBLE_WEIGHTS[t] * fold_out[t]['probs']
                  for t in ENSEMBLE_WEIGHTS)
    ens_pred = (ens_p >= 0.5).astype(int)
    ens_auc  = roc_auc_score(y_va, ens_p) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['ens'] = {
        'probs': ens_p, 'preds': ens_pred,
        'auc':  ens_auc,
        'acc':  accuracy_score(y_va, ens_pred),
        'cm':   confusion_matrix(y_va, ens_pred, labels=[0, 1]),
        'sites': sites_va, 'true': y_va,
    }

    print(f'    [{model_label}] fold {fold_i+1}: '
          f'LR={lr_auc:.3f} SVM={svm_auc:.3f} '
          f'XGB={xgb_auc:.3f} ENS={ens_auc:.3f}')

    return fold_out


# ══════════════════════════════════════════════════════════════════════════════
# CV runner
# ══════════════════════════════════════════════════════════════════════════════

ALL_TAGS = ('lr', 'svm', 'xgb', 'ens')


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    sites: list,
    model_label: str,
    apply_combat: bool = True,
) -> dict:
    """
    5-fold stratified CV.  Returns per-model aggregated metrics + fold data.
    """
    skf      = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    sites_arr = np.array(sites)

    agg = {t: {'auc': [], 'acc': [], 'hc_rec': [], 'pd_rec': [], 'cms': []}
           for t in ALL_TAGS}
    fold_results = []
    all_true  = {t: [] for t in ALL_TAGS}
    all_probs = {t: [] for t in ALL_TAGS}
    all_idx   = []

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, X_va   = X[tr_idx], X[va_idx]
        y_tr, y_va   = y[tr_idx], y[va_idx]
        st_tr        = sites_arr[tr_idx].tolist()
        st_va        = sites_arr[va_idx].tolist()

        fold_out = _run_fold(
            X_tr, y_tr, st_tr,
            X_va, y_va, st_va,
            fold_i, model_label, apply_combat,
        )
        fold_results.append(fold_out)

        for tag in ALL_TAGS:
            cm     = fold_out[tag]['cm']
            hc_rec = cm[0, 0] / max(cm[0].sum(), 1)
            pd_rec = cm[1, 1] / max(cm[1].sum(), 1)
            agg[tag]['auc'].append(fold_out[tag]['auc'])
            agg[tag]['acc'].append(fold_out[tag]['acc'])
            agg[tag]['hc_rec'].append(hc_rec)
            agg[tag]['pd_rec'].append(pd_rec)
            agg[tag]['cms'].append(cm)

            all_true[tag].extend(y_va.tolist())
            all_probs[tag].extend(fold_out[tag]['probs'].tolist())
        all_idx.extend(va_idx.tolist())

    # Summary
    print(f'\n  {model_label} — 5-fold CV summary:')
    print(f'  {"Model":<6}  {"AUC":>10}  {"Acc":>10}  {"HC-rec":>7}  {"PD-rec":>7}')
    best_ens_auc = float(np.mean(agg['ens']['auc']))
    for tag in ALL_TAGS:
        r = agg[tag]
        name = 'Ensemble' if tag == 'ens' else tag.upper()
        print(f'  {name:<8}  '
              f'{np.mean(r["auc"]):.3f}±{np.std(r["auc"]):.3f}  '
              f'{np.mean(r["acc"]):.3f}±{np.std(r["acc"]):.3f}  '
              f'{np.mean(r["hc_rec"]):.3f}  {np.mean(r["pd_rec"]):.3f}')

    cv_summary = {t: {
        'auc_mean': float(np.mean(agg[t]['auc'])),
        'auc_std':  float(np.std(agg[t]['auc'])),
        'acc_mean': float(np.mean(agg[t]['acc'])),
        'acc_std':  float(np.std(agg[t]['acc'])),
        'hc_recall_mean': float(np.mean(agg[t]['hc_rec'])),
        'pd_recall_mean': float(np.mean(agg[t]['pd_rec'])),
    } for t in ALL_TAGS}

    best_tag = max(('lr', 'svm', 'xgb'), key=lambda t: cv_summary[t]['auc_mean'])

    return {
        'cv_summary':   cv_summary,
        'fold_results': fold_results,
        'best_tag':     best_tag,
        'best_auc':     float(np.mean(agg[best_tag]['auc'])),
        'all_true':     {t: np.array(v) for t, v in all_true.items()},
        'all_probs':    {t: np.array(v) for t, v in all_probs.items()},
        'all_indices':  np.array(all_idx),
        'sites_arr':    sites_arr,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main experiment class
# ══════════════════════════════════════════════════════════════════════════════

class ParkinsonMultimodalExperiment:
    """
    V2: Multi-modal Parkinson's detection.
    Runs Models A (fMRI), B (T1w), C (multimodal) in sequence.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}

    # ── Data loading ───────────────────────────────────────────────────────────

    def load_fmri_data(self):
        """Load fMRI FC features for both ds005892 and ds004392."""
        print('\n--- fMRI Data Loading ---')
        fmri_cache = Path(self.config.get('fmri_cache_dir', str(FMRI_CACHE_DIR)))

        labels_df = load_pd_dataset_labels(DATASET_CONFIGS_FMRI)

        entries = discover_functional_data(
            dataset_dir=Path(DATASET_CONFIGS_FMRI[0]['dir']),
            labels_df=labels_df,
        )
        print(f'  Found {len(entries)} subjects with fMRI data')

        if not entries:
            raise RuntimeError(
                'No fMRI data found. Download ds005892 and ds004392 first:\n'
                '  aws s3 sync --no-sign-request s3://openneuro.org/ds005892 ds005892\n'
                '  aws s3 sync --no-sign-request s3://openneuro.org/ds004392 ds004392'
            )

        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            entries,
            force_preprocess=self.config.get('force_preprocess', False),
            cache_dir=fmri_cache,
        )
        return fc_features, labels, subject_ids, groups, sites

    def load_t1w_data(self):
        """Load T1w subcortical features for ds005892 only."""
        print('\n--- T1w Data Loading ---')
        t1w_cache = Path(self.config.get('t1w_cache_dir', str(T1W_CACHE_DIR)))

        import pandas as pd
        labels_df = load_pd_dataset_labels(DATASET_CONFIG_T1W)

        entries_t1w = discover_t1w_data(
            dataset_dir=Path(DATASET_CONFIG_T1W[0]['dir']),
            labels_df=labels_df,
        )
        print(f'  Found {len(entries_t1w)} subjects with T1w data')

        if not entries_t1w:
            raise RuntimeError(
                'No T1w data found. Download ds005892 first:\n'
                '  aws s3 sync --no-sign-request s3://openneuro.org/ds005892 ds005892'
            )

        extractor = T1wSubcorticalExtractor(cache_dir=t1w_cache)
        t1w_features, labels, subject_ids, groups, sites = extractor.extract_all(
            entries_t1w,
            force=self.config.get('force_preprocess', False),
        )
        return t1w_features, labels, subject_ids, groups, sites

    # ── Feature selection ──────────────────────────────────────────────────────

    def select_fmri_features(self, fc_features, labels_for_log=None):
        """Apply top-15 PD FC pair selection."""
        local_labels = _load_atlas_labels()
        fc_lit, lit_mask, feat_idx = apply_pd_fc_selection(fc_features, local_labels)
        print(f'  fMRI features: {fc_features.shape[1]} → {fc_lit.shape[1]}')
        return fc_lit, lit_mask, feat_idx

    # ── Save ───────────────────────────────────────────────────────────────────

    def _save_model(
        self,
        model_label: str,
        cv_result: dict,
        feature_mask,
        n_features: int,
        extra_info: dict = None,
    ):
        """Save best fold model + cv summary."""
        timestamp  = int(time.time())
        prod_dir   = PROJECT_ROOT / 'models' / 'parkinson_fmri'
        prod_dir.mkdir(parents=True, exist_ok=True)
        models_dir = PROJECT_ROOT / 'models'

        best_tag   = cv_result['best_tag']
        fold_results = cv_result['fold_results']
        best_fold_i  = int(np.argmax(
            [f[best_tag]['auc'] for f in fold_results]
        ))
        best_fold = fold_results[best_fold_i]

        checkpoint = {
            'model_backend':  'sklearn',
            'model_label':    model_label,
            'model_type':     best_tag.upper(),
            'sklearn_model':  pickle.dumps(best_fold[best_tag]['model']),
            'scaler':         pickle.dumps(best_fold['scaler']),
            'combat_params':  pickle.dumps(best_fold.get('combat_params')),
            'feature_mask':   feature_mask.tolist() if hasattr(feature_mask, 'tolist') else feature_mask,
            'n_features':     n_features,
            'class_names':    ['healthy', 'parkinson'],
            'cv_summary':     cv_result['cv_summary'],
            'best_auc':       cv_result['best_auc'],
            'experiment':     f'parkinson_v2_{model_label}',
            'timestamp':      datetime.now().isoformat(),
            'extra_info':     extra_info or {},
        }

        slug = model_label.lower().replace(' ', '_')
        versioned = models_dir / f'parkinson_{slug}_{timestamp}.pth'
        prod_path = prod_dir / f'{slug}.pth'
        torch.save(checkpoint, versioned)
        torch.save(checkpoint, prod_path)
        print(f'  Saved: {prod_path.name}')

        # Config JSON
        ens_summ = cv_result['cv_summary']['ens']
        config_data = {
            'model_label':  model_label,
            'model_type':   best_tag.upper(),
            'task':         'parkinson_detection',
            'input_type':   'functional_connectivity' if 'fmri' in slug else
                            'subcortical_t1w' if 't1w' in slug else 'multimodal',
            'cv_auc_mean':  ens_summ['auc_mean'],
            'cv_auc_std':   ens_summ['auc_std'],
            'cv_acc_mean':  ens_summ['acc_mean'],
            'trained_date': datetime.now().isoformat(),
        }
        cfg_path = prod_dir / f'{slug}_config.json'
        with open(cfg_path, 'w') as f:
            json.dump(config_data, f, indent=2)

        return prod_path

    # ── Full run ───────────────────────────────────────────────────────────────

    def run(self) -> dict:
        print(f'\n{"="*70}')
        print('PARKINSON v2 — Multimodal Classification')
        print(f'{"="*70}\n')

        results = {}

        # ────────────────────────────────────────────────────────────────────
        # MODEL A: fMRI only (both datasets)
        # ────────────────────────────────────────────────────────────────────
        print(f'\n{"─"*60}')
        print('MODEL A — fMRI only (ds005892 + ds004392)')
        print(f'{"─"*60}')

        try:
            fc_features_all, y_fmri, subj_fmri, grp_fmri, sites_fmri = \
                self.load_fmri_data()

            fc_lit_all, lit_mask_all, feat_idx_all = \
                self.select_fmri_features(fc_features_all)

            result_a = run_cv(
                fc_lit_all, y_fmri, sites_fmri,
                model_label='Model-A (fMRI)',
                apply_combat=True,
            )
            results['model_a'] = result_a
            self._save_model('model_a_fmri', result_a, lit_mask_all,
                             fc_lit_all.shape[1])
        except Exception as e:
            print(f'  Model A failed: {e}')
            results['model_a'] = None

        # ────────────────────────────────────────────────────────────────────
        # MODEL B: T1w only (ds005892 only)
        # ────────────────────────────────────────────────────────────────────
        print(f'\n{"─"*60}')
        print('MODEL B — T1w only (ds005892)')
        print(f'{"─"*60}')

        try:
            t1w_features, y_t1w, subj_t1w, grp_t1w, sites_t1w = \
                self.load_t1w_data()
            t1w_mask = np.ones(t1w_features.shape[1], dtype=bool)   # all 12 features

            result_b = run_cv(
                t1w_features, y_t1w, sites_t1w,
                model_label='Model-B (T1w)',
                apply_combat=False,    # single site
            )
            results['model_b'] = result_b
            self._save_model('model_b_t1w', result_b, t1w_mask,
                             t1w_features.shape[1])
        except Exception as e:
            print(f'  Model B failed: {e}')
            results['model_b'] = None

        # ────────────────────────────────────────────────────────────────────
        # MODEL C: Multimodal (ds005892 only, T1w + fMRI)
        # ────────────────────────────────────────────────────────────────────
        print(f'\n{"─"*60}')
        print('MODEL C — Multimodal fusion (ds005892: T1w + fMRI)')
        print(f'{"─"*60}')

        try:
            # Align subjects present in both modalities
            if results.get('model_b') is not None:
                # Use T1w subject list as reference
                t1w_subj_set = set(subj_t1w)
                # Reload fMRI for ds005892 only (subset of sites_fmri)
                ds5892_mask  = np.array([s == 'ds005892' for s in sites_fmri])
                fc_5892      = fc_lit_all[ds5892_mask]
                y_5892       = y_fmri[ds5892_mask]
                sites_5892   = np.array(sites_fmri)[ds5892_mask].tolist()
                subj_5892    = np.array(subj_fmri)[ds5892_mask].tolist()

                # Match subjects (T1w subjects ↔ fMRI ds005892 subjects)
                subj_fmri_set = set(subj_5892)
                common_subj   = sorted(t1w_subj_set & subj_fmri_set)
                print(f'  Multimodal subjects: {len(common_subj)} '
                      f'(T1w={len(t1w_subj_set)}, fMRI5892={len(subj_fmri_set)})')

                if len(common_subj) < 10:
                    raise RuntimeError(
                        f'Only {len(common_subj)} subjects with both modalities.'
                    )

                t1w_idx   = {s: i for i, s in enumerate(subj_t1w)}
                fmri_idx  = {s: i for i, s in enumerate(subj_5892)}
                rows_t1w  = [t1w_idx[s]  for s in common_subj]
                rows_fmri = [fmri_idx[s] for s in common_subj]

                X_t1w_c   = t1w_features[rows_t1w]
                X_fmri_c  = fc_5892[rows_fmri]
                y_c       = y_t1w[rows_t1w]
                sites_c   = [sites_t1w[i] for i in rows_t1w]

                # Early fusion: concatenate T1w + fMRI features
                X_mm = np.concatenate([X_t1w_c, X_fmri_c], axis=1)
                print(f'  Multimodal feature dim: {X_t1w_c.shape[1]} T1w + '
                      f'{X_fmri_c.shape[1]} fMRI = {X_mm.shape[1]}')

                mm_mask = np.ones(X_mm.shape[1], dtype=bool)
                result_c = run_cv(
                    X_mm, y_c, sites_c,
                    model_label='Model-C (Multimodal)',
                    apply_combat=False,   # single site after fusion
                )
                results['model_c'] = result_c
                self._save_model('model_c_multimodal', result_c, mm_mask,
                                 X_mm.shape[1])
            else:
                raise RuntimeError('Model B (T1w) failed — cannot run multimodal')
        except Exception as e:
            print(f'  Model C failed: {e}')
            results['model_c'] = None

        # ── Summary table ──────────────────────────────────────────────────────
        print(f'\n{"="*70}')
        print('RESULTS SUMMARY')
        print(f'{"="*70}')
        print(f'  {"Model":<28}  {"AUC (ens)":>12}  {"Acc (ens)":>12}  '
              f'{"HC-rec":>7}  {"PD-rec":>7}')
        print(f'  {"─"*68}')
        for model_key, label in [
            ('model_a', 'A: fMRI only (112 subj)'),
            ('model_b', 'B: T1w only  (55 subj)'),
            ('model_c', 'C: Multimodal (55 subj)'),
        ]:
            r = results.get(model_key)
            if r is None:
                print(f'  {label:<28}  FAILED')
                continue
            e = r['cv_summary']['ens']
            print(f'  {label:<28}  '
                  f'{e["auc_mean"]:.3f}±{e["auc_std"]:.3f}  '
                  f'{e["acc_mean"]:.3f}±{e["acc_std"]:.3f}  '
                  f'{e["hc_recall_mean"]:.3f}  '
                  f'{e["pd_recall_mean"]:.3f}')

        return results


# ══════════════════════════════════════════════════════════════════════════════

def main():
    config = {
        'fmri_cache_dir':   str(FMRI_CACHE_DIR),
        't1w_cache_dir':    str(T1W_CACHE_DIR),
        'force_preprocess': False,
    }
    exp = ParkinsonMultimodalExperiment(config)
    return exp.run()


if __name__ == '__main__':
    main()
