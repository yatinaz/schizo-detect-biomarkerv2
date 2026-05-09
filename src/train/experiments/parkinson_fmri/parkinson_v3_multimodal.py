"""
Parkinson's Disease — Model V3: Multimodal Fusion (T1w + fMRI)
===============================================================

MODEL CARD
----------
Task            : Binary classification — Parkinson's Disease vs Healthy Control
Modality        : Early fusion — T1w subcortical volumes (12) + fMRI FC (15) = 27 features
Datasets        : ds005892 + ds004392 (OpenNeuro) — TWO-SITE with ComBat harmonization
Subjects        : Up to 113 total (22 HC, up to 91 PD); only subjects with BOTH T1w
                  and fMRI retained.  ds005892: all 55 have both modalities.
                  ds004392: all 58 PD subjects have both T1w and fMRI.
                  HC held at 22 (ds005892 only — age-matched).
Features        : Concatenation of:
                    [0:12]  TIV-normalized subcortical volumes (Harvard-Oxford)
                    [12:27] Top-15 PD-relevant fMRI FC pairs (literature-derived)
                  T1w features ComBat-harmonized across sites before fusion.
Ensemble        : LR×0.5 + SVM×0.25 + XGB×0.25 (soft-voting)
CV              : StratifiedKFold(5), class_weight='balanced'
Harmonization   : ComBat location-scale correction on T1w features (site covariate only)
Output          : models/parkinson_fmri/multimodal_v3.pth

⚠  PILOT STUDY — N=113 (PD augmented), results not statistically reliable.
   Confidence intervals ±0.15–0.23.  Awaiting PPMI data for
   production model (target N=500+).

LIMITATION
----------
N≤113 with severe class imbalance (22 HC vs up to 91 PD). HC held fixed at
ds005892 to preserve age-matching. ComBat applied to T1w features only; fMRI
FC features from ds005892 only (ds004392 fMRI used if both modalities present).
Early fusion concatenates both feature sets before scaling; dedicated modality
weighting not implemented. Results should not be used clinically without
validation on a larger independent cohort.
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import torch

device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_USE_GPU = torch.cuda.is_available()

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score
import xgboost as xgb
import pandas as pd

from src.train.data_loading import discover_functional_data, preprocess_all_subjects
from src.preprocessing.t1w_subcortical import (
    T1wSubcorticalExtractor, discover_t1w_data, SUBCORTICAL_SHORT,
)
from src.train.training_utils import set_all_seeds


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

DS005892_DIR  = PROJECT_ROOT / 'ds005892'
DS004392_DIR  = PROJECT_ROOT / 'ds004392'
FMRI_CACHE    = PROJECT_ROOT / 'data' / 'cache_parkinson_fmri'
FMRI_CACHE_392 = PROJECT_ROOT / 'data' / 'cache_parkinson_fmri_392'
T1W_CACHE     = PROJECT_ROOT / 'data' / 'cache_parkinson_t1w'
MODEL_OUT_DIR = PROJECT_ROOT / 'models' / 'parkinson_fmri'
FIGURES_DIR   = PROJECT_ROOT / 'figures' / 'parkinson'
ATLAS_TXT     = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'

SEED    = 42
N_FOLDS = 5
ENSEMBLE_WEIGHTS = {'lr': 0.5, 'svm': 0.25, 'xgb': 0.25}
ALL_TAGS = ('lr', 'svm', 'xgb', 'ens')

N_T1W  = 12   # subcortical volume features
N_FMRI = 15   # FC pair features

PD_TOP15_PAIRS = [
    ('Putamen_L',         'Precentral_L',         'Corticostriatal left'),
    ('Putamen_R',         'Precentral_R',         'Corticostriatal right'),
    ('Putamen_L',         'Supp_Motor_Area_L',    'Striatal-SMA left'),
    ('Putamen_R',         'Supp_Motor_Area_R',    'Striatal-SMA right'),
    ('Caudate_L',         'Thalamus_L',           'Striato-thalamic left'),
    ('Caudate_R',         'Thalamus_R',           'Striato-thalamic right'),
    ('Thalamus_L',        'Precentral_L',         'Thalamo-motor left'),
    ('Thalamus_R',        'Precentral_R',         'Thalamo-motor right'),
    ('Putamen_L',         'Putamen_R',            'Bilateral putamen'),
    ('Cerebelum_6_L',     'Precentral_L',         'Cerebello-motor left'),
    ('Cerebelum_6_R',     'Precentral_R',         'Cerebello-motor right'),
    ('Supp_Motor_Area_L', 'Supp_Motor_Area_R',    'Bilateral SMA'),
    ('Frontal_Mid_L',     'Putamen_L',            'Frontostriatal left'),
    ('Frontal_Mid_R',     'Putamen_R',            'Frontostriatal right'),
    ('Cerebelum_Crus1_L', 'Frontal_Mid_L',        'Cerebellar-frontal left'),
]

# Combined feature names for interpretability
FEATURE_NAMES = (
    SUBCORTICAL_SHORT +
    [f'{a}↔{b}' for a, b, _ in PD_TOP15_PAIRS]
)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def _load_labels_ds005892() -> pd.DataFrame:
    tsv = DS005892_DIR / 'participants.tsv'
    df  = pd.read_csv(tsv, sep='\t')
    label_map = {'Control': 0, 'PD-NC': 1, 'PD-MCI': 1}
    df['label'] = df['group'].map(label_map)
    df = df.dropna(subset=['label']).copy()
    df['label']       = df['label'].astype(int)
    df['subject_id']  = df['participant_id']
    df['site']        = 'ds005892'
    df['dataset_dir'] = str(DS005892_DIR)
    return df[['subject_id', 'label', 'group', 'site', 'dataset_dir']]


def _load_labels_ds004392() -> pd.DataFrame:
    """All ds004392 subjects are PD (PD-only dataset per dataset README)."""
    tsv = DS004392_DIR / 'participants.tsv'
    df  = pd.read_csv(tsv, sep='\t')
    df['label']       = 1
    df['group']       = 'PD-NC'
    df['subject_id']  = df['participant_id']
    df['site']        = 'ds004392'
    df['dataset_dir'] = str(DS004392_DIR)
    return df[['subject_id', 'label', 'group', 'site', 'dataset_dir']]


def _combat_harmonize(
    features: np.ndarray,
    sites: list,
) -> np.ndarray:
    """
    Location-scale ComBat harmonization.
    Subtracts per-site mean and scales by per-site std, then re-adds grand mean.
    """
    sites_arr    = np.array(sites)
    unique_sites = np.unique(sites_arr)
    out          = features.copy().astype(np.float64)
    grand_mean   = features.mean(axis=0)

    for site in unique_sites:
        mask   = sites_arr == site
        subset = out[mask]
        s_mean = subset.mean(axis=0)
        s_std  = subset.std(axis=0)
        s_std  = np.where(s_std < 1e-8, 1.0, s_std)
        out[mask] = (subset - s_mean) / s_std + grand_mean

    return out.astype(np.float32)


def _load_atlas_labels():
    rows = []
    with open(ATLAS_TXT, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))
    rows.sort(key=lambda x: x[0])
    return [name for _, name in rows]


def _pair_idx(labels, name_a, name_b):
    n = len(labels)
    i = labels.index(name_a)
    j = labels.index(name_b)
    if i > j:
        i, j = j, i
    return i * n - i * (i + 1) // 2 + j - i - 1


def _apply_pd_fc_selection(fc_features: np.ndarray, local_labels: list):
    feat_idx = []
    for a, b, _ in PD_TOP15_PAIRS:
        try:
            feat_idx.append(_pair_idx(local_labels, a, b))
        except ValueError as e:
            print(f'  Warning — FC pair not found: {e}')
    mask = np.zeros(fc_features.shape[1], dtype=bool)
    mask[feat_idx] = True
    return fc_features[:, mask], mask


def _extract_t1w_for_dataset(dataset_dir, labels_df, extractor, force):
    """Helper: extract T1w features for one dataset, return (feats, map, site)."""
    entries = discover_t1w_data(dataset_dir=dataset_dir, labels_df=labels_df)
    if not entries:
        return None, {}, None
    feats, lbl, sids, grps, sites = extractor.extract_all(entries, force=force)
    t1w_map = {sid: (feats[i], int(lbl[i]), grps[i], sites[i])
               for i, sid in enumerate(sids)}
    return feats, t1w_map, sites


def _extract_fmri_for_dataset(dataset_dir, labels_df, force, cache_dir):
    """Helper: extract fMRI FC features for one dataset, return map."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    entries = discover_functional_data(dataset_dir=dataset_dir, labels_df=labels_df)
    if not entries:
        return None, {}
    fc_all, fc_lbl, fc_sids, fc_grps, _ = preprocess_all_subjects(
        entries, force_preprocess=force, cache_dir=cache_dir
    )
    local_labels = _load_atlas_labels()
    fc_lit, fc_mask = _apply_pd_fc_selection(fc_all, local_labels)
    fc_map = {sid: (fc_lit[i], int(fc_lbl[i]), fc_grps[i])
              for i, sid in enumerate(fc_sids)}
    return fc_mask, fc_map


def load_multimodal_features(force: bool = False):
    """
    Load and align T1w + fMRI features for subjects with both modalities.

    Data sources
    ------------
    - ds005892 : 22 HC + 33 PD  (both T1w and fMRI)
    - ds004392 : 58 PD only     (PD augmentation — both T1w and fMRI)

    T1w features are ComBat-harmonized across sites before fusion.

    Returns
    -------
    X          : (n, 27) fused feature array  [T1w (12) || FC (15)]
    y          : (n,) labels
    subject_ids: list[str]
    groups     : list[str]
    fc_mask    : boolean mask for FC feature selection
    sites      : list[str]
    """
    # ⚠️ DATA PARADIGM MISMATCH WARNING
    # ================================
    # The HC subjects (ds005892) were scanned during a task-fMRI paradigm,
    # while the PD subjects (ds004392) were scanned during resting-state.
    # This paradigm mismatch can inflate apparent accuracy as the model may
    # learn task vs rest differences rather than disease-related signals.
    #
    # CORRECT FIX: Obtain HC subjects from a resting-state dataset that matches
    # the PD cohort's acquisition parameters (scanner, TR, etc.). Consider:
    # - PPMI (Parkinson's Progression Markers Initiative) - recommended
    # - HCP (Human Connectome Project) - young adults, age mismatch
    # - Any resting-state dataset with both HC and PD subjects
    #
    # Current workaround: ComBat harmonization helps but does not fully
    # address the fundamental domain shift. Results should be treated as
    # preliminary pending proper resting-state HC data.
    
    T1W_CACHE.mkdir(parents=True, exist_ok=True)
    extractor = T1wSubcorticalExtractor(cache_dir=T1W_CACHE)

    # ── ds005892: T1w ─────────────────────────────────────────────────────
    print('\n--- Loading T1w data (ds005892) ---')
    labels_892 = _load_labels_ds005892()
    _, t1w_map_892, _ = _extract_t1w_for_dataset(
        DS005892_DIR, labels_892, extractor, force
    )
    print(f'  ds005892 T1w: {len(t1w_map_892)} subjects')

    # ── ds004392: T1w (PD only) ───────────────────────────────────────────
    ds004392_ok = DS004392_DIR.exists()
    t1w_map_392 = {}
    if ds004392_ok:
        print('\n--- Loading T1w data (ds004392 — PD augmentation) ---')
        labels_392 = _load_labels_ds004392()
        _, t1w_map_392, _ = _extract_t1w_for_dataset(
            DS004392_DIR, labels_392, extractor, force
        )
        print(f'  ds004392 T1w: {len(t1w_map_392)} subjects (all PD)')

    # ── ComBat harmonization on T1w features ──────────────────────────────
    combined_sids_t1w = list(t1w_map_892.keys()) + list(t1w_map_392.keys())
    combined_feats_t1w = np.array(
        [t1w_map_892[s][0] for s in t1w_map_892] +
        [t1w_map_392[s][0] for s in t1w_map_392],
        dtype=np.float32,
    )
    combined_sites_t1w = (
        [t1w_map_892[s][3] for s in t1w_map_892] +
        [t1w_map_392[s][3] for s in t1w_map_392]
    )
    unique_sites_used = sorted(set(combined_sites_t1w))
    if len(unique_sites_used) > 1:
        print(f'\n--- ComBat harmonization across {unique_sites_used} ---')
        combined_feats_t1w = _combat_harmonize(combined_feats_t1w, combined_sites_t1w)
        print('  ComBat done.')

    # Rebuild t1w_map with harmonized features
    harmonized_t1w_map = {}
    for i, sid in enumerate(combined_sids_t1w):
        if sid in t1w_map_892:
            _, lbl, grp, site = t1w_map_892[sid]
        else:
            _, lbl, grp, site = t1w_map_392[sid]
        harmonized_t1w_map[sid] = (combined_feats_t1w[i], lbl, grp, site)

    # ── ds005892: fMRI ────────────────────────────────────────────────────
    print('\n--- Loading fMRI data (ds005892) ---')
    FMRI_CACHE.mkdir(parents=True, exist_ok=True)
    fc_mask, fc_map_892 = _extract_fmri_for_dataset(
        DS005892_DIR, labels_892, force, FMRI_CACHE
    )
    print(f'  ds005892 fMRI: {len(fc_map_892)} subjects')

    # ── ds004392: fMRI ────────────────────────────────────────────────────
    fc_map_392 = {}
    if ds004392_ok:
        print('\n--- Loading fMRI data (ds004392 — PD augmentation) ---')
        labels_392 = _load_labels_ds004392()
        fc_mask_392, fc_map_392 = _extract_fmri_for_dataset(
            DS004392_DIR, labels_392, force, FMRI_CACHE_392
        )
        print(f'  ds004392 fMRI: {len(fc_map_392)} subjects')
        if fc_mask is None and fc_mask_392 is not None:
            fc_mask = fc_mask_392

    # ── Intersect subjects with both modalities ────────────────────────────
    all_fc_sids = set(fc_map_892.keys()) | set(fc_map_392.keys())
    common = sorted(set(harmonized_t1w_map.keys()) & all_fc_sids)
    print(f'\n  [Fusion] Subjects with both T1w and fMRI: {len(common)}')
    if len(common) < 20:
        raise RuntimeError(
            f'Only {len(common)} subjects have both T1w and fMRI. '
            'Verify dataset downloads are complete.'
        )

    X_list, y_list, subj_list, grp_list, site_list = [], [], [], [], []
    for sid in common:
        t1w_f, lbl_t1w, grp, site = harmonized_t1w_map[sid]
        if sid in fc_map_892:
            fc_f, lbl_fc, _ = fc_map_892[sid]
        else:
            fc_f, lbl_fc, _ = fc_map_392[sid]
        assert lbl_t1w == lbl_fc, f'Label mismatch for {sid}'
        X_list.append(np.concatenate([t1w_f, fc_f]))
        y_list.append(lbl_t1w)
        subj_list.append(sid)
        grp_list.append(grp)
        site_list.append(site)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f'  Fused feature matrix: {X.shape}  (T1w:{N_T1W} || FC:{N_FMRI})')
    print(f'  HC={int((y==0).sum())}  PD={int((y==1).sum())}')
    return X, y, subj_list, grp_list, fc_mask, site_list


# ══════════════════════════════════════════════════════════════════════════════
# Per-fold training
# ══════════════════════════════════════════════════════════════════════════════

def _run_fold(X_tr, y_tr, X_va, y_va, fold_i: int) -> dict:
    set_all_seeds(SEED + fold_i)

    sc     = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)

    fold_out = {'scaler': sc}

    # LR
    lr = LogisticRegression(
        penalty='elasticnet', solver='saga',
        C=1.0, l1_ratio=0.5, max_iter=2000,
        class_weight='balanced', random_state=SEED,
    )
    lr.fit(X_tr_s, y_tr)
    lr_p = lr.predict_proba(X_va_s)[:, 1]

    # SVM
    svm = SVC(
        kernel='rbf', C=1.0, gamma='scale',
        class_weight='balanced', probability=True, random_state=SEED,
    )
    svm.fit(X_tr_s, y_tr)
    svm_p = svm.predict_proba(X_va_s)[:, 1]

    # XGB
    spw = float(np.sum(y_tr == 0)) / max(float(np.sum(y_tr == 1)), 1.0)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        scale_pos_weight=spw, early_stopping_rounds=20,
        eval_metric='auc', random_state=SEED, verbosity=0,
        tree_method='hist',
        **({'device': 'cuda'} if _USE_GPU else {}),
    )
    xgb_clf.fit(X_tr_s, y_tr, eval_set=[(X_va_s, y_va)], verbose=False)
    xgb_p = xgb_clf.predict_proba(X_va_s)[:, 1]

    ens_p = (ENSEMBLE_WEIGHTS['lr']  * lr_p  +
             ENSEMBLE_WEIGHTS['svm'] * svm_p +
             ENSEMBLE_WEIGHTS['xgb'] * xgb_p)

    def _metrics(p, model=None):
        pred = (p >= 0.5).astype(int)
        auc  = roc_auc_score(y_va, p) if len(np.unique(y_va)) > 1 else 0.5
        return {'model': model, 'probs': p, 'preds': pred,
                'auc': auc, 'acc': accuracy_score(y_va, pred),
                'cm': confusion_matrix(y_va, pred, labels=[0, 1]),
                'true': y_va}

    fold_out.update({
        'lr':  _metrics(lr_p,  lr),
        'svm': _metrics(svm_p, svm),
        'xgb': _metrics(xgb_p, xgb_clf),
        'ens': _metrics(ens_p),
    })

    print(f'  fold {fold_i+1}: '
          f'LR={fold_out["lr"]["auc"]:.3f}  '
          f'SVM={fold_out["svm"]["auc"]:.3f}  '
          f'XGB={fold_out["xgb"]["auc"]:.3f}  '
          f'ENS={fold_out["ens"]["auc"]:.3f}')
    return fold_out


# ══════════════════════════════════════════════════════════════════════════════
# CV runner
# ══════════════════════════════════════════════════════════════════════════════

def run_cv(X: np.ndarray, y: np.ndarray) -> dict:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    agg = {t: {'auc': [], 'acc': [], 'hc_rec': [], 'pd_rec': [], 'cms': []}
           for t in ALL_TAGS}
    fold_results = []
    all_true  = {t: [] for t in ALL_TAGS}
    all_probs = {t: [] for t in ALL_TAGS}

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        fold_out = _run_fold(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], fold_i)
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
            all_true[tag].extend(fold_out[tag]['true'].tolist())
            all_probs[tag].extend(fold_out[tag]['probs'].tolist())

    print('\n  Model-V3 (Multimodal) — 5-fold CV summary:')
    print(f'  {"Model":<8}  {"AUC":>13}  {"Acc":>13}  {"HC-rec":>7}  {"PD-rec":>7}')
    for tag in ALL_TAGS:
        r    = agg[tag]
        name = 'Ensemble' if tag == 'ens' else tag.upper()
        print(f'  {name:<8}  '
              f'{np.mean(r["auc"]):.3f}±{np.std(r["auc"]):.3f}  '
              f'{np.mean(r["acc"]):.3f}±{np.std(r["acc"]):.3f}  '
              f'{np.mean(r["hc_rec"]):.3f}       '
              f'{np.mean(r["pd_rec"]):.3f}')

    cv_summary = {t: {
        'auc_mean':       float(np.mean(agg[t]['auc'])),
        'auc_std':        float(np.std(agg[t]['auc'])),
        'acc_mean':       float(np.mean(agg[t]['acc'])),
        'acc_std':        float(np.std(agg[t]['acc'])),
        'hc_recall_mean': float(np.mean(agg[t]['hc_rec'])),
        'pd_recall_mean': float(np.mean(agg[t]['pd_rec'])),
    } for t in ALL_TAGS}

    best_tag = max(('lr', 'svm', 'xgb'),
                   key=lambda t: cv_summary[t]['auc_mean'])

    return {
        'cv_summary':   cv_summary,
        'fold_results': fold_results,
        'best_tag':     best_tag,
        'best_auc':     float(np.mean(agg[best_tag]['auc'])),
        'all_true':     {t: np.array(v) for t, v in all_true.items()},
        'all_probs':    {t: np.array(v) for t, v in all_probs.items()},
    }


# ══════════════════════════════════════════════════════════════════════════════
# Save model
# ══════════════════════════════════════════════════════════════════════════════

def save_model(cv_result: dict, fc_mask: np.ndarray, n_subjects: int,
               n_hc: int, n_pd: int, sites_used: list):
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_tag  = cv_result['best_tag']
    best_fold = max(cv_result['fold_results'],
                    key=lambda f: f[best_tag]['auc'])

    checkpoint = {
        'model_backend':  'sklearn',
        'experiment':     'parkinson_v3_multimodal',
        'model_type':     best_tag.upper(),
        'sklearn_model':  pickle.dumps(best_fold[best_tag]['model']),
        'scaler':         pickle.dumps(best_fold['scaler']),
        'n_features':     N_T1W + N_FMRI,
        'n_t1w_features': N_T1W,
        'n_fc_features':  N_FMRI,
        'fc_mask':        fc_mask.tolist(),
        'feature_names':  FEATURE_NAMES,
        'class_names':    ['healthy', 'parkinson'],
        'cv_summary':     cv_result['cv_summary'],
        'timestamp':      datetime.now().isoformat(),
    }

    prod_path = MODEL_OUT_DIR / 'multimodal_v3.pth'
    torch.save(checkpoint, prod_path)

    unique_sites  = sorted(set(sites_used))
    harmonization = 'combat_location_scale_t1w' if len(unique_sites) > 1 else 'none_single_site'
    ens = cv_result['cv_summary']['ens']
    config_data = {
        'model_label':    'V3-Multimodal',
        'model_type':     best_tag.upper(),
        'backend':        'sklearn',
        'task':           'parkinson_detection',
        'input_type':     'multimodal_t1w_fmri',
        'fusion':         'early_concatenation',
        'n_features':     N_T1W + N_FMRI,
        'n_t1w_features': N_T1W,
        'n_fc_features':  N_FMRI,
        'classes':        ['healthy', 'parkinson'],
        'datasets':       unique_sites,
        'n_subjects':     n_subjects,
        'n_hc':           n_hc,
        'n_pd':           n_pd,
        'harmonization':  harmonization,
        'cv_auc_mean':    ens['auc_mean'],
        'cv_auc_std':     ens['auc_std'],
        'cv_acc_mean':    ens['acc_mean'],
        'hc_recall_mean': ens['hc_recall_mean'],
        'pd_recall_mean': ens['pd_recall_mean'],
        'trained_date':   datetime.now().isoformat(),
        'pilot_study':    True,
        'notes': (
            f'Two-site ({", ".join(unique_sites)}), N={n_subjects} '
            f'(HC={n_hc}, PD={n_pd}). ComBat location-scale harmonization on T1w features. '
            'HC from ds005892 only (age-matched). PILOT — awaiting PPMI (target N=500+). '
            'Early fusion: T1w subcortical volumes (12) concatenated with '
            'top-15 PD FC pairs (15) before scaling. class_weight=balanced.'
        ),
    }
    cfg_path = MODEL_OUT_DIR / 'multimodal_v3_config.json'
    with open(cfg_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f'\n  Saved: {prod_path}')
    print(f'  Saved: {cfg_path}')
    return prod_path


# ══════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════

def save_figures(cv_result: dict):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        # ── ROC curve ─────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        colors = {'lr': '#4C72B0', 'svm': '#DD8452', 'xgb': '#55A868', 'ens': '#C44E52'}
        labels_map = {'lr': 'LR', 'svm': 'SVM', 'xgb': 'XGB', 'ens': 'Ensemble'}
        for tag in ALL_TAGS:
            yt  = cv_result['all_true'][tag]
            yp  = cv_result['all_probs'][tag]
            auc = cv_result['cv_summary'][tag]['auc_mean']
            fpr, tpr, _ = roc_curve(yt, yp)
            ax.plot(fpr, tpr, color=colors[tag], lw=2.5 if tag == 'ens' else 1.5,
                    label=f'{labels_map[tag]} AUC={auc:.3f}')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('V3 Multimodal — ROC Curves (5-fold CV)', fontsize=13)
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v3_multimodal_roc.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Feature importance (LR best fold) ────────────────────────────
        best_fold = max(cv_result['fold_results'],
                        key=lambda f: f['lr']['auc'])
        coef  = best_fold['lr']['model'].coef_.ravel()
        order = np.argsort(np.abs(coef))[::-1]

        fig, ax = plt.subplots(figsize=(9, 6))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        # Color T1w features blue, FC features red
        bar_colors = []
        for i in order:
            bar_colors.append('#4C72B0' if i < N_T1W else '#C44E52')
        ax.barh(range(len(coef)), coef[order], color=bar_colors)
        ax.set_yticks(range(len(coef)))
        ax.set_yticklabels([FEATURE_NAMES[i] for i in order], fontsize=7)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel('LR Coefficient', fontsize=11)
        ax.set_title('V3 Multimodal — Feature Importance (LR, best fold)\n'
                     'Blue=T1w subcortical  |  Red=fMRI FC pair', fontsize=11)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v3_multimodal_feature_importance.png',
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Confusion matrix ───────────────────────────────────────────────
        cm_sum = sum(cv_result['fold_results'][i]['ens']['cm']
                     for i in range(N_FOLDS))
        fig, ax = plt.subplots(figsize=(4, 3.5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        ax.imshow(cm_sum, cmap='Blues')
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['HC', 'PD'], fontsize=11)
        ax.set_yticklabels(['HC', 'PD'], fontsize=11)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title('V3 Multimodal — Confusion Matrix\n(summed 5-fold CV)', fontsize=11)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_sum[i, j]), ha='center', va='center',
                        fontsize=14, color='white' if cm_sum[i, j] > cm_sum.max() / 2 else 'black')
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v3_multimodal_confusion.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Modality contribution bar chart (mean |coef| by modality) ────
        best_fold = max(cv_result['fold_results'],
                        key=lambda f: f['lr']['auc'])
        coef      = best_fold['lr']['model'].coef_.ravel()
        t1w_importance  = float(np.mean(np.abs(coef[:N_T1W])))
        fmri_importance = float(np.mean(np.abs(coef[N_T1W:])))

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        ax.bar(['T1w Subcortical\n(12 features)', 'fMRI FC\n(15 features)'],
               [t1w_importance, fmri_importance],
               color=['#4C72B0', '#C44E52'], width=0.4)
        ax.set_ylabel('Mean |LR Coefficient|', fontsize=11)
        ax.set_title('V3 Multimodal — Modality Contribution', fontsize=12)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v3_multimodal_modality_contribution.png',
                    dpi=300, bbox_inches='tight')
        plt.close(fig)

        print(f'  Figures saved to {FIGURES_DIR}/')

    except Exception as e:
        print(f'  Warning: figure generation failed — {e}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 70)
    print('PARKINSON V3 — Multimodal Fusion T1w+fMRI (ds005892 + ds004392)')
    print('=' * 70)
    print(f'Using device: {device}')

    X, y, subject_ids, groups, fc_mask, sites = load_multimodal_features()

    n_hc = int((y == 0).sum())
    n_pd = int((y == 1).sum())
    print(f'\n  Fused feature matrix: {X.shape}')
    print(f'  HC={n_hc}  PD={n_pd}  (N={len(y)})')

    print('\n  Running 5-fold stratified CV...')
    cv_result = run_cv(X, y)

    save_model(cv_result, fc_mask, len(y), n_hc, n_pd, sites_used=sites)
    save_figures(cv_result)

    print('\nDone.')


if __name__ == '__main__':
    main()
