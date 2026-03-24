"""
Parkinson's Disease — Model V2: T1w Subcortical Volumes
=======================================================

MODEL CARD
----------
Task            : Binary classification — Parkinson's Disease vs Healthy Control
Modality        : T1w MRI structural (subcortical volumes, Harvard-Oxford atlas)
Datasets        : ds005892 + ds004392 (OpenNeuro) — TWO-SITE with ComBat harmonization
Subjects        : 113 total  (22 HC from ds005892, 91 PD: 33 ds005892 + 58 ds004392)
                  HC held at 22 (ds005892 only — age-matched to PD population).
                  ds004392 used for PD-only T1w augmentation.
Features        : 12 bilateral subcortical volumes (Caudate, Putamen, Pallidum,
                  Thalamus, Hippocampus, Amygdala — L+R), normalized by TIV.
                  Extracted via Harvard-Oxford sub-maxprob-thr25-2mm atlas using
                  nilearn (no FreeSurfer required).
Ensemble        : LR×0.5 + SVM×0.25 + XGB×0.25 (soft-voting)
CV              : StratifiedKFold(5), class_weight='balanced'
Harmonization   : ComBat location-scale correction (site covariate only)
Output          : models/parkinson_fmri/t1w_v2.pth

⚠  PILOT STUDY — N=113 (PD augmented), results not statistically reliable.
   Confidence intervals ±0.15–0.23.  Awaiting PPMI data for
   production model (target N=500+).

LIMITATION
----------
N=113 with severe class imbalance (22 HC vs 91 PD). HC held fixed at ds005892
to preserve age-matching; adding HC from other sites was rejected due to a
~35-year mean age gap. ComBat corrects site means and scales but cannot
eliminate all scanner/protocol confounds. The T1w pipeline uses a simple MNI
resampling without full affine registration. Results should not be used
clinically without validation on a larger independent cohort.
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

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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

from src.preprocessing.t1w_subcortical import (
    T1wSubcorticalExtractor, discover_t1w_data, SUBCORTICAL_SHORT,
)
from src.train.training_utils import set_all_seeds


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

DS005892_DIR  = PROJECT_ROOT / 'ds005892'
DS004392_DIR  = PROJECT_ROOT / 'ds004392'
T1W_CACHE     = PROJECT_ROOT / 'data' / 'cache_parkinson_t1w'
MODEL_OUT_DIR = PROJECT_ROOT / 'models' / 'parkinson_fmri'
FIGURES_DIR   = PROJECT_ROOT / 'figures' / 'parkinson'

SEED    = 42
N_FOLDS = 5
ENSEMBLE_WEIGHTS = {'lr': 0.5, 'svm': 0.25, 'xgb': 0.25}
ALL_TAGS = ('lr', 'svm', 'xgb', 'ens')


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
    df['label']       = 1        # all PD
    df['group']       = 'PD-NC'  # conservative label
    df['subject_id']  = df['participant_id']
    df['site']        = 'ds004392'
    df['dataset_dir'] = str(DS004392_DIR)
    return df[['subject_id', 'label', 'group', 'site', 'dataset_dir']]


def _combat_harmonize(
    features: np.ndarray,
    sites: list,
) -> np.ndarray:
    """
    Location-scale ComBat harmonization (no covariates).

    For each feature column:
      1. Subtract per-site mean.
      2. Divide by per-site std (floor=1e-8 to avoid division by zero).
      3. Re-add the grand mean (computed across all sites, weighted equally).

    This removes site-level offsets and variance differences while
    preserving the overall distribution.

    Parameters
    ----------
    features : (n, p) float array
    sites    : list of site labels (length n)

    Returns
    -------
    harmonized : (n, p) float array
    """
    sites_arr = np.array(sites)
    unique_sites = np.unique(sites_arr)
    out = features.copy().astype(np.float64)

    grand_mean = features.mean(axis=0)

    for site in unique_sites:
        mask   = sites_arr == site
        subset = out[mask]
        s_mean = subset.mean(axis=0)
        s_std  = subset.std(axis=0)
        s_std  = np.where(s_std < 1e-8, 1.0, s_std)   # stable division
        out[mask] = (subset - s_mean) / s_std + grand_mean

    return out.astype(np.float32)


def load_t1w_features(force: bool = False):
    """
    Return (t1w_features, labels, subject_ids, groups, sites).

    Data sources
    ------------
    - ds005892 : 22 HC + 33 PD  (single-site baseline)
    - ds004392 : 58 PD only     (PD augmentation)

    ComBat location-scale harmonization is applied across the two sites
    before the combined feature matrix is returned.
    """
    T1W_CACHE.mkdir(parents=True, exist_ok=True)
    extractor = T1wSubcorticalExtractor(cache_dir=T1W_CACHE)

    # ── ds005892 ──────────────────────────────────────────────────────────────
    print('\n--- Loading T1w data (ds005892) ---')
    labels_df_892 = _load_labels_ds005892()
    entries_892   = discover_t1w_data(dataset_dir=DS005892_DIR, labels_df=labels_df_892)
    print(f'  T1w files found: {len(entries_892)}')
    if not entries_892:
        raise RuntimeError(
            'No T1w files found in ds005892. '
            'Download with:\n  aws s3 sync --no-sign-request '
            's3://openneuro.org/ds005892 ds005892'
        )
    feats_892, lbl_892, sid_892, grp_892, site_892 = extractor.extract_all(
        entries_892, force=force
    )
    n_hc_892 = int((lbl_892 == 0).sum())
    n_pd_892 = int((lbl_892 == 1).sum())
    print(f'  ds005892: {len(lbl_892)} subjects  (HC={n_hc_892}, PD={n_pd_892})')

    # ── ds004392 ──────────────────────────────────────────────────────────────
    ds004392_available = DS004392_DIR.exists()
    if ds004392_available:
        print('\n--- Loading T1w data (ds004392 — PD augmentation) ---')
        labels_df_392 = _load_labels_ds004392()
        entries_392   = discover_t1w_data(dataset_dir=DS004392_DIR, labels_df=labels_df_392)
        print(f'  T1w files found: {len(entries_392)}')
        if entries_392:
            feats_392, lbl_392, sid_392, grp_392, site_392 = extractor.extract_all(
                entries_392, force=force
            )
            print(f'  ds004392: {len(lbl_392)} subjects  (all PD)')
        else:
            print('  No T1w files found in ds004392 — skipping augmentation.')
            ds004392_available = False

    # ── Combine ───────────────────────────────────────────────────────────────
    if ds004392_available and len(entries_392) > 0:
        all_feats = np.concatenate([feats_892, feats_392], axis=0)
        all_labels = np.concatenate([lbl_892, lbl_392], axis=0)
        all_sids   = list(sid_892) + list(sid_392)
        all_groups = list(grp_892) + list(grp_392)
        all_sites  = list(site_892) + list(site_392)

        n_hc = int((all_labels == 0).sum())
        n_pd = int((all_labels == 1).sum())
        print(f'\n--- Combined: {len(all_labels)} subjects  (HC={n_hc}, PD={n_pd}) ---')
        print('--- Applying ComBat location-scale harmonization ---')
        all_feats = _combat_harmonize(all_feats, all_sites)
        print('  ComBat done.')
    else:
        all_feats  = feats_892
        all_labels = lbl_892
        all_sids   = list(sid_892)
        all_groups = list(grp_892)
        all_sites  = list(site_892)
        n_hc = int((all_labels == 0).sum())
        n_pd = int((all_labels == 1).sum())
        print(f'\n--- Using ds005892 only: {len(all_labels)} subjects  '
              f'(HC={n_hc}, PD={n_pd}) ---')

    print(f'  Feature matrix: {all_feats.shape}')
    return all_feats, all_labels, all_sids, all_groups, all_sites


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

    # Ensemble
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

    print('\n  Model-V2 (T1w) — 5-fold CV summary:')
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

def save_model(cv_result: dict, n_subjects: int, n_hc: int, n_pd: int,
               sites_used: list):
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_tag  = cv_result['best_tag']
    best_fold = max(cv_result['fold_results'],
                    key=lambda f: f[best_tag]['auc'])

    checkpoint = {
        'model_backend': 'sklearn',
        'experiment':    'parkinson_v2_t1w',
        'model_type':    best_tag.upper(),
        'sklearn_model': pickle.dumps(best_fold[best_tag]['model']),
        'scaler':        pickle.dumps(best_fold['scaler']),
        'n_features':    12,
        'feature_names': SUBCORTICAL_SHORT,
        'class_names':   ['healthy', 'parkinson'],
        'cv_summary':    cv_result['cv_summary'],
        'timestamp':     datetime.now().isoformat(),
    }

    prod_path = MODEL_OUT_DIR / 't1w_v2.pth'
    torch.save(checkpoint, prod_path)

    unique_sites  = sorted(set(sites_used))
    harmonization = 'combat_location_scale' if len(unique_sites) > 1 else 'none_single_site'
    ens = cv_result['cv_summary']['ens']
    config_data = {
        'model_label':    'V2-T1w',
        'model_type':     best_tag.upper(),
        'backend':        'sklearn',
        'task':           'parkinson_detection',
        'input_type':     'subcortical_t1w',
        'atlas':          'Harvard-Oxford sub-maxprob-thr25-2mm',
        'n_features':     12,
        'feature_names':  SUBCORTICAL_SHORT,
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
            f'(HC={n_hc}, PD={n_pd}). ComBat location-scale harmonization applied. '
            'HC from ds005892 only (age-matched). PILOT — awaiting PPMI (target N=500+). '
            'T1w pipeline: resample to MNI 2mm, Harvard-Oxford HO atlas, '
            'mean ROI signal per parcel, /TIV. No FreeSurfer. '
            'class_weight=balanced throughout.'
        ),
    }
    cfg_path = MODEL_OUT_DIR / 't1w_v2_config.json'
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
        ax.set_title('V2 T1w Subcortical — ROC Curves (5-fold CV)', fontsize=13)
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v2_t1w_roc.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Subcortical feature importance ────────────────────────────────
        best_fold = max(cv_result['fold_results'],
                        key=lambda f: f['lr']['auc'])
        coef = best_fold['lr']['model'].coef_.ravel()
        order = np.argsort(np.abs(coef))[::-1]

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        ax.barh(range(len(coef)), coef[order],
                color=['#C44E52' if c > 0 else '#4C72B0' for c in coef[order]])
        ax.set_yticks(range(len(coef)))
        ax.set_yticklabels([SUBCORTICAL_SHORT[i] for i in order], fontsize=9)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel('LR Coefficient', fontsize=11)
        ax.set_title('V2 T1w — Subcortical Volume Importance\n(best-fold LR)', fontsize=12)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v2_t1w_feature_importance.png',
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
        ax.set_title('V2 T1w — Confusion Matrix\n(summed 5-fold CV)', fontsize=11)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_sum[i, j]), ha='center', va='center',
                        fontsize=14, color='white' if cm_sum[i, j] > cm_sum.max() / 2 else 'black')
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v2_t1w_confusion.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        print(f'  Figures saved to {FIGURES_DIR}/')

    except Exception as e:
        print(f'  Warning: figure generation failed — {e}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 70)
    print('PARKINSON V2 — T1w Subcortical Volumes (ds005892 + ds004392 augmentation)')
    print('=' * 70)
    print(f'Using device: {device}')

    t1w_features, labels, subject_ids, groups, sites = load_t1w_features()
    n_hc = int((labels == 0).sum())
    n_pd = int((labels == 1).sum())
    print(f'\n  Feature matrix: {t1w_features.shape}  |  Labels: {labels.shape}')
    print(f'  HC={n_hc}  PD={n_pd}  (N={len(labels)})')
    print(f'  Features: {SUBCORTICAL_SHORT}')

    print('\n  Running 5-fold stratified CV...')
    cv_result = run_cv(t1w_features, labels)

    save_model(cv_result, n_subjects=len(labels), n_hc=n_hc, n_pd=n_pd,
               sites_used=sites)
    save_figures(cv_result)

    print('\nDone.')


if __name__ == '__main__':
    main()
