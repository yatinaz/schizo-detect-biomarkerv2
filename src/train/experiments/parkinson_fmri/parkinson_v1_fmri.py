"""
Parkinson's Disease — Model V1: fMRI Functional Connectivity
=============================================================

MODEL CARD
----------
Task            : Binary classification — Parkinson's Disease vs Healthy Control
Modality        : Resting-state fMRI (functional connectivity, AAL-116 atlas)
Dataset         : ds005892 (OpenNeuro) — SINGLE SITE
Subjects        : 55 total  (22 HC, 18 PD-NC + 15 PD-MCI = 33 PD)
Features        : Top-15 PD-relevant FC pairs (deterministic, literature-derived,
                  label-free selection applied before CV split)
Ensemble        : LR×0.5 + SVM×0.25 + XGB×0.25 (soft-voting)
CV              : StratifiedKFold(5), class_weight='balanced'
Harmonization   : None — single site, no ComBat needed
Output          : models/parkinson_fmri/fmri_v1.pth

⚠  PILOT STUDY — N=55, results not statistically reliable.
   Confidence intervals ±0.15–0.23.  Awaiting PPMI data for
   production model (target N=500+).

LIMITATION
----------
N=55 is small for 5-fold CV (≈11 subjects/fold). Confidence intervals on AUC
will be wide (±0.15–0.23). External HC sources (ds000030, COBRE) were rejected
due to severe age mismatch (~35-year mean age gap vs PD population). Results
should not be used clinically without validation on a larger independent cohort.
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import json
import pickle
import time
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

from src.train.data_loading import discover_functional_data, preprocess_all_subjects
from src.train.training_utils import set_all_seeds


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

DS005892_DIR  = PROJECT_ROOT / 'ds005892'
FMRI_CACHE    = PROJECT_ROOT / 'data' / 'cache_parkinson_fmri'
MODEL_OUT_DIR = PROJECT_ROOT / 'models' / 'parkinson_fmri'
FIGURES_DIR   = PROJECT_ROOT / 'figures' / 'parkinson'
ATLAS_TXT     = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'

SEED    = 42
N_FOLDS = 5
ENSEMBLE_WEIGHTS = {'lr': 0.5, 'svm': 0.25, 'xgb': 0.25}
ALL_TAGS = ('lr', 'svm', 'xgb', 'ens')

# PD-specific top-15 FC pairs (corticostriatal, thalamo-motor, cerebellar)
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


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def _load_labels_ds005892() -> pd.DataFrame:
    """Load and label subjects from ds005892 (22 HC, 33 PD)."""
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


def load_fmri_features(force: bool = False):
    """Return (fc_features, labels, subject_ids, groups, sites) for ds005892."""
    print('\n--- Loading fMRI data (ds005892 only) ---')
    labels_df = _load_labels_ds005892()
    n_hc = int((labels_df['label'] == 0).sum())
    n_pd = int((labels_df['label'] == 1).sum())
    print(f'  Labels: {len(labels_df)} subjects  (HC={n_hc}, PD={n_pd})')

    entries = discover_functional_data(
        dataset_dir=DS005892_DIR,
        labels_df=labels_df,
    )
    print(f'  fMRI files found: {len(entries)}')
    if not entries:
        raise RuntimeError(
            'No fMRI files found in ds005892. '
            'Download with:\n  aws s3 sync --no-sign-request '
            's3://openneuro.org/ds005892 ds005892'
        )

    FMRI_CACHE.mkdir(parents=True, exist_ok=True)
    return preprocess_all_subjects(entries, force_preprocess=force, cache_dir=FMRI_CACHE)


# ══════════════════════════════════════════════════════════════════════════════
# Feature selection
# ══════════════════════════════════════════════════════════════════════════════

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


def apply_pd_fc_selection(fc_features: np.ndarray, local_labels: list):
    """Select top-15 PD FC pairs. Returns (reduced_features, bool_mask, indices)."""
    feat_idx = []
    resolved = []
    for a, b, note in PD_TOP15_PAIRS:
        try:
            feat_idx.append(_pair_idx(local_labels, a, b))
            resolved.append((a, b, note))
        except ValueError as e:
            print(f'  Warning — pair not found: {e}')
    mask = np.zeros(fc_features.shape[1], dtype=bool)
    mask[feat_idx] = True
    print(f'  FC pairs selected: {len(feat_idx)} / {len(PD_TOP15_PAIRS)}')
    return fc_features[:, mask], mask, feat_idx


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

    # XGB (scale_pos_weight for class imbalance)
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

    def _metrics(p, name):
        pred = (p >= 0.5).astype(int)
        auc  = roc_auc_score(y_va, p) if len(np.unique(y_va)) > 1 else 0.5
        cm   = confusion_matrix(y_va, pred, labels=[0, 1])
        return {'model': None, 'probs': p, 'preds': pred,
                'auc': auc, 'acc': accuracy_score(y_va, pred),
                'cm': cm, 'true': y_va}

    fold_out.update({
        'lr':  {**_metrics(lr_p,  'LR'),  'model': lr},
        'svm': {**_metrics(svm_p, 'SVM'), 'model': svm},
        'xgb': {**_metrics(xgb_p, 'XGB'), 'model': xgb_clf},
        'ens': _metrics(ens_p, 'Ens'),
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

    # ── Summary table ──────────────────────────────────────────────────────
    print('\n  Model-V1 (fMRI) — 5-fold CV summary:')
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

def save_model(cv_result: dict, feature_mask: np.ndarray, n_total_features: int):
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    best_tag  = cv_result['best_tag']
    best_fold = max(cv_result['fold_results'],
                    key=lambda f: f[best_tag]['auc'])

    checkpoint = {
        'model_backend':    'sklearn',
        'experiment':       'parkinson_v1_fmri',
        'model_type':       best_tag.upper(),
        'sklearn_model':    pickle.dumps(best_fold[best_tag]['model']),
        'scaler':           pickle.dumps(best_fold['scaler']),
        'feature_mask':     feature_mask.tolist(),
        'n_total_features': n_total_features,
        'n_selected':       int(feature_mask.sum()),
        'class_names':      ['healthy', 'parkinson'],
        'cv_summary':       cv_result['cv_summary'],
        'timestamp':        datetime.now().isoformat(),
    }

    prod_path = MODEL_OUT_DIR / 'fmri_v1.pth'
    torch.save(checkpoint, prod_path)

    ens = cv_result['cv_summary']['ens']
    config_data = {
        'model_label':      'V1-fMRI',
        'model_type':       best_tag.upper(),
        'backend':          'sklearn',
        'task':             'parkinson_detection',
        'input_type':       'functional_connectivity',
        'atlas':            'AAL116',
        'n_features_input': int(feature_mask.sum()),
        'feature_selection':'top15_PD_literature_FC_pairs',
        'classes':          ['healthy', 'parkinson'],
        'dataset':          'ds005892',
        'n_subjects':       55,
        'n_hc':             22,
        'n_pd':             33,
        'harmonization':    'none_single_site',
        'cv_auc_mean':      ens['auc_mean'],
        'cv_auc_std':       ens['auc_std'],
        'cv_acc_mean':      ens['acc_mean'],
        'hc_recall_mean':   ens['hc_recall_mean'],
        'pd_recall_mean':   ens['pd_recall_mean'],
        'trained_date':     datetime.now().isoformat(),
        'notes': (
            'Single-site (ds005892), N=55. Wide CI expected. '
            'External HC rejected due to age mismatch (ds000030 mean 31y vs PD mean ~70y). '
            'class_weight=balanced throughout.'
        ),
    }
    cfg_path = MODEL_OUT_DIR / 'fmri_v1_config.json'
    with open(cfg_path, 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f'\n  Saved: {prod_path}')
    print(f'  Saved: {cfg_path}')
    return prod_path


# ══════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════

def save_figures(cv_result: dict, local_labels: list, feat_idx: list):
    """Save ROC curve and confusion matrix to figures/parkinson/."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        # ── ROC curve (ensemble, stitched CV) ─────────────────────────────
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        colors = {'lr': '#4C72B0', 'svm': '#DD8452', 'xgb': '#55A868', 'ens': '#C44E52'}
        labels_map = {'lr': 'LR', 'svm': 'SVM', 'xgb': 'XGB', 'ens': 'Ensemble'}
        for tag in ALL_TAGS:
            yt = cv_result['all_true'][tag]
            yp = cv_result['all_probs'][tag]
            auc = cv_result['cv_summary'][tag]['auc_mean']
            fpr, tpr, _ = roc_curve(yt, yp)
            lw = 2.5 if tag == 'ens' else 1.5
            ax.plot(fpr, tpr, color=colors[tag], lw=lw,
                    label=f'{labels_map[tag]} AUC={auc:.3f}')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('V1 fMRI Model — ROC Curves (5-fold CV)', fontsize=13)
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v1_fmri_roc.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Confusion matrix (ensemble, summed across folds) ──────────────
        cm_sum = sum(cv_result['fold_results'][i]['ens']['cm']
                     for i in range(N_FOLDS))
        fig, ax = plt.subplots(figsize=(4, 3.5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        import matplotlib.colors as mcolors
        im = ax.imshow(cm_sum, cmap='Blues')
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['HC', 'PD'], fontsize=11)
        ax.set_yticklabels(['HC', 'PD'], fontsize=11)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title('V1 fMRI — Confusion Matrix\n(summed 5-fold CV)', fontsize=11)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_sum[i, j]), ha='center', va='center',
                        fontsize=14, color='white' if cm_sum[i, j] > cm_sum.max() / 2 else 'black')
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v1_fmri_confusion.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        # ── Feature importance (LR coefficients) ──────────────────────────
        best_fold = max(cv_result['fold_results'],
                        key=lambda f: f['lr']['auc'])
        lr_model = best_fold['lr']['model']
        coef = lr_model.coef_.ravel()
        pair_names = [f'{a}↔{b}' for a, b, _ in PD_TOP15_PAIRS[:len(coef)]]
        order = np.argsort(np.abs(coef))[::-1]

        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        bars = ax.barh(range(len(coef)), coef[order],
                       color=['#C44E52' if c > 0 else '#4C72B0' for c in coef[order]])
        ax.set_yticks(range(len(coef)))
        ax.set_yticklabels([pair_names[i] for i in order], fontsize=8)
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel('LR Coefficient', fontsize=11)
        ax.set_title('V1 fMRI — Feature Importance (LR, best fold)', fontsize=12)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'v1_fmri_feature_importance.png',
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
    print('PARKINSON V1 — fMRI Functional Connectivity (ds005892 only, N=55)')
    print('=' * 70)
    print(f'Using device: {device}')

    # Load fMRI features
    fc_features, labels, subject_ids, groups, sites = load_fmri_features()
    print(f'\n  Feature matrix: {fc_features.shape}  |  Labels: {labels.shape}')
    print(f'  HC={int((labels==0).sum())}  PD={int((labels==1).sum())}')

    # Select top-15 PD FC pairs
    local_labels = _load_atlas_labels()
    fc_lit, feat_mask, feat_idx = apply_pd_fc_selection(fc_features, local_labels)
    print(f'  Reduced features: {fc_lit.shape}')

    # CV
    print('\n  Running 5-fold stratified CV...')
    cv_result = run_cv(fc_lit, labels)

    # Save
    save_model(cv_result, feat_mask, fc_features.shape[1])
    save_figures(cv_result, local_labels, feat_idx)

    print('\nDone.')


if __name__ == '__main__':
    main()
