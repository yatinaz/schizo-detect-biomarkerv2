"""
Schizophrenia fMRI — v2.1 (High-Dim / Small-N Fix)
====================================================

Problem with v3 (and all MLP-based experiments)
------------------------------------------------
n=71 subjects, ~2110 features after literature selection → 30:1 ratio.
MLP over-fits noise.  45.5% accuracy < 64.7% majority-class baseline
(model effectively learned to predict the minority class incorrectly).

Root causes diagnosed
---------------------
1. Too many features for too few subjects → high-dim curse
2. MLP needs far more data than SVM/LR to generalise
3. Feature selection (if run globally) leaks val statistics into the model
4. Class weights possibly not reaching the loss function

This experiment
---------------
Step 1 — Diagnostics:
  - Print n_subjects, n_features, class distribution
  - Print actual class_weight values to confirm they reach the loss

Step 2 — Two-stage feature reduction (all fit inside each CV fold):
  a. ANOVA (f_classif) SelectKBest → top 50-100 features
  b. PCA(n_components=50) if features still > 100

Step 3 — Model comparison inside 5-fold stratified CV:
  A. SVM (RBF kernel)          ← preferred for high-dim small-N
  B. Logistic Regression + ElasticNet
  C. Shallow MLP [64, 32]      ← only if the above fail
  Pick whichever gives best 5-fold CV AUC.

Step 4 — Sanity checks:
  - Feature selection fit INSIDE each fold (no leakage)
  - PCA fit INSIDE each fold
  - StandardScaler fit INSIDE each fold
  - Report: per-class accuracy (HC / SZ separately), AUC, CM

Step 5 — Save best model with suffix v2.1.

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
from datetime import datetime

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError with emoji)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix, accuracy_score
)
from torch.utils.data import TensorDataset, DataLoader

from src.train.data_loading import (
    load_dataset_labels,
    discover_functional_data,
    preprocess_all_subjects,
    load_preprocessed_cache,
)
from src.train.training_utils import set_all_seeds, compute_class_weights
from src.train.components.feature_selectors import ROIImportanceAnalyzer
from src.models.fc_mlp import FCMLP


# ---------------------------------------------------------------------------
# Cache probe — checked before touching any dataset directory
# ---------------------------------------------------------------------------
# All paths where v1/v2/v3 may have written preprocessed_fc_features.npz
_CACHE_SEARCH_PATHS = [
    PROJECT_ROOT / "data" / "cache",
    PROJECT_ROOT.parent / "data" / "cache",          # one level up
    PROJECT_ROOT.parent.parent / "data" / "cache",   # two levels up (download root)
    Path.home() / "schizo_cache",                    # explicit user cache
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ANOVA_TOP_K = 75       # features kept by ANOVA inside each fold
PCA_COMPONENTS = 50    # applied only if n_features > 100 after ANOVA
N_FOLDS = 5
SEED = 42


# ---------------------------------------------------------------------------
# Shallow MLP (Option C)
# ---------------------------------------------------------------------------

def _build_shallow_mlp(input_dim: int, n_classes: int = 2) -> FCMLP:
    return FCMLP(
        input_dim=input_dim,
        hidden_dims=[64, 32],
        n_classes=n_classes,
        dropout=0.5,
    )


def _train_shallow_mlp(X_tr: np.ndarray, y_tr: np.ndarray,
                        X_va: np.ndarray, y_va: np.ndarray,
                        device: str = 'cpu',
                        epochs: int = 80, patience: int = 15,
                        lr: float = 1e-4):
    """Train shallow MLP with weighted cross-entropy + early stopping."""
    set_all_seeds(SEED)
    model = _build_shallow_mlp(X_tr.shape[1]).to(device)

    # ── Verify class_weights reach the loss (Step 1 diagnostic) ──────────
    class_weights = compute_class_weights(y_tr)
    print(f"    [MLP] class_weights passed to loss: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=8
    )

    tr_ds = TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr))
    va_ds = TensorDataset(torch.FloatTensor(X_va), torch.LongTensor(y_va))
    tr_dl = DataLoader(tr_ds, batch_size=8, shuffle=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=8, shuffle=False)

    best_val_loss = float('inf')
    best_state = None
    no_improve = 0

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item()
        val_loss /= len(va_dl)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model


def _eval_mlp(model, X: np.ndarray, y: np.ndarray, device: str = 'cpu'):
    ds = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
    dl = DataLoader(ds, batch_size=len(X), shuffle=False)
    model.eval()
    with torch.no_grad():
        for xb, _ in dl:
            probs = F.softmax(model(xb.to(device)), dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)
    probs_pos = probs[:, 1]
    auc = roc_auc_score(y, probs_pos) if len(np.unique(y)) > 1 else 0.5
    return preds, probs_pos, auc


# ---------------------------------------------------------------------------
# Per-fold pipeline
# ---------------------------------------------------------------------------

def _run_one_fold(X_tr: np.ndarray, y_tr: np.ndarray,
                  X_va: np.ndarray, y_va: np.ndarray,
                  fold_i: int, device: str) -> dict:
    """
    Full per-fold pipeline (all transforms fit on X_tr only).
    Returns metrics dict for SVM, LR, and shallow MLP.
    """
    set_all_seeds(SEED + fold_i)

    # ── Stage A: ANOVA feature selection ──────────────────────────────────
    k = min(ANOVA_TOP_K, X_tr.shape[1])
    selector = SelectKBest(f_classif, k=k)
    X_tr_a = selector.fit_transform(X_tr, y_tr)
    X_va_a = selector.transform(X_va)
    anova_mask = selector.get_support()

    # ── Stage B: optional PCA ─────────────────────────────────────────────
    pca = None
    if X_tr_a.shape[1] > 100:
        n_comp = min(PCA_COMPONENTS, X_tr_a.shape[0] - 1, X_tr_a.shape[1])
        pca = PCA(n_components=n_comp, random_state=SEED)
        X_tr_a = pca.fit_transform(X_tr_a)
        X_va_a = pca.transform(X_va_a)

    # ── Stage C: StandardScaler ───────────────────────────────────────────
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_a)
    X_va_s = scaler.transform(X_va_a)

    print(f"    Fold {fold_i+1}: "
          f"n_train={len(X_tr_s)}, n_val={len(X_va_s)}, "
          f"n_features={X_tr_s.shape[1]} "
          f"(ANOVA: {k}, PCA: {'yes' if pca else 'no'})")

    fold_out = {
        'anova_mask': anova_mask,
        'pca': pca,
        'scaler': scaler,
    }

    # ── Model A: SVM (RBF) ────────────────────────────────────────────────
    svm = SVC(kernel='rbf', C=1.0, gamma='scale',
              class_weight='balanced',   # handles imbalance
              probability=True, random_state=SEED)
    svm.fit(X_tr_s, y_tr)
    svm_preds = svm.predict(X_va_s)
    svm_probs = svm.predict_proba(X_va_s)[:, 1]
    svm_auc = roc_auc_score(y_va, svm_probs) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['svm'] = {
        'model': svm,
        'acc': accuracy_score(y_va, svm_preds),
        'auc': svm_auc,
        'preds': svm_preds,
        'probs': svm_probs,
        'cm': confusion_matrix(y_va, svm_preds, labels=[0, 1]),
    }

    # ── Model B: LR + ElasticNet with inner GridSearchCV ─────────────────
    _lr_base = LogisticRegression(
        penalty='elasticnet', solver='saga',
        max_iter=2000, class_weight='balanced',
        random_state=SEED,
    )
    _lr_grid = {
        'C':        [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        'l1_ratio': [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    _inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    _lr_search = GridSearchCV(
        _lr_base, _lr_grid, cv=_inner_cv,
        scoring='roc_auc', refit=True, n_jobs=-1,
    )
    _lr_search.fit(X_tr_s, y_tr)
    lr = _lr_search.best_estimator_
    lr_best_params = _lr_search.best_params_
    print(f"    [LR] best params: C={lr_best_params['C']}, "
          f"l1_ratio={lr_best_params['l1_ratio']}  "
          f"(inner CV AUC={_lr_search.best_score_:.3f})")
    lr_preds = lr.predict(X_va_s)
    lr_probs = lr.predict_proba(X_va_s)[:, 1]
    lr_auc = roc_auc_score(y_va, lr_probs) if len(np.unique(y_va)) > 1 else 0.5
    fold_out['lr'] = {
        'model': lr,
        'best_params': lr_best_params,
        'acc': accuracy_score(y_va, lr_preds),
        'auc': lr_auc,
        'preds': lr_preds,
        'probs': lr_probs,
        'cm': confusion_matrix(y_va, lr_preds, labels=[0, 1]),
    }

    # ── Model C: Shallow MLP ──────────────────────────────────────────────
    mlp = _train_shallow_mlp(X_tr_s, y_tr, X_va_s, y_va, device=device)
    mlp_preds, mlp_probs, mlp_auc = _eval_mlp(mlp, X_va_s, y_va, device)
    fold_out['mlp'] = {
        'model': mlp,
        'acc': accuracy_score(y_va, mlp_preds),
        'auc': mlp_auc,
        'preds': mlp_preds,
        'probs': mlp_probs,
        'cm': confusion_matrix(y_va, mlp_preds, labels=[0, 1]),
    }

    return fold_out


# ---------------------------------------------------------------------------
# Main experiment class
# ---------------------------------------------------------------------------

class V4SVMLRExperiment:
    """
    V4: SVM / LR / Shallow-MLP with in-fold ANOVA + PCA feature reduction.
    Fixes the 45.5% accuracy / 0.571 AUC from v3 MLP.
    """

    def __init__(self, config: dict):
        self.config = config

    # ── Data loading ───────────────────────────────────────────────────────

    def load_data(self):
        """
        Load preprocessed FC features.

        Strategy (in order):
          1. Check all known cache paths for preprocessed_fc_features.npz
             that were written by v1/v2/v3 training runs.
          2. If a valid cache is found, load it directly — dataset dir
             is NOT required.
          3. Fall back to raw BIDS preprocessing only if no cache exists
             and the dataset directory is present.

        This means v4 can run immediately after v2/v3 without needing
        the raw NIfTI dataset to be present.
        """
        # ── Step 1: probe all known cache locations ────────────────────────
        extra_dirs = self.config.get('dataset', {}).get('cache_search_dirs', [])
        search_paths = _CACHE_SEARCH_PATHS + [Path(p) for p in extra_dirs]

        # Also honour an explicit cache_dir in config
        explicit_cache = self.config.get('dataset', {}).get('cache_dir')
        if explicit_cache:
            search_paths = [Path(explicit_cache)] + search_paths

        for cache_dir in search_paths:
            cached = load_preprocessed_cache(cache_dir)
            if cached is not None:
                print(f"  ✓ Cache found: {cache_dir}")
                print(f"    Subjects: {cached['n_subjects']}, "
                      f"Features: {cached['fc_features'].shape[1]}, "
                      f"Saved: {cached['timestamp']}")
                return (
                    cached['fc_features'],
                    cached['labels'],
                    cached['subject_ids'],
                    cached['groups'],
                    cached.get('sites', [''] * cached['n_subjects']),
                )

        # ── Step 2: no cache — try raw dataset ────────────────────────────
        data_dir = Path(
            self.config.get('dataset', {}).get(
                'data_dir', PROJECT_ROOT / "ds004302-1.0.1"
            )
        )

        if not data_dir.exists():
            searched = '\n    '.join(str(p) for p in search_paths)
            raise FileNotFoundError(
                f"\n\nCould not find preprocessed FC features OR raw dataset.\n\n"
                f"Cache locations searched (none had preprocessed_fc_features.npz):\n"
                f"    {searched}\n\n"
                f"Raw dataset expected at:\n"
                f"    {data_dir}\n\n"
                f"To fix, do ONE of:\n"
                f"  A) Run v3 first to build the cache:\n"
                f"       python scripts/run_experiment.py --experiment v3_kfold_cv\n"
                f"  B) Place cache files at:\n"
                f"       {PROJECT_ROOT / 'data' / 'cache' / 'preprocessed_fc_features.npz'}\n"
                f"       {PROJECT_ROOT / 'data' / 'cache' / 'preprocessing_metadata.json'}\n"
                f"  C) Download the dataset:\n"
                f"       bash scripts/ds004302-1.0.1.sh\n"
                f"  D) Set explicit cache_dir in config:\n"
                f"       config['dataset']['cache_dir'] = '/path/to/cache'\n"
            )

        print(f"  No cache found — preprocessing raw dataset at {data_dir}")
        labels_df = load_dataset_labels(data_dir)
        entries = discover_functional_data(data_dir, labels_df)
        cache_dir = Path(
            self.config.get('dataset', {}).get(
                'cache_dir', str(PROJECT_ROOT / "data" / "cache")
            )
        )
        fc_features, labels, subject_ids, groups, sites = preprocess_all_subjects(
            entries,
            force_preprocess=False,
            cache_dir=cache_dir,
        )
        return fc_features, labels, subject_ids, groups, sites

    # ── Literature feature selection (safe before split — deterministic) ───

    def apply_literature_selection(self, fc_features: np.ndarray):
        """
        Select the 15 most-cited schizophrenia FC pairs from meta-analyses.

        Sources: Anticevic et al. 2014 (thalamo-cortical), Pettersson-Yeo
        et al. 2011 (fronto-temporal), Lynall et al. 2010 (ACC/DMN),
        Karbasforoushan & Woodward 2012 (review), Rotarska-Jagiela et al.
        2010 (hippo-PFC), Salvador et al. 2010 (bilateral STG),
        Palaniyappan & Liddle 2012 (insula-ACC salience network).
        """
        # ── Load local AAL labels ──────────────────────────────────────────
        _atlas_txt = PROJECT_ROOT / "atlas_data" / "aal_SPM12" / "aal" / "ROI_MNI_V4.txt"
        rows = []
        with open(_atlas_txt, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    rows.append((int(parts[2]), parts[1]))
        rows.sort(key=lambda x: x[0])
        local_labels = [name for _, name in rows]
        n_rois = len(local_labels)

        # ── Top 15 specific ROI pairs ──────────────────────────────────────
        # Format: (roi_a, roi_b, citation_note)
        TOP15_PAIRS = [
            # DMN / prefrontal dysconnection
            ('Frontal_Sup_L',  'Frontal_Sup_R',   'bilateral DLPFC hypoconnectivity'),
            ('Cingulum_Ant_L', 'Cingulum_Ant_R',  'bilateral ACC / DMN hub'),
            ('Cingulum_Ant_L', 'Frontal_Mid_L',   'ACC-DLPFC left (cognitive control)'),
            ('Cingulum_Ant_R', 'Frontal_Mid_R',   'ACC-DLPFC right'),
            # Thalamo-cortical (most replicated across studies)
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
            # Bilateral STG — language lateralisation / hallucinations
            ('Temporal_Sup_L', 'Temporal_Sup_R',  'bilateral STG'),
        ]

        def _pair_idx(name_a, name_b):
            i = local_labels.index(name_a)
            j = local_labels.index(name_b)
            if i > j:
                i, j = j, i
            # flat upper-triangle index for 116x116 matrix
            return i * n_rois - i * (i + 1) // 2 + j - i - 1

        feature_indices = []
        resolved_pairs = []
        for a, b, note in TOP15_PAIRS:
            try:
                feature_indices.append(_pair_idx(a, b))
                resolved_pairs.append((a, b, note))
            except ValueError as exc:
                print(f"  Warning: ROI not found — {exc}")

        print(f"  Top-15 FC pairs selected ({len(feature_indices)} features):")
        for a, b, note in resolved_pairs:
            print(f"    {a} — {b}  [{note}]")

        lit_mask = np.zeros(fc_features.shape[1], dtype=bool)
        lit_mask[feature_indices] = True
        fc_lit = fc_features[:, lit_mask]
        return fc_lit, lit_mask

    # ── Full run ───────────────────────────────────────────────────────────

    def run(self) -> dict:
        MAJORITY_BASELINE = 0.0

        print(f"\n{'='*70}")
        print("SCHIZOPHRENIA v2.2 — SVM/LR(tuned)/Shallow-MLP | Top-15 FC pairs")
        print(f"{'='*70}\n")

        # ── Step 1: Load + diagnostics ─────────────────────────────────────
        print("Step 1: Loading data + diagnostics…")
        print("-" * 60)
        fc_features, labels, subject_ids, groups, sites = self.load_data()

        n_subj, n_feat_raw = fc_features.shape
        classes, counts = np.unique(labels, return_counts=True)
        class_dist = dict(zip(classes.tolist(), counts.tolist()))
        MAJORITY_BASELINE = float(max(counts) / n_subj)

        print(f"  n_subjects   : {n_subj}")
        print(f"  n_features   : {n_feat_raw}")
        print(f"  class dist   : {class_dist}  (0=HC, 1=SZ)")
        print(f"  Majority-class baseline: {MAJORITY_BASELINE:.3f} "
              f"({int(100*MAJORITY_BASELINE)}%)")
        print(f"  feature/subject ratio: {n_feat_raw/n_subj:.0f}:1  "
              f"← primary overfitting driver")

        # Verify class_weights (print actual values so they're visible)
        cw = compute_class_weights(labels)
        print(f"\n  class_weights (HC=0, SZ=1): {[round(float(w), 4) for w in cw]}")
        print("  ✓ class_weights will be passed to CrossEntropyLoss in Shallow MLP")

        # ── Step 2: Top-15 literature FC pairs (extreme dim reduction) ────────
        print("\nStep 2: Top-15 cited schizophrenia FC pairs (extreme dim reduction)…")
        print("-" * 60)
        fc_lit, lit_mask = self.apply_literature_selection(fc_features)
        print(f"  Features: {n_feat_raw} → {fc_lit.shape[1]} "
              f"(top-15 literature FC pairs)")

        # ── Step 3: 5-fold CV with in-fold transforms ──────────────────────
        print("\nStep 3: 5-fold stratified CV (in-fold scaling; ANOVA/PCA bypassed at 15 features)…")
        print("-" * 60)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        fold_results = []  # list of _run_one_fold outputs
        agg = {
            'svm':  {'acc': [], 'auc': [], 'hc_rec': [], 'sz_rec': [], 'cms': []},
            'lr':   {'acc': [], 'auc': [], 'hc_rec': [], 'sz_rec': [], 'cms': []},
            'mlp':  {'acc': [], 'auc': [], 'hc_rec': [], 'sz_rec': [], 'cms': []},
        }

        for fold_i, (tr_idx, va_idx) in enumerate(skf.split(fc_lit, labels)):
            print(f"\n  --- Fold {fold_i+1}/{N_FOLDS} ---")
            X_tr, X_va = fc_lit[tr_idx], fc_lit[va_idx]
            y_tr, y_va = labels[tr_idx], labels[va_idx]

            # ── SANITY CHECK: test set never used for selection ────────────
            # X_va is passed in raw form; selector/scaler fitted on X_tr only
            fold_out = _run_one_fold(X_tr, y_tr, X_va, y_va, fold_i, device)
            fold_results.append(fold_out)

            for tag in ('svm', 'lr', 'mlp'):
                cm = fold_out[tag]['cm']
                hc_rec = cm[0, 0] / max(cm[0].sum(), 1)
                sz_rec = cm[1, 1] / max(cm[1].sum(), 1)
                agg[tag]['acc'].append(fold_out[tag]['acc'])
                agg[tag]['auc'].append(fold_out[tag]['auc'])
                agg[tag]['hc_rec'].append(hc_rec)
                agg[tag]['sz_rec'].append(sz_rec)
                agg[tag]['cms'].append(cm)

            print(f"    {'Model':<5}  {'Acc':>6}  {'AUC':>6}  {'HC-rec':>7}  {'SZ-rec':>7}")
            for tag in ('svm', 'lr', 'mlp'):
                cm = fold_out[tag]['cm']
                print(f"    {tag.upper():<5}  "
                      f"{fold_out[tag]['acc']:>6.3f}  "
                      f"{fold_out[tag]['auc']:>6.3f}  "
                      f"{agg[tag]['hc_rec'][-1]:>7.3f}  "
                      f"{agg[tag]['sz_rec'][-1]:>7.3f}")

        # ── Aggregate results ──────────────────────────────────────────────
        print(f"\n{'='*70}")
        print(f"CROSS-VALIDATION SUMMARY  ({N_FOLDS}-fold)")
        print(f"{'='*70}")
        print(f"  {'Model':<5}  {'Acc±std':>12}  {'AUC±std':>12}  {'HC-rec':>7}  {'SZ-rec':>7}")
        print(f"  {'─'*55}")

        for tag in ('svm', 'lr', 'mlp'):
            r = agg[tag]
            print(f"  {tag.upper():<5}  "
                  f"{np.mean(r['acc']):>6.3f}±{np.std(r['acc']):.3f}  "
                  f"{np.mean(r['auc']):>6.3f}±{np.std(r['auc']):.3f}  "
                  f"{np.mean(r['hc_rec']):>7.3f}  "
                  f"{np.mean(r['sz_rec']):>7.3f}")

        print(f"\n  Majority-class baseline : {MAJORITY_BASELINE:.3f}")

        # LR tuning summary across folds
        print(f"\n  LR GridSearchCV best params per fold:")
        from collections import Counter
        all_c      = [fr['lr']['best_params']['C']        for fr in fold_results]
        all_l1     = [fr['lr']['best_params']['l1_ratio'] for fr in fold_results]
        for fi, (c, l) in enumerate(zip(all_c, all_l1)):
            print(f"    Fold {fi+1}: C={c}, l1_ratio={l}")
        c_mode  = Counter(all_c).most_common(1)[0][0]
        l1_mode = Counter(all_l1).most_common(1)[0][0]
        print(f"  Most-selected: C={c_mode}, l1_ratio={l1_mode}")

        # Aggregated CMs
        for tag in ('svm', 'lr', 'mlp'):
            agg_cm = np.sum(agg[tag]['cms'], axis=0)
            print(f"\n  Aggregated CM ({tag.upper()}, all folds):")
            print(f"             Pred HC  Pred SZ")
            print(f"  True HC     {agg_cm[0,0]:5d}    {agg_cm[0,1]:5d}")
            print(f"  True SZ     {agg_cm[1,0]:5d}    {agg_cm[1,1]:5d}")

        # Pick best by mean AUC
        best_tag = max(('svm', 'lr', 'mlp'), key=lambda t: np.mean(agg[t]['auc']))
        best_mean_auc = float(np.mean(agg[best_tag]['auc']))
        best_mean_acc = float(np.mean(agg[best_tag]['acc']))

        print(f"\n  Best model: {best_tag.upper()} (mean AUC={best_mean_auc:.3f})")

        if best_mean_acc < MAJORITY_BASELINE:
            print(f"\n  ⚠ WARNING: {best_tag.upper()} accuracy {best_mean_acc:.3f} "
                  f"still below majority baseline {MAJORITY_BASELINE:.3f}.")
            print("  Consider: more data, stronger regularisation, or simpler features.")

        # ── Step 4: Identify best fold + save ─────────────────────────────
        best_fold_i = int(np.argmax(agg[best_tag]['auc']))
        best_fold = fold_results[best_fold_i]

        print(f"\nStep 4: Saving best fold ({best_fold_i+1}) model…")
        print("-" * 60)

        self._save_model(
            best_fold=best_fold,
            best_tag=best_tag,
            lit_mask=lit_mask,
            cv_summary={t: {
                'acc_mean': float(np.mean(agg[t]['acc'])),
                'acc_std':  float(np.std(agg[t]['acc'])),
                'auc_mean': float(np.mean(agg[t]['auc'])),
                'auc_std':  float(np.std(agg[t]['auc'])),
                'hc_recall_mean': float(np.mean(agg[t]['hc_rec'])),
                'sz_recall_mean': float(np.mean(agg[t]['sz_rec'])),
            } for t in ('svm', 'lr', 'mlp')},
            majority_baseline=MAJORITY_BASELINE,
        )

        print(f"\n{'='*70}")
        print("EXPERIMENT COMPLETE")
        print(f"{'='*70}\n")

        return {
            'best_model': best_tag,
            'best_fold': best_fold_i,
            'mean_acc': best_mean_acc,
            'mean_auc': best_mean_auc,
            'majority_baseline': MAJORITY_BASELINE,
            'cv_summary': {t: {
                'acc_mean': float(np.mean(agg[t]['acc'])),
                'auc_mean': float(np.mean(agg[t]['auc'])),
            } for t in ('svm', 'lr', 'mlp')},
        }

    # ── Save ───────────────────────────────────────────────────────────────

    def _save_model(self, best_fold: dict, best_tag: str,
                    lit_mask: np.ndarray, cv_summary: dict,
                    majority_baseline: float):
        """
        Save best fold's transforms + model in FCMLPInference-compatible format.

        Two-stage feature selection stored in checkpoint:
          feature_mask  → literature mask (6670 → ~2110 features)
          second_mask   → ANOVA mask (applied to literature-reduced features)
          scaler        → StandardScaler fitted on that fold's training data
          pca           → PCA (if used), else None

        If best model is MLP (PyTorch), saves using pytorch backend format.
        """
        timestamp = int(time.time())
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(exist_ok=True)

        anova_mask = best_fold['anova_mask']
        scaler = best_fold['scaler']
        pca = best_fold['pca']
        model = best_fold[best_tag]['model']

        acc = cv_summary[best_tag]['acc_mean']
        auc = cv_summary[best_tag]['auc_mean']

        # ── Sklearn backend (SVM or LR) ────────────────────────────────────
        if best_tag in ('svm', 'lr'):
            checkpoint = {
                'model_backend': 'sklearn',
                'model_type': best_tag.upper(),
                'sklearn_model': pickle.dumps(model),
                'scaler': pickle.dumps(scaler),
                'pca': pickle.dumps(pca) if pca is not None else None,
                'feature_mask': lit_mask.tolist(),        # stage 1
                'second_mask':  anova_mask.tolist(),       # stage 2
                'class_names': ['healthy', 'schizophrenia'],
                'model_config': {
                    'model_type': best_tag.upper(),
                    'n_classes': 2,
                    'input_dim': (int(anova_mask.sum())
                                  if pca is None
                                  else (pca.n_components_
                                        if hasattr(pca, 'n_components_')
                                        else 50)),
                },
                'cv_summary': cv_summary,
                'majority_baseline': majority_baseline,
                'experiment': 'schizophrenia_v2.2_svm_lr',
                'timestamp': datetime.now().isoformat(),
            }
        # ── PyTorch backend (shallow MLP) ──────────────────────────────────
        else:
            model.eval()
            checkpoint = {
                'model_backend': 'pytorch',
                'model_state_dict': model.state_dict(),
                'model_config': {
                    'input_dim': model.input_dim,
                    'hidden_dims': [64, 32],
                    'n_classes': 2,
                    'dropout': 0.5,
                },
                # For MLP we need to chain the transforms at inference time.
                # Store them as pickle bytes under extra keys (FCMLPInference
                # will pick them up via the sklearn-path machinery even though
                # the network itself is pytorch — we do this via a hybrid
                # checkpoint that signals model_backend='pytorch' but carries
                # the sklearn transforms for pre-processing).
                'scaler': pickle.dumps(scaler),
                'pca': pickle.dumps(pca) if pca is not None else None,
                'feature_mask': lit_mask.tolist(),
                'second_mask':  anova_mask.tolist(),
                'class_names': ['healthy', 'schizophrenia'],
                'cv_summary': cv_summary,
                'majority_baseline': majority_baseline,
                'experiment': 'schizophrenia_v2.2_shallow_mlp',
                'timestamp': datetime.now().isoformat(),
            }

        # Versioned copy
        versioned_path = (
            models_dir / f"fc_mlp_v2.2_{best_tag}_{timestamp}.pth"
        )
        torch.save(checkpoint, versioned_path)
        print(f"  ✅ Versioned model saved: {versioned_path}")

        # Production copy
        prod_dir = PROJECT_ROOT / "models" / "schizophrenia_fmri"
        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_path = prod_dir / "fc_mlp.pth"
        torch.save(checkpoint, prod_path)
        print(f"  ✅ Production model saved: {prod_path}")

        # Config JSON
        config_json = {
            'model_type': best_tag.upper(),
            'backend': 'sklearn' if best_tag in ('svm', 'lr') else 'pytorch',
            'task': 'schizophrenia_detection',
            'input_type': 'functional_connectivity',
            'atlas': 'AAL116',
            'classes': ['healthy', 'schizophrenia'],
            'version': 'v2.2',
            'cv_accuracy': acc,
            'cv_auc': auc,
            'majority_baseline': majority_baseline,
            'trained_date': datetime.now().isoformat(),
            'feature_selection': {
                'stage_1': 'top15_literature_FC_pairs',
                'stage_2': f'ANOVA_top{ANOVA_TOP_K}_passthrough_at_15',
                'stage_3': f'PCA_{PCA_COMPONENTS}' if pca is not None else 'none',
            },
            'lr_tuning': 'GridSearchCV_elasticnet_C_l1_ratio_inner3fold',
        }
        config_path = prod_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config_json, f, indent=2)
        print(f"  ✅ Config saved: {config_path}")


# ---------------------------------------------------------------------------

def main():
    config = {
        'dataset': {
            'data_dir': str(PROJECT_ROOT / "ds004302-1.0.1"),
            'random_seed': SEED,
        },
    }
    experiment = V4SVMLRExperiment(config)
    return experiment.run()


if __name__ == '__main__':
    main()
