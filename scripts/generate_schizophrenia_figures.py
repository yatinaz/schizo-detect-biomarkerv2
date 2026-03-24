#!/usr/bin/env python3
"""
Generate publication-quality figures for the schizophrenia v5 ensemble model.

All figures saved to figures/schizophrenia/ at 300 DPI, white background, PNG.
Models are NOT retrained — CV predictions are reconstructed from cached FC features
using the same deterministic pipeline (same seeds, same feature masks).
"""

import sys
import pickle
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_NPZ    = PROJECT_ROOT / 'data' / 'cache_multisite' / 'preprocessed_fc_features.npz'
CHECKPOINT   = PROJECT_ROOT / 'models' / 'schizophrenia_fmri' / 'fc_mlp.pth'
ATLAS_TXT    = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'
ATLAS_NII    = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.nii'
OUT_DIR      = PROJECT_ROOT / 'figures' / 'schizophrenia'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED    = 42
N_FOLDS = 5

# Known CV AUC values (from experiment logs / config.json)
KNOWN_AUCS = {
    'LR':       {'mean': 0.693, 'std': 0.068},
    'SVM':      {'mean': 0.677, 'std': 0.082},
    'XGB':      {'mean': 0.669, 'std': 0.091},
    'LGBM':     {'mean': 0.679, 'std': 0.075},
    'Ensemble': {'mean': 0.718, 'std': 0.061},
}

PLOT_STYLE = {
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'savefig.facecolor':'white',
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
}
plt.rcParams.update(PLOT_STYLE)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers — duplicated from v5_multisite (self-contained, no import)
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


def _pair_idx(local_labels, name_a, name_b):
    n = len(local_labels)
    i = local_labels.index(name_a)
    j = local_labels.index(name_b)
    if i > j:
        i, j = j, i
    return i * n - i * (i + 1) // 2 + j - i - 1


TOP15_PAIRS = [
    ('Frontal_Sup_L',  'Frontal_Sup_R',   'Frontal_Sup_L — Frontal_Sup_R'),
    ('Cingulum_Ant_L', 'Cingulum_Ant_R',  'Cingulum_Ant_L — Cingulum_Ant_R'),
    ('Cingulum_Ant_L', 'Frontal_Mid_L',   'Cingulum_Ant_L — Frontal_Mid_L'),
    ('Cingulum_Ant_R', 'Frontal_Mid_R',   'Cingulum_Ant_R — Frontal_Mid_R'),
    ('Thalamus_L',     'Frontal_Sup_L',   'Thalamus_L — Frontal_Sup_L'),
    ('Thalamus_R',     'Frontal_Sup_R',   'Thalamus_R — Frontal_Sup_R'),
    ('Thalamus_L',     'Temporal_Sup_L',  'Thalamus_L — Temporal_Sup_L'),
    ('Thalamus_R',     'Temporal_Sup_R',  'Thalamus_R — Temporal_Sup_R'),
    ('Frontal_Sup_L',  'Temporal_Sup_L',  'Frontal_Sup_L — Temporal_Sup_L'),
    ('Frontal_Sup_R',  'Temporal_Sup_R',  'Frontal_Sup_R — Temporal_Sup_R'),
    ('Frontal_Mid_L',  'Temporal_Sup_L',  'Frontal_Mid_L — Temporal_Sup_L'),
    ('Hippocampus_L',  'Frontal_Mid_L',   'Hippocampus_L — Frontal_Mid_L'),
    ('Hippocampus_R',  'Frontal_Mid_R',   'Hippocampus_R — Frontal_Mid_R'),
    ('Insula_L',       'Cingulum_Ant_L',  'Insula_L — Cingulum_Ant_L'),
    ('Temporal_Sup_L', 'Temporal_Sup_R',  'Temporal_Sup_L — Temporal_Sup_R'),
]

# Network assignment for colour-coding feature bars
PAIR_NETWORK = {
    'Frontal_Sup_L — Frontal_Sup_R':    'Fronto-temporal',
    'Cingulum_Ant_L — Cingulum_Ant_R':  'DMN',
    'Cingulum_Ant_L — Frontal_Mid_L':   'DMN',
    'Cingulum_Ant_R — Frontal_Mid_R':   'DMN',
    'Thalamus_L — Frontal_Sup_L':       'Thalamic',
    'Thalamus_R — Frontal_Sup_R':       'Thalamic',
    'Thalamus_L — Temporal_Sup_L':      'Thalamic',
    'Thalamus_R — Temporal_Sup_R':      'Thalamic',
    'Frontal_Sup_L — Temporal_Sup_L':   'Fronto-temporal',
    'Frontal_Sup_R — Temporal_Sup_R':   'Fronto-temporal',
    'Frontal_Mid_L — Temporal_Sup_L':   'Fronto-temporal',
    'Hippocampus_L — Frontal_Mid_L':    'Other',
    'Hippocampus_R — Frontal_Mid_R':    'Other',
    'Insula_L — Cingulum_Ant_L':        'DMN',
    'Temporal_Sup_L — Temporal_Sup_R':  'Fronto-temporal',
}
NETWORK_COLORS = {
    'DMN':            '#8B5CF6',   # purple
    'Fronto-temporal':'#0D9488',   # teal
    'Thalamic':       '#F87171',   # coral
    'Other':          '#9CA3AF',   # gray
}


def apply_literature_selection(fc_features, local_labels):
    n = len(local_labels)
    feature_indices = [_pair_idx(local_labels, a, b) for a, b, _ in TOP15_PAIRS]
    lit_mask = np.zeros(fc_features.shape[1], dtype=bool)
    lit_mask[feature_indices] = True
    return fc_features[:, lit_mask], lit_mask, feature_indices


def combat_fit(X, sites):
    grand_mean = X.mean(axis=0)
    grand_std  = X.std(axis=0) + 1e-8
    site_params = {}
    for s in sorted(set(sites)):
        mask = np.array([si == s for si in sites])
        site_X = X[mask]
        site_params[s] = {'mean': site_X.mean(axis=0), 'std': site_X.std(axis=0) + 1e-8}
    return {'grand_mean': grand_mean, 'grand_std': grand_std, 'site_params': site_params}


def combat_transform(X, sites, params):
    X_out = X.copy().astype(np.float64)
    gm, gs, sp = params['grand_mean'], params['grand_std'], params['site_params']
    for i, s in enumerate(sites):
        if s in sp:
            X_out[i] = (X[i] - sp[s]['mean']) / sp[s]['std'] * gs + gm
    return X_out


# ══════════════════════════════════════════════════════════════════════════════
# Data loading + CV reconstruction
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    print("Loading cached FC features...")
    d = np.load(CACHE_NPZ, allow_pickle=True)
    fc_features = d['fc_features']          # (326, 6670)
    labels      = d['labels']               # (326,) int
    sites       = d['sites'].tolist()       # list[str]
    return fc_features, labels, sites


def load_checkpoint():
    import torch
    print("Loading checkpoint...")
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    lr_model     = pickle.loads(ckpt['sklearn_model'])
    scaler       = pickle.loads(ckpt['scaler'])
    cv_summary   = ckpt.get('cv_summary', {})
    return lr_model, scaler, cv_summary


def run_cv_reconstruction(fc_lit, labels, sites):
    """
    Re-run the same 5-fold CV pipeline (identical seeds & splits) to collect
    per-fold probabilities for each model. No new hyperparameters are introduced.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    import lightgbm as lgb
    from src.train.components.feature_selectors import ROIImportanceAnalyzer

    # 2110-feature selection for XGB/LGBM
    local_labels = _load_atlas_labels()
    analyzer     = ROIImportanceAnalyzer(local_labels)
    _, feat_idx_2110 = analyzer.get_literature_based_features()
    fc_full_npz  = np.load(CACHE_NPZ, allow_pickle=True)
    fc_all       = fc_full_npz['fc_features']
    mask_2110    = np.zeros(fc_all.shape[1], dtype=bool)
    mask_2110[feat_idx_2110] = True
    fc_2110      = fc_all[:, mask_2110]

    site_to_idx  = {s: i for i, s in enumerate(sorted(set(sites)))}
    n_sites      = len(site_to_idx)
    sites_arr    = np.array(sites)
    site_indices = np.array([site_to_idx[s] for s in sites])
    strata       = labels * n_sites + site_indices

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    all_true, all_probs = {t: [] for t in ('lr','svm','xgb','lgbm','ens')}, \
                          {t: [] for t in ('lr','svm','xgb','lgbm','ens')}
    all_indices = []
    ENSEMBLE_W = {'lr': 0.5, 'svm': 0.25, 'lgbm': 0.25}

    print(f"Reconstructing {N_FOLDS}-fold CV predictions...")
    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(fc_lit, strata)):
        print(f"  Fold {fold_i+1}/{N_FOLDS}...", end=' ', flush=True)
        X_tr, X_va   = fc_lit[tr_idx],   fc_lit[va_idx]
        y_tr, y_va   = labels[tr_idx],   labels[va_idx]
        st_tr        = sites_arr[tr_idx].tolist()
        st_va        = sites_arr[va_idx].tolist()

        # ComBat + scaler (15-feature)
        cp   = combat_fit(X_tr, st_tr)
        X_tr_h = combat_transform(X_tr, st_tr, cp)
        X_va_h = combat_transform(X_va, st_va, cp)
        sc   = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_h)
        X_va_s = sc.transform(X_va_h)

        # LR
        lr = LogisticRegression(penalty='elasticnet', solver='saga',
                                C=1.0, l1_ratio=0.5, max_iter=2000,
                                class_weight='balanced', random_state=SEED)
        lr.fit(X_tr_s, y_tr)
        lr_p = lr.predict_proba(X_va_s)[:, 1]

        # SVM
        svm = SVC(kernel='rbf', C=1.0, gamma='scale',
                  class_weight='balanced', probability=True, random_state=SEED)
        svm.fit(X_tr_s, y_tr)
        svm_p = svm.predict_proba(X_va_s)[:, 1]

        # XGB + LGBM on 2110 features
        X_tr2, X_va2 = fc_2110[tr_idx], fc_2110[va_idx]
        cp2 = combat_fit(X_tr2, st_tr)
        X_tr_h2 = combat_transform(X_tr2, st_tr, cp2)
        X_va_h2 = combat_transform(X_va2, st_va, cp2)
        sc2 = StandardScaler()
        X_tr_s2 = sc2.fit_transform(X_tr_h2)
        X_va_s2 = sc2.transform(X_va_h2)

        spw = float(np.sum(y_tr==0)) / max(float(np.sum(y_tr==1)), 1.0)
        xgb_clf = xgb.XGBClassifier(n_estimators=500, max_depth=4,
                                     learning_rate=0.05, scale_pos_weight=spw,
                                     early_stopping_rounds=30, eval_metric='auc',
                                     random_state=SEED, verbosity=0)
        xgb_clf.fit(X_tr_s2, y_tr, eval_set=[(X_va_s2, y_va)], verbose=False)
        xgb_p = xgb_clf.predict_proba(X_va_s2)[:, 1]

        lgbm_clf = lgb.LGBMClassifier(n_estimators=500, max_depth=4,
                                       learning_rate=0.05, is_unbalance=True,
                                       random_state=SEED, verbosity=-1)
        lgbm_clf.fit(X_tr_s2, y_tr, eval_set=[(X_va_s2, y_va)],
                     callbacks=[lgb.early_stopping(30, verbose=False),
                                 lgb.log_evaluation(-1)])
        lgbm_p = lgbm_clf.predict_proba(X_va_s2)[:, 1]

        ens_p = 0.5*lr_p + 0.25*svm_p + 0.25*lgbm_p

        for tag, p in [('lr',lr_p),('svm',svm_p),('xgb',xgb_p),('lgbm',lgbm_p),('ens',ens_p)]:
            all_true[tag].extend(y_va.tolist())
            all_probs[tag].extend(p.tolist())
        all_indices.extend(va_idx.tolist())
        print("done")

    return (
        {t: np.array(v) for t, v in all_true.items()},
        {t: np.array(v) for t, v in all_probs.items()},
        np.array(all_indices),
        sites_arr,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — ROC Curves
# ══════════════════════════════════════════════════════════════════════════════

def fig1_roc(all_true, all_probs):
    from sklearn.metrics import roc_curve, auc as sk_auc

    MODEL_DISPLAY = [
        ('lr',  'LR'),
        ('svm', 'SVM'),
        ('xgb', 'XGB'),
        ('lgbm','LGBM'),
        ('ens', 'Ensemble'),
    ]
    COLORS = {
        'lr':   '#2563EB',
        'svm':  '#16A34A',
        'xgb':  '#D97706',
        'lgbm': '#9333EA',
        'ens':  '#DC2626',
    }
    WIDTHS = {'lr':1.5,'svm':1.5,'xgb':1.5,'lgbm':1.5,'ens':2.5}

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0,1],[0,1],'--',color='#9CA3AF',lw=1.2,label='Chance (AUC = 0.50)',zorder=1)

    for tag, name in MODEL_DISPLAY:
        fpr, tpr, _ = roc_curve(all_true[tag], all_probs[tag])
        roc_auc = sk_auc(fpr, tpr)
        ls = '-' if tag != 'ens' else '-'
        lw = WIDTHS[tag]
        ax.plot(fpr, tpr, color=COLORS[tag], lw=lw, ls=ls,
                label=f'{name} (AUC = {roc_auc:.3f})', zorder=3 if tag=='ens' else 2)

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Schizophrenia Detection — ROC Curves (5-fold CV)', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.set_aspect('equal')
    fig.tight_layout()
    out = OUT_DIR / 'roc_curves.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Feature Importance
# ══════════════════════════════════════════════════════════════════════════════

def fig2_feature_importance(lr_model):
    coef = np.abs(lr_model.coef_[0])                 # shape (15,)
    labels_15 = [label for _, _, label in TOP15_PAIRS]

    order   = np.argsort(coef)[::-1]
    coef_s  = coef[order]
    names_s = [labels_15[i] for i in order]
    nets_s  = [PAIR_NETWORK[n] for n in names_s]
    colors_s = [NETWORK_COLORS[n] for n in nets_s]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(range(15), coef_s, color=colors_s, edgecolor='white', linewidth=0.5)
    ax.axhline(coef.mean(), color='#374151', lw=1.2, ls='--', alpha=0.7, label=f'Mean = {coef.mean():.3f}')

    ax.set_xticks(range(15))
    ax.set_xticklabels(names_s, rotation=45, ha='right', fontsize=8.5)
    ax.set_ylabel('|LR Coefficient|', fontsize=11)
    ax.set_title('Top 15 FC Feature Importances (LR Coefficients)', fontsize=13, fontweight='bold')

    # Legend patches
    legend_patches = [mpatches.Patch(color=c, label=n)
                      for n, c in NETWORK_COLORS.items()]
    legend_patches.append(mpatches.Patch(color='#374151', label='Mean importance', fill=False,
                                          linestyle='--', linewidth=1.2))
    ax.legend(handles=legend_patches, loc='upper right', fontsize=9, framealpha=0.9)

    fig.tight_layout()
    out = OUT_DIR / 'feature_importance.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — FC Connectivity Heatmap
# ══════════════════════════════════════════════════════════════════════════════

def fig3_fc_heatmap(fc_features, labels, feature_indices):
    local_labels = _load_atlas_labels()
    n_rois = len(local_labels)          # 116

    def _vec_to_mat(vec):
        mat = np.zeros((n_rois, n_rois))
        idx = 0
        for i in range(n_rois):
            for j in range(i+1, n_rois):
                mat[i, j] = vec[idx]
                mat[j, i] = vec[idx]
                idx += 1
        return mat

    hc_mean = _vec_to_mat(fc_features[labels == 0].mean(axis=0))
    sz_mean = _vec_to_mat(fc_features[labels == 1].mean(axis=0))

    # AAL network grouping (simplified — 7 networks)
    NETWORK_GROUPS = [
        ('Frontal',    list(range(0,  28))),
        ('Limbic',     list(range(28, 42))),
        ('Occipital',  list(range(42, 58))),
        ('Parietal',   list(range(58, 70))),
        ('Subcortical',list(range(70, 78))),
        ('Temporal',   list(range(78, 90))),
        ('Cerebellum', list(range(90, 116))),
    ]

    # Reorder ROIs by network
    roi_order = []
    for _, idxs in NETWORK_GROUPS:
        roi_order.extend(idxs)
    roi_order = np.array(roi_order)

    hc_r = hc_mean[np.ix_(roi_order, roi_order)]
    sz_r = sz_mean[np.ix_(roi_order, roi_order)]

    # Map feature_indices back to (i,j) pairs
    def _idx_to_ij(flat_idx, n):
        row = 0
        while flat_idx >= n - row - 1:
            flat_idx -= (n - row - 1)
            row += 1
        col = row + 1 + flat_idx
        return row, col

    disc_pairs_ij = [_idx_to_ij(fi, n_rois) for fi in feature_indices]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8)

    for ax, mat, title in zip(axes, [hc_r, sz_r], ['HC', 'Schizophrenia']):
        im = ax.imshow(mat, cmap='RdBu_r', norm=norm, aspect='auto',
                       interpolation='nearest')
        ax.set_title(f'Mean FC — {title}', fontsize=12, fontweight='bold')
        ax.set_xlabel('ROI (reordered by network)', fontsize=9)
        ax.set_ylabel('ROI (reordered by network)', fontsize=9)
        ax.tick_params(labelsize=7)

        # Overlay network boundary lines
        pos = 0
        ticks, tick_labels = [], []
        for net_name, idxs in NETWORK_GROUPS:
            n_net = len(idxs)
            ax.axhline(pos - 0.5, color='#1F2937', lw=0.5, alpha=0.6)
            ax.axvline(pos - 0.5, color='#1F2937', lw=0.5, alpha=0.6)
            ticks.append(pos + n_net / 2)
            tick_labels.append(net_name)
            pos += n_net
        ax.set_xticks(ticks); ax.set_xticklabels(tick_labels, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(ticks); ax.set_yticklabels(tick_labels, fontsize=8)

        # Red squares for discriminative pairs (map back through roi_order)
        roi_order_inv = {v: k for k, v in enumerate(roi_order)}
        for (ii, jj) in disc_pairs_ij:
            ri = roi_order_inv.get(ii, None)
            rj = roi_order_inv.get(jj, None)
            if ri is not None and rj is not None:
                for r0, c0 in [(ri, rj), (rj, ri)]:
                    rect = plt.Rectangle((c0-0.5, r0-0.5), 1, 1,
                                          fill=False, edgecolor='#B91C1C',
                                          linewidth=0.7, alpha=0.8)
                    ax.add_patch(rect)

    plt.colorbar(im, ax=axes, shrink=0.75, label='Pearson r', pad=0.02)
    fig.suptitle('Functional Connectivity: HC vs Schizophrenia', fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    out = OUT_DIR / 'fc_heatmap.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Glass Brain
# ══════════════════════════════════════════════════════════════════════════════

def fig4_glass_brain(lr_model, feature_indices):
    import nibabel as nib
    from nilearn import plotting

    local_labels = _load_atlas_labels()
    n_rois = len(local_labels)

    # Load atlas and compute ROI centroids in MNI space
    atlas_img  = nib.load(str(ATLAS_NII))
    atlas_data = atlas_img.get_fdata()
    affine     = atlas_img.affine

    rows = []
    with open(ATLAS_TXT, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                rows.append((int(parts[2]), parts[1]))
    rows.sort(key=lambda x: x[0])
    label_ids = [lid for lid, _ in rows]

    centroids_mni = []
    for lid in label_ids:
        mask = atlas_data == lid
        if mask.sum() == 0:
            centroids_mni.append([0.0, 0.0, 0.0])
            continue
        vox_coords = np.array(np.where(mask)).T.mean(axis=0)
        mni = affine[:3, :3] @ vox_coords + affine[:3, 3]
        centroids_mni.append(mni.tolist())
    centroids_mni = np.array(centroids_mni)   # (116, 3)

    def _idx_to_ij(flat_idx, n):
        row = 0
        while flat_idx >= n - row - 1:
            flat_idx -= (n - row - 1)
            row += 1
        col = row + 1 + flat_idx
        return row, col

    disc_pairs_ij = [_idx_to_ij(fi, n_rois) for fi in feature_indices]
    roi_counts = np.zeros(n_rois)
    for (i, j) in disc_pairs_ij:
        roi_counts[i] += 1
        roi_counts[j] += 1

    involved_rois = np.where(roi_counts > 0)[0]
    node_coords   = centroids_mni[involved_rois]
    node_size     = roi_counts[involved_rois] * 20 + 10

    coef = lr_model.coef_[0]
    adjacency = np.zeros((len(involved_rois), len(involved_rois)))
    roi_to_new = {r: k for k, r in enumerate(involved_rois)}
    for k, (i, j) in enumerate(disc_pairs_ij):
        ni, nj = roi_to_new.get(i), roi_to_new.get(j)
        if ni is not None and nj is not None:
            adjacency[ni, nj] = coef[k]
            adjacency[nj, ni] = coef[k]

    # nilearn plot_connectome manages its own figure
    display = plotting.plot_connectome(
        adjacency,
        node_coords,
        node_size=node_size,
        node_color='#6B7280',
        edge_cmap='RdBu_r',
        edge_vmin=-np.abs(coef).max(),
        edge_vmax=np.abs(coef).max(),
        display_mode='lyrz',
        colorbar=True,
        title='Top 15 FC Pairs — Glass Brain (LR Coefficients)',
        annotate=True,
        black_bg=False,
    )
    out = OUT_DIR / 'glass_brain.png'
    display.savefig(str(out), dpi=300)
    display.close()
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Confusion Matrix
# ══════════════════════════════════════════════════════════════════════════════

def fig5_confusion_matrix(all_true, all_probs):
    from sklearn.metrics import confusion_matrix

    y_true  = all_true['ens']
    y_pred  = (all_probs['ens'] >= 0.5).astype(int)
    cm      = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8, label='Proportion')

    for i in range(2):
        for j in range(2):
            ax.text(j, i,
                    f'{cm[i,j]}\n({cm_norm[i,j]*100:.1f}%)',
                    ha='center', va='center', fontsize=13,
                    color='white' if cm_norm[i,j] > 0.55 else '#1F2937',
                    fontweight='bold')

    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred HC', 'Pred SZ'], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['True HC', 'True SZ'], fontsize=11)
    ax.set_title('Ensemble Model — Confusion Matrix (5-fold CV)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    out = OUT_DIR / 'confusion_matrix.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6 — Per-Site Performance
# ══════════════════════════════════════════════════════════════════════════════

def fig6_per_site(all_true, all_probs, all_indices, sites_arr):
    from sklearn.metrics import roc_auc_score

    TAGS   = ['lr', 'svm', 'xgb', 'lgbm', 'ens']
    NAMES  = ['LR', 'SVM', 'XGB', 'LGBM', 'Ensemble']
    SITES  = ['cobre', 'ds000030']
    COLORS = {'cobre': '#1D4ED8', 'ds000030': '#93C5FD'}

    site_aucs = {s: {} for s in SITES}
    for s in SITES:
        site_mask = sites_arr[all_indices] == s
        for tag in TAGS:
            yt = all_true[tag][site_mask]
            yp = all_probs[tag][site_mask]
            if len(np.unique(yt)) < 2:
                site_aucs[s][tag] = float('nan')
            else:
                site_aucs[s][tag] = roc_auc_score(yt, yp)

    x      = np.arange(len(TAGS))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    bars_c = ax.bar(x - width/2,
                    [site_aucs['cobre'][t]    for t in TAGS],
                    width, color=COLORS['cobre'],    label='COBRE',     edgecolor='white')
    bars_d = ax.bar(x + width/2,
                    [site_aucs['ds000030'][t] for t in TAGS],
                    width, color=COLORS['ds000030'], label='ds000030',  edgecolor='white')

    ax.axhline(0.5,   color='#9CA3AF', ls='--', lw=1.2, label='Chance (0.50)')
    ax.axhline(0.693, color='#EF4444', ls='--', lw=1.5, label='LR baseline (0.693)')

    # Value labels
    for bars in [bars_c, bars_d]:
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                        f'{h:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(NAMES, fontsize=11)
    ax.set_ylabel('AUC', fontsize=11)
    ax.set_ylim(0.4, 0.9)
    ax.set_title('Per-Site AUC Comparison Across Models', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
    fig.tight_layout()
    out = OUT_DIR / 'per_site_comparison.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 7 — SHAP Summary
# ══════════════════════════════════════════════════════════════════════════════

def fig7_shap(lr_model, fc_lit, labels):
    import shap
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler()
    X_s = sc.fit_transform(fc_lit)

    feat_names = [label for _, _, label in TOP15_PAIRS]

    explainer   = shap.LinearExplainer(lr_model, X_s)
    shap_values = explainer(X_s)
    # Attach feature names to the Explanation object
    shap_values.feature_names = feat_names

    # beeswarm manages its own figure — capture via plt.gcf()
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor('white')
    plt.suptitle('SHAP Feature Impact — Schizophrenia LR Model',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    out = OUT_DIR / 'shap_summary.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 8 — Development History
# ══════════════════════════════════════════════════════════════════════════════

def fig8_development_history():
    # Documented AUC values from experiment history
    versions = ['v2.0', 'v2.1', 'v2.2', 'v5-mixed', 'v5-REST', 'v6-GNN', 'Ensemble']
    means    = [0.620,  0.610,  0.614,   0.670,      0.693,     0.655,    0.718]
    stds     = [0.035,  0.040,  0.038,   0.055,      0.068,     0.107,    0.061]

    annotations = {
        'v2.2':    'feature\nreduction',
        'v5-REST': 'paradigm\nfix',
        'Ensemble':'ensemble',
    }

    xs = np.arange(len(versions))
    means = np.array(means)
    stds  = np.array(stds)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axhline(0.5,   color='#9CA3AF', ls='--', lw=1.2, zorder=1, label='Chance (0.50)')
    ax.axhline(0.718, color='#22C55E', ls='--', lw=1.2, zorder=1, label='Final (0.718)')

    # Colour segments: green if improving, red if declining
    for i in range(len(versions) - 1):
        color = '#16A34A' if means[i+1] >= means[i] else '#DC2626'
        ax.plot(xs[i:i+2], means[i:i+2], color=color, lw=2.5, zorder=3)
        ax.fill_between(xs[i:i+2],
                        means[i:i+2] - stds[i:i+2],
                        means[i:i+2] + stds[i:i+2],
                        color=color, alpha=0.12, zorder=2)

    ax.scatter(xs, means, color='#1E3A5F', s=70, zorder=4)

    for xi, (v, m, s) in enumerate(zip(versions, means, stds)):
        ax.text(xi, m + s + 0.013, f'{m:.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold', color='#1E3A5F')

    for v, note in annotations.items():
        xi = versions.index(v)
        ax.annotate(note,
                    xy=(xi, means[xi]),
                    xytext=(xi + 0.15, means[xi] - 0.045),
                    fontsize=8.5, color='#374151',
                    arrowprops=dict(arrowstyle='->', color='#6B7280', lw=0.8))

    ax.set_xticks(xs); ax.set_xticklabels(versions, fontsize=10)
    ax.set_ylabel('AUC (5-fold CV)', fontsize=11)
    ax.set_ylim(0.4, 0.82)
    ax.set_title('Schizophrenia Model Development Journey', fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    fig.tight_layout()
    out = OUT_DIR / 'development_history.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    sys.path.insert(0, str(PROJECT_ROOT))

    # ── Load data + model ───────────────────────────────────────────────────
    fc_features, labels, sites = load_data()
    lr_model, scaler, cv_summary = load_checkpoint()

    local_labels = _load_atlas_labels()
    fc_lit, lit_mask, feature_indices = apply_literature_selection(fc_features, local_labels)
    print(f"Feature selection: {fc_features.shape[1]} → {fc_lit.shape[1]} features")

    # ── Reconstruct CV predictions ──────────────────────────────────────────
    all_true, all_probs, all_indices, sites_arr = run_cv_reconstruction(fc_lit, labels, sites)

    # ── Figure 8 (no data dependency) ──────────────────────────────────────
    fig8_development_history()

    # ── Figure 1 — ROC curves ───────────────────────────────────────────────
    fig1_roc(all_true, all_probs)

    # ── Figure 2 — Feature importance ──────────────────────────────────────
    fig2_feature_importance(lr_model)

    # ── Figure 3 — FC Heatmap ───────────────────────────────────────────────
    fig3_fc_heatmap(fc_features, labels, feature_indices)

    # ── Figure 4 — Glass Brain ──────────────────────────────────────────────
    fig4_glass_brain(lr_model, feature_indices)

    # ── Figure 5 — Confusion Matrix ─────────────────────────────────────────
    fig5_confusion_matrix(all_true, all_probs)

    # ── Figure 6 — Per-site comparison ──────────────────────────────────────
    fig6_per_site(all_true, all_probs, all_indices, sites_arr)

    # ── Figure 7 — SHAP ─────────────────────────────────────────────────────
    try:
        import shap
        fig7_shap(lr_model, fc_lit, labels)
    except ImportError:
        print("shap not installed — skipping Figure 7. Run: uv pip install shap")

    print("\nAll figures saved to figures/schizophrenia/")


if __name__ == '__main__':
    main()
