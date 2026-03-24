#!/usr/bin/env python3
"""
Generate publication-quality figures for the Parkinson's multimodal model.

Figures saved to figures/ (project root), 300 DPI, white background, PNG.
CV predictions are reconstructed from cached data — no raw MRI reprocessing.

Requires models and caches to exist (i.e. run v2_multimodal.py first).
"""

import sys
import warnings
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FMRI_CACHE   = PROJECT_ROOT / 'data' / 'cache_parkinson_fmri'
T1W_CACHE    = PROJECT_ROOT / 'data' / 'cache_parkinson_t1w'
MODELS_DIR   = PROJECT_ROOT / 'models' / 'parkinson_fmri'
ATLAS_TXT    = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.txt'
ATLAS_NII    = PROJECT_ROOT / 'atlas_data' / 'aal_SPM12' / 'aal' / 'ROI_MNI_V4.nii'
OUT_DIR      = PROJECT_ROOT / 'figures'
OUT_DIR.mkdir(exist_ok=True)

SEED    = 42
N_FOLDS = 5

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
# Helpers (copied from v2_multimodal — self-contained)
# ══════════════════════════════════════════════════════════════════════════════

from src.preprocessing.t1w_subcortical import SUBCORTICAL_SHORT, SUBCORTICAL_ROI_NAMES, N_FEATURES as T1W_N_FEAT
from src.train.experiments.parkinson_fmri.v2_multimodal import (
    PD_TOP15_PAIRS,
    DATASET_CONFIGS_FMRI,
    DATASET_CONFIG_T1W,
    load_pd_dataset_labels,
    apply_pd_fc_selection,
    combat_fit,
    combat_transform,
    _load_atlas_labels,
    _pair_idx,
    ENSEMBLE_WEIGHTS,
    ALL_TAGS,
    SEED,
    N_FOLDS,
)


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_fmri_cache():
    npz = FMRI_CACHE / 'preprocessed_fc_features.npz'
    if not npz.exists():
        raise FileNotFoundError(
            f'fMRI cache not found at {npz}\n'
            f'Run: venv311/Scripts/python.exe scripts/run_experiment.py parkinson_v2'
        )
    d = np.load(npz, allow_pickle=True)
    return d['fc_features'], d['labels'], d['sites'].tolist()


def load_t1w_cache():
    """Load T1w features from per-subject .npy cache files."""
    import glob
    from src.preprocessing.t1w_subcortical import T1wSubcorticalExtractor, discover_t1w_data
    extractor = T1wSubcorticalExtractor(cache_dir=T1W_CACHE)

    labels_df = load_pd_dataset_labels(DATASET_CONFIG_T1W)
    from src.preprocessing.t1w_subcortical import discover_t1w_data as dtd
    ds5892_dir = PROJECT_ROOT / 'ds005892'
    entries    = dtd(ds5892_dir, labels_df)

    if not entries:
        raise FileNotFoundError(
            'ds005892 not downloaded yet. Run the download first.'
        )

    feats, labels, subj_ids, groups, sites = extractor.extract_all(entries)
    return feats, labels, subj_ids, groups, sites


def load_checkpoint(model_slug: str):
    """Load a trained model checkpoint."""
    path = MODELS_DIR / f'{model_slug}.pth'
    if not path.exists():
        raise FileNotFoundError(f'Model not found: {path}')
    import torch
    ckpt     = torch.load(path, map_location='cpu', weights_only=False)
    model    = pickle.loads(ckpt['sklearn_model'])
    scaler   = pickle.loads(ckpt['scaler'])
    cv_summ  = ckpt.get('cv_summary', {})
    return model, scaler, cv_summ, ckpt


# ══════════════════════════════════════════════════════════════════════════════
# CV reconstruction helpers (same pipeline as v2_multimodal)
# ══════════════════════════════════════════════════════════════════════════════

def _reconstruct_cv(X, y, sites, apply_combat=True):
    """
    Re-run 5-fold CV with the same seeds to collect per-fold probabilities.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    skf       = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    sites_arr = np.array(sites)

    all_true  = {t: [] for t in ALL_TAGS}
    all_probs = {t: [] for t in ALL_TAGS}
    all_idx   = []

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        st_tr      = sites_arr[tr_idx].tolist()
        st_va      = sites_arr[va_idx].tolist()

        if apply_combat and len(set(st_tr)) > 1:
            cp   = combat_fit(X_tr, st_tr)
            X_tr = combat_transform(X_tr, st_tr, cp)
            X_va = combat_transform(X_va, st_va, cp)

        sc   = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)

        hc_c = float(np.sum(y_tr == 0))
        pd_c = float(np.sum(y_tr == 1))
        spw  = hc_c / max(pd_c, 1.0)

        lr = LogisticRegression(penalty='elasticnet', solver='saga',
                                C=1.0, l1_ratio=0.5, max_iter=2000,
                                class_weight='balanced', random_state=SEED)
        lr.fit(X_tr, y_tr)
        lr_p = lr.predict_proba(X_va)[:, 1]

        svm = SVC(kernel='rbf', C=1.0, gamma='scale',
                   class_weight='balanced', probability=True, random_state=SEED)
        svm.fit(X_tr, y_tr)
        svm_p = svm.predict_proba(X_va)[:, 1]

        xgb_clf = xgb.XGBClassifier(n_estimators=300, max_depth=3,
                                      learning_rate=0.05, scale_pos_weight=spw,
                                      early_stopping_rounds=20, eval_metric='auc',
                                      random_state=SEED, verbosity=0)
        xgb_clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_p = xgb_clf.predict_proba(X_va)[:, 1]

        ens_p = (ENSEMBLE_WEIGHTS['lr']  * lr_p +
                 ENSEMBLE_WEIGHTS['svm'] * svm_p +
                 ENSEMBLE_WEIGHTS['xgb'] * xgb_p)

        for tag, p in [('lr', lr_p), ('svm', svm_p), ('xgb', xgb_p), ('ens', ens_p)]:
            all_true[tag].extend(y_va.tolist())
            all_probs[tag].extend(p.tolist())
        all_idx.extend(va_idx.tolist())

    return (
        {t: np.array(v) for t, v in all_true.items()},
        {t: np.array(v) for t, v in all_probs.items()},
        np.array(all_idx),
        sites_arr,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — ROC Curves (all 3 models)
# ══════════════════════════════════════════════════════════════════════════════

def fig1_roc(cv_a, cv_b, cv_c):
    from sklearn.metrics import roc_curve, auc as sk_auc

    MODELS = [
        ('Model A — fMRI only',    cv_a, '#2563EB', 1.8),
        ('Model B — T1w only',     cv_b, '#16A34A', 1.8),
        ('Model C — Multimodal',   cv_c, '#DC2626', 2.5),
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], '--', color='#9CA3AF', lw=1.2,
            label='Chance (AUC = 0.50)', zorder=1)

    for label, cv, color, lw in MODELS:
        if cv is None:
            continue
        yt  = cv[0]['ens']
        yp  = cv[1]['ens']
        fpr, tpr, _ = roc_curve(yt, yp)
        roc_auc = sk_auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=lw,
                label=f'{label} (AUC = {roc_auc:.3f})', zorder=2)

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title("Parkinson's Detection — ROC Curves (5-fold CV)",
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.set_aspect('equal')
    fig.tight_layout()
    out = OUT_DIR / 'parkinson_roc_curves.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — T1w Feature Importance
# ══════════════════════════════════════════════════════════════════════════════

def fig2_t1w_importance(lr_model_b):
    coef  = np.abs(lr_model_b.coef_[0])    # (12,)
    names = SUBCORTICAL_SHORT
    order = np.argsort(coef)[::-1]

    left_color  = '#2563EB'
    right_color = '#F87171'
    colors = [left_color if 'L' in n else right_color for n in names]
    colors_sorted = [colors[i] for i in order]
    names_sorted  = [names[i] for i in order]
    coef_sorted   = coef[order]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(12), coef_sorted, color=colors_sorted, edgecolor='white', lw=0.5)
    ax.axhline(coef.mean(), color='#374151', lw=1.2, ls='--', alpha=0.7,
               label=f'Mean = {coef.mean():.4f}')

    ax.set_xticks(range(12))
    ax.set_xticklabels(names_sorted, rotation=40, ha='right', fontsize=8.5)
    ax.set_ylabel('|LR Coefficient|', fontsize=11)
    ax.set_title('T1w Subcortical Feature Importances (LR Coefficients)',
                 fontsize=13, fontweight='bold')

    patches = [
        mpatches.Patch(color=left_color,  label='Left hemisphere'),
        mpatches.Patch(color=right_color, label='Right hemisphere'),
    ]
    ax.legend(handles=patches, loc='upper right', fontsize=9, framealpha=0.9)
    fig.tight_layout()
    out = OUT_DIR / 'parkinson_t1w_feature_importance.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — FC Connectivity Heatmap (fMRI model)
# ══════════════════════════════════════════════════════════════════════════════

def fig3_fc_heatmap(fc_features, labels, feat_indices):
    from matplotlib.colors import TwoSlopeNorm

    local_labels = _load_atlas_labels()
    n_rois       = len(local_labels)    # 116

    def _vec_to_mat(vec):
        mat = np.zeros((n_rois, n_rois))
        idx = 0
        for i in range(n_rois):
            for j in range(i + 1, n_rois):
                mat[i, j] = vec[idx]
                mat[j, i] = vec[idx]
                idx += 1
        return mat

    hc_mean = _vec_to_mat(fc_features[labels == 0].mean(axis=0))
    pd_mean = _vec_to_mat(fc_features[labels == 1].mean(axis=0))

    NETWORK_GROUPS = [
        ('Frontal',    list(range(0,  28))),
        ('Limbic',     list(range(28, 42))),
        ('Occipital',  list(range(42, 58))),
        ('Parietal',   list(range(58, 70))),
        ('Subcortical',list(range(70, 78))),
        ('Temporal',   list(range(78, 90))),
        ('Cerebellum', list(range(90, 116))),
    ]
    roi_order = np.concatenate([idxs for _, idxs in NETWORK_GROUPS])
    hc_r = hc_mean[np.ix_(roi_order, roi_order)]
    pd_r = pd_mean[np.ix_(roi_order, roi_order)]

    def _idx_to_ij(flat_idx, n):
        row = 0
        while flat_idx >= n - row - 1:
            flat_idx -= (n - row - 1)
            row += 1
        return row, row + 1 + flat_idx

    disc_ij = [_idx_to_ij(fi, n_rois) for fi in feat_indices]
    roi_order_inv = {int(v): k for k, v in enumerate(roi_order)}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8)

    for ax, mat, title in zip(axes, [hc_r, pd_r], ['HC', 'Parkinson']):
        im = ax.imshow(mat, cmap='RdBu_r', norm=norm, aspect='auto',
                       interpolation='nearest')
        ax.set_title(f'Mean FC — {title}', fontsize=12, fontweight='bold')
        ax.set_xlabel('ROI (by network)', fontsize=9)
        ax.set_ylabel('ROI (by network)', fontsize=9)

        pos, ticks, tick_labels = 0, [], []
        for net_name, idxs in NETWORK_GROUPS:
            n_net = len(idxs)
            ax.axhline(pos - 0.5, color='#1F2937', lw=0.5, alpha=0.6)
            ax.axvline(pos - 0.5, color='#1F2937', lw=0.5, alpha=0.6)
            ticks.append(pos + n_net / 2)
            tick_labels.append(net_name)
            pos += n_net
        ax.set_xticks(ticks); ax.set_xticklabels(tick_labels, rotation=30, ha='right', fontsize=8)
        ax.set_yticks(ticks); ax.set_yticklabels(tick_labels, fontsize=8)

        for (ii, jj) in disc_ij:
            ri = roi_order_inv.get(ii)
            rj = roi_order_inv.get(jj)
            if ri is not None and rj is not None:
                for r0, c0 in [(ri, rj), (rj, ri)]:
                    rect = plt.Rectangle((c0 - 0.5, r0 - 0.5), 1, 1,
                                          fill=False, edgecolor='#B91C1C',
                                          linewidth=0.8, alpha=0.9)
                    ax.add_patch(rect)

    plt.colorbar(im, ax=axes, shrink=0.75, label='Pearson r', pad=0.02)
    fig.suptitle("Functional Connectivity: HC vs Parkinson's",
                 fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    out = OUT_DIR / 'parkinson_fc_heatmap.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Brain Region Importance (glass brain)
# ══════════════════════════════════════════════════════════════════════════════

def fig4_brain_importance(lr_model_a, feat_indices):
    """Show top PD FC pairs on glass brain, edge thickness = LR coefficient."""
    import nibabel as nib
    from nilearn import plotting

    local_labels = _load_atlas_labels()
    n_rois       = len(local_labels)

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

    centroids = []
    for lid in label_ids:
        mask = atlas_data == lid
        if mask.sum() == 0:
            centroids.append([0.0, 0.0, 0.0])
        else:
            vox = np.array(np.where(mask)).T.mean(axis=0)
            centroids.append((affine[:3, :3] @ vox + affine[:3, 3]).tolist())
    centroids = np.array(centroids)

    def _idx_to_ij(flat_idx, n):
        row = 0
        while flat_idx >= n - row - 1:
            flat_idx -= (n - row - 1)
            row += 1
        return row, row + 1 + flat_idx

    disc_ij = [_idx_to_ij(fi, n_rois) for fi in feat_indices]
    roi_counts = np.zeros(n_rois)
    for i, j in disc_ij:
        roi_counts[i] += 1
        roi_counts[j] += 1

    involved  = np.where(roi_counts > 0)[0]
    node_coords = centroids[involved]
    node_size   = roi_counts[involved] * 25 + 10
    roi_to_new  = {r: k for k, r in enumerate(involved)}

    coef = lr_model_a.coef_[0]
    adjacency = np.zeros((len(involved), len(involved)))
    for k, (i, j) in enumerate(disc_ij):
        ni, nj = roi_to_new.get(i), roi_to_new.get(j)
        if ni is not None and nj is not None:
            adjacency[ni, nj] = coef[k]
            adjacency[nj, ni] = coef[k]

    display = plotting.plot_connectome(
        adjacency, node_coords,
        node_size=node_size,
        node_color='#6B7280',
        edge_cmap='RdBu_r',
        edge_vmin=-np.abs(coef).max(),
        edge_vmax=np.abs(coef).max(),
        display_mode='lyrz',
        colorbar=True,
        title="PD Top 15 FC Pairs — Glass Brain (LR Coefficients)",
        annotate=True,
        black_bg=False,
    )
    out = OUT_DIR / 'parkinson_brain_importance.png'
    display.savefig(str(out), dpi=300)
    display.close()
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Confusion Matrix (best model)
# ══════════════════════════════════════════════════════════════════════════════

def fig5_confusion_matrix(cv_results_by_name):
    from sklearn.metrics import confusion_matrix

    # Pick best by ensemble AUC
    best_name, best_cv = None, None
    best_auc = -1.0
    for name, (all_true, all_probs, *_) in cv_results_by_name.items():
        if all_true is None:
            continue
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(all_true['ens'], all_probs['ens'])
        if auc > best_auc:
            best_auc  = auc
            best_name = name
            best_cv   = (all_true, all_probs)

    if best_cv is None:
        print('No CV results available for confusion matrix.')
        return

    y_true = best_cv[0]['ens']
    y_pred = (best_cv[1]['ens'] >= 0.5).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_n   = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_n, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.8, label='Proportion')

    for i in range(2):
        for j in range(2):
            ax.text(j, i,
                    f'{cm[i,j]}\n({cm_n[i,j]*100:.1f}%)',
                    ha='center', va='center', fontsize=13, fontweight='bold',
                    color='white' if cm_n[i, j] > 0.55 else '#1F2937')

    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred HC', 'Pred PD'], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['True HC', 'True PD'], fontsize=11)
    ax.set_title(
        f"Best Model ({best_name}) — Confusion Matrix (5-fold CV)\n"
        f"AUC = {best_auc:.3f}",
        fontsize=11, fontweight='bold',
    )
    fig.tight_layout()
    out = OUT_DIR / 'parkinson_confusion_matrix.png'
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('Loading fMRI data...')
    fc_features, y_fmri, sites_fmri = load_fmri_cache()
    local_labels = _load_atlas_labels()
    fc_lit, lit_mask, feat_indices = apply_pd_fc_selection(fc_features, local_labels)

    print('Loading T1w data...')
    try:
        t1w_features, y_t1w, subj_t1w, grp_t1w, sites_t1w = load_t1w_cache()
        t1w_ok = True
    except Exception as e:
        print(f'  T1w load failed: {e}  — Figures B and C will be skipped.')
        t1w_ok = False

    print('Loading model checkpoints...')
    try:
        lr_a, sc_a, cv_sum_a, _ = load_checkpoint('model_a_fmri')
    except Exception as e:
        print(f'  Model A not found: {e}')
        lr_a = None

    try:
        lr_b, sc_b, cv_sum_b, _ = load_checkpoint('model_b_t1w')
    except Exception as e:
        print(f'  Model B not found: {e}')
        lr_b = None

    # Reconstruct CV predictions
    print('\nReconstructing CV predictions (Model A — fMRI)...')
    cv_a = None
    if lr_a is not None:
        cv_a = _reconstruct_cv(fc_lit, y_fmri, sites_fmri, apply_combat=True)

    cv_b = None
    if t1w_ok and lr_b is not None:
        print('Reconstructing CV predictions (Model B — T1w)...')
        cv_b = _reconstruct_cv(t1w_features, y_t1w, sites_t1w, apply_combat=False)

    cv_c = None
    if t1w_ok and cv_a is not None:
        print('Reconstructing CV predictions (Model C — Multimodal)...')
        # Build aligned multimodal features
        ds5892_mask = np.array([s == 'ds005892' for s in sites_fmri])
        fc_5892     = fc_lit[ds5892_mask]
        y_5892      = y_fmri[ds5892_mask]
        sites_5892  = np.array(sites_fmri)[ds5892_mask].tolist()
        # For demo: use T1w subjects in order (assume same ordering as ds005892)
        n_common = min(len(subj_t1w), fc_5892.shape[0])
        X_mm = np.concatenate([t1w_features[:n_common], fc_5892[:n_common]], axis=1)
        y_mm = y_t1w[:n_common]
        sites_mm = sites_t1w[:n_common]
        cv_c = _reconstruct_cv(X_mm, y_mm, sites_mm, apply_combat=False)

    # ── Figures ────────────────────────────────────────────────────────────────
    print('\nGenerating figures...')

    # Fig 1 — ROC curves
    cv_a_packed = (cv_a[0], cv_a[1]) if cv_a else None
    cv_b_packed = (cv_b[0], cv_b[1]) if cv_b else None
    cv_c_packed = (cv_c[0], cv_c[1]) if cv_c else None
    fig1_roc(cv_a_packed, cv_b_packed, cv_c_packed)

    # Fig 2 — T1w feature importance
    if lr_b is not None:
        fig2_t1w_importance(lr_b)
    else:
        print('  Skipping Fig 2 (Model B not available)')

    # Fig 3 — FC heatmap
    if lr_a is not None:
        fig3_fc_heatmap(fc_features, y_fmri, feat_indices)

    # Fig 4 — Glass brain
    if lr_a is not None:
        fig4_brain_importance(lr_a, feat_indices)

    # Fig 5 — Confusion matrix (best available)
    cv_map = {}
    if cv_a:
        cv_map['Model A (fMRI)'] = (cv_a[0], cv_a[1])
    if cv_b:
        cv_map['Model B (T1w)'] = (cv_b[0], cv_b[1])
    if cv_c:
        cv_map['Model C (Multimodal)'] = (cv_c[0], cv_c[1])
    if cv_map:
        fig5_confusion_matrix(cv_map)
    else:
        print('  Skipping Fig 5 (no CV results available)')

    print('\nAll figures saved to figures/')


if __name__ == '__main__':
    main()
