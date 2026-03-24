"""
Generate figures/parkinson/model_comparison.png

Bar chart comparing V1 fMRI, V2 T1w, V3 Multimodal ensemble AUC ± std,
with chance line at 0.5 and a "N=55, results preliminary" annotation.

Reads AUC values from the saved config JSON files so the figure always
reflects the last training run.
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CONFIG_FILES = {
    'V1 fMRI\n(FC features)':        PROJECT_ROOT / 'models' / 'parkinson_fmri' / 'fmri_v1_config.json',
    'V2 T1w\n(subcortical vols)':    PROJECT_ROOT / 'models' / 'parkinson_fmri' / 't1w_v2_config.json',
    'V3 Multimodal\n(T1w + fMRI)':   PROJECT_ROOT / 'models' / 'parkinson_fmri' / 'multimodal_v3_config.json',
}

COLORS = ['#4C72B0', '#DD8452', '#55A868']

FIGURES_DIR = PROJECT_ROOT / 'figures' / 'parkinson'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    labels, aucs, stds, n_subjects = [], [], [], []
    for label, cfg_path in CONFIG_FILES.items():
        if not cfg_path.exists():
            print(f'  Warning: config not found: {cfg_path}')
            labels.append(label)
            aucs.append(0.5)
            stds.append(0.0)
            n_subjects.append(0)
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        labels.append(label)
        aucs.append(cfg.get('cv_auc_mean', 0.5))
        stds.append(cfg.get('cv_auc_std', 0.0))
        n_subjects.append(cfg.get('n_subjects', 0))
    return labels, aucs, stds, n_subjects


def main():
    labels, aucs, stds, n_subjects_list = load_results()

    x = np.arange(len(labels))
    bar_width = 0.45

    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    bars = ax.bar(
        x, aucs,
        width=bar_width,
        color=COLORS,
        yerr=stds,
        capsize=6,
        error_kw=dict(elinewidth=1.5, capthick=1.5, ecolor='#333333'),
        zorder=3,
    )

    # Chance line
    ax.axhline(0.5, color='#888888', lw=1.5, ls='--', zorder=2,
               label='Chance (AUC = 0.5)')

    # Value labels above each bar
    for bar, auc, std in zip(bars, aucs, stds):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + std + 0.015,
            f'{auc:.3f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold',
            color='#222222',
        )

    # ── Preliminary annotation ─────────────────────────────────────────────
    # Use the max N across models for the annotation
    max_n = max(n_subjects_list) if n_subjects_list else 55
    ax.text(
        0.5, 0.03,
        f'N={max_n}, results preliminary',
        transform=ax.transAxes,
        ha='center', va='bottom',
        fontsize=9, color='#C0392B',
        style='italic',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FDECEA',
                  edgecolor='#C0392B', alpha=0.85),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('AUC (5-fold CV, ensemble)', fontsize=11)
    ax.set_title(
        "Parkinson's Disease Detection — Model Comparison\n"
        "AUC ± std (5-fold stratified CV, LR×0.5 + SVM×0.25 + XGB×0.25)",
        fontsize=12,
    )
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.8)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / 'model_comparison.png'
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main()
