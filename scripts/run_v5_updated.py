"""
Run v5 multisite experiment using the updated preprocessing pipeline.

Points dataset dirs at the original data in schizo-detect-biomarker-main
and forces reprocessing so the new Fisher-Z + GSR features are computed.
The old cache (raw Pearson r) is bypassed via force_preprocess=True.
"""

import sys
from pathlib import Path

# Ensure src/ is on the path (matches how tests and the API run)
_repo_root = Path(__file__).parent.parent
if str(_repo_root / 'src') not in sys.path:
    sys.path.insert(0, str(_repo_root / 'src'))
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ── Paths ──────────────────────────────────────────────────────────────────
ORIG = Path(r"C:\Users\yatin\Downloads\schizo-detect-biomarker-main\schizo-detect-biomarker-main")

# New cache dir in the current workspace — keeps old cache intact
NEW_CACHE = Path(__file__).parent.parent / "data" / "cache_multisite_v2"
NEW_CACHE.mkdir(parents=True, exist_ok=True)

DATASET_CONFIGS = [
    {
        'dir':       ORIG / 'ds000030',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'ds000030',
    },
    {
        'dir':       ORIG / 'cobre_bids',
        'label_col': 'diagnosis',
        'label_map': {'CONTROL': 0, 'SCHZ': 1},
        'site':      'cobre',
    },
]

# ── Run ────────────────────────────────────────────────────────────────────
from src.train.experiments.schizophrenia_fmri.v5_multisite import V5MultisiteExperiment

config = {
    'dataset_configs':  DATASET_CONFIGS,
    'cache_dir':        str(NEW_CACHE),
    'force_preprocess': False,   # cache already built — load it
}

experiment = V5MultisiteExperiment(config)
results = experiment.run()

print(f"\n{'='*60}")
print(f"DONE")
print(f"  AUC  : {results['mean_auc']:.4f}")
print(f"  Acc  : {results['mean_acc']:.4f}")
print(f"  Model: {results['best_model'].upper()}")
print(f"{'='*60}")
