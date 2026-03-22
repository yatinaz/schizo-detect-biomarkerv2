#!/usr/bin/env python3
"""
Universal Experiment Runner
Executes training experiments with pluggable configurations
"""

import sys
import argparse
from pathlib import Path
import importlib

# Ensure UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError with emoji)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def get_experiment_class(experiment_name: str):
    """
    Dynamically import experiment class
    
    Args:
        experiment_name: Name of experiment (e.g., 'v1_baseline', 'v2_feature_selection')
        
    Returns:
        Experiment class
    """
    # Map experiment names to module paths and class names
    experiment_map = {
        # ── Schizophrenia ──────────────────────────────────────────────────
        'v1_baseline': (
            'src.train.experiments.schizophrenia_fmri.v1_baseline',
            'V1BaselineExperiment',
        ),
        'v2_feature_selection': (
            'src.train.experiments.schizophrenia_fmri.v2_feature_selection',
            'V2FeatureSelectionExperiment',
        ),
        'v3_kfold_cv': (
            'src.train.experiments.schizophrenia_fmri.v3_kfold_cv',
            'V3KFoldCVExperiment',
        ),
        # v2.1: SVM/LR/Shallow-MLP — fixes 45.5% accuracy on n=71 subjects
        'v4_svm_lr': (
            'src.train.experiments.schizophrenia_fmri.v4_svm_lr',
            'V4SVMLRExperiment',
        ),
        # v5: multi-site (ds004302 + ds000030) with ComBat harmonization
        'v5_multisite': (
            'src.train.experiments.schizophrenia_fmri.v5_multisite',
            'V5MultisiteExperiment',
        ),
        # v6: GNN (BrainGCN 2-layer) on 116-node AAL brain graphs
        'v6_gnn': (
            'src.train.experiments.schizophrenia_fmri.v6_gnn',
            'V6GNNExperiment',
        ),
        # ── Parkinson's ────────────────────────────────────────────────────
        'parkinson_fc': (
            'src.train.experiments.parkinson_fmri.train_parkinson_fc',
            'ParkinsonFCExperiment',
        ),
        'parkinson_cv': (
            'src.train.experiments.parkinson_fmri.train_parkinson_cv',
            'ParkinsonCVExperiment',
        ),
        # v1.1: site-leakage fix (ComBat harmonization + SVM/LR)
        'parkinson_v2': (
            'src.train.experiments.parkinson_fmri.train_parkinson_v2',
            'ParkinsonV2Experiment',
        ),
    }

    if experiment_name not in experiment_map:
        available = ', '.join(sorted(experiment_map.keys()))
        raise ValueError(
            f"Unknown experiment: '{experiment_name}'\n"
            f"Available experiments: {available}"
        )
    
    module_path, class_name = experiment_map[experiment_name]
    
    # Import module and get class
    module = importlib.import_module(module_path)
    experiment_class = getattr(module, class_name)
    
    return experiment_class


def main():
    parser = argparse.ArgumentParser(
        description='Run training experiments with configurable pipelines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run V1 baseline with default config
  python scripts/run_experiment.py --experiment v1_baseline
  
  # Run V2 feature selection with default config
  python scripts/run_experiment.py --experiment v2_feature_selection
  
  # Run with custom config
  python scripts/run_experiment.py --experiment v1_baseline --config my_config.yaml
  
  # List available experiments
  python scripts/run_experiment.py --list

Available Experiments:
  v1_baseline           - Full 6670 features, no selection (baseline ~61% accuracy)
  v2_feature_selection  - Literature-based ROI filtering (target >65% accuracy)
  
Future Experiments:
  v3_data_augmentation  - Temporal jittering + noise injection
  v4_transfer_learning  - Pre-trained on larger dataset
        """
    )
    
    parser.add_argument(
        '--experiment',
        type=str,
        help='Name of experiment to run (e.g., v1_baseline, v2_feature_selection)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to experiment config YAML (default: configs/experiments/<experiment>.yaml)'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available experiments and exit'
    )
    
    args = parser.parse_args()
    
    # Handle --list
    if args.list:
        print("\nAvailable Experiments:")
        print("=" * 70)
        rows = [
            ("v1_baseline",         "Schizophrenia", "Full 6670 FC features (MLP baseline)"),
            ("v2_feature_selection","Schizophrenia", "Literature ROI filtering + MLP"),
            ("v3_kfold_cv",         "Schizophrenia", "5-fold CV + literature selection (MLP)"),
            ("v4_svm_lr",           "Schizophrenia", "★ v2.2 — SVM/LR/Shallow-MLP, in-fold ANOVA+PCA"),
            ("v5_multisite",        "Schizophrenia", "★ v5  — Multi-site ds004302+ds000030, ComBat, LR+SVM"),
            ("v6_gnn",              "Schizophrenia", "★ v6  — BrainGCN 2-layer, 116-node AAL graphs"),
            ("parkinson_fc",        "Parkinson's",   "Single split + feature selection (MLP, v1.0)"),
            ("parkinson_cv",        "Parkinson's",   "5-fold CV (MLP, v1.0)"),
            ("parkinson_v2",        "Parkinson's",   "★ v1.1 — ComBat harmonization + SVM/LR"),
        ]
        for name, disease, desc in rows:
            print(f"  {name:<25} [{disease:<13}] {desc}")
        print()
        print("★ = recommended / latest version")
        print()
        return
    
    # Validate arguments
    if not args.experiment:
        parser.error("--experiment is required (or use --list to see options)")
    
    # Determine config path
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = PROJECT_ROOT / "configs" / "experiments" / f"{args.experiment}.yaml"
    
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        print(f"\nDefault config location: configs/experiments/{args.experiment}.yaml")
        print(f"Or specify custom config with --config <path>")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"UNIVERSAL EXPERIMENT RUNNER")
    print(f"{'='*70}")
    print(f"Experiment: {args.experiment}")
    print(f"Config:     {config_path}")
    print(f"{'='*70}\n")
    
    try:
        # Get experiment class
        experiment_class = get_experiment_class(args.experiment)
        
        # Instantiate experiment with config
        experiment = experiment_class(config_path=config_path)
        
        # Run experiment
        results = experiment.run()
        
        # Print final summary
        print(f"\n{'='*70}")
        print("EXPERIMENT RUNNER: SUCCESS ✓")
        print(f"{'='*70}")
        print(f"Experiment:  {args.experiment}")
        print(f"Model:       {results['version_id']}")
        print(f"Accuracy:    {results['metrics']['test_acc']:.3f}")
        print(f"ROC-AUC:     {results['metrics']['test_auc']:.3f}")
        if 'n_features_selected' in results:
            print(f"Features:    {results['n_features_selected']} / 6670")
        print(f"{'='*70}\n")
        
        print("Next steps:")
        print("  1. Restart backend: docker compose restart backend")
        print("  2. Model automatically loaded from registry")
        print("  3. Test with frontend or API")
        print()
        
    except Exception as e:
        print(f"\n❌ EXPERIMENT FAILED")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
