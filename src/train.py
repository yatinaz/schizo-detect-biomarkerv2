"""
DEPRECATED: Legacy Training Script

This script has been replaced by the new experiment system.
Please use: python scripts/run_experiment.py --experiment <name>

Available experiments:
  - v1_baseline          : Baseline model with all features
  - v2_feature_selection : Literature-based feature selection

For more information, see EXPERIMENT_QUICKSTART.md
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))


if __name__ == "__main__":
    print("\n" + "="*70)
    print("⚠️  DEPRECATION WARNING")
    print("="*70)
    print("src/train.py is deprecated and no longer functional.")
    print()
    print("Please use the new experiment system:")
    print()
    print("  # List available experiments")
    print("  python scripts/run_experiment.py --list")
    print()
    print("  # Run baseline experiment")
    print("  python scripts/run_experiment.py --experiment v1_baseline")
    print()
    print("  # Run feature selection experiment")
    print("  python scripts/run_experiment.py --experiment v2_feature_selection")
    print()
    print("Benefits of the new system:")
    print("  ✓ Versioned experiment configurations (YAML)")
    print("  ✓ Reusable training components")
    print("  ✓ Easy experiment comparison")
    print("  ✓ Plugin architecture for new research ideas")
    print()
    print("See EXPERIMENT_QUICKSTART.md for detailed guide.")
    print("="*70 + "\n")
    
    sys.exit(1)
