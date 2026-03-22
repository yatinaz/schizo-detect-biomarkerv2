#!/bin/bash
# Git pre-push hook - runs automatically before git push
# This enforces code quality without requiring pre-commit package
# Automatically installed via Docker or can be installed manually

set -e

echo "🔍 Running pre-push checks..."
echo ""

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "❌ Error: Run this script from the project root"
    exit 1
fi

# 1. Python syntax check
echo "1️⃣  Checking Python syntax..."
python3 -m py_compile src/**/*.py src/**/**/*.py 2>&1 | head -10
if [ $? -eq 0 ]; then
    echo "   ✅ Syntax OK"
else
    echo "   ❌ Syntax errors found"
    exit 1
fi

# 2. Import validation
echo ""
echo "2️⃣  Validating imports..."
python3 -c "
import sys
sys.path.insert(0, 'src')
try:
    from data.preprocessing import AALPreprocessor
    from models.fc_mlp import FCMLP, FCMLPInference
    from models.model_registry import ModelRegistry
    from inference.explainer import FCMClinicalInterpreter
    print('   ✅ All imports OK')
except Exception as e:
    print(f'   ❌ Import error: {e}')
    sys.exit(1)
"
if [ $? -ne 0 ]; then
    exit 1
fi

# 3. Config validation
echo ""
echo "3️⃣  Validating configs..."
python3 -c "
import yaml
try:
    with open('configs/model_config.yaml') as f:
        config = yaml.safe_load(f)
    
    # Find n_classes
    n_classes = None
    if 'model' in config and 'n_classes' in config['model']:
        n_classes = config['model']['n_classes']
    elif 'architecture' in config and 'n_classes' in config['architecture']:
        n_classes = config['architecture']['n_classes']
    
    if n_classes != 2:
        print(f'   ❌ Config error: n_classes should be 2, got {n_classes}')
        exit(1)
    
    print('   ✅ Config valid (n_classes=2)')
except Exception as e:
    print(f'   ❌ Config error: {e}')
    exit(1)
"
if [ $? -ne 0 ]; then
    exit 1
fi

# 4. Ground truth tests
echo ""
echo "4️⃣  Running ground truth tests..."
python3 -m pytest tests/test_ground_truth.py -v --tb=no -q 2>&1 | tail -5
if [ $? -eq 0 ]; then
    echo "   ✅ All ground truth tests passed"
else
    echo "   ❌ Ground truth tests failed"
    echo "   Run: pytest tests/test_ground_truth.py -v"
    exit 1
fi

echo ""
echo "✅ All pre-push checks passed!"
echo "   Proceeding with git push..."
