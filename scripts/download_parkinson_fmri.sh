#!/bin/bash
# Download Parkinson's Disease fMRI dataset from OpenNeuro
# Dataset: ds004392 - Parkinson's Disease patients (resting-state fMRI)
# Note: Contains only PD patients. Healthy controls taken from schizophrenia dataset (ds004302)
# Reference: https://openneuro.org/datasets/ds004392

set -e  # Exit on error

DATASET_ID="ds004392"
DATASET_DIR="data/parkinson_fmri"
DATASET_VERSION="1.0.0"

echo "======================================"
echo "Parkinson's fMRI Dataset Downloader"
echo "Dataset: ${DATASET_ID}"
echo "======================================"
echo "NOTE: This dataset contains only PD patients (no controls)"
echo "      Healthy controls will be taken from ds004302 (schizophrenia dataset)"
echo ""

# Create data directory
mkdir -p "$DATASET_DIR"
cd "$DATASET_DIR"

# Check if aws CLI is installed
if ! command -v aws &> /dev/null; then
    echo "❌ AWS CLI not found. Installing..."
    pip install awscli
fi

# Download using OpenNeuro S3 bucket (public access)
echo "📥 Downloading dataset from OpenNeuro..."
echo "   This may take a while depending on your internet connection..."

# OpenNeuro datasets are available via AWS S3
# Format: s3://openneuro.org/{dataset_id}
aws s3 sync --no-sign-request \
    s3://openneuro.org/${DATASET_ID} \
    . \
    --exclude "derivatives/*" \
    --exclude "sourcedata/*"

echo ""
echo "✅ Download complete!"
echo ""

# Show dataset structure
echo "📂 Dataset structure:"
tree -L 2 -d . || find . -type d -maxdepth 2

echo ""
echo "📊 Dataset statistics:"
SUBJECTS=$(find . -type d -name "sub-*" | wc -l)
echo "   Total subjects: ${SUBJECTS}"

# Count participants by group (if participants.tsv exists)
if [ -f "participants.tsv" ]; then
    echo ""
    echo "📋 Participant groups:"
    tail -n +2 participants.tsv | cut -f2 | sort | uniq -c
fi

echo ""
echo "✅ Dataset ready at: $(pwd)"
echo ""
echo "Next steps:"
echo "  1. Review the dataset in: ${DATASET_DIR}"
echo "  2. Check participants.tsv for group labels"
echo "  3. Run training script: python src/train/experiments/parkinson_fmri/train_parkinson_fc.py"
