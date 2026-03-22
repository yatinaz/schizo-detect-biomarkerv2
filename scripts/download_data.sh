#!/bin/bash
# Quick dataset download options for different use cases

set -e  # Exit on error

BASE_URL="https://s3.amazonaws.com/openneuro.org/ds004302"
DATASET_DIR="ds004302-1.0.1"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}================================================${NC}"
echo -e "${BLUE}   OpenNeuro ds004302 Quick Download Tool${NC}"
echo -e "${BLUE}================================================${NC}"
echo ""
echo "Choose download option:"
echo ""
echo "  1) Metadata only (participants.tsv, README) - 10 KB"
echo "  2) Sample subjects (3 subjects for testing) - 450 MB"
echo "  3) Full dataset (all 71 subjects) - 15 GB [USE: ./ds004302-1.0.1.sh]"
echo ""
read -p "Enter choice (1-3): " choice

case $choice in
  1)
    echo -e "\n${GREEN}Downloading metadata only...${NC}"
    mkdir -p $DATASET_DIR
    
    curl -s "${BASE_URL}/README" -o "${DATASET_DIR}/README"
    curl -s "${BASE_URL}/participants.tsv" -o "${DATASET_DIR}/participants.tsv"
    curl -s "${BASE_URL}/participants.json" -o "${DATASET_DIR}/participants.json"
    curl -s "${BASE_URL}/dataset_description.json" -o "${DATASET_DIR}/dataset_description.json"
    
    echo -e "${GREEN}✓ Metadata downloaded to ${DATASET_DIR}/${NC}"
    echo ""
    echo "View participants:"
    echo "  cat ${DATASET_DIR}/participants.tsv"
    ;;
    
  2)
    echo -e "\n${GREEN}Downloading 3 sample subjects...${NC}"
    echo -e "${YELLOW}This will take 5-10 minutes (~450 MB)${NC}"
    echo ""
    
    # Download metadata first
    mkdir -p $DATASET_DIR
    curl -s "${BASE_URL}/README" -o "${DATASET_DIR}/README"
    curl -s "${BASE_URL}/participants.tsv" -o "${DATASET_DIR}/participants.tsv"
    
    # Sample subjects: 1 HC, 1 AVH-, 1 AVH+
    subjects=("sub-19" "sub-30" "sub-55")
    
    for sub in "${subjects[@]}"; do
      echo -e "Downloading ${sub}..."
      mkdir -p "${DATASET_DIR}/${sub}/func"
      curl --create-dirs --progress-bar \
        "${BASE_URL}/${sub}/func/${sub}_task-speech_bold.nii.gz" \
        -o "${DATASET_DIR}/${sub}/func/${sub}_task-speech_bold.nii.gz"
    done
    
    echo -e "\n${GREEN}✓ Sample subjects downloaded${NC}"
    echo ""
    echo "Subjects downloaded:"
    echo "  - sub-19 (Healthy Control)"
    echo "  - sub-30 (Schizophrenia without hallucinations)"
    echo "  - sub-55 (Schizophrenia with hallucinations)"
    echo ""
    echo "Test preprocessing:"
    echo "  python tests/test_system.py"
    ;;
    
  3)
    echo -e "\n${YELLOW}For full dataset, use:${NC}"
    echo "  chmod +x ds004302-1.0.1.sh"
    echo "  ./ds004302-1.0.1.sh"
    echo ""
    echo -e "${YELLOW}Warning: This will download ~15 GB and take 30-60 minutes${NC}"
    ;;
    
  *)
    echo -e "${YELLOW}Invalid choice. Exiting.${NC}"
    exit 1
    ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"
