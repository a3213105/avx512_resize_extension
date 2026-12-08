#!/bin/bash
# Find optimal optimization configuration for AVX-512 resize extension
# Tests rgb_path, bilinear opt_flags, and bicubic options to find best performance

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Results directory
RESULTS_DIR="$PROJECT_ROOT/results/optimal_config"
mkdir -p "$RESULTS_DIR"

# Parse arguments
FULL_COMBINATIONS=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --full-combinations)
            FULL_COMBINATIONS=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--full-combinations]"
            echo "  --full-combinations: Test all combinations of bicubic options (144 tests per case)"
            exit 1
            ;;
    esac
done

echo "========================================"
echo "AVX-512 Resize Optimization Search"
echo "========================================"
echo ""

# Check prerequisites
if ! python -c "import torch" 2>/dev/null; then
    echo -e "${RED}Error: PyTorch not found${NC}"
    exit 1
fi

if ! python -c "import avx512_resize_extension as avx" 2>/dev/null; then
    echo -e "${RED}Error: AVX-512 extension not found${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Prerequisites checked${NC}"
echo ""

# Run Python script
if [ "$FULL_COMBINATIONS" = true ]; then
    echo -e "${YELLOW}Running with full bicubic combinations (144 tests per case)${NC}"
    echo ""
    python "$SCRIPT_DIR/find_optimal_config.py" --results-dir "$RESULTS_DIR" --full-combinations
else
    python "$SCRIPT_DIR/find_optimal_config.py" --results-dir "$RESULTS_DIR"
fi

echo ""
echo -e "${GREEN}========================================"
echo "Optimization search completed!"
echo "========================================${NC}"