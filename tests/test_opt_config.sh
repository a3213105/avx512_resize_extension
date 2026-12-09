#!/bin/bash
# Quick test of optimization configuration search

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of the tree
# Results land in results/optimal_config_<timestamp>/ (one dir per run)

echo "Testing optimization configuration search..."
echo ""

# Test 1: rgb_path variants (NHWC C3 bilinear)
echo "Test 1: rgb_path variants"
echo "-------------------------"
python "$SCRIPT_DIR/test_rgb_path.py"
echo ""

# Test 2: bilinear opt_flags
echo "Test 2: bilinear opt_flags"
echo "-------------------------"
python "$SCRIPT_DIR/test_bilinear_opt_flags.py"
echo ""

# Test 3: bicubic options
echo "Test 3: bicubic options"
echo "-----------------------"
python "$SCRIPT_DIR/test_bicubic_options.py"
echo ""

# Test 4: Combined bilinear rgb_path and opt_flag
echo "Test 4: Combined bilinear rgb_path and opt_flag"
echo "-----------------------------------------------"
python "$SCRIPT_DIR/find_optimal_config.py" --results-dir "$PROJECT_ROOT/results"
echo ""

echo "All tests completed successfully!"