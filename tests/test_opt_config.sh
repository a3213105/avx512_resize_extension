#!/bin/bash
# Quick test of optimization configuration search (u8 kernels)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of the tree
# Results land in results/optimal_config_<timestamp>/ (one dir per run)

echo "Testing optimization configuration search (u8 kernels)..."
echo ""

echo "Test: u8 option sweeps (bilinear_u8 / bicubic_u8)"
echo "--------------------------------------------------"
python "$SCRIPT_DIR/find_optimal_config.py" --results-dir "$PROJECT_ROOT/results"

echo ""
echo "All tests completed successfully!"
