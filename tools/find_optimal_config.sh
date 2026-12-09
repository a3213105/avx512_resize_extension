#!/bin/bash
# Find the optimal AVX-512 resize configuration for all four kernels
# (bilinear_u8 / bicubic_u8 / bilinear_f32 / bicubic_f32).
#
# The OpenMP pool is fixed by OMP_NUM_THREADS at process start, so this wrapper
# launches one subprocess per thread count and appends the results into a single
# cumulative CSV + combined summary.
#
# Usage:
#   ./tools/find_optimal_config.sh                          # all cases, threads 1 and 8
#   ./tools/find_optimal_config.sh --quick                  # small representative subset
#   ./tools/find_optimal_config.sh --threads "1 4 8"        # custom thread counts
#   ./tools/find_optimal_config.sh --iters 30 --warmup 5

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}
export PYTHONDONTWRITEBYTECODE=1   # keep __pycache__ out of the tree

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Results directory: one timestamped run directory per invocation under results/
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="$PROJECT_ROOT/results/optimal_config_${RUN_STAMP}"
mkdir -p "$RESULTS_DIR"
CSV_OUT="$RESULTS_DIR/optimal_all.csv"
SUMMARY_OUT="$RESULTS_DIR/optimal_all_summary.txt"

# Parse arguments
THREADS="1 8"
MODES="bilinear_u8 bicubic_u8 bilinear_f32 bicubic_f32"
QUICK=false
ITERS=""
WARMUP=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick) QUICK=true; shift ;;
        --threads) THREADS="$2"; shift 2 ;;
        --modes) MODES="$2"; shift 2 ;;
        --iters) ITERS="$2"; shift 2 ;;
        --warmup) WARMUP="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--quick] [--threads '1 4 8'] [--modes 'bilinear_u8 bicubic_u8 bilinear_f32 bicubic_f32'] [--iters N] [--warmup N]"
            exit 0 ;;
        *)
            echo "Unknown option: $1"
            exit 1 ;;
    esac
done

echo "========================================"
echo "AVX-512 Resize (u8 + f32) Optimization Search"
echo "========================================"
echo ""
echo -e "${BLUE}Thread counts : ${THREADS}${NC}"
echo -e "${BLUE}Modes         : ${MODES}${NC}"
echo -e "${BLUE}Mode          : $( [ "$QUICK" = true ] && echo quick || echo all ) cases${NC}"
echo ""

# Prerequisites
if ! $PYTHON_CMD -c "import torch" 2>/dev/null; then
    echo -e "${RED}Error: PyTorch not found${NC}"
    exit 1
fi
if ! $PYTHON_CMD -c "import avx512_resize_extension as avx" 2>/dev/null; then
    echo -e "${RED}Error: AVX-512 extension not found (build it first)${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Prerequisites checked${NC}"
echo ""

# Fresh timestamped run directory for this run (nothing is overwritten).

# Build the extra python args.
PY_ARGS=(--csv-out "$CSV_OUT" --summary-out "$SUMMARY_OUT" --modes $MODES)
[ "$QUICK" = true ] && PY_ARGS+=(--quick)
[ -n "$ITERS" ] && PY_ARGS+=(--iters "$ITERS")
[ -n "$WARMUP" ] && PY_ARGS+=(--warmup "$WARMUP")

# Run one subprocess per thread count, appending into the same CSV.
for t in $THREADS; do
    echo -e "${YELLOW}=== Launching OMP_NUM_THREADS=$t ===${NC}"
    OMP_NUM_THREADS="$t" $PYTHON_CMD "$SCRIPT_DIR/find_optimal_config.py" \
        --results-dir "$RESULTS_DIR" --threads "$t" "${PY_ARGS[@]}"
    echo ""
done

echo ""
echo -e "${GREEN}========================================"
echo "Optimization search completed!"
echo "========================================${NC}"
echo "  CSV     : $CSV_OUT"
echo "  Summary : $SUMMARY_OUT"