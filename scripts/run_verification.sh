#!/bin/bash
# Full verification: installation check + accuracy report for all four kernels.
#
# Combines the two verification tools:
#   1. scripts/verify_install.py  - import / CPU ISA / kernel accuracy /
#                                   interception checks (all four kernels)
#   2. scripts/check_accuracy.py  - per-channel error statistics vs PyTorch
#
# Usage:
#   ./scripts/run_verification.sh                       # random 1x3x128x128 -> 256x256
#   ./scripts/run_verification.sh --shape 2 3 512 512 --out 224 224
#   ./scripts/run_verification.sh --image img.png --out 512 512

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OMP_NUM_THREADS PYTHONDONTWRITEBYTECODE=1

ACC_ARGS=("--f32" "--interception")
SRC_ARGS=(--shape 1 3 128 128 --out 256 256)   # default source
while [[ $# -gt 0 ]]; do
    case $1 in
        --shape) SRC_ARGS=(--shape "$2" "$3" "$4" "$5"); shift 5 ;;
        --image) SRC_ARGS=(--image "$2"); shift 2 ;;
        --out)   SRC_ARGS+=(--out "$2" "$3"); shift 3 ;;
        --layout) SRC_ARGS+=(--layout "$2"); shift 2 ;;
        --align-corners) ACC_ARGS+=(--align-corners); shift ;;
        -h|--help)
            echo "Usage: $0 [--shape N C H W --out H W | --image PATH] [--layout nchw|nhwc] [--align-corners]"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=========================================================="
echo " AVX-512 Resize Extension - full verification"
echo " OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "=========================================================="

echo ""
echo "### Step 1/2: verify_install.py (install + ISA + kernels + interception)"
$PYTHON_CMD "$SCRIPT_DIR/verify_install.py"
STEP1=$?

echo ""
echo "### Step 2/2: check_accuracy.py (per-channel error statistics)"
$PYTHON_CMD "$SCRIPT_DIR/check_accuracy.py" "${SRC_ARGS[@]}" "${ACC_ARGS[@]}"
STEP2=$?

if [ "$STEP1" -eq 0 ] && [ "$STEP2" -eq 0 ]; then
    echo ""
    echo "ALL VERIFICATION STEPS PASSED"
    exit 0
else
    echo ""
    echo "VERIFICATION FAILED (verify_install=$STEP1, check_accuracy=$STEP2)"
    exit 1
fi
