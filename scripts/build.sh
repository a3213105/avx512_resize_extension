#!/bin/bash
# Build script for PyTorch Resize AVX-512 Extension

set -e

echo "========================================="
echo "Building PyTorch Resize AVX-512 Extension"
echo "========================================="

# Detect Python command
PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}

# Check if PyTorch is available in the current Python environment
if ! $PYTHON_CMD -c "import torch" 2>/dev/null; then
    echo "❌ PyTorch is not installed in the current Python environment"
    echo "Please install PyTorch first: pip install torch"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# Check PyTorch installation
echo "Checking PyTorch installation..."
$PYTHON_CMD -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Check for AVX-512BW support
echo "Checking CPU capabilities..."
if lscpu | grep -q "avx512bw"; then
    echo "✓ AVX-512BW is supported by CPU"
else
    echo "⚠ AVX-512BW is NOT supported by CPU"
    echo "  The extension will build but will not provide performance benefits"
fi

# Build wheel
echo "Building wheel package..."
"$PYTHON_CMD" setup.py build_ext --inplace bdist_wheel

# Find the built wheel
WHEEL_FILE=$(find dist -name "*.whl" | head -1)

if [ -z "$WHEEL_FILE" ]; then
    echo "❌ Failed to build wheel"
    exit 1
fi

echo "✓ Wheel built successfully: $WHEEL_FILE"

# Test the in-tree build without modifying the active environment.
echo "Testing import..."
"$PYTHON_CMD" -c "import avx512_resize_extension; print(f'Extension version: {avx512_resize_extension.get_version()}')"

# Test availability
echo "Testing AVX-512BW availability..."
"$PYTHON_CMD" -c "import avx512_resize_extension; print(f'AVX-512BW available: {avx512_resize_extension.is_available()}')"

echo ""
echo "========================================="
echo "Build completed successfully!"
echo "========================================="
echo "Wheel file: $WHEEL_FILE"
echo ""
echo "To install on another system:"
echo "  pip install $WHEEL_FILE"
echo ""
echo "To test the extension:"
echo "  python tests/verify_install.py"
echo "  OMP_NUM_THREADS=4 python tests/check_accuracy.py --shape 2,3,128,128 --out 256 256"
