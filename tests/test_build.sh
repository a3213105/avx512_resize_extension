#!/bin/bash
# Quick test script to verify the extension can be built

set -e

echo "========================================="
echo "Quick Build Test"
echo "========================================="

# Check Python
echo "Checking Python..."
PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}
$PYTHON_CMD --version

# Check PyTorch
echo "Checking PyTorch..."
$PYTHON_CMD -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Check CPU capabilities
echo "Checking CPU capabilities..."
if lscpu | grep -q "avx512bw"; then
    echo "✓ AVX-512BW is supported"
else
    echo "⚠ AVX-512BW is NOT supported (extension will build but won't provide benefits)"
fi

# Try to build
echo ""
echo "Attempting to build extension..."
$PYTHON_CMD setup.py build_ext --inplace

# Test import
echo ""
echo "Testing import..."
$PYTHON_CMD -c "import avx512_resize_extension; print('✓ Extension imported successfully')"

# Test availability
echo ""
echo "Testing AVX-512BW availability..."
$PYTHON_CMD -c "import avx512_resize_extension; print(f'AVX-512BW available: {avx512_resize_extension.is_available()}')"

echo ""
echo "========================================="
echo "Build test completed successfully!"
echo "========================================="