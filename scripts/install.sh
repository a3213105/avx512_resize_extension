#!/bin/bash
# Installation script for PyTorch Resize AVX-512 Extension

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "========================================="
echo "PyTorch Resize AVX-512 Extension Installer"
echo "========================================="
echo ""

# Check Python
echo -e "${YELLOW}Checking Python...${NC}"
PYTHON_CMD=${PYTHON_CMD:-$(command -v python3 || command -v python)}
if [ -z "$PYTHON_CMD" ]; then
    echo -e "${RED}Error: Python is not installed${NC}"
    exit 1
fi
$PYTHON_CMD --version

# Check PyTorch
echo -e "${YELLOW}Checking PyTorch...${NC}"
if ! $PYTHON_CMD -c "import torch" 2>/dev/null; then
    echo -e "${RED}Error: PyTorch is not installed${NC}"
    echo "Please install PyTorch first: https://pytorch.org/get-started/locally/"
    exit 1
fi
$PYTHON_CMD -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Check CPU capabilities
echo -e "${YELLOW}Checking CPU capabilities...${NC}"
if lscpu | grep -q "avx512bw"; then
    echo -e "${GREEN}✓ AVX-512BW is supported${NC}"
else
    echo -e "${YELLOW}⚠ AVX-512BW is NOT supported${NC}"
    echo "The extension will build but won't provide performance benefits"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if already installed
echo -e "${YELLOW}Checking if extension is already installed...${NC}"
if $PYTHON_CMD -c "import avx512_resize_extension" 2>/dev/null; then
    echo -e "${YELLOW}Extension is already installed${NC}"
    read -p "Reinstall? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 0
    fi
    echo -e "${YELLOW}Uninstalling existing package distributions...${NC}"
    for DIST_NAME in pytorch-resize-avx512-extension avx512_resize_extension; do
        if "$PYTHON_CMD" -m pip show "$DIST_NAME" >/dev/null 2>&1; then
            "$PYTHON_CMD" -m pip uninstall -y "$DIST_NAME"
        fi
    done
fi

# Build and install
echo ""
echo -e "${YELLOW}Building and installing extension...${NC}"
echo ""

# Build wheel
$PYTHON_CMD setup.py bdist_wheel

# Find the wheel file
WHEEL_FILE=$(ls dist/pytorch_resize_avx512_extension-*.whl | head -n 1)

if [ -z "$WHEEL_FILE" ]; then
    echo -e "${RED}Error: Failed to build wheel${NC}"
    exit 1
fi

# Install wheel
"$PYTHON_CMD" -m pip install "$WHEEL_FILE"

# Verify installation
echo ""
echo -e "${YELLOW}Verifying installation...${NC}"
$PYTHON_CMD -c "import avx512_resize_extension; print(f'Extension version: {avx512_resize_extension.get_version()}')"
$PYTHON_CMD -c "import avx512_resize_extension; print(f'AVX-512BW available: {avx512_resize_extension.is_available()}')"

# Run quick test
echo ""
echo -e "${YELLOW}Running quick test...${NC}"
$PYTHON_CMD -c "
import torch
import avx512_resize_extension

# Test basic functionality
input = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
output = avx512_resize_extension.resize(input, size=(448, 448))
print(f'✓ Basic resize test passed: {input.shape} -> {output.shape}')
"

echo ""
echo -e "${GREEN}=========================================${NC}"
echo -e "${GREEN}Installation completed successfully!${NC}"
echo -e "${GREEN}=========================================${NC}"
echo ""
echo "Quick start:"
echo "  import torch"
echo "  import avx512_resize_extension"
echo "  avx512_resize_extension.enable()"
echo "  output = torch.nn.functional.interpolate(input, size=(448, 448), mode='bilinear')"
echo ""
echo "For more information, see README.md or VERIFICATION_GUIDE.md"