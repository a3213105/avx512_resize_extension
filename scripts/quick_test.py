#!/usr/bin/env python3
"""
Quick test script for AVX-512 resize extension.
Tests basic functionality after installation.
"""

import sys
import torch
import avx512_resize_extension


def quick_test():
    """Run quick test."""
    # Test basic functionality
    input = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    output = avx512_resize_extension.resize(input, size=(448, 448))
    print(f'✓ Basic resize test passed: {input.shape} -> {output.shape}')


if __name__ == '__main__':
    quick_test()