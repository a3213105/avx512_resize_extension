#!/usr/bin/env python3
"""
Simple verification script for PyTorch Resize AVX-512 Extension

This script provides a quick way to verify the extension's correctness and performance.
"""

import torch
import torch.nn.functional as F
import avx512_resize_extension as avx
import time
import numpy as np


def check_availability():
    """Check if the extension is available."""
    print("=" * 80)
    print("1. Checking Extension Availability")
    print("=" * 80)

    print(f"Version: {avx.get_version()}")
    print(f"Available: {avx.is_available()}")
    print(f"Enabled: {avx.is_enabled()}")

    if not avx.is_available():
        print("\n⚠ Extension is not available. Please check installation.")
        return False

    print("\n✓ Extension is available")
    return True


def test_correctness(mode='bilinear'):
    """Test correctness of the extension."""
    print("\n" + "=" * 80)
    print(f"2. Testing Correctness ({mode})")
    print("=" * 80)

    # Create test data
    input_tensor = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
    output_size = (512, 512)

    # Run extension
    try:
        output_ext = avx.resize(input_tensor, output_size, mode=mode, align_corners=False)
        print(f"✓ Extension output shape: {output_ext.shape}")
        print(f"✓ Extension output dtype: {output_ext.dtype}")
    except Exception as e:
        print(f"✗ Extension failed: {e}")
        return False

    # Run PyTorch reference
    try:
        output_pytorch = F.interpolate(
            input_tensor.float(),
            size=output_size,
            mode=mode,
            align_corners=False
        ).to(torch.uint8)
        print(f"✓ PyTorch output shape: {output_pytorch.shape}")
        print(f"✓ PyTorch output dtype: {output_pytorch.dtype}")
    except Exception as e:
        print(f"✗ PyTorch failed: {e}")
        return False

    # Compare results
    diff = torch.abs(output_ext.float() - output_pytorch.float())
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    exact_match_rate = (diff == 0).sum().item() / diff.numel() * 100

    print(f"\nComparison:")
    print(f"  Max difference: {max_diff:.2f}")
    print(f"  Mean difference: {mean_diff:.4f}")
    print(f"  Exact match rate: {exact_match_rate:.2f}%")

    if max_diff == 0:
        print(f"\n✅ PASS: Perfect match!")
        return True
    elif max_diff <= 1:
        print(f"\n✅ PASS: Acceptable difference (<= 1)")
        return True
    elif max_diff <= 2:
        print(f"\n⚠ WARNING: Difference within tolerance (<= 2)")
        return True
    else:
        print(f"\n❌ FAIL: Difference exceeds tolerance (> 2)")
        return False


def test_performance(mode='bilinear', num_runs=10):
    """Test performance of the extension."""
    print("\n" + "=" * 80)
    print(f"3. Testing Performance ({mode})")
    print("=" * 80)

    # Create test data
    input_tensor = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
    output_size = (512, 512)

    # Warmup
    print("Warming up...")
    for _ in range(3):
        _ = avx.resize(input_tensor, output_size, mode=mode, align_corners=False)
        _ = F.interpolate(
            input_tensor.float(),
            size=output_size,
            mode=mode,
            align_corners=False
        ).to(torch.uint8)

    # Benchmark extension
    print(f"\nBenchmarking extension ({num_runs} runs)...")
    times_ext = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = avx.resize(input_tensor, output_size, mode=mode, align_corners=False)
        end = time.perf_counter()
        times_ext.append((end - start) * 1000)

    # Benchmark PyTorch
    print(f"Benchmarking PyTorch ({num_runs} runs)...")
    times_pytorch = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = F.interpolate(
            input_tensor.float(),
            size=output_size,
            mode=mode,
            align_corners=False
        ).to(torch.uint8)
        end = time.perf_counter()
        times_pytorch.append((end - start) * 1000)

    # Calculate statistics
    avg_ext = np.mean(times_ext)
    std_ext = np.std(times_ext)
    avg_pytorch = np.mean(times_pytorch)
    std_pytorch = np.std(times_pytorch)
    speedup = avg_pytorch / avg_ext

    print(f"\nResults:")
    print(f"  Extension: {avg_ext:.3f} ± {std_ext:.3f} ms")
    print(f"  PyTorch:   {avg_pytorch:.3f} ± {std_pytorch:.3f} ms")
    print(f"  Speedup:   {speedup:.2f}x")

    if speedup > 1.0:
        print(f"\n✓ Extension is faster than PyTorch")
    else:
        print(f"\n⚠ Extension is slower than PyTorch")
        print(f"  Note: Current implementation may not use AVX-512BW instructions")

    return True


def main():
    """Main function."""
    print("\n" + "=" * 80)
    print("PyTorch Resize AVX-512 Extension - Verification Script")
    print("=" * 80)

    # Check availability
    if not check_availability():
        return

    # Test bilinear
    print("\n" + "#" * 80)
    print("# Testing Bilinear Mode")
    print("#" * 80)
    bilinear_correct = test_correctness('bilinear')
    bilinear_perf = test_performance('bilinear')

    # Test bicubic
    print("\n" + "#" * 80)
    print("# Testing Bicubic Mode")
    print("#" * 80)
    bicubic_correct = test_correctness('bicubic')
    bicubic_perf = test_performance('bicubic')

    # Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Bilinear Correctness: {'✓ PASS' if bilinear_correct else '✗ FAIL'}")
    print(f"Bicubic Correctness: {'✓ PASS' if bicubic_correct else '✗ FAIL'}")
    print("\nNote: Performance results depend on implementation.")
    print("      Current implementation may not use AVX-512BW instructions.")
    print("=" * 80)


if __name__ == "__main__":
    main()