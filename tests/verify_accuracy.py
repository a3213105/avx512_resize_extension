#!/usr/bin/env python3
"""
Accuracy verification script for AVX512-VNNI bicubic interpolation.
Compares our implementation with PyTorch's reference implementation.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import avx512_resize_extension as avx

_C_bicubic = avx._C_bicubic


def compute_accuracy_stats(our_result, pytorch_result):
    """
    Compute accuracy statistics between two tensors.
    """
    # Convert to numpy for easier computation
    our_np = our_result.numpy()
    pytorch_np = pytorch_result.numpy()

    # Compute absolute differences
    abs_diff = np.abs(our_np.astype(np.float32) - pytorch_np.astype(np.float32))

    # Statistics
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    median_diff = np.median(abs_diff)
    std_diff = np.std(abs_diff)

    # Count exact matches
    exact_matches = np.sum(abs_diff == 0)
    total_pixels = abs_diff.size
    exact_match_rate = exact_matches / total_pixels * 100

    # Count differences by magnitude
    diff_0 = np.sum(abs_diff == 0)
    diff_1 = np.sum(abs_diff == 1)
    diff_2 = np.sum(abs_diff == 2)
    diff_3 = np.sum(abs_diff == 3)
    diff_4_plus = np.sum(abs_diff >= 4)

    return {
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'median_diff': median_diff,
        'std_diff': std_diff,
        'exact_match_rate': exact_match_rate,
        'diff_distribution': {
            '0': diff_0,
            '1': diff_1,
            '2': diff_2,
            '3': diff_3,
            '4+': diff_4_plus
        }
    }


def test_case(input_size, output_size, test_name):
    """
    Test a specific input/output size configuration.
    """
    print(f"\n{'='*70}")
    print(f"Test Case: {test_name}")
    print(f"{'='*70}")
    print(f"Input size:  {input_size}")
    print(f"Output size: {output_size}")

    # Create test input
    input_tensor = torch.randint(0, 256, input_size, dtype=torch.uint8)

    # Compute with PyTorch
    pytorch_result = torch.nn.functional.interpolate(
        input_tensor.float(),
        size=output_size[2:],
        mode='bicubic',
        align_corners=False
    ).to(torch.uint8)

    # Compute with our implementation
    our_result = _C_bicubic.resize(input_tensor, output_size[2:], False)

    # Compute accuracy statistics
    stats = compute_accuracy_stats(our_result, pytorch_result)

    # Print results
    print(f"\nAccuracy Statistics:")
    print(f"  Maximum difference:  {stats['max_diff']:.0f}")
    print(f"  Mean difference:     {stats['mean_diff']:.4f}")
    print(f"  Median difference:   {stats['median_diff']:.4f}")
    print(f"  Std deviation:       {stats['std_diff']:.4f}")
    print(f"  Exact match rate:    {stats['exact_match_rate']:.2f}%")

    print(f"\nDifference Distribution:")
    print(f"  0 pixels:  {stats['diff_distribution']['0']:10d} ({stats['diff_distribution']['0']/our_result.numel()*100:.2f}%)")
    print(f"  1 pixel:   {stats['diff_distribution']['1']:10d} ({stats['diff_distribution']['1']/our_result.numel()*100:.2f}%)")
    print(f"  2 pixels:  {stats['diff_distribution']['2']:10d} ({stats['diff_distribution']['2']/our_result.numel()*100:.2f}%)")
    print(f"  3 pixels:  {stats['diff_distribution']['3']:10d} ({stats['diff_distribution']['3']/our_result.numel()*100:.2f}%)")
    print(f"  4+ pixels: {stats['diff_distribution']['4+']:10d} ({stats['diff_distribution']['4+']/our_result.numel()*100:.2f}%)")

    # Check if results are acceptable
    if stats['max_diff'] <= 3:
        print(f"\n✓ PASS: Maximum difference is within acceptable range (<= 3)")
    else:
        print(f"\n✗ FAIL: Maximum difference exceeds acceptable range (> 3)")

    return stats


def main():
    """
    Main test function.
    """
    if not avx.is_available():
        print("AVX-512 is unavailable; skipping extension accuracy tests.")
        return

    print("="*70)
    print("AVX512-VNNI Bicubic Interpolation Accuracy Verification")
    print("="*70)

    # Test various configurations
    test_cases = [
        ((1, 3, 256, 256), (1, 3, 512, 512), "2x Upscale (256 -> 512)"),
        ((1, 3, 512, 512), (1, 3, 256, 256), "2x Downscale (512 -> 256)"),
        ((1, 3, 128, 128), (1, 3, 256, 256), "2x Upscale (128 -> 256)"),
        ((1, 3, 1024, 1024), (1, 3, 512, 512), "2x Downscale (1024 -> 512)"),
        ((1, 3, 256, 256), (1, 3, 384, 384), "1.5x Upscale (256 -> 384)"),
        ((1, 3, 384, 384), (1, 3, 256, 256), "1.5x Downscale (384 -> 256)"),
    ]

    all_stats = []
    for input_size, output_size, test_name in test_cases:
        stats = test_case(input_size, output_size, test_name)
        all_stats.append((test_name, stats))

    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")

    all_pass = True
    for test_name, stats in all_stats:
        status = "✓ PASS" if stats['max_diff'] <= 3 else "✗ FAIL"
        print(f"{test_name:30s} {status} (max_diff={stats['max_diff']:.0f})")
        if stats['max_diff'] > 3:
            all_pass = False

    print(f"\n{'='*70}")
    if all_pass:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()