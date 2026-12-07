#!/usr/bin/env python3
"""
Comprehensive accuracy verification for AVX512 resize modes.
Compares AVX512 implementation with PyTorch reference implementation.

Note: This extension currently implements Bilinear and Bicubic modes only.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict


def compute_accuracy_stats(our_result, pytorch_result, mode_name):
    """
    Compute detailed accuracy statistics between two tensors.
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
    diff_counts = defaultdict(int)
    for diff in abs_diff.flatten():
        if diff == 0:
            diff_counts[0] += 1
        elif diff == 1:
            diff_counts[1] += 1
        elif diff == 2:
            diff_counts[2] += 1
        elif diff == 3:
            diff_counts[3] += 1
        elif diff <= 10:
            diff_counts[10] += 1
        else:
            diff_counts[100] += 1

    # Find error locations
    error_mask = abs_diff > 0
    if error_mask.any():
        error_locations = np.where(error_mask)
        first_error_idx = tuple(loc[0] for loc in error_locations)
        first_error_diff = abs_diff[first_error_idx]
    else:
        first_error_idx = None
        first_error_diff = 0

    return {
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'median_diff': median_diff,
        'std_diff': std_diff,
        'exact_match_rate': exact_match_rate,
        'diff_counts': dict(diff_counts),
        'first_error_idx': first_error_idx,
        'first_error_diff': first_error_diff,
        'total_pixels': total_pixels
    }


def test_bilinear(input_tensor, output_size):
    """Test bilinear interpolation."""
    try:
        import avx512_resize_extension as avx
        our_result = avx._C_bilinear.resize(input_tensor, output_size, False)
    except Exception as e:
        print(f"  ✗ Failed to run AVX512 bilinear: {e}")
        return None

    # PyTorch reference
    pytorch_result = F.interpolate(
        input_tensor.float(),
        size=output_size,
        mode='bilinear',
        align_corners=False
    ).to(torch.uint8)

    return our_result, pytorch_result


def test_bicubic(input_tensor, output_size):
    """Test bicubic interpolation."""
    try:
        import avx512_resize_extension as avx
        our_result = avx._C_bicubic.resize(input_tensor, output_size, False)
    except Exception as e:
        print(f"  ✗ Failed to run AVX512 bicubic: {e}")
        return None

    # PyTorch reference
    pytorch_result = F.interpolate(
        input_tensor.float(),
        size=output_size,
        mode='bicubic',
        align_corners=False
    ).to(torch.uint8)

    return our_result, pytorch_result


def test_bilinear_channels_last_rgb_paths():
    """Check V7 RGB block paths against legacy gathers and PyTorch."""
    import avx512_resize_extension as avx

    cases = [
        (64, 128),     # PERMB-friendly upsample
        (512, 256),    # PERMT2B-friendly downsample
        (1024, 256),   # SPLIT8-friendly downsample
        (1024, 64),    # GATHER fallback for wide source spans
    ]
    for input_size, output_size in cases:
        input_tensor = torch.randint(
            0, 256, (1, 3, input_size, input_size), dtype=torch.uint8
        ).contiguous(memory_format=torch.channels_last)
        for align_corners in (False, True):
            reference = F.interpolate(
                input_tensor.float(),
                size=(output_size, output_size),
                mode="bilinear",
                align_corners=align_corners,
            ).to(torch.uint8)
            outputs = {
                path: avx._C_bilinear.resize(
                    input_tensor,
                    (output_size, output_size),
                    align_corners,
                    rgb_path=path,
                )
                for path in ("cached", "cached_nosplit", "legacy")
            }
            assert torch.equal(outputs["cached"], outputs["legacy"])
            assert torch.equal(outputs["cached_nosplit"], outputs["legacy"])
            for output in outputs.values():
                difference = (output.to(torch.int16) - reference.to(torch.int16)).abs()
                assert difference.max().item() <= 1
    print("NHWC C3 V7 path regression: 24/24 cases passed")


def print_stats(stats, mode_name, test_name):
    """Print accuracy statistics."""
    print(f"\n{'='*70}")
    print(f"Mode: {mode_name.upper()} - {test_name}")
    print(f"{'='*70}")
    print(f"  Maximum difference:  {stats['max_diff']:.0f}")
    print(f"  Mean difference:     {stats['mean_diff']:.4f}")
    print(f"  Median difference:   {stats['median_diff']:.4f}")
    print(f"  Std deviation:       {stats['std_diff']:.4f}")
    print(f"  Exact match rate:    {stats['exact_match_rate']:.2f}%")

    print(f"\n  Difference Distribution:")
    for diff, count in sorted(stats['diff_counts'].items()):
        pct = count / stats['total_pixels'] * 100
        if diff == 0:
            print(f"    0 pixels:  {count:10d} ({pct:.2f}%)")
        elif diff == 1:
            print(f"    1 pixel:   {count:10d} ({pct:.2f}%)")
        elif diff == 2:
            print(f"    2 pixels:  {count:10d} ({pct:.2f}%)")
        elif diff == 3:
            print(f"    3 pixels:  {count:10d} ({pct:.2f}%)")
        elif diff == 10:
            print(f"    4-10:      {count:10d} ({pct:.2f}%)")
        else:
            print(f"    11+:       {count:10d} ({pct:.2f}%)")

    if stats['first_error_idx'] is not None:
        print(f"\n  First error location: {stats['first_error_idx']}")
        print(f"  First error value: {stats['first_error_diff']:.0f}")

    # Determine pass/fail
    if stats['max_diff'] == 0:
        print(f"\n  ✓ PASS: Perfect match!")
    elif stats['max_diff'] <= 1:
        print(f"\n  ✓ PASS: Maximum difference is acceptable (<= 1)")
    elif stats['max_diff'] <= 3:
        print(f"\n  ⚠ WARNING: Maximum difference is within tolerance (<= 3)")
    else:
        print(f"\n  ✗ FAIL: Maximum difference exceeds tolerance (> 3)")

    return stats['max_diff'] <= 3


def main():
    """Main test function."""
    import avx512_resize_extension as avx
    if not avx.is_available():
        print("AVX-512 is unavailable; skipping extension accuracy tests.")
        return

    print("="*70)
    print("PyTorch Resize AVX-512 Extension - Comprehensive Accuracy Verification")
    print("="*70)
    print("\nNote: Testing the implemented Bilinear and Bicubic modes.")

    # Test configurations
    test_configs = [
        ((1, 3, 128, 128), (112, 112), "Downscale 128->112"),
        ((1, 3, 128, 128), (256, 256), "Upscale 2x 128->256"),
        ((1, 3, 256, 256), (128, 128), "Downscale 2x 256->128"),
        ((1, 3, 224, 224), (448, 448), "Upscale 2x 224->448"),
        ((1, 3, 512, 512), (256, 256), "Downscale 2x 512->256"),
    ]

    # Modes currently implemented by this extension.
    modes = [
        ('bilinear', test_bilinear),
        ('bicubic', test_bicubic),
    ]

    # Set random seed for reproducibility
    torch.manual_seed(42)

    # Track results
    all_results = {}

    for mode_name, test_func in modes:
        print(f"\n\n{'#'*70}")
        print(f"# Testing {mode_name.upper()} interpolation mode")
        print(f"{'#'*70}")

        mode_results = []

        for input_shape, output_size, test_name in test_configs:
            # Create test input
            input_tensor = torch.randint(0, 256, input_shape, dtype=torch.uint8)

            # Run test
            result = test_func(input_tensor, output_size)

            if result is None:
                print(f"\n  ✗ {test_name}: Test failed")
                mode_results.append((test_name, None, None))
                continue

            our_result, pytorch_result = result

            # Compute statistics
            stats = compute_accuracy_stats(our_result, pytorch_result, mode_name)

            # Print results
            passed = print_stats(stats, mode_name, test_name)

            mode_results.append((test_name, stats, passed))

        all_results[mode_name] = mode_results

    # Print summary
    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    for mode_name, mode_results in all_results.items():
        print(f"\n{mode_name.upper()}:")
        passed_count = sum(1 for _, _, passed in mode_results if passed)
        total_count = len(mode_results)

        for test_name, stats, passed in mode_results:
            if stats is None:
                status = "✗ ERROR"
                max_diff = "N/A"
            else:
                status = "✓ PASS" if passed else "✗ FAIL"
                max_diff = f"{stats['max_diff']:.0f}"

            print(f"  {test_name:25s} {status:10s} (max_diff={max_diff})")

        print(f"  Mode summary: {passed_count}/{total_count} tests passed")

    test_bilinear_channels_last_rgb_paths()

    print(f"\n{'='*70}")
    print("Test complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()