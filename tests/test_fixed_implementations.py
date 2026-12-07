"""
Test script to verify the AVX-512 resize implementations.
Only the Bilinear and Bicubic modes implemented by this package are tested.
"""

import torch
import torch.nn.functional as F
import sys
import os

# Add the parent directory to the module path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the packaged extension modules.
import avx512_resize_extension as avx

_C_bicubic = avx._C_bicubic
_C_bilinear = avx._C_bilinear


def test_bicubic():
    """Test bicubic interpolation with verified implementation."""
    if _C_bicubic is None:
        print("\n⚠ Skipping bicubic test (module not available)")
        return

    print("\n" + "="*60)
    print("Testing BICUBIC Interpolation (Fixed)")
    print("="*60)

    test_cases = [
        # (H_in, W_in, H_out, W_out, align_corners)
        (64, 64, 128, 128, False),  # Upscale 2x
        (128, 128, 64, 64, False),   # Downscale 2x
        (100, 100, 150, 150, False), # Non-integer scale
        (64, 64, 128, 128, True),    # Upscale with align_corners
    ]

    for H_in, W_in, H_out, W_out, align_corners in test_cases:
        print(f"\nTest: {H_in}x{W_in} -> {H_out}x{W_out}, align_corners={align_corners}")

        # Create test image
        input_tensor = torch.randint(0, 256, (1, 3, H_in, W_in), dtype=torch.uint8)

        # PyTorch reference
        output_pytorch = F.interpolate(
            input_tensor.float(),
            size=(H_out, W_out),
            mode='bicubic',
            align_corners=align_corners
        ).byte()

        # AVX-512 verified implementation
        try:
            output_avx512 = _C_bicubic.resize(
                input_tensor,
                (H_out, W_out),
                align_corners
            )

            # Compare
            diff = torch.abs(output_avx512.float() - output_pytorch.float())
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()
            exact_match = (diff == 0).sum().item()
            total_pixels = diff.numel()
            exact_match_rate = exact_match / total_pixels

            print(f"  Max diff: {max_diff:.2f}")
            print(f"  Mean diff: {mean_diff:.4f}")
            print(f"  Exact match rate: {exact_match_rate*100:.2f}%")

            if max_diff <= 1:
                print(f"  ✓ PASS (max diff <= 1)")
            elif max_diff <= 2:
                print(f"  ⚠ ACCEPTABLE (max diff <= 2, likely rounding differences)")
            else:
                print(f"  ✗ FAIL (max diff > 2)")

        except Exception as e:
            print(f"  ✗ Error: {e}")


def test_bilinear():
    """Test bilinear interpolation (should already work)."""
    print("\n" + "="*60)
    print("Testing BILINEAR Interpolation (Should Work)")
    print("="*60)

    test_cases = [
        # (H_in, W_in, H_out, W_out, align_corners)
        (64, 64, 128, 128, False),  # Upscale 2x
        (128, 128, 64, 64, False),   # Downscale 2x
        (64, 64, 128, 128, True),    # Upscale with align_corners
    ]

    for H_in, W_in, H_out, W_out, align_corners in test_cases:
        print(f"\nTest: {H_in}x{W_in} -> {H_out}x{W_out}, align_corners={align_corners}")

        # Create test image
        input_tensor = torch.randint(0, 256, (1, 3, H_in, W_in), dtype=torch.uint8)

        # PyTorch reference
        output_pytorch = F.interpolate(
            input_tensor.float(),
            size=(H_out, W_out),
            mode='bilinear',
            align_corners=align_corners
        ).byte()

        # AVX-512 implementation
        try:
            output_avx512 = _C_bilinear.resize(
                input_tensor,
                (H_out, W_out),
                align_corners
            )

            # Compare
            diff = torch.abs(output_avx512.float() - output_pytorch.float())
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()
            exact_match = (diff == 0).sum().item()
            total_pixels = diff.numel()
            exact_match_rate = exact_match / total_pixels

            print(f"  Max diff: {max_diff:.2f}")
            print(f"  Mean diff: {mean_diff:.4f}")
            print(f"  Exact match rate: {exact_match_rate*100:.2f}%")

            if max_diff <= 1:
                print(f"  ✓ PASS (max diff <= 1)")
            elif max_diff <= 2:
                print(f"  ⚠ ACCEPTABLE (max diff <= 2)")
            else:
                print(f"  ✗ FAIL (max diff > 2)")

        except Exception as e:
            print(f"  ✗ Error: {e}")


if __name__ == "__main__":
    if not avx.is_available():
        print("AVX-512 is unavailable; skipping extension tests.")
        sys.exit(0)
    print("="*60)
    print("PyTorch Resize AVX-512 Extension - Implementation Tests")
    print("="*60)
    print("\nTesting the Bilinear and Bicubic modes implemented by this package.")

    # Test only Bilinear and Bicubic
    test_bilinear()
    test_bicubic()

    print("\n" + "="*60)
    print("Testing Complete")
    print("="*60)
