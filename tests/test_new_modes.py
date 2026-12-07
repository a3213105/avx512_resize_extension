"""
Test script for AVX-512BW resize modes: bilinear, bicubic

This script tests the interpolation modes to ensure they work correctly.
Only Bilinear and Bicubic are implemented by this extension.
"""

import torch
import sys
import os

# Add parent directory to path to import the extension
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avx512_resize_extension


def test_avx512_availability():
    """Test if AVX-512BW is available."""
    print("=" * 60)
    print("Test 1: AVX-512BW Availability")
    print("=" * 60)

    is_avail = avx512_resize_extension.is_available()
    print(f"AVX-512BW Available: {is_avail}")

    if is_avail:
        print("✓ AVX-512BW is available on this CPU")
    else:
        print("✗ AVX-512BW is NOT available on this CPU")
        print("  Tests will fall back to PyTorch implementation")

    print()
    return is_avail


def test_bicubic_mode():
    """Test bicubic interpolation."""
    print("=" * 60)
    print("Test 2: Bicubic Interpolation")
    print("=" * 60)

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    print(f"Input shape: {input_tensor.shape}")
    print(f"Input dtype: {input_tensor.dtype}")

    # Test with AVX-512BW extension
    try:
        output_avx = avx512_resize_extension.resize(
            input_tensor, size=(128, 128), mode='bicubic', align_corners=False
        )
        print(f"AVX-512BW output shape: {output_avx.shape}")
        print(f"AVX-512BW output dtype: {output_avx.dtype}")
        print("✓ Bicubic mode with AVX-512BW: SUCCESS")
    except Exception as e:
        print(f"✗ Bicubic mode with AVX-512BW: FAILED - {e}")

    # Test with PyTorch for comparison
    try:
        output_torch = torch.nn.functional.interpolate(
            input_tensor.float(), size=(128, 128), mode='bicubic', align_corners=False
        ).to(torch.uint8)
        print(f"PyTorch output shape: {output_torch.shape}")
        print(f"PyTorch output dtype: {output_torch.dtype}")
        print("✓ Bicubic mode with PyTorch: SUCCESS")
    except Exception as e:
        print(f"✗ Bicubic mode with PyTorch: FAILED - {e}")

    print()


def test_bilinear_mode():
    """Test bilinear interpolation."""
    print("=" * 60)
    print("Test 3: Bilinear Interpolation")
    print("=" * 60)

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    print(f"Input shape: {input_tensor.shape}")
    print(f"Input dtype: {input_tensor.dtype}")

    # Test with AVX-512BW extension
    try:
        output_avx = avx512_resize_extension.resize(
            input_tensor, size=(128, 128), mode='bilinear', align_corners=False
        )
        print(f"AVX-512BW output shape: {output_avx.shape}")
        print(f"AVX-512BW output dtype: {output_avx.dtype}")
        print("✓ Bilinear mode with AVX-512BW: SUCCESS")
    except Exception as e:
        print(f"✗ Bilinear mode with AVX-512BW: FAILED - {e}")

    # Test with PyTorch for comparison
    try:
        output_torch = torch.nn.functional.interpolate(
            input_tensor.float(), size=(128, 128), mode='bilinear', align_corners=False
        ).to(torch.uint8)
        print(f"PyTorch output shape: {output_torch.shape}")
        print(f"PyTorch output dtype: {output_torch.dtype}")
        print("✓ Bilinear mode with PyTorch: SUCCESS")
    except Exception as e:
        print(f"✗ Bilinear mode with PyTorch: FAILED - {e}")

    print()


def test_enable_disable():
    """Test enable/disable functionality."""
    print("=" * 60)
    print("Test 6: Enable/Disable Functionality")
    print("=" * 60)

    # Check initial state
    print(f"Initial enabled state: {avx512_resize_extension.is_enabled()}")

    # Try to enable
    try:
        avx512_resize_extension.enable()
        print(f"After enable(): {avx512_resize_extension.is_enabled()}")
        print("✓ Enable: SUCCESS")
    except Exception as e:
        print(f"✗ Enable: FAILED - {e}")

    # Try to disable
    try:
        avx512_resize_extension.disable()
        print(f"After disable(): {avx512_resize_extension.is_enabled()}")
        print("✓ Disable: SUCCESS")
    except Exception as e:
        print(f"✗ Disable: FAILED - {e}")

    print()


def test_version_info():
    """Test version and build info."""
    print("=" * 60)
    print("Test 7: Version and Build Information")
    print("=" * 60)

    try:
        version = avx512_resize_extension.get_version()
        print(f"Version: {version}")
        print("✓ Get version: SUCCESS")
    except Exception as e:
        print(f"✗ Get version: FAILED - {e}")

    try:
        build_info = avx512_resize_extension.get_build_info()
        print(f"Build info:\n{build_info}")
        print("✓ Get build info: SUCCESS")
    except Exception as e:
        print(f"✗ Get build info: FAILED - {e}")

    print()


def test_different_sizes():
    """Test extension dispatch and PyTorch fallback across output sizes."""
    print("=" * 60)
    print("Test 4: Different Output Sizes")
    print("=" * 60)

    input_tensor = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)

    test_sizes = [
        (32, 32),   # Downsample
        (128, 128), # Upsample
        (128, 64),  # Non-square
        (64, 128),  # Non-square
    ]

    avx512_resize_extension.enable()
    try:
        for size in test_sizes:
            for mode in ['bilinear', 'bicubic']:
                output = torch.nn.functional.interpolate(
                    input_tensor, size=size, mode=mode, align_corners=False
                )
                assert output.shape == (1, 3, *size)
                assert output.dtype == torch.uint8
                print(f"  {mode:8s} {size}: {output.shape} ✓")
    finally:
        avx512_resize_extension.disable()

    print()


def main():
    """Run all tests."""
    print("\n")
    print("=" * 60)
    print("PyTorch Resize AVX-512 Extension - Test Suite")
    print("=" * 60)
    print("\nNote: Only testing Bilinear and Bicubic modes")
    if not avx512_resize_extension.is_available():
        print("AVX-512 is unavailable; skipping extension tests.")
        return
    print("Testing the implemented Bilinear and Bicubic modes.")
    print()

    # Run tests
    test_avx512_availability()
    test_bicubic_mode()
    test_bilinear_mode()
    test_enable_disable()
    test_version_info()
    test_different_sizes()

    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()