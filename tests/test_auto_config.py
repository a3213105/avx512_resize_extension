#!/usr/bin/env python3
"""
Test automatic configuration based on input dimensions.

This script verifies that the extension automatically selects optimal
optimization flags based on image size and layout.
"""

import sys
import os

# Add parent directory to path to import the extension
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import avx512_resize_extension as avx


def test_bilinear_auto_config():
    """Test bilinear auto-configuration."""
    print("\n=== Testing Bilinear Auto-Configuration ===")

    test_cases = [
        # (name, N, C, H_in, W_in, H_out, W_out, layout, expected_opt_flag)
        ("Small NCHW", 1, 3, 256, 256, 512, 512, "NCHW", 1),  # SPREAD_VPERMB
        ("Medium NCHW", 1, 3, 720, 1280, 1080, 1920, "NCHW", 2),  # VERTICAL_PACK64
        ("Large NCHW", 1, 3, 1080, 1920, 2160, 3840, "NCHW", 2),  # VERTICAL_PACK64
        ("Medium NHWC", 1, 3, 720, 1280, 1080, 1920, "NHWC", 3),  # ALL
    ]

    for name, N, C, H_in, W_in, H_out, W_out, layout, expected_flag in test_cases:
        # Create input tensor
        if layout == "NHWC":
            x = torch.randint(0, 256, (N, C, H_in, W_in), dtype=torch.uint8)
            x = x.to(memory_format=torch.channels_last)
        else:
            x = torch.randint(0, 256, (N, C, H_in, W_in), dtype=torch.uint8)

        # Get opt_flags before resize
        opt_flags_before = avx._C_bilinear.get_opt_flags()

        # Perform resize (this should trigger auto-config)
        try:
            output = avx._C_bilinear.resize(x, (H_out, W_out), False)

            # Get opt_flags after resize
            opt_flags_after = avx._C_bilinear.get_opt_flags()

            # Check if auto-config worked
            if opt_flags_after == expected_flag:
                print(f"✓ {name}: opt_flags = {opt_flags_after} (expected {expected_flag})")
            else:
                print(f"✗ {name}: opt_flags = {opt_flags_after} (expected {expected_flag})")
                return False

        except Exception as e:
            print(f"✗ {name}: Error - {e}")
            return False

    return True


def test_bicubic_auto_config():
    """Test bicubic auto-configuration."""
    print("\n=== Testing Bicubic Auto-Configuration ===")

    test_cases = [
        # (name, N, C, H_in, W_in, H_out, W_out, layout)
        ("Small NCHW", 1, 3, 256, 256, 512, 512, "NCHW"),
        ("Medium NCHW", 1, 3, 720, 1280, 1080, 1920, "NCHW"),
        ("Large NCHW", 1, 3, 1080, 1920, 2160, 3840, "NCHW"),
        ("Medium NHWC", 1, 3, 720, 1280, 1080, 1920, "NHWC"),
        ("Batch NCHW", 4, 3, 720, 1280, 1080, 1920, "NCHW"),
    ]

    for name, N, C, H_in, W_in, H_out, W_out, layout in test_cases:
        # Create input tensor
        if layout == "NHWC":
            x = torch.randint(0, 256, (N, C, H_in, W_in), dtype=torch.uint8)
            x = x.to(memory_format=torch.channels_last)
        else:
            x = torch.randint(0, 256, (N, C, H_in, W_in), dtype=torch.uint8)

        # Perform resize (this should trigger auto-config)
        try:
            output = avx._C_bicubic.resize(x, (H_out, W_out), False)
            print(f"✓ {name}: Auto-configured and resized successfully")
        except Exception as e:
            print(f"✗ {name}: Error - {e}")
            return False

    return True


def test_auto_config_api():
    """Test auto-config API functions."""
    print("\n=== Testing Auto-Config API ===")

    # Test set_auto_config
    try:
        avx.set_auto_config(True)
        print("✓ set_auto_config(True) works")
    except Exception as e:
        print(f"✗ set_auto_config failed: {e}")
        return False

    # Test get_auto_config_info
    try:
        info = avx.get_auto_config_info()
        print(f"✓ get_auto_config_info() returns: {info}")
    except Exception as e:
        print(f"✗ get_auto_config_info failed: {e}")
        return False

    # Test print_auto_config_info
    try:
        avx.print_auto_config_info()
        print("✓ print_auto_config_info() works")
    except Exception as e:
        print(f"✗ print_auto_config_info failed: {e}")
        return False

    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("AVX-512 Resize Extension - Auto-Configuration Test")
    print("=" * 60)

    if not avx.is_available():
        print("ERROR: AVX512BW is not available on this CPU")
        return 1

    print(f"\nExtension version: {avx.get_version()}")
    print(f"Build info:\n{avx.get_build_info()}")

    all_passed = True

    # Test bilinear auto-config
    if not test_bilinear_auto_config():
        all_passed = False

    # Test bicubic auto-config
    if not test_bicubic_auto_config():
        all_passed = False

    # Test auto-config API
    if not test_auto_config_api():
        all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests passed!")
        return 0
    else:
        print("✗ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())