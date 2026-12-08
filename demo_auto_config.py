#!/usr/bin/env python3
"""
Demo script showing automatic configuration in action.

This script demonstrates how the extension automatically selects
optimal configuration based on input dimensions and layout.
"""

import torch
import avx512_resize_extension as avx
import time


def demo_auto_config():
    """Demonstrate auto-configuration for different use cases."""
    print("=" * 70)
    print("AVX-512 Resize Extension - Auto-Configuration Demo")
    print("=" * 70)

    if not avx.is_available():
        print("ERROR: AVX512BW is not available on this CPU")
        return

    print(f"\nExtension version: {avx.get_version()}")
    print(f"Build info:\n{avx.get_build_info()}")

    # Test cases
    test_cases = [
        {
            "name": "Small Image (256x256 -> 512x512)",
            "input": (1, 3, 256, 256),
            "output": (512, 512),
            "mode": "bilinear",
            "layout": "NCHW"
        },
        {
            "name": "Medium Image (720p -> 1080p)",
            "input": (1, 3, 720, 1280),
            "output": (1080, 1920),
            "mode": "bilinear",
            "layout": "NCHW"
        },
        {
            "name": "Large Image (1080p -> 4K)",
            "input": (1, 3, 1080, 1920),
            "output": (2160, 3840),
            "mode": "bilinear",
            "layout": "NCHW"
        },
        {
            "name": "NHWC Medium Image (720p -> 1080p)",
            "input": (1, 3, 720, 1280),
            "output": (1080, 1920),
            "mode": "bilinear",
            "layout": "NHWC"
        },
        {
            "name": "Batch Processing (N=4, 720p -> 1080p)",
            "input": (4, 3, 720, 1280),
            "output": (1080, 1920),
            "mode": "bicubic",
            "layout": "NCHW"
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'=' * 70}")
        print(f"Test Case {i}: {case['name']}")
        print(f"{'=' * 70}")

        # Create input tensor
        if case["layout"] == "NHWC":
            x = torch.randint(0, 256, case["input"], dtype=torch.uint8)
            x = x.to(memory_format=torch.channels_last)
        else:
            x = torch.randint(0, 256, case["input"], dtype=torch.uint8)

        print(f"Input shape: {tuple(x.shape)}")
        print(f"Output size: {case['output']}")
        print(f"Mode: {case['mode']}")
        print(f"Layout: {case['layout']}")

        # Get configuration before resize
        print("\n--- Before Resize ---")
        avx.print_auto_config_info()

        # Perform resize
        start_time = time.time()
        if case["mode"] == "bilinear":
            output = avx._C_bilinear.resize(x, case["output"], False)
        else:
            output = avx._C_bicubic.resize(x, case["output"], False)
        elapsed = time.time() - start_time

        # Get configuration after resize
        print("\n--- After Resize ---")
        avx.print_auto_config_info()

        print(f"\nOutput shape: {tuple(output.shape)}")
        print(f"Resize time: {elapsed*1000:.3f} ms")

        # Interpret configuration
        if case["mode"] == "bilinear":
            opt_flags = avx._C_bilinear.get_opt_flags()
            if opt_flags == 1:
                print("Configuration: SPREAD_VPERMB (optimized for small images)")
            elif opt_flags == 2:
                print("Configuration: VERTICAL_PACK64 (optimized for medium/large images)")
            elif opt_flags == 3:
                print("Configuration: ALL (optimized for NHWC layout)")
            else:
                print(f"Configuration: opt_flags={opt_flags}")

    print("\n" + "=" * 70)
    print("Demo completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    demo_auto_config()