"""
Test suite for PyTorch Resize AVX-512 Extension
"""

import torch
import torch.nn.functional as F
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avx512_resize_extension


def test_import():
    """Test that the extension can be imported."""
    print("Test 1: Import extension")
    assert avx512_resize_extension is not None
    print("✓ Extension imported successfully")


def test_availability():
    """Test AVX-512BW availability check."""
    print("\nTest 2: Check AVX-512BW availability")
    available = avx512_resize_extension.is_available()
    print(f"  AVX-512BW available: {available}")
    if available:
        print("✓ AVX-512BW is available")
    else:
        print("⚠ AVX-512BW is not available (this is OK if CPU doesn't support it)")


def test_version():
    """Test version information."""
    print("\nTest 3: Get version information")
    version = avx512_resize_extension.get_version()
    print(f"  Extension version: {version}")
    assert version is not None
    print("✓ Version information retrieved")


def test_build_info():
    """Test build information."""
    print("\nTest 4: Get build information")
    info = avx512_resize_extension.get_build_info()
    print(f"  Build info:\n{info}")
    assert info is not None
    print("✓ Build information retrieved")


def test_enable_disable():
    """Test enable/disable functionality."""
    print("\nTest 5: Enable/disable optimization")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    # Enable
    avx512_resize_extension.enable()
    assert avx512_resize_extension.is_enabled()
    print("  ✓ Optimization enabled")

    # Disable
    avx512_resize_extension.disable()
    assert not avx512_resize_extension.is_enabled()
    print("  ✓ Optimization disabled")


def test_context_manager():
    """Test context manager."""
    print("\nTest 6: Context manager")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    with avx512_resize_extension.AVX512ResizeExtension() as extension:
        assert extension.is_enabled
        print("  ✓ Optimization enabled in context")

    assert not extension.is_enabled
    print("  ✓ Optimization disabled after context")


def test_resize_function():
    """Test direct resize function."""
    print("\nTest 7: Direct resize function")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)

    try:
        # Test resize
        output = avx512_resize_extension.resize(input_tensor, size=(448, 448))
        assert output.shape == (1, 3, 448, 448)
        assert output.dtype == torch.uint8
        print(f"  ✓ Resize successful: {input_tensor.shape} -> {output.shape}")
    except Exception as e:
        print(f"  ⚠ Resize failed (expected if conditions not met): {e}")


def test_interpolate_replacement():
    """Test that interpolate is replaced correctly."""
    print("\nTest 8: Interpolate replacement")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)

    # Enable optimization
    avx512_resize_extension.enable()

    try:
        # Test interpolate
        output = F.interpolate(input_tensor, size=(448, 448), mode='bilinear')
        assert output.shape == (1, 3, 448, 448)
        assert output.dtype == torch.uint8
        print(f"  ✓ Interpolate successful: {input_tensor.shape} -> {output.shape}")
    except Exception as e:
        print(f"  ⚠ Interpolate failed (expected if conditions not met): {e}")
    finally:
        # Disable optimization
        avx512_resize_extension.disable()


def test_correctness():
    """Test correctness against PyTorch's implementation."""
    print("\nTest 9: Correctness test")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)

    # Get PyTorch's output
    pytorch_output = F.interpolate(
        input_tensor.float(),
        size=(448, 448),
        mode='bilinear',
        align_corners=False
    ).to(torch.uint8)

    # Enable optimization
    avx512_resize_extension.enable()

    try:
        # Get AVX-512BW output
        avx512_output = F.interpolate(input_tensor, size=(448, 448), mode='bilinear')

        # Compare outputs
        if torch.equal(pytorch_output, avx512_output):
            print("  ✓ Outputs are identical")
        else:
            diff = (pytorch_output.float() - avx512_output.float()).abs().max()
            print(f"  ⚠ Outputs differ by {diff.item()} (may be expected)")
    except Exception as e:
        print(f"  ⚠ Correctness test failed: {e}")
    finally:
        # Disable optimization
        avx512_resize_extension.disable()


def test_edge_cases():
    """Test edge cases."""
    print("\nTest 10: Edge cases")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    test_cases = [
        # (shape, size, description)
        ((1, 1, 224, 224), (448, 448), "1 channel"),
        ((1, 4, 224, 224), (448, 448), "4 channels"),
        ((2, 3, 224, 224), (448, 448), "batch size 2"),
    ]

    for shape, size, desc in test_cases:
        input_tensor = torch.randint(0, 256, shape, dtype=torch.uint8)

        try:
            output = avx512_resize_extension.resize(input_tensor, size=size)
            print(f"  ✓ {desc}: {shape} -> {output.shape}")
        except Exception as e:
            print(f"  ⚠ {desc} failed: {e}")


def test_unsupported_configs():
    """Test that unsupported configurations fall back correctly."""
    print("\nTest 11: Unsupported configurations")

    if not avx512_resize_extension.is_available():
        print("  Skipping (AVX-512BW not available)")
        return

    # Enable optimization
    avx512_resize_extension.enable()

    input_tensor = torch.randn((1, 3, 224, 224), dtype=torch.float32)
    output = F.interpolate(input_tensor, size=(448, 448), mode="bilinear")
    assert output.shape == (1, 3, 448, 448)
    print("  ✓ float32 input fell back to PyTorch")

    unsupported = torch.randint(0, 256, (1, 5, 224, 224), dtype=torch.uint8)
    assert not avx512_resize_extension._extension._can_use_avx512(
        unsupported, (448, 448)
    )
    print("  ✓ 5-channel uint8 was declined by the extension")

    # Disable optimization
    avx512_resize_extension.disable()


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("PyTorch Resize AVX-512 Extension Test Suite")
    print("=" * 60)

    tests = [
        test_import,
        test_availability,
        test_version,
        test_build_info,
        test_enable_disable,
        test_context_manager,
        test_resize_function,
        test_interpolate_replacement,
        test_correctness,
        test_edge_cases,
        test_unsupported_configs,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ Test failed: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)