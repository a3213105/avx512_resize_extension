"""
Benchmark script for PyTorch Resize AVX-512 Extension
"""

import torch
import torch.nn.functional as F
import time
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avx512_resize_extension


def benchmark_resize(
    input_tensor,
    output_size,
    mode='bilinear',
    align_corners=False,
    num_iterations=100,
    warmup_iterations=10
):
    """
    Benchmark resize operation.

    Args:
        input_tensor: Input tensor
        output_size: Output size (H, W)
        mode: Interpolation mode
        align_corners: Whether to align corners
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations

    Returns:
        Average time in milliseconds
    """
    # Warmup
    for _ in range(warmup_iterations):
        _ = F.interpolate(input_tensor, size=output_size, mode=mode, align_corners=align_corners)

    # Synchronize CUDA if needed
    if input_tensor.is_cuda:
        torch.cuda.synchronize()

    # Benchmark
    start_time = time.time()
    for _ in range(num_iterations):
        _ = F.interpolate(input_tensor, size=output_size, mode=mode, align_corners=align_corners)

    if input_tensor.is_cuda:
        torch.cuda.synchronize()

    end_time = time.time()

    # Calculate average time
    avg_time_ms = (end_time - start_time) * 1000 / num_iterations

    return avg_time_ms


def run_benchmark():
    """Run comprehensive benchmark."""
    print("=" * 80)
    print("PyTorch Resize AVX-512 Extension Benchmark")
    print("=" * 80)

    # Check availability
    print("\nChecking AVX-512BW availability...")
    if not avx512_resize_extension.is_available():
        print("❌ AVX-512BW is not available on this CPU")
        print("   Benchmark will compare PyTorch's AVX2 implementation only")
        print()
        return False

    print("✓ AVX-512BW is available")
    print()

    # Test configurations
    test_configs = [
        # (batch, channels, height, width, output_height, output_width, description)
        (1, 3, 224, 224, 448, 448, "ImageNet upscaling (2x)"),
        (1, 3, 448, 448, 224, 224, "ImageNet downscaling (0.5x)"),
        (1, 3, 512, 512, 256, 256, "HD downscaling (0.5x)"),
        (1, 3, 256, 256, 512, 512, "HD upscaling (2x)"),
        (1, 1, 224, 224, 448, 448, "Grayscale upscaling (2x)"),
        (1, 4, 224, 224, 448, 448, "RGBA upscaling (2x)"),
        (4, 3, 224, 224, 448, 448, "Batch processing (batch=4)"),
        (8, 3, 224, 224, 448, 448, "Batch processing (batch=8)"),
    ]

    print("Running benchmarks...")
    print()

    results = []

    for batch, channels, h_in, w_in, h_out, w_out, desc in test_configs:
        print(f"Test: {desc}")
        print(f"  Input:  ({batch}, {channels}, {h_in}, {w_in})")
        print(f"  Output: ({batch}, {channels}, {h_out}, {w_out})")

        # Create test input
        input_tensor = torch.randint(0, 256, (batch, channels, h_in, w_in), dtype=torch.uint8)

        # Benchmark without AVX-512BW
        print("  Benchmarking PyTorch (AVX2)...")
        time_pytorch = benchmark_resize(input_tensor, (h_out, w_out))
        print(f"    Time: {time_pytorch:.3f} ms")

        # Benchmark with AVX-512BW
        avx512_resize_extension.enable()
        print("  Benchmarking AVX-512BW...")
        try:
            time_avx512 = benchmark_resize(input_tensor, (h_out, w_out))
            print(f"    Time: {time_avx512:.3f} ms")

            # Calculate speedup
            speedup = time_pytorch / time_avx512
            print(f"    Speedup: {speedup:.2f}x")

            results.append({
                'description': desc,
                'input_shape': (batch, channels, h_in, w_in),
                'output_shape': (batch, channels, h_out, w_out),
                'time_pytorch': time_pytorch,
                'time_avx512': time_avx512,
                'speedup': speedup,
            })
        except Exception as e:
            print(f"    ⚠ AVX-512BW benchmark failed: {e}")
            results.append({
                'description': desc,
                'input_shape': (batch, channels, h_in, w_in),
                'output_shape': (batch, channels, h_out, w_out),
                'time_pytorch': time_pytorch,
                'time_avx512': None,
                'speedup': None,
            })
        finally:
            avx512_resize_extension.disable()

        print()

    # Print summary
    print("=" * 80)
    print("Benchmark Summary")
    print("=" * 80)
    print()
    print(f"{'Test':<40} {'PyTorch (ms)':<15} {'AVX-512 (ms)':<15} {'Speedup':<10}")
    print("-" * 80)

    total_speedup = 0
    valid_speedups = 0

    for result in results:
        desc = result['description']
        time_pytorch = result['time_pytorch']
        time_avx512 = result['time_avx512']
        speedup = result['speedup']

        if speedup is not None:
            print(f"{desc:<40} {time_pytorch:<15.3f} {time_avx512:<15.3f} {speedup:<10.2f}x")
            total_speedup += speedup
            valid_speedups += 1
        else:
            print(f"{desc:<40} {time_pytorch:<15.3f} {'N/A':<15} {'N/A':<10}")

    print("-" * 80)

    if valid_speedups > 0:
        avg_speedup = total_speedup / valid_speedups
        print(f"{'Average speedup':<40} {'':<15} {'':<15} {avg_speedup:<10.2f}x")
        print()

        # Performance categories
        print("Performance Categories:")
        print(f"  Average speedup: {avg_speedup:.2f}x")
        print(f"  Best speedup: {max(r['speedup'] for r in results if r['speedup']):.2f}x")
        print(f"  Worst speedup: {min(r['speedup'] for r in results if r['speedup']):.2f}x")
        print()

        # Count improvements
        improved = sum(1 for r in results if r['speedup'] and r['speedup'] > 1.0)
        total = len(results)
        print(f"Tests with improvement: {improved}/{total} ({improved/total*100:.1f}%)")

    print()
    print("=" * 80)

    return True


def run_quick_benchmark():
    """Run a quick benchmark with a single test case."""
    print("Quick Benchmark")
    print("=" * 60)

    # Check availability
    if not avx512_resize_extension.is_available():
        print("❌ AVX-512BW is not available")
        return False

    # Create test input
    input_tensor = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)

    # Benchmark without AVX-512BW
    print("Benchmarking PyTorch (AVX2)...")
    time_pytorch = benchmark_resize(input_tensor, (448, 448))
    print(f"  Time: {time_pytorch:.3f} ms")

    # Benchmark with AVX-512BW
    avx512_resize_extension.enable()
    print("Benchmarking AVX-512BW...")
    time_avx512 = benchmark_resize(input_tensor, (448, 448))
    print(f"  Time: {time_avx512:.3f} ms")

    # Calculate speedup
    speedup = time_pytorch / time_avx512
    print(f"Speedup: {speedup:.2f}x")

    avx512_resize_extension.disable()

    return True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        success = run_quick_benchmark()
    else:
        success = run_benchmark()

    sys.exit(0 if success else 1)