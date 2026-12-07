"""
Performance benchmark for PyTorch Resize AVX-512 Extension

This script benchmarks the performance of AVX-512BW optimized resize
operations compared to PyTorch's default implementation.
"""

import torch
import time
import sys
import os
from typing import Dict, List, Tuple
import numpy as np

# Add parent directory to path to import the extension
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avx512_resize_extension


class PerformanceBenchmark:
    """Benchmark class for measuring resize performance."""

    def __init__(self, warmup_runs: int = 5, benchmark_runs: int = 20):
        """
        Initialize benchmark.

        Args:
            warmup_runs: Number of warmup runs before benchmarking
            benchmark_runs: Number of benchmark runs for averaging
        """
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.results = {}

    def _warmup(self, func, *args, **kwargs):
        """Run warmup iterations."""
        for _ in range(self.warmup_runs):
            func(*args, **kwargs)

    def _benchmark(self, func, *args, **kwargs) -> Tuple[float, float]:
        """
        Benchmark a function.

        Returns:
            Tuple of (mean_time, std_time) in milliseconds
        """
        times = []

        # Warmup
        self._warmup(func, *args, **kwargs)

        # Synchronize CUDA if available
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Benchmark
        for _ in range(self.benchmark_runs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            end = time.perf_counter()

            # Synchronize CUDA if available
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            times.append((end - start) * 1000)  # Convert to ms

        return np.mean(times), np.std(times)

    def benchmark_mode(
        self,
        input_tensor: torch.Tensor,
        output_size: Tuple[int, int],
        mode: str,
        align_corners: bool = False
    ) -> Dict:
        """
        Benchmark a specific interpolation mode.

        Args:
            input_tensor: Input tensor
            output_size: Output size (H, W)
            mode: Interpolation mode
            align_corners: Whether to align corners

        Returns:
            Dictionary with benchmark results
        """
        print(f"\nBenchmarking {mode} mode:")
        print(f"  Input: {input_tensor.shape} ({input_tensor.dtype})")
        print(f"  Output: {output_size}")

        results = {
            'mode': mode,
            'input_shape': input_tensor.shape,
            'output_size': output_size,
            'avx512_time': None,
            'avx512_std': None,
            'pytorch_time': None,
            'pytorch_std': None,
            'speedup': None,
        }

        # Benchmark AVX-512BW version
        try:
            avx512_func = lambda: avx512_resize_extension.resize(
                input_tensor, size=output_size, mode=mode, align_corners=align_corners
            )
            mean_time, std_time = self._benchmark(avx512_func)
            results['avx512_time'] = mean_time
            results['avx512_std'] = std_time
            print(f"  AVX-512BW: {mean_time:.3f} ± {std_time:.3f} ms")
        except Exception as e:
            print(f"  AVX-512BW: FAILED - {e}")

        # Benchmark PyTorch version
        try:
            # Only pass align_corners for modes that support it
            if mode in ['bilinear', 'bicubic', 'trilinear']:
                pytorch_func = lambda: torch.nn.functional.interpolate(
                    input_tensor.float(), size=output_size, mode=mode, align_corners=align_corners
                ).to(torch.uint8)
            else:
                pytorch_func = lambda: torch.nn.functional.interpolate(
                    input_tensor.float(), size=output_size, mode=mode
                ).to(torch.uint8)
            mean_time, std_time = self._benchmark(pytorch_func)
            results['pytorch_time'] = mean_time
            results['pytorch_std'] = std_time
            print(f"  PyTorch:  {mean_time:.3f} ± {std_time:.3f} ms")
        except Exception as e:
            print(f"  PyTorch:  FAILED - {e}")

        # Calculate speedup
        if results['avx512_time'] and results['pytorch_time']:
            speedup = results['pytorch_time'] / results['avx512_time']
            results['speedup'] = speedup
            print(f"  Speedup:  {speedup:.2f}x")

        return results

    def print_summary(self):
        """Print benchmark summary."""
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)

        if not self.results:
            print("No results to display.")
            return

        print(f"\n{'Mode':<12} {'Input':<20} {'Output':<12} {'AVX-512BW':<12} {'PyTorch':<12} {'Speedup':<10}")
        print("-" * 80)

        for mode, results in self.results.items():
            input_str = f"{results['input_shape'][2]}x{results['input_shape'][3]}"
            output_str = f"{results['output_size'][0]}x{results['output_size'][1]}"

            avx512_str = f"{results['avx512_time']:.3f}ms" if results['avx512_time'] else "N/A"
            pytorch_str = f"{results['pytorch_time']:.3f}ms" if results['pytorch_time'] else "N/A"
            speedup_str = f"{results['speedup']:.2f}x" if results['speedup'] else "N/A"

            print(f"{mode:<12} {input_str:<20} {output_str:<12} {avx512_str:<12} {pytorch_str:<12} {speedup_str:<10}")

        # Calculate average speedup
        speedups = [r['speedup'] for r in self.results.values() if r['speedup'] is not None]
        if speedups:
            avg_speedup = np.mean(speedups)
            print("-" * 80)
            print(f"{'Average Speedup':<48} {avg_speedup:.2f}x")

        print("=" * 80)


def run_benchmark_suite():
    """Run comprehensive benchmark suite."""
    print("\n" + "=" * 80)
    print("PyTorch Resize AVX-512 Extension - Performance Benchmark")
    print("=" * 80)

    # Check AVX-512BW availability
    if not avx512_resize_extension.is_available():
        print("\n⚠ WARNING: AVX-512BW is not available on this CPU")
        print("  Benchmark will still run but AVX-512BW results may not be accurate")
    else:
        print("\n✓ AVX-512BW is available on this CPU")

    # Enable extension
    try:
        avx512_resize_extension.enable()
        print("✓ AVX-512BW extension enabled")
    except Exception as e:
        print(f"⚠ Could not enable extension: {e}")

    # Create benchmark instance
    benchmark = PerformanceBenchmark(warmup_runs=5, benchmark_runs=20)

    # Test configurations for the implemented modes.
    test_configs = [
        # (input_shape, output_size, mode, align_corners)
        ((1, 3, 64, 64), (128, 128), 'bicubic', False),
        ((1, 3, 64, 64), (128, 128), 'bilinear', False),

        ((1, 3, 128, 128), (256, 256), 'bicubic', False),
        ((1, 3, 128, 128), (256, 256), 'bilinear', False),

        ((1, 3, 256, 256), (512, 512), 'bicubic', False),
        ((1, 3, 256, 256), (512, 512), 'bilinear', False),

        ((1, 3, 512, 512), (1024, 1024), 'bicubic', False),
        ((1, 3, 512, 512), (1024, 1024), 'bilinear', False),

        # Test downsampling
        ((1, 3, 512, 512), (256, 256), 'bicubic', False),
        ((1, 3, 512, 512), (256, 256), 'bilinear', False),

        # Test non-square
        ((1, 3, 512, 256), (1024, 512), 'bicubic', False),
        ((1, 3, 512, 256), (1024, 512), 'bilinear', False),

        # Test different channel counts
        ((1, 1, 256, 256), (512, 512), 'bilinear', False),
        ((1, 4, 256, 256), (512, 512), 'bilinear', False),
    ]

    # Run benchmarks
    for input_shape, output_size, mode, align_corners in test_configs:
        input_tensor = torch.randint(0, 256, input_shape, dtype=torch.uint8)

        key = f"{mode}_{input_shape[2]}x{input_shape[3]}_{output_size[0]}x{output_size[1]}"
        results = benchmark.benchmark_mode(input_tensor, output_size, mode, align_corners)
        benchmark.results[key] = results

    # Print summary
    benchmark.print_summary()

    # Print system info
    print("\n" + "=" * 80)
    print("SYSTEM INFORMATION")
    print("=" * 80)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"AVX-512BW available: {avx512_resize_extension.is_available()}")
    print(f"Extension version: {avx512_resize_extension.get_version()}")
    print("=" * 80)


def run_quick_benchmark():
    """Run a quick benchmark with fewer test cases."""
    print("\n" + "=" * 80)
    print("PyTorch Resize AVX-512 Extension - Quick Benchmark")
    print("=" * 80)

    # Check AVX-512BW availability
    if not avx512_resize_extension.is_available():
        print("\n⚠ WARNING: AVX-512BW is not available on this CPU")
    else:
        print("\n✓ AVX-512BW is available on this CPU")

    # Enable extension
    try:
        avx512_resize_extension.enable()
        print("✓ AVX-512BW extension enabled")
    except Exception as e:
        print(f"⚠ Could not enable extension: {e}")

    # Create benchmark instance
    benchmark = PerformanceBenchmark(warmup_runs=3, benchmark_runs=10)

    # Quick test configurations for the implemented modes.
    test_configs = [
        ((1, 3, 256, 256), (512, 512), 'bicubic', False),
        ((1, 3, 256, 256), (512, 512), 'bilinear', False),
    ]

    # Run benchmarks
    for input_shape, output_size, mode, align_corners in test_configs:
        input_tensor = torch.randint(0, 256, input_shape, dtype=torch.uint8)

        key = f"{mode}_{input_shape[2]}x{input_shape[3]}_{output_size[0]}x{output_size[1]}"
        results = benchmark.benchmark_mode(input_tensor, output_size, mode, align_corners)
        benchmark.results[key] = results

    # Print summary
    benchmark.print_summary()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Benchmark PyTorch Resize AVX-512 Extension')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick benchmark with fewer test cases')
    args = parser.parse_args()

    if args.quick:
        run_quick_benchmark()
    else:
        run_benchmark_suite()