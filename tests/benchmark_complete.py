#!/usr/bin/env python3
"""
Complete performance benchmark for PyTorch Resize AVX-512 Extension

This script benchmarks the performance of AVX-512BW optimized resize
operations compared to PyTorch's default implementation across different
core counts and NUMA configurations.
"""

import torch
import torch.nn.functional as F
import time
import sys
import os
import numpy as np
from typing import Dict, List, Tuple
import json
from datetime import datetime

# Add parent directory to path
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

    def benchmark_resize(
        self,
        input_tensor: torch.Tensor,
        output_size: Tuple[int, int],
        mode: str = 'bilinear',
        align_corners: bool = False,
        use_avx512: bool = True
    ) -> Dict[str, float]:
        """
        Benchmark resize operation.

        Args:
            input_tensor: Input tensor
            output_size: Output size (H, W)
            mode: Interpolation mode
            align_corners: Whether to align corners
            use_avx512: Whether to use AVX-512 extension

        Returns:
            Dictionary with timing results
        """
        # Convert to float32 for PyTorch
        if not use_avx512:
            input_tensor_float = input_tensor.float()
        else:
            input_tensor_float = input_tensor

        # Warmup
        for _ in range(self.warmup_runs):
            if use_avx512:
                _ = avx512_resize_extension.resize(
                    input_tensor_float,
                    output_size,
                    mode=mode,
                    align_corners=align_corners
                )
            else:
                _ = F.interpolate(
                    input_tensor_float,
                    size=output_size,
                    mode=mode,
                    align_corners=align_corners
                )

        # Synchronize CUDA if available
        if input_tensor.is_cuda:
            torch.cuda.synchronize()

        # Benchmark
        times = []
        for _ in range(self.benchmark_runs):
            start = time.perf_counter()

            if use_avx512:
                _ = avx512_resize_extension.resize(
                    input_tensor_float,
                    output_size,
                    mode=mode,
                    align_corners=align_corners
                )
            else:
                _ = F.interpolate(
                    input_tensor_float,
                    size=output_size,
                    mode=mode,
                    align_corners=align_corners
                )

            # Synchronize CUDA if available
            if input_tensor.is_cuda:
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append(end - start)

        times = np.array(times)

        return {
            'mean': float(np.mean(times)),
            'std': float(np.std(times)),
            'min': float(np.min(times)),
            'max': float(np.max(times)),
            'median': float(np.median(times))
        }

    def run_benchmark_suite(
        self,
        input_sizes: List[Tuple[int, int]],
        output_sizes: List[Tuple[int, int]],
        modes: List[str],
        batch_sizes: List[int] = [1],
        device: str = 'cpu'
    ) -> Dict:
        """
        Run complete benchmark suite.

        Args:
            input_sizes: List of input sizes (H, W)
            output_sizes: List of output sizes (H, W)
            modes: List of interpolation modes
            batch_sizes: List of batch sizes
            device: Device to run on ('cpu' or 'cuda')

        Returns:
            Dictionary with all benchmark results
        """
        results = {
            'device': device,
            'avx512_available': avx512_resize_extension.is_available(),
            'timestamp': datetime.now().isoformat(),
            'benchmarks': []
        }

        print(f"\n{'='*80}")
        print(f"Performance Benchmark Suite")
        print(f"{'='*80}")
        print(f"Device: {device}")
        print(f"AVX-512 Available: {results['avx512_available']}")
        print(f"Warmup runs: {self.warmup_runs}")
        print(f"Benchmark runs: {self.benchmark_runs}")
        print(f"{'='*80}\n")

        for batch_size in batch_sizes:
            for input_size in input_sizes:
                for output_size in output_sizes:
                    for mode in modes:
                        # Create input tensor (uint8 for AVX-512 extension)
                        input_tensor = torch.randint(
                            0, 256,
                            (batch_size, 3, input_size[0], input_size[1]),
                            dtype=torch.uint8,
                            device=device
                        )

                        # Determine align_corners based on mode
                        align_corners = mode in ['bilinear', 'bicubic']

                        print(f"\nBenchmark: Batch={batch_size}, "
                              f"Input={input_size}, Output={output_size}, "
                              f"Mode={mode}")

                        # Benchmark AVX-512
                        if results['avx512_available']:
                            print("  Running AVX-512 benchmark...")
                            avx512_times = self.benchmark_resize(
                                input_tensor,
                                output_size,
                                mode=mode,
                                align_corners=align_corners if align_corners else None,
                                use_avx512=True
                            )
                        else:
                            avx512_times = None
                            print("  AVX-512 not available, skipping...")

                        # Benchmark PyTorch
                        print("  Running PyTorch benchmark...")
                        pytorch_times = self.benchmark_resize(
                            input_tensor,
                            output_size,
                            mode=mode,
                            align_corners=align_corners if align_corners else None,
                            use_avx512=False
                        )

                        # Calculate speedup
                        if avx512_times:
                            speedup = pytorch_times['mean'] / avx512_times['mean']
                            print(f"  AVX-512: {avx512_times['mean']*1000:.2f} ms")
                            print(f"  PyTorch: {pytorch_times['mean']*1000:.2f} ms")
                            print(f"  Speedup: {speedup:.2f}x")
                        else:
                            speedup = None
                            print(f"  PyTorch: {pytorch_times['mean']*1000:.2f} ms")

                        # Store results
                        benchmark_result = {
                            'batch_size': batch_size,
                            'input_size': input_size,
                            'output_size': output_size,
                            'mode': mode,
                            'align_corners': align_corners,
                            'avx512_times': avx512_times,
                            'pytorch_times': pytorch_times,
                            'speedup': speedup
                        }

                        results['benchmarks'].append(benchmark_result)

        return results

    def save_results(self, results: Dict, filename: str):
        """
        Save benchmark results to JSON file.

        Args:
            results: Benchmark results dictionary
            filename: Output filename
        """
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {filename}")

    def print_summary(self, results: Dict):
        """
        Print summary of benchmark results.

        Args:
            results: Benchmark results dictionary
        """
        print(f"\n{'='*80}")
        print(f"Performance Summary")
        print(f"{'='*80}\n")

        if not results['avx512_available']:
            print("AVX-512 is not available on this system")
            return

        # Group by mode
        modes = {}
        for benchmark in results['benchmarks']:
            mode = benchmark['mode']
            if mode not in modes:
                modes[mode] = []
            modes[mode].append(benchmark)

        for mode, benchmarks in modes.items():
            print(f"\n{mode.upper()} Interpolation:")
            print(f"{'-'*80}")
            print(f"{'Input':<15} {'Output':<15} {'AVX-512 (ms)':<15} {'PyTorch (ms)':<15} {'Speedup':<10}")
            print(f"{'-'*80}")

            for benchmark in benchmarks:
                input_size = f"{benchmark['input_size'][0]}x{benchmark['input_size'][1]}"
                output_size = f"{benchmark['output_size'][0]}x{benchmark['output_size'][1]}"
                avx512_time = benchmark['avx512_times']['mean'] * 1000 if benchmark['avx512_times'] else 'N/A'
                pytorch_time = benchmark['pytorch_times']['mean'] * 1000
                speedup = f"{benchmark['speedup']:.2f}x" if benchmark['speedup'] else 'N/A'

                print(f"{input_size:<15} {output_size:<15} {avx512_time:<15} {pytorch_time:<15} {speedup:<10}")

        # Calculate average speedup
        speedups = [b['speedup'] for b in results['benchmarks'] if b['speedup'] is not None]
        if speedups:
            avg_speedup = np.mean(speedups)
            print(f"\n{'='*80}")
            print(f"Average Speedup: {avg_speedup:.2f}x")
            print(f"{'='*80}")


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Benchmark PyTorch Resize AVX-512 Extension'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='benchmark_results.json',
        help='Output JSON file for results'
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=5,
        help='Number of warmup runs'
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=20,
        help='Number of benchmark runs'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to run on'
    )

    args = parser.parse_args()

    # Create benchmark instance
    benchmark = PerformanceBenchmark(
        warmup_runs=args.warmup,
        benchmark_runs=args.runs
    )

    # Define test configurations
    input_sizes = [
        (720, 1280),   # 720p
        (1080, 1920),  # 1080p
        (2160, 3840),  # 4K
    ]

    output_sizes = [
        (360, 640),    # Downscale 2x
        (1440, 2560), # Upscale 2x
        (1620, 2880), # Upscale 1.5x
    ]

    modes = ['bilinear', 'bicubic']

    # Run benchmarks
    results = benchmark.run_benchmark_suite(
        input_sizes=input_sizes,
        output_sizes=output_sizes,
        modes=modes,
        batch_sizes=[1],
        device=args.device
    )

    # Save results
    benchmark.save_results(results, args.output)

    # Print summary
    benchmark.print_summary(results)


if __name__ == '__main__':
    main()