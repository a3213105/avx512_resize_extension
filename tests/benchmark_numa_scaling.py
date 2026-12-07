#!/usr/bin/env python3
"""
NUMA Core Scaling Benchmark for PyTorch Resize AVX-512 Extension

This script benchmarks the performance scaling across different core counts
on a specific NUMA node, comparing AVX-512BW implementation with PyTorch.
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
import multiprocessing as mp

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avx512_resize_extension


def set_affinity(core_list):
    """Set CPU affinity for the current process."""
    try:
        import psutil
        p = psutil.Process()
        p.cpu_affinity(core_list)
        return True
    except Exception as e:
        print(f"Warning: Could not set CPU affinity: {e}")
        return False


def benchmark_worker(args):
    """
    Worker function for parallel benchmarking.

    Args:
        args: Tuple of (input_tensor, output_size, mode, align_corners, use_avx512, warmup_runs, benchmark_runs, core_list)

    Returns:
        Dictionary with timing results
    """
    input_tensor, output_size, mode, align_corners, use_avx512, warmup_runs, benchmark_runs, core_list = args

    # Set CPU affinity
    set_affinity(core_list)

    # Convert to float32 for PyTorch
    if not use_avx512:
        input_tensor_float = input_tensor.float()
    else:
        input_tensor_float = input_tensor

    # Warmup
    for _ in range(warmup_runs):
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

    # Benchmark
    times = []
    for _ in range(benchmark_runs):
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


class NUMACoreScalingBenchmark:
    """Benchmark class for measuring core scaling performance."""

    def __init__(self, numa_node: int = 3, warmup_runs: int = 5, benchmark_runs: int = 20):
        """
        Initialize benchmark.

        Args:
            numa_node: NUMA node to use (0-3)
            warmup_runs: Number of warmup runs
            benchmark_runs: Number of benchmark runs
        """
        self.numa_node = numa_node
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.results = {}

        # Get CPU cores for the specified NUMA node
        self.numa_cores = self._get_numa_cores(numa_node)
        print(f"NUMA node {numa_node} cores: {self.numa_cores}")

    def _get_numa_cores(self, numa_node: int) -> List[int]:
        """Get CPU cores for a specific NUMA node."""
        try:
            import subprocess
            result = subprocess.run(
                ['lscpu', '-p=CPU,SOCKET,NODE'],
                capture_output=True,
                text=True
            )

            cores = []
            for line in result.stdout.split('\n'):
                if line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) >= 3:
                    try:
                        cpu = int(parts[0])
                        node = int(parts[2])
                        if node == numa_node:
                            cores.append(cpu)
                    except (ValueError, IndexError):
                        continue

            return sorted(cores)
        except Exception as e:
            print(f"Warning: Could not get NUMA cores: {e}")
            # Fallback to default core ranges
            numa_core_ranges = {
                0: list(range(0, 24)) + list(range(96, 120)),
                1: list(range(24, 48)) + list(range(120, 144)),
                2: list(range(48, 72)) + list(range(144, 168)),
                3: list(range(72, 96)) + list(range(168, 192))
            }
            return numa_core_ranges.get(numa_node, [])

    def run_core_scaling_benchmark(
        self,
        input_size: Tuple[int, int],
        output_size: Tuple[int, int],
        mode: str = 'bilinear',
        core_counts: List[int] = [1, 2, 4, 8, 12, 16]
    ) -> Dict:
        """
        Run core scaling benchmark.

        Args:
            input_size: Input size (H, W)
            output_size: Output size (H, W)
            mode: Interpolation mode
            core_counts: List of core counts to test

        Returns:
            Dictionary with benchmark results
        """
        results = {
            'numa_node': self.numa_node,
            'numa_cores': self.numa_cores,
            'input_size': input_size,
            'output_size': output_size,
            'mode': mode,
            'avx512_available': avx512_resize_extension.is_available(),
            'timestamp': datetime.now().isoformat(),
            'core_scaling': []
        }

        print(f"\n{'='*80}")
        print(f"NUMA Core Scaling Benchmark")
        print(f"{'='*80}")
        print(f"NUMA Node: {self.numa_node}")
        print(f"Available Cores: {len(self.numa_cores)}")
        print(f"Input Size: {input_size}")
        print(f"Output Size: {output_size}")
        print(f"Mode: {mode}")
        print(f"AVX-512 Available: {results['avx512_available']}")
        print(f"{'='*80}\n")

        # Determine align_corners based on mode
        align_corners = mode in ['bilinear', 'bicubic']

        for num_cores in core_counts:
            if num_cores > len(self.numa_cores):
                print(f"\nSkipping {num_cores} cores (only {len(self.numa_cores)} available)")
                continue

            # Select cores to use
            selected_cores = self.numa_cores[:num_cores]
            print(f"\n{'='*80}")
            print(f"Testing with {num_cores} cores: {selected_cores}")
            print(f"{'='*80}")

            # Create input tensor (uint8 for AVX-512 extension)
            input_tensor = torch.randint(0, 256, (1, 3, input_size[0], input_size[1]), dtype=torch.uint8)

            # Benchmark AVX-512
            if results['avx512_available']:
                print(f"\nAVX-512 Benchmark ({num_cores} cores)...")
                avx512_times = benchmark_worker((
                    input_tensor,
                    output_size,
                    mode,
                    align_corners if align_corners else None,
                    True,
                    self.warmup_runs,
                    self.benchmark_runs,
                    selected_cores
                ))
                print(f"  Mean: {avx512_times['mean']*1000:.2f} ms")
                print(f"  Std:  {avx512_times['std']*1000:.2f} ms")
            else:
                avx512_times = None
                print("AVX-512 not available, skipping...")

            # Benchmark PyTorch
            print(f"\nPyTorch Benchmark ({num_cores} cores)...")
            pytorch_times = benchmark_worker((
                input_tensor,
                output_size,
                mode,
                align_corners if align_corners else None,
                False,
                self.warmup_runs,
                self.benchmark_runs,
                selected_cores
            ))
            print(f"  Mean: {pytorch_times['mean']*1000:.2f} ms")
            print(f"  Std:  {pytorch_times['std']*1000:.2f} ms")

            # Calculate speedup
            if avx512_times:
                speedup = pytorch_times['mean'] / avx512_times['mean']
                print(f"\nSpeedup: {speedup:.2f}x")
            else:
                speedup = None

            # Store results
            core_result = {
                'num_cores': num_cores,
                'cores_used': selected_cores,
                'avx512_times': avx512_times,
                'pytorch_times': pytorch_times,
                'speedup': speedup
            }

            results['core_scaling'].append(core_result)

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
        print(f"Core Scaling Summary")
        print(f"{'='*80}\n")

        if not results['avx512_available']:
            print("AVX-512 is not available on this system")
            return

        print(f"{'Cores':<10} {'AVX-512 (ms)':<15} {'PyTorch (ms)':<15} {'Speedup':<10} {'Efficiency':<12}")
        print(f"{'-'*80}")

        baseline_speedup = None
        for i, core_result in enumerate(results['core_scaling']):
            num_cores = core_result['num_cores']
            avx512_time = core_result['avx512_times']['mean'] * 1000 if core_result['avx512_times'] else 'N/A'
            pytorch_time = core_result['pytorch_times']['mean'] * 1000
            speedup = f"{core_result['speedup']:.2f}x" if core_result['speedup'] else 'N/A'

            # Calculate efficiency (speedup / num_cores)
            if core_result['speedup']:
                efficiency = (core_result['speedup'] / num_cores) * 100
                efficiency_str = f"{efficiency:.1f}%"

                # Store baseline for comparison
                if i == 0:
                    baseline_speedup = core_result['speedup']
            else:
                efficiency_str = 'N/A'

            print(f"{num_cores:<10} {avx512_time:<15} {pytorch_time:<15} {speedup:<10} {efficiency_str:<12}")

        # Calculate scaling efficiency
        if baseline_speedup and len(results['core_scaling']) > 1:
            last_speedup = results['core_scaling'][-1]['speedup']
            last_cores = results['core_scaling'][-1]['num_cores']
            ideal_speedup = baseline_speedup * last_cores
            scaling_efficiency = (last_speedup / ideal_speedup) * 100

            print(f"\n{'='*80}")
            print(f"Scaling Efficiency: {scaling_efficiency:.1f}%")
            print(f"{'='*80}")


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(
        description='NUMA core scaling benchmark for PyTorch Resize AVX-512 Extension'
    )
    parser.add_argument(
        '--numa-node',
        type=int,
        default=3,
        choices=[0, 1, 2, 3],
        help='NUMA node to use (default: 3)'
    )
    parser.add_argument(
        '--input-size',
        type=str,
        default='1080,1920',
        help='Input size (H,W) (default: 1080,1920)'
    )
    parser.add_argument(
        '--output-size',
        type=str,
        default='1440,2560',
        help='Output size (H,W) (default: 1440,2560)'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='bilinear',
        choices=['bilinear', 'bicubic'],
        help='Interpolation mode (default: bilinear)'
    )
    parser.add_argument(
        '--core-counts',
        type=str,
        default='1,2,4,8,12,16',
        help='Comma-separated list of core counts to test (default: 1,2,4,8,12,16)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='numa_core_scaling_results.json',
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

    args = parser.parse_args()

    # Parse sizes
    input_size = tuple(map(int, args.input_size.split(',')))
    output_size = tuple(map(int, args.output_size.split(',')))
    core_counts = list(map(int, args.core_counts.split(',')))

    # Create benchmark instance
    benchmark = NUMACoreScalingBenchmark(
        numa_node=args.numa_node,
        warmup_runs=args.warmup,
        benchmark_runs=args.runs
    )

    # Run benchmarks
    results = benchmark.run_core_scaling_benchmark(
        input_size=input_size,
        output_size=output_size,
        mode=args.mode,
        core_counts=core_counts
    )

    # Save results
    benchmark.save_results(results, args.output)

    # Print summary
    benchmark.print_summary(results)


if __name__ == '__main__':
    main()