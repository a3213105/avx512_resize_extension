#!/usr/bin/env python3
"""
Complete Test Suite for PyTorch Resize AVX-512 Extension

This script runs the complete test suite including:
1. Functional correctness tests
2. Performance benchmarks
3. NUMA core scaling tests
4. Comparison report generation
"""

import subprocess
import sys
import os
import json
from datetime import datetime
import argparse


def run_command(cmd, description):
    """Run a command and return success status."""
    print(f"\n{'='*80}")
    print(f"Running: {description}")
    print(f"{'='*80}")
    print(f"Command: {cmd}\n")

    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)

    if result.returncode == 0:
        print(f"\n✓ {description} completed successfully")
        return True
    else:
        print(f"\n✗ {description} failed with return code {result.returncode}")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description='Complete test suite for PyTorch Resize AVX-512 Extension'
    )
    parser.add_argument(
        '--skip-functional',
        action='store_true',
        help='Skip functional correctness tests'
    )
    parser.add_argument(
        '--skip-performance',
        action='store_true',
        help='Skip performance benchmarks'
    )
    parser.add_argument(
        '--skip-numa',
        action='store_true',
        help='Skip NUMA core scaling tests'
    )
    parser.add_argument(
        '--numa-node',
        type=int,
        default=3,
        choices=[0, 1, 2, 3],
        help='NUMA node for core scaling tests (default: 3)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='test_results',
        help='Output directory for test results'
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get current directory
    test_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(test_dir)

    # Test results
    test_results = {
        'timestamp': datetime.now().isoformat(),
        'tests': {}
    }

    print(f"\n{'='*80}")
    print(f"PyTorch Resize AVX-512 Extension - Complete Test Suite")
    print(f"{'='*80}")
    print(f"Project Directory: {project_dir}")
    print(f"Test Directory: {test_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"{'='*80}")

    # Change to project directory
    os.chdir(project_dir)

    # Test 1: Functional Correctness
    if not args.skip_functional:
        print(f"\n{'#'*80}")
        print(f"# Phase 1: Functional Correctness Tests")
        print(f"{'#'*80}")

        success = run_command(
            f'"{sys.executable}" "{test_dir}/test_fixed_implementations.py"',
            "Functional Correctness Tests"
        )

        test_results['tests']['functional'] = {
            'status': 'passed' if success else 'failed',
            'timestamp': datetime.now().isoformat()
        }

        if not success:
            print("\n⚠ Functional tests failed. Continuing with other tests...")
    else:
        print("\n⏭ Skipping functional correctness tests")
        test_results['tests']['functional'] = {
            'status': 'skipped',
            'timestamp': datetime.now().isoformat()
        }

    # Test 2: Performance Benchmarks
    if not args.skip_performance:
        print(f"\n{'#'*80}")
        print(f"# Phase 2: Performance Benchmarks")
        print(f"{'#'*80}")

        output_file = os.path.join(args.output_dir, 'performance_benchmark.json')

        success = run_command(
            f'"{sys.executable}" "{test_dir}/benchmark_complete.py" --output "{output_file}"',
            "Performance Benchmarks"
        )

        test_results['tests']['performance'] = {
            'status': 'passed' if success else 'failed',
            'timestamp': datetime.now().isoformat(),
            'output_file': output_file
        }

        # Load performance results
        if success and os.path.exists(output_file):
            with open(output_file, 'r') as f:
                perf_results = json.load(f)
                test_results['performance_results'] = perf_results
    else:
        print("\n⏭ Skipping performance benchmarks")
        test_results['tests']['performance'] = {
            'status': 'skipped',
            'timestamp': datetime.now().isoformat()
        }

    # Test 3: NUMA Core Scaling
    if not args.skip_numa:
        print(f"\n{'#'*80}")
        print(f"# Phase 3: NUMA Core Scaling Tests")
        print(f"{'#'*80}")

        output_file = os.path.join(args.output_dir, f'numa_scaling_node{args.numa_node}.json')

        success = run_command(
            f'"{sys.executable}" "{test_dir}/benchmark_numa_scaling.py" '
            f'--numa-node {args.numa_node} --output "{output_file}"',
            f"NUMA Core Scaling (Node {args.numa_node})"
        )

        test_results['tests']['numa_scaling'] = {
            'status': 'passed' if success else 'failed',
            'timestamp': datetime.now().isoformat(),
            'output_file': output_file,
            'numa_node': args.numa_node
        }

        # Load NUMA scaling results
        if success and os.path.exists(output_file):
            with open(output_file, 'r') as f:
                numa_results = json.load(f)
                test_results['numa_scaling_results'] = numa_results
    else:
        print("\n⏭ Skipping NUMA core scaling tests")
        test_results['tests']['numa_scaling'] = {
            'status': 'skipped',
            'timestamp': datetime.now().isoformat()
        }

    # Generate Comparison Report
    print(f"\n{'#'*80}")
    print(f"# Phase 4: Generating Comparison Report")
    print(f"{'#'*80}")

    report_file = os.path.join(args.output_dir, 'comparison_report.md')
    generate_comparison_report(test_results, report_file)

    test_results['tests']['report'] = {
        'status': 'completed',
        'timestamp': datetime.now().isoformat(),
        'output_file': report_file
    }

    # Save test results
    results_file = os.path.join(args.output_dir, 'test_results.json')
    with open(results_file, 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Test Suite Complete")
    print(f"{'='*80}")
    print(f"Results saved to: {results_file}")
    print(f"Comparison report: {report_file}")

    # Print summary
    print(f"\n{'='*80}")
    print(f"Test Summary")
    print(f"{'='*80}")

    for test_name, test_info in test_results['tests'].items():
        status = test_info['status']
        status_symbol = '✓' if status == 'passed' else '✗' if status == 'failed' else '⏭'
        print(f"{status_symbol} {test_name}: {status.upper()}")

    # Check if all tests passed
    all_passed = all(
        test_info['status'] in ['passed', 'skipped', 'completed']
        for test_info in test_results['tests'].values()
    )

    if all_passed:
        print(f"\n{'='*80}")
        print(f"✓ All tests completed successfully!")
        print(f"{'='*80}")
        return 0
    else:
        print(f"\n{'='*80}")
        print(f"✗ Some tests failed. Please check the output above.")
        print(f"{'='*80}")
        return 1


def generate_comparison_report(test_results, output_file):
    """Generate comparison report in Markdown format."""
    report = []

    report.append("# PyTorch Resize AVX-512 Extension - Performance Comparison Report")
    report.append("")
    report.append(f"**Generated:** {test_results['timestamp']}")
    report.append("")

    # Test Summary
    report.append("## Test Summary")
    report.append("")
    report.append("| Test | Status |")
    report.append("|------|--------|")

    for test_name, test_info in test_results['tests'].items():
        status = test_info['status']
        status_symbol = '✓' if status == 'passed' else '✗' if status == 'failed' else '⏭'
        report.append(f"| {test_name} | {status_symbol} {status.upper()} |")

    report.append("")

    # Performance Results
    if 'performance_results' in test_results:
        report.append("## Performance Benchmarks")
        report.append("")

        perf_results = test_results['performance_results']

        if perf_results.get('avx512_available'):
            report.append("### Overall Performance")
            report.append("")
            report.append("| Mode | Input Size | Output Size | AVX-512 (ms) | PyTorch (ms) | Speedup |")
            report.append("|------|------------|-------------|--------------|--------------|---------|")

            for benchmark in perf_results['benchmarks']:
                mode = benchmark['mode']
                input_size = f"{benchmark['input_size'][0]}x{benchmark['input_size'][1]}"
                output_size = f"{benchmark['output_size'][0]}x{benchmark['output_size'][1]}"
                avx512_time = f"{benchmark['avx512_times']['mean']*1000:.2f}" if benchmark['avx512_times'] else 'N/A'
                pytorch_time = f"{benchmark['pytorch_times']['mean']*1000:.2f}"
                speedup = f"{benchmark['speedup']:.2f}x" if benchmark['speedup'] else 'N/A'

                report.append(f"| {mode} | {input_size} | {output_size} | {avx512_time} | {pytorch_time} | {speedup} |")

            report.append("")

            # Calculate average speedup per mode
            report.append("### Average Speedup by Mode")
            report.append("")
            report.append("| Mode | Average Speedup |")
            report.append("|------|-----------------|")

            modes = {}
            for benchmark in perf_results['benchmarks']:
                mode = benchmark['mode']
                if mode not in modes:
                    modes[mode] = []
                if benchmark['speedup']:
                    modes[mode].append(benchmark['speedup'])

            for mode, speedups in modes.items():
                avg_speedup = sum(speedups) / len(speedups)
                report.append(f"| {mode} | {avg_speedup:.2f}x |")

            report.append("")
        else:
            report.append("⚠ AVX-512 is not available on this system")
            report.append("")

    # NUMA Core Scaling Results
    if 'numa_scaling_results' in test_results:
        report.append("## NUMA Core Scaling")
        report.append("")

        numa_results = test_results['numa_scaling_results']

        if numa_results.get('avx512_available'):
            report.append(f"### NUMA Node {numa_results['numa_node']}")
            report.append("")
            report.append(f"**Input Size:** {numa_results['input_size'][0]}x{numa_results['input_size'][1]}")
            report.append(f"**Output Size:** {numa_results['output_size'][0]}x{numa_results['output_size'][1]}")
            report.append(f"**Mode:** {numa_results['mode']}")
            report.append("")

            report.append("| Cores | AVX-512 (ms) | PyTorch (ms) | Speedup | Efficiency |")
            report.append("|-------|--------------|--------------|---------|------------|")

            for core_result in numa_results['core_scaling']:
                num_cores = core_result['num_cores']
                avx512_time = f"{core_result['avx512_times']['mean']*1000:.2f}" if core_result['avx512_times'] else 'N/A'
                pytorch_time = f"{core_result['pytorch_times']['mean']*1000:.2f}"
                speedup = f"{core_result['speedup']:.2f}x" if core_result['speedup'] else 'N/A'

                if core_result['speedup']:
                    efficiency = (core_result['speedup'] / num_cores) * 100
                    efficiency_str = f"{efficiency:.1f}%"
                else:
                    efficiency_str = 'N/A'

                report.append(f"| {num_cores} | {avx512_time} | {pytorch_time} | {speedup} | {efficiency_str} |")

            report.append("")

            # Calculate scaling efficiency
            if len(numa_results['core_scaling']) > 1:
                baseline_speedup = numa_results['core_scaling'][0]['speedup']
                last_speedup = numa_results['core_scaling'][-1]['speedup']
                last_cores = numa_results['core_scaling'][-1]['num_cores']

                if baseline_speedup and last_speedup:
                    ideal_speedup = baseline_speedup * last_cores
                    scaling_efficiency = (last_speedup / ideal_speedup) * 100

                    report.append(f"**Scaling Efficiency:** {scaling_efficiency:.1f}%")
                    report.append("")
        else:
            report.append("⚠ AVX-512 is not available on this system")
            report.append("")

    # Conclusions
    report.append("## Conclusions")
    report.append("")

    if 'performance_results' in test_results and test_results['performance_results'].get('avx512_available'):
        perf_results = test_results['performance_results']

        # Calculate overall average speedup
        all_speedups = [
            b['speedup'] for b in perf_results['benchmarks']
            if b['speedup'] is not None
        ]

        if all_speedups:
            avg_speedup = sum(all_speedups) / len(all_speedups)
            report.append(f"- **Average Performance Improvement:** {avg_speedup:.2f}x over PyTorch")
            report.append("")

    if 'numa_scaling_results' in test_results and test_results['numa_scaling_results'].get('avx512_available'):
        numa_results = test_results['numa_scaling_results']

        if len(numa_results['core_scaling']) > 1:
            baseline_speedup = numa_results['core_scaling'][0]['speedup']
            last_speedup = numa_results['core_scaling'][-1]['speedup']
            last_cores = numa_results['core_scaling'][-1]['num_cores']

            if baseline_speedup and last_speedup:
                ideal_speedup = baseline_speedup * last_cores
                scaling_efficiency = (last_speedup / ideal_speedup) * 100

                report.append(f"- **Core Scaling Efficiency:** {scaling_efficiency:.1f}% on NUMA node {numa_results['numa_node']}")
                report.append("")

    report.append("---")
    report.append("")
    report.append("*This report was automatically generated by the PyTorch Resize AVX-512 Extension test suite.*")

    # Write report to file
    with open(output_file, 'w') as f:
        f.write('\n'.join(report))

    print(f"\n✓ Comparison report generated: {output_file}")


if __name__ == '__main__':
    sys.exit(main())