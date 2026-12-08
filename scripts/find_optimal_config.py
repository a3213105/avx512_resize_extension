#!/usr/bin/env python3
"""
Find optimal optimization configuration for AVX-512 resize extension.
Tests rgb_path, bilinear opt_flags, and bicubic options to find best performance.
"""

import sys
import os
import csv
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add parent directory to path to use local version of avx512_resize_extension
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

import torch
import avx512_resize_extension as avx


# Test configurations
RGB_PATHS = ["cached", "cached_nosplit", "legacy"]
BILINEAR_FLAGS = [0, 1, 2, 3]  # none, SPREAD_VPERMB, VERTICAL_PACK64, ALL
BILINEAR_FLAG_NAMES = ["none", "SPREAD_VPERMB", "VERTICAL_PACK64", "ALL"]

# Thread counts to test
THREAD_COUNTS = [1, 4, 8]

# Test cases (name, n, c, h_in, w_in, h_out, w_out, layout)
TEST_CASES = [
    # Small images (upsampling)
    ("cifar_32_nchw", 1, 3, 32, 32, 64, 64, "nchw"),
    ("small_64_nchw", 1, 3, 64, 64, 128, 128, "nchw"),
    ("small_nchw", 1, 3, 256, 256, 512, 512, "nchw"),
    
    # Small images (downsampling)
    ("cifar_64_nchw", 1, 3, 64, 64, 32, 32, "nchw"),
    ("small_128_nchw", 1, 3, 128, 128, 64, 64, "nchw"),
    ("small_512_nchw", 1, 3, 512, 512, 256, 256, "nchw"),
    
    # ImageNet sizes (classification models) - downsampling
    ("imagenet_224_nchw", 1, 3, 256, 256, 224, 224, "nchw"),
    ("imagenet_299_nchw", 1, 3, 320, 320, 299, 299, "nchw"),
    ("imagenet_224_nhwc", 1, 3, 256, 256, 224, 224, "nhwc"),
    
    # ImageNet sizes (classification models) - upsampling
    ("imagenet_224_up_nchw", 1, 3, 224, 224, 256, 256, "nchw"),
    ("imagenet_299_up_nchw", 1, 3, 299, 299, 320, 320, "nchw"),
    ("imagenet_224_up_nhwc", 1, 3, 224, 224, 256, 256, "nhwc"),
    
    # Medium sizes (downsampling)
    ("medium_384_nchw", 1, 3, 512, 512, 384, 384, "nchw"),
    # Medium sizes (upsampling)
    ("medium_nchw", 1, 3, 720, 1280, 1080, 1920, "nchw"),
    ("medium_nhwc", 1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("medium_1080_nchw", 1, 3, 1080, 1920, 720, 1280, "nchw"),
    ("medium_1080_nhwc", 1, 3, 1080, 1920, 720, 1280, "nhwc"),
    
    # Large sizes (downsampling)
    ("large_768_nchw", 1, 3, 1024, 1024, 768, 768, "nchw"),
    # Large sizes (upsampling)
    ("large_nchw", 1, 3, 1080, 1920, 2160, 3840, "nchw"),
    ("large_2160_nchw", 1, 3, 2160, 3840, 1080, 1920, "nchw"),
    
    # Detection/segmentation sizes (downsampling)
    ("yolo_640_nchw", 1, 3, 1280, 1280, 640, 640, "nchw"),
    ("detection_800_nchw", 1, 3, 1024, 1333, 800, 1333, "nchw"),
    # Detection/segmentation sizes (upsampling)
    ("yolo_640_up_nchw", 1, 3, 640, 640, 1280, 1280, "nchw"),
    ("detection_800_up_nchw", 1, 3, 800, 1333, 1024, 1333, "nchw"),
    
    # Batch processing (upsampling)
    ("batch_nchw", 4, 3, 720, 1280, 1080, 1920, "nchw"),
    # Batch processing (downsampling)
    ("batch_1080_nchw", 4, 3, 1080, 1920, 720, 1280, "nchw"),
    
    # Video resolutions to model sizes
    # 720p (1280x720) to ImageNet
    ("video_720p_to_224_nchw", 1, 3, 720, 1280, 224, 224, "nchw"),
    ("video_720p_to_299_nchw", 1, 3, 720, 1280, 299, 299, "nchw"),
    ("video_720p_to_384_nchw", 1, 3, 720, 1280, 384, 384, "nchw"),
    # 720p to detection
    ("video_720p_to_640_nchw", 1, 3, 720, 1280, 640, 640, "nchw"),
    ("video_720p_to_800_nchw", 1, 3, 720, 1280, 800, 1333, "nchw"),
    
    # 1080p (1920x1080) to ImageNet
    ("video_1080p_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("video_1080p_to_299_nchw", 1, 3, 1080, 1920, 299, 299, "nchw"),
    ("video_1080p_to_384_nchw", 1, 3, 1080, 1920, 384, 384, "nchw"),
    # 1080p to detection
    ("video_1080p_to_640_nchw", 1, 3, 1080, 1920, 640, 640, "nchw"),
    ("video_1080p_to_800_nchw", 1, 3, 1080, 1920, 800, 1333, "nchw"),
    
    # 4K (3840x2160) to ImageNet
    ("video_4k_to_224_nchw", 1, 3, 2160, 3840, 224, 224, "nchw"),
    ("video_4k_to_299_nchw", 1, 3, 2160, 3840, 299, 299, "nchw"),
    ("video_4k_to_384_nchw", 1, 3, 2160, 3840, 384, 384, "nchw"),
    # 4K to detection
    ("video_4k_to_640_nchw", 1, 3, 2160, 3840, 640, 640, "nchw"),
    ("video_4k_to_800_nchw", 1, 3, 2160, 3840, 800, 1333, "nchw"),
    
    # Photo sizes to model sizes
    # 4:3 aspect ratio photos
    ("photo_640x480_to_224_nchw", 1, 3, 480, 640, 224, 224, "nchw"),
    ("photo_800x600_to_224_nchw", 1, 3, 600, 800, 224, 224, "nchw"),
    ("photo_1024x768_to_224_nchw", 1, 3, 768, 1024, 224, 224, "nchw"),
    ("photo_1600x1200_to_224_nchw", 1, 3, 1200, 1600, 224, 224, "nchw"),
    
    # 3:2 aspect ratio photos
    ("photo_800x533_to_224_nchw", 1, 3, 533, 800, 224, 224, "nchw"),
    ("photo_1024x683_to_224_nchw", 1, 3, 683, 1024, 224, 224, "nchw"),
    ("photo_1600x1067_to_224_nchw", 1, 3, 1067, 1600, 224, 224, "nchw"),
    
    # 16:9 aspect ratio photos
    ("photo_1280x720_to_224_nchw", 1, 3, 720, 1280, 224, 224, "nchw"),
    ("photo_1920x1080_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    
    # Photo to detection sizes
    ("photo_1600x1200_to_640_nchw", 1, 3, 1200, 1600, 640, 640, "nchw"),
    ("photo_1920x1080_to_640_nchw", 1, 3, 1080, 1920, 640, 640, "nchw"),
    
    # Mobile phone photos to model sizes
    ("mobile_1080x1920_to_224_nchw", 1, 3, 1920, 1080, 224, 224, "nchw"),
    ("mobile_2160x3840_to_224_nchw", 1, 3, 3840, 2160, 224, 224, "nchw"),
    ("mobile_2160x3840_to_640_nchw", 1, 3, 3840, 2160, 640, 640, "nchw"),
]

# Bicubic options to test (each option can have multiple values)
# These are independent and can be combined
BICUBIC_OPTIONS = {
    "vbmi": [0, 1],
    "pack64": [0, 1],
    "pad_lines": [0, 1],
    "plan_cache": [0, 1],
    "tile_pixels": [0, 64, 128],
    "min_work_per_thread": [0, 32768, 65536],
}


def run_benchmark(case_name, n, c, h_in, w_in, h_out, w_out, layout,
                   mode, rgb_path, opt_flag, opt_name, opt_value, thread_count):
    """Run benchmark and return metrics."""
    # Set thread count
    os.environ['OMP_NUM_THREADS'] = str(thread_count)

    # Enable extension
    avx.enable()

    # Set optimization flags
    if mode == 'bilinear':
        avx._C_bilinear.set_opt_flags(opt_flag)
    else:
        if opt_name != 'none':
            avx._C_bicubic.set_option(opt_name, opt_value)

    # Prepare tensors
    torch.manual_seed(0)
    x = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if layout == 'nhwc':
        x = x.to(memory_format=torch.channels_last)
    xf = x.float()
    size = (h_out, w_out)

    # Warm up
    for _ in range(10):
        avx.resize(x, size, mode=mode, align_corners=False, rgb_path=rgb_path)

    # Benchmark
    iters = 50
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        avx.resize(x, size, mode=mode, align_corners=False, rgb_path=rgb_path)
        samples.append((time.perf_counter_ns() - t0) / 1e6)

    avg_ms = sum(samples) / len(samples)
    samples.sort()
    p99_ms = samples[int(len(samples) * 0.99)]

    # Baseline torch-f32
    torch_samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        torch.nn.functional.interpolate(xf, size=size, mode=mode, align_corners=False)
        torch_samples.append((time.perf_counter_ns() - t0) / 1e6)
    torch_f32_avg = sum(torch_samples) / len(torch_samples)

    # Baseline torch-u8
    torch_u8_samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        torch.nn.functional.interpolate(x, size=size, mode=mode, align_corners=False, antialias=False)
        torch_u8_samples.append((time.perf_counter_ns() - t0) / 1e6)
    torch_u8_avg = sum(torch_u8_samples) / len(torch_u8_samples)

    return avg_ms, p99_ms, torch_f32_avg / avg_ms, torch_u8_avg / avg_ms


def run_benchmark_with_options(case_name, n, c, h_in, w_in, h_out, w_out, layout,
                                mode, rgb_path, opt_flag, options, thread_count):
    """Run benchmark with multiple bicubic options.

    Args:
        options: Dictionary of option_name -> option_value
        thread_count: Number of OMP threads to use

    Returns:
        Tuple of (avg_ms, p99_ms, speedup_f32, speedup_u8)
    """
    # Set thread count
    os.environ['OMP_NUM_THREADS'] = str(thread_count)

    # Enable extension
    avx.enable()

    # Set all optimization flags
    for opt_name, opt_value in options.items():
        avx._C_bicubic.set_option(opt_name, opt_value)

    # Prepare tensors
    torch.manual_seed(0)
    x = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if layout == 'nhwc':
        x = x.to(memory_format=torch.channels_last)
    xf = x.float()
    size = (h_out, w_out)

    # Warm up
    for _ in range(10):
        avx.resize(x, size, mode=mode, align_corners=False, rgb_path=rgb_path)

    # Benchmark
    iters = 50
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        avx.resize(x, size, mode=mode, align_corners=False, rgb_path=rgb_path)
        samples.append((time.perf_counter_ns() - t0) / 1e6)

    avg_ms = sum(samples) / len(samples)
    samples.sort()
    p99_ms = samples[int(len(samples) * 0.99)]

    # Baseline torch-f32
    torch_samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        torch.nn.functional.interpolate(xf, size=size, mode=mode, align_corners=False)
        torch_samples.append((time.perf_counter_ns() - t0) / 1e6)
    torch_f32_avg = sum(torch_samples) / len(torch_samples)

    # Baseline torch-u8
    torch_u8_samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        torch.nn.functional.interpolate(x, size=size, mode=mode, align_corners=False, antialias=False)
        torch_u8_samples.append((time.perf_counter_ns() - t0) / 1e6)
    torch_u8_avg = sum(torch_u8_samples) / len(torch_u8_samples)

    return avg_ms, p99_ms, torch_f32_avg / avg_ms, torch_u8_avg / avg_ms


def test_bilinear_combinations(results_file):
    """Test bilinear rgb_path and opt_flag combinations.

    For NHWC C3 bilinear: test all 3 rgb_path × 4 opt_flag = 12 combinations.
    For other cases: test 4 opt_flag (rgb_path not applicable).
    Tests with 1C and 8C thread counts.
    """
    print("=" * 40)
    print("Testing bilinear rgb_path and opt_flag combinations")
    print("=" * 40)
    print()

    for thread_count in THREAD_COUNTS:
        print(f"Testing with {thread_count} thread(s)")
        print("-" * 40)

        for case_name, n, c, h_in, w_in, h_out, w_out, layout in TEST_CASES:
            print(f"  Testing bilinear for {case_name}")

            if layout == "nhwc" and c == 3:
                # Test all rgb_path × opt_flag combinations for NHWC C3
                print(f"    Testing {len(RGB_PATHS)} × {len(BILINEAR_FLAGS)} = {len(RGB_PATHS) * len(BILINEAR_FLAGS)} combinations...")

                for rgb_path in RGB_PATHS:
                    for flag, flag_name in zip(BILINEAR_FLAGS, BILINEAR_FLAG_NAMES):
                        print(f"      rgb_path={rgb_path}, opt_flag={flag_name} ({flag}) ... ", end='', flush=True)

                        try:
                            avg_ms, p99_ms, speedup_f32, speedup_u8 = run_benchmark(
                                case_name, n, c, h_in, w_in, h_out, w_out, layout,
                                "bilinear", rgb_path, flag, "none", 0, thread_count
                            )

                            with open(results_file, 'a', newline='') as f:
                                writer = csv.writer(f)
                                writer.writerow([
                                    case_name, "bilinear", rgb_path, flag, "opt_flag", flag,
                                    thread_count, avg_ms, p99_ms, speedup_f32, speedup_u8
                                ])

                            print(f"✓ (avg: {avg_ms:.3f}ms, vs f32: {speedup_f32:.2f}x)")
                        except Exception as e:
                            print(f"✗ ({e})")
            else:
                # Test only opt_flag for other cases (rgb_path not applicable)
                print(f"    Testing {len(BILINEAR_FLAGS)} opt_flag variants...")

                for flag, flag_name in zip(BILINEAR_FLAGS, BILINEAR_FLAG_NAMES):
                    print(f"      opt_flag={flag_name} ({flag}) ... ", end='', flush=True)

                    try:
                        avg_ms, p99_ms, speedup_f32, speedup_u8 = run_benchmark(
                            case_name, n, c, h_in, w_in, h_out, w_out, layout,
                            "bilinear", "cached", flag, "none", 0, thread_count
                        )

                        with open(results_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                case_name, "bilinear", "cached", flag, "opt_flag", flag,
                                thread_count, avg_ms, p99_ms, speedup_f32, speedup_u8
                            ])

                        print(f"✓ (avg: {avg_ms:.3f}ms, vs f32: {speedup_f32:.2f}x)")
                    except Exception as e:
                        print(f"✗ ({e})")

            print()
        print()


def test_bicubic_options(results_file, full_combinations=False):
    """Test bicubic options.

    Args:
        results_file: Path to results CSV file
        full_combinations: If True, test all combinations (2^4 * 3^2 = 144 tests per case).
                         If False, test each option independently (14 tests per case).
    """
    print("=" * 40)
    print("Testing bicubic options")
    if full_combinations:
        print(f"Mode: Full combinations (2^4 * 3^2 = {2**4 * 3**2} tests per case)")
    else:
        print(f"Mode: Independent options (14 tests per case)")
    print("=" * 40)
    print()

    for thread_count in THREAD_COUNTS:
        print(f"Testing with {thread_count} thread(s)")
        print("-" * 40)

        for case_name, n, c, h_in, w_in, h_out, w_out, layout in TEST_CASES:
            print(f"  Testing bicubic options for {case_name}")

            if full_combinations:
                # Test all combinations
                from itertools import product

                option_names = list(BICUBIC_OPTIONS.keys())
                option_values_list = list(BICUBIC_OPTIONS.values())

                total_tests = 1
                for values in option_values_list:
                    total_tests *= len(values)

                print(f"    Testing {total_tests} combinations...")

                for i, values in enumerate(product(*option_values_list)):
                    options = dict(zip(option_names, values))

                    # Build option string for display
                    opt_str = ", ".join(f"{k}={v}" for k, v in options.items())
                    print(f"    [{i+1}/{total_tests}] {opt_str} ... ", end='', flush=True)

                    try:
                        avg_ms, p99_ms, speedup_f32, speedup_u8 = run_benchmark_with_options(
                            case_name, n, c, h_in, w_in, h_out, w_out, layout,
                            "bicubic", "cached", 3, options, thread_count
                        )

                        with open(results_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            # Store all options in a single field
                            opt_str = "|".join(f"{k}={v}" for k, v in options.items())
                            writer.writerow([
                                case_name, "bicubic", "cached", 3, opt_str, "",
                                thread_count, avg_ms, p99_ms, speedup_f32, speedup_u8
                            ])

                        print(f"✓ (avg: {avg_ms:.3f}ms, vs f32: {speedup_f32:.2f}x)")
                    except Exception as e:
                        print(f"✗ ({e})")
            else:
                # Test each option independently
                for opt_name, opt_values in BICUBIC_OPTIONS.items():
                    for opt_value in opt_values:
                        print(f"    {opt_name}={opt_value} ... ", end='', flush=True)

                        try:
                            avg_ms, p99_ms, speedup_f32, speedup_u8 = run_benchmark(
                                case_name, n, c, h_in, w_in, h_out, w_out, layout,
                                "bicubic", "cached", 3, opt_name, opt_value, thread_count
                            )

                            with open(results_file, 'a', newline='') as f:
                                writer = csv.writer(f)
                                writer.writerow([
                                    case_name, "bicubic", "cached", 3, opt_name, opt_value,
                                    thread_count, avg_ms, p99_ms, speedup_f32, speedup_u8
                                ])

                            print(f"✓ (avg: {avg_ms:.3f}ms, vs f32: {speedup_f32:.2f}x)")
                        except Exception as e:
                            print(f"✗ ({e})")

            print()
        print()


def generate_summary(results_file, summary_file):
    """Generate summary report."""
    print("=" * 40)
    print("Generating optimal configuration report")
    print("=" * 40)
    print()

    with open(summary_file, 'w') as f:
        f.write("=" * 40 + "\n")
        f.write("Optimal Configuration Summary\n")
        f.write("=" * 40 + "\n")
        f.write(f"Generated: {datetime.now()}\n")
        f.write("\n")

        # Find best bilinear configuration for each test case and thread count
        f.write("Best bilinear configuration:\n")
        f.write("-" * 40 + "\n")

        results = {}
        with open(results_file, 'r') as rf:
            reader = csv.DictReader(rf)
            for row in reader:
                if row['mode'] == 'bilinear' and row['option_name'] == 'opt_flag':
                    key = (row['test_case'], int(row['thread_count']))
                    if key not in results:
                        results[key] = []
                    results[key].append((
                        row['rgb_path'],
                        int(row['option_value']),
                        float(row['avg_ms']),
                        float(row['speedup_vs_f32'])
                    ))

        for (test_case, thread_count) in sorted(results.keys()):
            best = min(results[(test_case, thread_count)], key=lambda x: x[2])
            flag_names = {0: 'none', 1: 'SPREAD_VPERMB', 2: 'VERTICAL_PACK64', 3: 'ALL'}
            f.write(f"{test_case} [{thread_count}C]: rgb_path={best[0]}, opt_flag={flag_names[best[1]]} ({best[1]}) "
                   f"(avg: {best[2]:.3f}ms, speedup: {best[3]:.2f}x)\n")

        f.write("\n")

        # Find best bicubic options for each test case and thread count
        f.write("Best bicubic options:\n")
        f.write("-" * 40 + "\n")

        results = {}
        with open(results_file, 'r') as rf:
            reader = csv.DictReader(rf)
            for row in reader:
                if row['mode'] == 'bicubic' and row['rgb_path'] == 'cached' and row['opt_flag'] == '3':
                    key = (row['test_case'], int(row['thread_count']), row['option_name'])
                    if key not in results:
                        results[key] = []
                    results[key].append((row['option_value'], float(row['avg_ms']), float(row['speedup_vs_f32'])))

        # Group by test case and thread count
        test_cases = {}
        for (test_case, thread_count, opt_name), data in results.items():
            if (test_case, thread_count) not in test_cases:
                test_cases[(test_case, thread_count)] = {}
            best = min(data, key=lambda x: x[1])
            test_cases[(test_case, thread_count)][opt_name] = best

        for (test_case, thread_count) in sorted(test_cases.keys()):
            f.write(f"{test_case} [{thread_count}C]:\n")
            for opt_name in ['vbmi', 'pack64', 'pad_lines', 'plan_cache', 'tile_pixels', 'min_work_per_thread']:
                if opt_name in test_cases[(test_case, thread_count)]:
                    best = test_cases[(test_case, thread_count)][opt_name]
                    f.write(f"  {opt_name}={best[0]} (avg: {best[1]:.3f}ms, speedup: {best[2]:.2f}x)\n")

        f.write("\n")
        f.write("=" * 40 + "\n")
        f.write("Detailed results saved to:\n")
        f.write(f"  {results_file}\n")
        f.write("=" * 40 + "\n")

    with open(summary_file, 'r') as f:
        print(f.read())


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Find optimal optimization configuration')
    parser.add_argument('--results-dir', type=str, default='results/optimal_config',
                        help='Results directory')
    parser.add_argument('--full-combinations', action='store_true',
                        help='Test all combinations of bicubic options (144 tests per case)')
    args = parser.parse_args()

    # Create results directory
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = results_dir / f'optimal_config_{timestamp}.csv'
    summary_file = results_dir / f'summary_{timestamp}.txt'

    # Initialize results file
    with open(results_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'test_case', 'mode', 'rgb_path', 'opt_flag', 'option_name', 'option_value',
            'thread_count', 'avg_ms', 'p99_ms', 'speedup_vs_f32', 'speedup_vs_u8'
        ])

    print("=" * 40)
    print("AVX-512 Resize Optimization Search")
    print("=" * 40)
    print(f"Results will be saved to: {results_file}")
    print()

    # Check prerequisites
    try:
        import torch
        import avx512_resize_extension as avx
    except ImportError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("✓ Prerequisites checked")
    print()

    # Run tests
    test_bilinear_combinations(results_file)
    test_bicubic_options(results_file, full_combinations=args.full_combinations)

    # Generate summary
    generate_summary(results_file, summary_file)

    print()
    print("=" * 40)
    print("Optimization search completed!")
    print("=" * 40)
    print()
    print("Results saved to:")
    print(f"  - CSV: {results_file}")
    print(f"  - Summary: {summary_file}")


if __name__ == '__main__':
    main()