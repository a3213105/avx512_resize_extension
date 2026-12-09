#!/usr/bin/env python3
"""
Find the optimal AVX-512 resize configuration for all four kernels.

f32 family (float arithmetic, "best speed" mode; may not be bit-exact to
torch's uint8 path):
    * bilinear   (_C_bilinear):  opt_flag bits (SPREAD_VPERMB | VERTICAL_PACK64)
                                  + NHWC rgb_path
    * bicubic    (_C_bicubic):   vbmi / pack64 / pad_lines / plan_cache /
                                  tile_pixels / min_work_per_thread.
                                  "default" = production per-call auto-config
                                  (on); "defaults" = the same call with it
                                  turned off at C++ defaults; the other rows
                                  pin a single option with auto-config off.
u8 torch-exact family (fixed-point; bit-identical to torch's uint8 path,
all options are pure perf switches):
    * bilinear_u8 (_C_bilinear_u8): opt_flag (V16 | H16) + min_parallel_bytes
    * bicubic_u8  (_C_bicubic_u8):  vbmi | vnni | window | permute |
                                   permute_split | two_phase | plan_cache |
                                   min_work_per_thread

Kernels that cannot handle a geometry (e.g. f32 bilinear requires both
spatial axes to be resized) are measured via torch's native u8 path and
flagged source="torch_fallback(1.0x)".

The OpenMP pool is fixed by OMP_NUM_THREADS at process start, so
find_optimal_config.sh launches one subprocess per thread count; this script
only records the thread label. The baseline is torch's native uint8
F.interpolate (unpatched).

Usage:
    OMP_NUM_THREADS=8 python find_optimal_config.py          # all 4 modes
    OMP_NUM_THREADS=8 python find_optimal_config.py --quick --modes bicubic bicubic_u8
"""

import sys
import os
import csv
import time
import argparse
from datetime import datetime
from pathlib import Path

# Use the in-tree extension next to this script's parent directory.
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

import torch
import avx512_resize_extension as avx

# ---------------------------------------------------------------------------
# Test geometries (name, N, C, H_in, W_in, H_out, W_out, layout)
# ---------------------------------------------------------------------------
TEST_CASES = [
    # Small images (upsampling)
    ("cifar_32_nchw", 1, 3, 32, 32, 64, 64, "nchw"),
    ("small_64_nchw", 1, 3, 64, 64, 128, 128, "nchw"),
    ("small_nchw", 1, 3, 256, 256, 512, 512, "nchw"),

    # Small images (downsampling)
    ("cifar_64_nchw", 1, 3, 64, 64, 32, 32, "nchw"),
    ("small_128_nchw", 1, 3, 128, 128, 64, 64, "nchw"),
    ("small_512_nchw", 1, 3, 512, 512, 256, 256, "nchw"),

    # ImageNet sizes (classification)
    ("imagenet_224_nchw", 1, 3, 256, 256, 224, 224, "nchw"),
    ("imagenet_299_nchw", 1, 3, 320, 320, 299, 299, "nchw"),
    ("imagenet_224_nhwc", 1, 3, 256, 256, 224, 224, "nhwc"),
    ("imagenet_224_up_nchw", 1, 3, 224, 224, 256, 256, "nchw"),
    ("imagenet_224_up_nhwc", 1, 3, 224, 224, 256, 256, "nhwc"),

    # Medium sizes
    ("medium_384_nchw", 1, 3, 512, 512, 384, 384, "nchw"),
    ("medium_nchw", 1, 3, 720, 1280, 1080, 1920, "nchw"),
    ("medium_nhwc", 1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("medium_1080_nchw", 1, 3, 1080, 1920, 720, 1280, "nchw"),
    ("medium_1080_nhwc", 1, 3, 1080, 1920, 720, 1280, "nhwc"),

    # Large sizes
    ("large_768_nchw", 1, 3, 1024, 1024, 768, 768, "nchw"),
    ("large_nchw", 1, 3, 1080, 1920, 2160, 3840, "nchw"),
    ("large_2160_nchw", 1, 3, 2160, 3840, 1080, 1920, "nchw"),

    # Detection / segmentation
    ("yolo_640_nchw", 1, 3, 1280, 1280, 640, 640, "nchw"),
    ("detection_800_nchw", 1, 3, 1024, 1333, 800, 1333, "nchw"),
    ("yolo_640_up_nchw", 1, 3, 640, 640, 1280, 1280, "nchw"),
    ("detection_800_up_nchw", 1, 3, 800, 1333, 1024, 1333, "nchw"),

    # Batch processing
    ("batch_nchw", 4, 3, 720, 1280, 1080, 1920, "nchw"),
    ("batch_1080_nchw", 4, 3, 1080, 1920, 720, 1280, "nchw"),

    # Video / photo -> model sizes
    ("video_720p_to_224_nchw", 1, 3, 720, 1280, 224, 224, "nchw"),
    ("video_720p_to_640_nchw", 1, 3, 720, 1280, 640, 640, "nchw"),
    ("video_720p_to_800_nchw", 1, 3, 720, 1280, 800, 1333, "nchw"),
    ("video_1080p_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("video_1080p_to_640_nchw", 1, 3, 1080, 1920, 640, 640, "nchw"),
    ("video_4k_to_224_nchw", 1, 3, 2160, 3840, 224, 224, "nchw"),
    ("video_4k_to_640_nchw", 1, 3, 2160, 3840, 640, 640, "nchw"),
    ("photo_1920x1080_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("mobile_2160x3840_to_640_nchw", 1, 3, 3840, 2160, 640, 640, "nchw"),
]

# A representative subset for fast smoke-testing of the harness itself.
QUICK_CASES = [
    ("imagenet_299_nchw", 1, 3, 320, 320, 299, 299, "nchw"),
    ("imagenet_224_nhwc", 1, 3, 256, 256, 224, 224, "nhwc"),
    ("yolo_640_nchw", 1, 3, 1280, 1280, 640, 640, "nchw"),
    ("medium_nhwc", 1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("video_1080p_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("batch_1080_nchw", 4, 3, 1080, 1920, 720, 1280, "nchw"),
]

MODES = ["bilinear", "bicubic", "bilinear_u8", "bicubic_u8"]
MODULE_OF_MODE = {
    "bilinear": "_C_bilinear",
    "bicubic": "_C_bicubic",
    "bilinear_u8": "_C_bilinear_u8",
    "bicubic_u8": "_C_bicubic_u8",
}

# ---------------------------------------------------------------------------
# Option defaults and sweeps. value None = "all defaults" baseline row.
# ---------------------------------------------------------------------------
BILINEAR_F32_DEFAULT_FLAGS = 3                   # SPREAD_VPERMB | VERTICAL_PACK64
BILINEAR_F32_DEFAULT_RGB = "cached"

F32_BICUBIC_DEFAULTS = {
    "vbmi": -1,
    "pack64": -1,
    "pad_lines": -1,
    "plan_cache": -1,
    "tile_pixels": 0,
    "min_work_per_thread": 32768,
}

BILINEAR_U8_DEFAULT_OPT_FLAG = 3                 # V16 | H16
BILINEAR_U8_DEFAULT_MIN_PAR = 16384

BICUBIC_U8_DEFAULTS = {
    "vbmi": -1,
    "vnni": -1,            # auto -> off on CPUs without VNNI
    "window": -1,
    "permute": -1,
    "permute_split": -1,
    "two_phase": -1,
    "plan_cache": -1,
    "min_work_per_thread": 32768,
}

# Multi-threading-only knobs (no-op for a single thread: skipped there).
MT_ONLY = {"min_parallel_bytes", "min_work_per_thread", "two_phase"}

CSV_HEADER = [
    "test_case", "mode", "layout", "option_name", "option_value",
    "threads", "avg_ms", "p95_ms", "torch_u8_ms", "speedup_vs_torch_u8",
    "source",
]

# Rows the kernel cannot serve are measured through torch's native u8 path.
TORCH_FALLBACK_SOURCE = "torch_fallback(1.0x)"


def bilinear_sweep(layout):
    sweep = [("default", None),
             ("opt_flag", 0), ("opt_flag", 1), ("opt_flag", 2)]
    if layout == "nhwc":
        sweep += [("rgb_path", "cached_nosplit"), ("rgb_path", "legacy")]
    return sweep


def bicubic_sweep(multi_thread):
    # "default" = production per-call auto-config (on); "defaults" = the same
    # call with auto-config off at C++ defaults; then each single option.
    sweep = [("default", None), ("defaults", None),
             ("vbmi", 0), ("vbmi", 1),
             ("pack64", 0), ("pack64", 1),
             ("pad_lines", 0), ("pad_lines", 1),
             ("tile_pixels", 64), ("tile_pixels", 128),
             ("plan_cache", 0), ("plan_cache", 1)]
    if multi_thread:
        sweep += [("min_work_per_thread", 0),
                  ("min_work_per_thread", 65536),
                  ("min_work_per_thread", 262144)]
    return sweep


def bilinear_u8_sweep(multi_thread):
    sweep = [("default", None)] + [("opt_flag", f) for f in (0, 1, 2, 3)]
    if multi_thread:
        sweep += [("min_parallel_bytes", m)
                  for m in (0, 16384, 65536, 262144)]
    return sweep


def bicubic_u8_sweep(multi_thread):
    sweep = [("default", None),
             ("vbmi", 0), ("window", 0), ("permute", 0),
             ("permute_split", 0), ("plan_cache", 0)]
    if multi_thread:
        sweep += [("two_phase", 0), ("two_phase", 1),
                  ("min_work_per_thread", 0),
                  ("min_work_per_thread", 65536),
                  ("min_work_per_thread", 262144)]
    return sweep


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def _time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    samples.sort()
    avg = sum(samples) / len(samples)
    p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))]
    return avg, p95


def _torch_baseline_ms(x, size, t_mode, warmup, iters):
    def call():
        return torch.nn.functional.interpolate(
            x, size=size, mode=t_mode, align_corners=False, antialias=False)
    return _time_fn(call, warmup, iters)[0]


# ---------------------------------------------------------------------------
# Option application (one option at a time; persistent globals are reset)
# ---------------------------------------------------------------------------
def _apply_bilinear_f32(opt_name, opt_value):
    flag = (opt_value if opt_name == "opt_flag" else BILINEAR_F32_DEFAULT_FLAGS)
    avx.set_bilinear_opt_flags(flag)


def _apply_bilinear_u8(opt_name, opt_value):
    flag = (opt_value if opt_name == "opt_flag"
            else BILINEAR_U8_DEFAULT_OPT_FLAG)
    mpb = (opt_value if opt_name == "min_parallel_bytes"
           else BILINEAR_U8_DEFAULT_MIN_PAR)
    avx.set_u8_bilinear_flags(flag)
    avx.set_u8_bilinear_min_parallel_bytes(mpb)


def _apply_bicubic_f32(opt_name, opt_value):
    # Reset to C++ defaults with auto-config off (g_opt is a persistent
    # global), then override the single option under test (if any).
    avx.set_bicubic_auto_config(False)
    for name, value in F32_BICUBIC_DEFAULTS.items():
        avx.set_bicubic_option(name, value)
    if opt_name not in ("default", "defaults") and opt_value is not None:
        avx.set_bicubic_option(opt_name, opt_value)


def _apply_bicubic_u8(opt_name, opt_value):
    for name, value in BICUBIC_U8_DEFAULTS.items():
        avx.set_u8_bicubic_option(name, value)
    if opt_value is not None:
        avx.set_u8_bicubic_option(opt_name, opt_value)


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------
def run_case(case, args, multi_thread, writer):
    case_name, n, c, h_in, w_in, h_out, w_out, layout = case
    torch.manual_seed(0)
    x = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if layout == "nhwc":
        x = x.to(memory_format=torch.channels_last)
    size = (h_out, w_out)

    for mode in args.modes:
        t_mode = mode.split("_")[0]     # bilinear_u8 -> bilinear (torch name)
        torch_ref = _torch_baseline_ms(x, size, t_mode, args.warmup, args.iters)
        sweep = {
            "bilinear": bilinear_sweep(layout),
            "bicubic": bicubic_sweep(multi_thread),
            "bilinear_u8": bilinear_u8_sweep(multi_thread),
            "bicubic_u8": bicubic_u8_sweep(multi_thread),
        }[mode]

        for opt_name, opt_value in sweep:
            if opt_name in MT_ONLY and not multi_thread:
                continue

            rgb = BILINEAR_F32_DEFAULT_RGB
            if mode == "bilinear":
                _apply_bilinear_f32(opt_name, opt_value)
                if opt_name == "rgb_path":
                    rgb = opt_value
            elif mode == "bicubic":
                if opt_name == "default":
                    # Production path: per-call auto-config stays on and
                    # overwrites g_opt with the shape-driven settings.
                    avx.set_bicubic_auto_config(True)
                else:
                    _apply_bicubic_f32(opt_name, opt_value)
            elif mode == "bilinear_u8":
                _apply_bilinear_u8(opt_name, opt_value)
            else:  # bicubic_u8
                _apply_bicubic_u8(opt_name, opt_value)

            try:
                ams, p95 = _time_fn(
                    lambda: avx.resize(x, size, mode=mode, rgb_path=rgb),
                    args.warmup, args.iters)
                source = "kernel"
            except Exception:
                # The kernel rejects this geometry (e.g. the f32 bilinear
                # requires both spatial axes to be resized). Record torch's
                # native u8 path as the result, speedup 1.0x.
                ams, p95 = torch_ref, torch_ref
                source = TORCH_FALLBACK_SOURCE

            if mode == "bicubic":
                avx.set_bicubic_auto_config(True)   # restore production state

            writer.writerow([
                case_name, mode, layout,
                opt_name,
                "" if opt_value is None else str(opt_value),
                args.threads,
                round(ams, 5), round(p95, 5),
                round(torch_ref, 5),
                round(torch_ref / ams, 3) if ams > 0 else 0.0,
                source,
            ])


def generate_summary(csv_path, summary_path):
    by_case_mode_opt = {}
    best_single = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            src = row.get("source", "kernel")
            if src == TORCH_FALLBACK_SOURCE:
                continue   # kernel-unsupported row: excluded from ranking
            k = (row["test_case"], row["mode"], row["option_name"], row["threads"])
            by_case_mode_opt.setdefault(k, []).append(
                (row["option_value"] or "default", float(row["avg_ms"]),
                 float(row["speedup_vs_torch_u8"])))
            k2 = (row["test_case"], row["mode"], row["threads"])
            v = float(row["avg_ms"])
            if k2 not in best_single or v < best_single[k2][0]:
                best_single[k2] = (v, row["option_name"], row["option_value"],
                                   float(row["speedup_vs_torch_u8"]))

    lines = []
    lines.append("=" * 64)
    lines.append("AVX-512 Resize (f32 + u8) - Optimal Configuration Summary")
    lines.append(f"Generated: {datetime.now()}")
    lines.append("=" * 64)
    lines.append("")
    lines.append("Best option value per (case, mode, option):")
    lines.append("-" * 64)
    for (case_name, mode, opt_name, threads), rows in sorted(by_case_mode_opt.items()):
        best = min(rows, key=lambda r: r[1])
        tag = best[0] if opt_name == "default" else f"{opt_name}={best[0]}"
        lines.append(f"  {case_name:28s} [{mode}] {threads}T  {tag:30s} "
                     f"avg {best[1]:.4f}ms  {best[2]:.2f}x torch-u8")
    lines.append("")
    lines.append("Best single setting per (case, mode, threads):")
    lines.append("-" * 64)
    for (case_name, mode, threads), (v, on, ov, sp) in sorted(best_single.items()):
        setting = ("auto" if on == "default"
                   else ("defaults" if on == "defaults" else f"{on}={ov}"))
        lines.append(f"  {case_name:28s} [{mode}] {threads}T -> {setting:30s} "
                     f"avg {v:.4f}ms  {sp:.2f}x torch-u8")
    lines.append("")
    lines.append("=" * 64)
    text = "\n".join(lines)
    with open(summary_path, "w") as f:
        f.write(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(
        description="Find the optimal AVX-512 resize configuration (f32 + u8)")
    parser.add_argument("--results-dir", type=str,
                        default=str(parent_dir / "results"),
                        help="Base results dir; a per-run timestamped "
                             "subdirectory is created inside it")
    parser.add_argument("--quick", action="store_true",
                        help="Run only a small representative subset of cases")
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES,
                        help="Kernel modes to sweep (default: all four)")
    parser.add_argument("--threads", type=int,
                        default=int(os.environ.get("OMP_NUM_THREADS",
                                                    os.cpu_count() or 1)),
                        help="CSV thread label (actual threads via OMP_NUM_THREADS)")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--csv-out", type=str, default=None,
                        help="Append benchmark rows to this CSV (cumulative "
                             "per-thread runs)")
    parser.add_argument("--summary-out", type=str, default=None,
                        help="Path for the combined summary (regenerated each run)")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Only regenerate the summary from --csv-out")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = results_dir / f"optimal_config_{run_id}"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = Path(args.csv_out) if args.csv_out \
        else results_dir / f"optimal_{run_id}.csv"
    summary_file = Path(args.summary_out) if args.summary_out \
        else results_dir / f"optimal_summary_{run_id}.txt"
    is_new_csv = not (results_file.exists() and results_file.stat().st_size > 0)

    multi_thread = args.threads > 1
    cases = QUICK_CASES if args.quick else TEST_CASES

    print("=" * 64)
    print("AVX-512 Resize (f32 + u8) Optimization Search")
    print(f"  extension version : {avx.get_version()}")
    print(f"  OMP threads       : {args.threads}")
    print(f"  modes             : {args.modes}")
    print(f"  iters / warmup    : {args.iters} / {args.warmup}")
    print(f"  cases             : {len(cases)}")
    print(f"  results dir       : {results_dir}")
    print("=" * 64)

    missing = [m for m in args.modes
               if getattr(avx, MODULE_OF_MODE[m], None) is None]
    if missing:
        print(f"ERROR: missing required extension module(s) for modes {missing}; "
              "build the extension first.")
        sys.exit(1)

    # Drive every option explicitly: turn off the per-shape u8 auto-config (so
    # it never overwrites the option being measured) and set the f32 baseline
    # state.
    avx.set_u8_auto_config(False)
    avx.set_f32_auto_config(False)
    avx.set_bilinear_opt_flags(BILINEAR_F32_DEFAULT_FLAGS)
    avx.set_bicubic_auto_config(True)

    if not args.summarize_only:
        with open(results_file, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new_csv:
                writer.writerow(CSV_HEADER)
            for i, case in enumerate(cases, 1):
                print(f"[{i:3d}/{len(cases)}] {case[0]:28s} ... ", end="", flush=True)
                run_case(case, args, multi_thread, writer)
                print("ok")

    generate_summary(results_file, summary_file)

    # Restore production auto-config state before exiting.
    avx.set_u8_auto_config(True)
    avx.set_bicubic_auto_config(True)
    avx.set_f32_auto_config(True)
    avx.set_bilinear_opt_flags(BILINEAR_F32_DEFAULT_FLAGS)

    print("\nSaved:")
    print(f"  CSV     : {results_file}")
    print(f"  Summary : {summary_file}")


if __name__ == "__main__":
    main()
