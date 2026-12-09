#!/usr/bin/env python3
"""
Find the optimal AVX-512 resize configuration for all four kernels.

u8 torch-exact family (fixed-point; bit-identical to torch's uint8 path,
all options are pure perf switches):
    * bilinear_u8 (_C_bilinear_u8): opt_flag (V16 | H16) + min_parallel_bytes
    * bicubic_u8  (_C_bicubic_u8):  vbmi | vnni | window | permute |
                                   permute_split | two_phase | plan_cache |
                                   min_work_per_thread

f32 family (float32 in/out, ~ULP vs torch's float path):
    * bilinear_f32 (_C_bilinear_f32): opt_flag (V16 | H16) + rgb_path
                                     (cached | cached_nosplit | legacy)
    * bicubic_f32  (_C_bicubic_f32): vbmi | pack64 | pad_lines | plan_cache |
                                    tile_pixels | min_work_per_thread

The OpenMP pool is fixed by OMP_NUM_THREADS at process start, so
find_optimal_config.sh launches one subprocess per thread count; this script
only records the thread label. The baseline is torch's native F.interpolate
on the same dtype (uint8 for u8 modes, float32 for f32 modes).

Usage:
    OMP_NUM_THREADS=8 python tools/find_optimal_config.py        # all four
    OMP_NUM_THREADS=8 python tools/find_optimal_config.py --quick \
        --modes bicubic_u8 bicubic_f32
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

# Shared case definitions live in scripts/ next to bench_latency.py.
sys.path.insert(0, str(parent_dir / "scripts"))
from bench_cases import (PROFILE_CASES, PROFILE_DOCS, QUICK_CASES,
                         TEST_CASES)

MODES = ["bilinear_u8", "bicubic_u8", "bilinear_f32", "bicubic_f32"]

MODULE_OF_MODE = {
    "bilinear_u8": "_C_bilinear_u8",
    "bicubic_u8": "_C_bicubic_u8",
    "bilinear_f32": "_C_bilinear_f32",
    "bicubic_f32": "_C_bicubic_f32",
}

# ---------------------------------------------------------------------------
# Option defaults and sweeps. value None = "all defaults" baseline row.
# ---------------------------------------------------------------------------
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

BICUBIC_F32_DEFAULTS = {
    "vbmi": -1,
    "pack64": -1,
    "pad_lines": -1,
    "plan_cache": -1,
    "tile_pixels": 0,
    "min_work_per_thread": 32768,
}

F32_RGB_PATHS = ("cached", "cached_nosplit", "legacy")

# Multi-threading-only knobs (no-op for a single thread: skipped there).
MT_ONLY = {"min_parallel_bytes", "min_work_per_thread", "two_phase"}

CSV_HEADER = [
    "test_case", "mode", "layout", "option_name", "option_value",
    "threads", "avg_ms", "p95_ms", "torch_ref_ms", "speedup_vs_torch",
    "source",
]

# Rows the kernel cannot serve are measured through torch's native u8 path.
TORCH_FALLBACK_SOURCE = "torch_fallback(1.0x)"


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


def bilinear_f32_sweep(multi_thread):
    sweep = [("default", None)] + [("opt_flag", f) for f in (0, 1, 2, 3)]
    sweep += [("rgb_path", p) for p in F32_RGB_PATHS]
    return sweep


def bicubic_f32_sweep(multi_thread):
    sweep = [("default", None),
             ("vbmi", 0), ("vbmi", 1),
             ("pack64", 0), ("pack64", 1),
             ("pad_lines", 0), ("pad_lines", 1),
             ("plan_cache", 0),
             ("tile_pixels", 0), ("tile_pixels", 64), ("tile_pixels", 128)]
    if multi_thread:
        sweep += [("min_work_per_thread", 0),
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
def _apply_bilinear_u8(opt_name, opt_value):
    flag = (opt_value if opt_name == "opt_flag"
            else BILINEAR_U8_DEFAULT_OPT_FLAG)
    mpb = (opt_value if opt_name == "min_parallel_bytes"
           else BILINEAR_U8_DEFAULT_MIN_PAR)
    avx.set_u8_bilinear_flags(flag)
    avx.set_u8_bilinear_min_parallel_bytes(mpb)


def _apply_bicubic_u8(opt_name, opt_value):
    for name, value in BICUBIC_U8_DEFAULTS.items():
        avx.set_u8_bicubic_option(name, value)
    if opt_value is not None:
        avx.set_u8_bicubic_option(opt_name, opt_value)
    return {}


def _apply_bilinear_f32(opt_name, opt_value):
    flag = (opt_value if opt_name == "opt_flag"
            else BILINEAR_U8_DEFAULT_OPT_FLAG)
    avx.set_bilinear_f32_opt_flags(flag)
    # rgb_path is a per-call argument, returned for the benchmark call.
    if opt_name == "rgb_path":
        return {"rgb_path": opt_value}
    return {}


def _apply_bicubic_f32(opt_name, opt_value):
    for name, value in BICUBIC_F32_DEFAULTS.items():
        avx.set_bicubic_f32_option(name, value)
    if opt_value is not None:
        avx.set_bicubic_f32_option(opt_name, opt_value)
    return {}


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------
def run_case(case, args, multi_thread, writer):
    case_name, n, c, h_in, w_in, h_out, w_out, layout = case
    torch.manual_seed(0)
    x_u8 = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if layout == "nhwc":
        x_u8 = x_u8.to(memory_format=torch.channels_last)
    inputs = {"u8": x_u8, "f32": x_u8.float()}
    size = (h_out, w_out)

    apply = {
        "bilinear_u8": _apply_bilinear_u8,
        "bicubic_u8": _apply_bicubic_u8,
        "bilinear_f32": _apply_bilinear_f32,
        "bicubic_f32": _apply_bicubic_f32,
    }
    sweeps = {
        "bilinear_u8": bilinear_u8_sweep(multi_thread),
        "bicubic_u8": bicubic_u8_sweep(multi_thread),
        "bilinear_f32": bilinear_f32_sweep(multi_thread),
        "bicubic_f32": bicubic_f32_sweep(multi_thread),
    }

    for mode in args.modes:
        kind = mode.split("_")[-1]          # u8 | f32
        t_mode = mode.split("_")[0]         # bilinear_u8 -> bilinear (torch)
        x = inputs[kind]
        torch_ref = _torch_baseline_ms(x, size, t_mode, args.warmup,
                                       args.iters)

        for opt_name, opt_value in sweeps[mode]:
            if opt_name in MT_ONLY and not multi_thread:
                continue

            call_kwargs = apply[mode](opt_name, opt_value)

            try:
                ams, p95 = _time_fn(
                    lambda: avx.resize(x, size, mode=mode, **call_kwargs),
                    args.warmup, args.iters)
                source = "kernel"
            except Exception:
                # The kernel rejects this configuration/geometry. Record
                # torch's native path as the result, speedup 1.0x.
                ams, p95 = torch_ref, torch_ref
                source = TORCH_FALLBACK_SOURCE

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
                 float(row["speedup_vs_torch"])))
            k2 = (row["test_case"], row["mode"], row["threads"])
            v = float(row["avg_ms"])
            if k2 not in best_single or v < best_single[k2][0]:
                best_single[k2] = (v, row["option_name"], row["option_value"],
                                   float(row["speedup_vs_torch"]))

    lines = []
    lines.append("=" * 64)
    lines.append("AVX-512 Resize - Optimal Configuration Summary")
    lines.append(f"Generated: {datetime.now()}")
    lines.append("=" * 64)
    lines.append("")
    lines.append("Best option value per (case, mode, option):")
    lines.append("-" * 64)
    for (case_name, mode, opt_name, threads), rows in sorted(by_case_mode_opt.items()):
        best = min(rows, key=lambda r: r[1])
        tag = best[0] if opt_name == "default" else f"{opt_name}={best[0]}"
        lines.append(f"  {case_name:28s} [{mode}] {threads}T  {tag:30s} "
                     f"avg {best[1]:.4f}ms  {best[2]:.2f}x torch")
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
        description="Find the optimal AVX-512 resize configuration "
                    "(all four kernels)")
    parser.add_argument("--results-dir", type=str,
                        default=str(parent_dir / "results"),
                        help="Base results dir; a per-run timestamped "
                             "subdirectory is created inside it")
    parser.add_argument("--quick", action="store_true",
                        help="Run only a small representative subset of cases")
    parser.add_argument("--profile", action="append", metavar="NAME",
                        choices=sorted(PROFILE_CASES),
                        help="restrict the sweep to the cases of a named "
                             "micro-arch profile (from scripts/bench_cases.py); "
                             "repeatable, overrides --quick")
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
    if args.profile:
        # Profile entries are bench-string cases; TEST_CASES uses tuples.
        def norm(case_str):
            parts = case_str.split(",")
            vals = [int(v) for v in parts[:6]]
            return tuple(vals + [parts[6] if len(parts) == 7 else "nchw"])

        wanted = {norm(c) for prof in args.profile
                  for _lbl, c, _note in PROFILE_CASES[prof]}
        cases = [tc for tc in TEST_CASES if tuple(tc[1:]) in wanted]
        if not cases:
            raise SystemExit("--profile matched no TEST_CASES geometries; "
                             "add matching rows to scripts/bench_cases.py "
                             "or run the full matrix without --profile")
    else:
        cases = QUICK_CASES if args.quick else TEST_CASES

    print("=" * 64)
    print("AVX-512 Resize Optimization Search")
    print(f"  extension version : {avx.get_version()}")
    if args.profile:
        print(f"  profiles          : {', '.join(args.profile)} - "
              f"{PROFILE_DOCS[args.profile[0]]}")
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

    # Drive every option explicitly: turn off the per-shape auto-configs (so
    # they never overwrite the option being measured).
    if any(m.endswith("_u8") for m in args.modes):
        avx.set_u8_auto_config(False)
    if "bicubic_f32" in args.modes:
        avx.set_bicubic_f32_auto_config(False)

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
    if "bicubic_f32" in args.modes:
        avx.set_bicubic_f32_auto_config(True)

    print("\nSaved:")
    print(f"  CSV     : {results_file}")
    print(f"  Summary : {summary_file}")


if __name__ == "__main__":
    main()
