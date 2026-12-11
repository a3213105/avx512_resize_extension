#!/usr/bin/env python3
"""
Find the optimal AVX-512 resize configuration for all four kernels.

u8 torch-exact family (fixed-point; bit-identical to torch's uint8 path,
all options are pure perf switches):
    * bilinear_u8 (_C_bilinear_u8): opt_flag (V16 | H16), min_parallel_bytes,
                                   min_work_per_thread (fork-width cap)
    * bicubic_u8  (_C_bicubic_u8):  vbmi | vnni | window | permute |
                                   permute_split | two_phase |
                                   compact_two_phase | plan_cache |
                                   min_work_per_thread

f32 family (float32 in/out, ~ULP vs torch's float path):
    * bilinear_f32 (_C_bilinear_f32): opt_flag (V16 | H16) + rgb_path
                                     (cached | cached_nosplit | legacy),
                                     fusion (H/V row blending),
                                     min_work_per_thread (fork-width cap)
    * bicubic_f32  (_C_bicubic_f32): vbmi | pack64 | pad_lines | plan_cache |
                                    tile_pixels | nhwc_fast |
                                    min_work_per_thread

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
import io
import heapq
import time
import shutil
import tempfile
import argparse
import itertools
import threading
import multiprocessing
from datetime import datetime
from pathlib import Path

# Use the in-tree extension next to this script's parent directory.
script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

# torch and the extension are imported lazily (_load_heavy_imports):
# --summarize-only only needs csv/argparse and must not pay the torch +
# extension import cost (or the get_build_info probe below).
torch = None
avx = None


def _load_heavy_imports():
    """Import torch + the extension once (idempotent)."""
    global torch, avx
    if avx is not None:
        return
    import torch as _torch
    import avx512_resize_extension as _avx
    torch = _torch
    avx = _avx
    # CPU feature probes via the extension's own build report: flags whose
    # bool semantics are "!= 0" are equivalent for -1 and 1 at runtime, so
    # the f32 sweep collapses them to {-1, 0} (avx512_bicubic_fp32.cpp lines
    # 277/278/337 and 912/992: the value is only ever tested against 0).
    global _F32_VBMI
    _F32_VBMI = 'AVX512-VBMI paths: available' in avx.get_build_info()


_F32_VBMI = False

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
BILINEAR_U8_DEFAULT_MWPT = -1                    # legacy uncapped fork

# bicubic_u8: the knob set is exactly what _C_bicubic_u8.set_option accepts
# (pack64/pad_lines/tile_pixels are bicubic_f32-only and are rejected here).
# Swept as single-option rows (each knob at -1/0/1 against the other defaults)
# plus the one Cartesian that batch 1/2 showed interacts:
#   two_phase x compact_two_phase x min_work_per_thread = 27 combos.
BICUBIC_U8_SINGLES = {
    "vbmi": (-1, 0, 1),
    "vnni": (-1, 0, 1),
    "window": (-1, 0, 1),
    "permute": (-1, 0, 1),
    "permute_split": (-1, 0, 1),
    "plan_cache": (-1, 0, 1),
    "min_work_per_thread": (0, 32768, 65536),
}
BICUBIC_U8_COMBOS = {
    "two_phase": (-1, 0, 1),
    "compact_two_phase": (-1, 0, 1),
    "min_work_per_thread": (0, 32768, 65536),
}
BICUBIC_U8_DEFAULTS = {
    "vbmi": -1,
    "vnni": -1,
    "window": -1,
    "permute": -1,
    "permute_split": -1,
    "two_phase": -1,
    "compact_two_phase": -1,
    "plan_cache": -1,
    "min_work_per_thread": 32768,
}

# bicubic_f32 sweep space. The ablation axis of every flag knob is 0 vs
# non-zero (avx512_bicubic_fp32.cpp tests them only against 0), so 1 and -1
# select the same code path on any fixed machine and only {-1, 0} are swept:
#   nhwc_fast (-1, 0)     : 1 == -1 by the same rule
#   vbmi     (-1, 0)      : 1 == -1 with or without VBMI on the host
#   pack64 / pad_lines (-1, 0) : unconditional "!= 0"
#   plan_cache (-1, 0)    : only the == 0 case takes the no-reuse branch
#   tile_pixels (0,64,128,256) : clamped to multiples of 64, all distinct
#   min_work_per_thread (0, 32768, 65536): clamp thresholds, all distinct
# 2*2*2*2*2*4*3 = 384 combos per (case, threads).
# c3_split stays 0 (P0 batch 1 measured it neutral) and is not swept here.
BICUBIC_F32_VALUES = {
    "nhwc_fast": (-1, 0),
    "vbmi": (-1, 0),
    "pack64": (-1, 0),
    "pad_lines": (-1, 0),
    "plan_cache": (-1, 0),
    "tile_pixels": (0, 64, 128, 256),
    "min_work_per_thread": (0, 32768, 65536),
}
BICUBIC_F32_DEFAULTS = {
    "nhwc_fast": -1,
    "vbmi": -1,
    "pack64": -1,
    "pad_lines": -1,
    "plan_cache": -1,
    "tile_pixels": 0,
    "min_work_per_thread": 32768,
}

# bilinear_f32: opt_flag (0..3) x rgb_path (3 paths) = 12 combos, plus the
# single-option rows for fusion (-1 auto / 0 / 1) and min_work_per_thread.
F32_RGB_PATHS = ("cached", "cached_nosplit", "legacy")
F32_OPT_FLAGS = (0, 1, 2, 3)
BILINEAR_F32_DEFAULT_OPT_FLAG = 3
BILINEAR_F32_DEFAULT_FUSION = -1                 # kernel runtime decides
BILINEAR_F32_DEFAULT_MWPT = -1                   # legacy uncapped fork

# Multi-threading-only knobs (no-op for a single thread). In 1-thread runs
# they are NOT dropped (a full Cartesian containing one would lose every
# combo); each carrying entry is kept with the knob pinned to its default.
MT_ONLY = {"min_parallel_bytes", "min_work_per_thread", "two_phase"}  # two_phase requires threads > 1 (C++ guard)

CSV_HEADER = [
    "test_case", "mode", "layout", "option_name", "option_value",
    "threads", "avg_ms", "p95_ms", "torch_ref_ms", "speedup_vs_torch",
    "source",
]

# Rows the kernel cannot serve are measured through torch's native u8 path.
TORCH_FALLBACK_SOURCE = "torch_fallback(1.0x)"


# Sweep format: one entry per configuration. Each entry is a list of
# (option_name, option_value) pairs applied together; a single-pair list
# means one option at a time, longer lists are Cartesian combos. The
# sentinel ("default", None) pairs is the all-defaults baseline row.


def bilinear_u8_sweep(multi_thread):
    sweep = [("default", None)] + [[("opt_flag", f)] for f in (0, 1, 2, 3)]
    if multi_thread:
        sweep += [[("min_parallel_bytes", m)]
                  for m in (0, 16384, 65536, 262144)]
        sweep += [[("min_work_per_thread", m)] for m in (-1, 0, 65536)]
    return sweep


def bicubic_u8_sweep(multi_thread):
    # Single-option rows + the two_phase x compact_two_phase x mwpt Cartesian.
    sweep = [("default", None)]
    sweep += [[(n, v)] for n, values in BICUBIC_U8_SINGLES.items()
              for v in values]
    names = list(BICUBIC_U8_COMBOS)
    sweep += [list(zip(names, values))
              for values in itertools.product(*BICUBIC_U8_COMBOS.values())]
    return sweep


def bilinear_f32_sweep(multi_thread):
    # opt_flag (0..3) x rgb_path (3 paths) = 12 combos + fusion/mwpt rows.
    sweep = [("default", None)]
    for f in F32_OPT_FLAGS:
        for p in F32_RGB_PATHS:
            sweep.append([("opt_flag", f), ("rgb_path", p)])
    sweep += [[("fusion", v)] for v in (-1, 0, 1)]
    if multi_thread:
        sweep += [[("min_work_per_thread", m)] for m in (-1, 0, 65536)]
    return sweep


def bicubic_f32_sweep(multi_thread):
    # Full Cartesian over BICUBIC_F32_VALUES: 1944 combos per (case, threads).
    names = list(BICUBIC_F32_VALUES)
    combos = [list(zip(names, values))
              for values in itertools.product(*BICUBIC_F32_VALUES.values())]
    return [("default", None)] + combos


MT_ONLY_DEFAULTS = {
    ("bilinear_u8", "min_parallel_bytes"): BILINEAR_U8_DEFAULT_MIN_PAR,
    ("bilinear_u8", "min_work_per_thread"): BILINEAR_U8_DEFAULT_MWPT,
    ("bicubic_u8", "two_phase"): BICUBIC_U8_DEFAULTS["two_phase"],
    ("bicubic_u8", "min_work_per_thread"): BICUBIC_U8_DEFAULTS["min_work_per_thread"],
    ("bilinear_f32", "min_work_per_thread"): BILINEAR_F32_DEFAULT_MWPT,
    ("bicubic_f32", "min_work_per_thread"): BICUBIC_F32_DEFAULTS["min_work_per_thread"],
}


def effective_sweep(mode, multi_thread):
    """Canonicalize effective settings; shared by LPT and actual execution."""
    factory = {"bilinear_u8": bilinear_u8_sweep,
               "bicubic_u8": bicubic_u8_sweep,
               "bilinear_f32": bilinear_f32_sweep,
               "bicubic_f32": bicubic_f32_sweep}[mode]
    defaults = {"bilinear_u8": {"opt_flag": BILINEAR_U8_DEFAULT_OPT_FLAG,
                                "min_parallel_bytes": BILINEAR_U8_DEFAULT_MIN_PAR,
                                "min_work_per_thread": BILINEAR_U8_DEFAULT_MWPT},
                "bicubic_u8": BICUBIC_U8_DEFAULTS,
                "bilinear_f32": {"opt_flag": BILINEAR_F32_DEFAULT_OPT_FLAG,
                                 "rgb_path": "cached", "fusion": BILINEAR_F32_DEFAULT_FUSION,
                                 "min_work_per_thread": BILINEAR_F32_DEFAULT_MWPT},
                "bicubic_f32": BICUBIC_F32_DEFAULTS}[mode]
    seen = set()
    for entry in factory(multi_thread):
        vals = dict(defaults)
        vals.update(dict(entry) if isinstance(entry, list) else {})
        if not multi_thread:
            for knob in MT_ONLY:
                if knob in defaults:
                    vals[knob] = defaults[knob]
        # compact_two_phase is effective only when the two_phase path runs.
        # Preserve its value when two_phase is active in multi-thread runs.
        if mode == "bicubic_u8" and (not multi_thread or vals["two_phase"] == 0):
            vals["compact_two_phase"] = defaults["compact_two_phase"]
        key = tuple(sorted(vals.items()))
        if key in seen:
            continue
        seen.add(key)
        # Preserve the default sentinel and report the effective knobs.
        yield entry if entry == ("default", None) else list(key)


def _combo_label(entry):
    """(option_name, option_value) columns for a sweep entry."""
    if entry == ("default", None):
        return "default", ""
    return ("+".join(name for name, _ in entry),
            ",".join(f"{n}={v}" for n, v in entry))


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
def _apply_bilinear_u8(entry):
    opt = dict(entry) if isinstance(entry, list) else {}
    flag = opt.get("opt_flag", BILINEAR_U8_DEFAULT_OPT_FLAG)
    mpb = opt.get("min_parallel_bytes", BILINEAR_U8_DEFAULT_MIN_PAR)
    mwpt = opt.get("min_work_per_thread", BILINEAR_U8_DEFAULT_MWPT)
    avx.set_u8_bilinear_flags(flag)
    avx.set_u8_bilinear_min_parallel_bytes(mpb)
    avx._C_bilinear_u8.set_min_work_per_thread(mwpt)
    return {}


def _apply_bicubic_u8(entry):
    for name, value in BICUBIC_U8_DEFAULTS.items():
        avx.set_u8_bicubic_option(name, value)
    for name, value in (entry if isinstance(entry, list) else []):
        avx.set_u8_bicubic_option(name, value)
    return {}


def _apply_bilinear_f32(entry):
    opt = dict(entry) if isinstance(entry, list) else {}
    flag = opt.get("opt_flag", BILINEAR_F32_DEFAULT_OPT_FLAG)
    avx.set_bilinear_f32_opt_flags(flag)
    avx.set_bilinear_f32_fusion(
        opt.get("fusion", BILINEAR_F32_DEFAULT_FUSION))
    avx.set_bilinear_f32_min_work_per_thread(
        opt.get("min_work_per_thread", BILINEAR_F32_DEFAULT_MWPT))
    # rgb_path is a per-call argument, returned for the benchmark call.
    return {"rgb_path": opt.get("rgb_path", "cached")}


def _apply_bicubic_f32(entry):
    for name, value in BICUBIC_F32_DEFAULTS.items():
        avx.set_bicubic_f32_option(name, value)
    for name, value in (entry if isinstance(entry, list) else []):
        avx.set_bicubic_f32_option(name, value)
    return {}


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------
def run_case(case, args, multi_thread, writer, modes, drift_retry=0):
    case_name, n, c, h_in, w_in, h_out, w_out, layout = case
    torch.manual_seed(0)
    x_u8 = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if layout == "nhwc":
        x_u8 = x_u8.to(memory_format=torch.channels_last)
        x_f32 = x_u8.float().to(memory_format=torch.channels_last)
    else:
        x_f32 = x_u8.float().contiguous()
    inputs = {"u8": x_u8, "f32": x_f32}
    size = (h_out, w_out)

    apply = {
        "bilinear_u8": _apply_bilinear_u8,
        "bicubic_u8": _apply_bicubic_u8,
        "bilinear_f32": _apply_bilinear_f32,
        "bicubic_f32": _apply_bicubic_f32,
    }
    sweeps = {
        "bilinear_u8": list(effective_sweep("bilinear_u8", multi_thread)),
        "bicubic_u8": list(effective_sweep("bicubic_u8", multi_thread)),
        "bilinear_f32": list(effective_sweep("bilinear_f32", multi_thread)),
        "bicubic_f32": list(effective_sweep("bicubic_f32", multi_thread)),
    }

    # Reference outputs for the correctness gate: **torch itself** is the
    # ground truth, not the extension at its default config (P0 — the default
    # could itself be wrong without anything noticing). u8 modes are
    # documented bit-exact vs torch's native uint8 path; f32 modes match to
    # ~1e-3 (observed max |diff| 2.3e-4), matching check_accuracy's f32 tol.
    _REF_OUTPUT = {}
    for mode in modes:
        kind = mode.split("_")[-1]          # u8 | f32
        t_mode = mode.split("_")[0]         # bilinear_u8 -> bilinear (torch)
        _REF_OUTPUT[(case_name, mode)] = torch.nn.functional.interpolate(
            inputs[kind], size=size, mode=t_mode,
            align_corners=False, antialias=False)

    prev_mode = None
    for mode in modes:
        kind = mode.split("_")[-1]          # u8 | f32
        t_mode = mode.split("_")[0]         # bilinear_u8 -> bilinear (torch)
        x = inputs[kind]
        torch_ref = _torch_baseline_ms(x, size, t_mode, args.warmup,
                                       args.iters)

        if mode != prev_mode:
            n_opts = len(sweeps[mode]) - 1
            print(f"    {mode}: {n_opts} combo(s)", flush=True)
            prev_mode = mode

        mode_buffer = io.StringIO()
        mode_writer = csv.writer(mode_buffer)
        for entry in sweeps[mode]:
            opt_name, opt_value = _combo_label(entry)

            call_kwargs = apply[mode](entry)

            try:
                got = avx.resize(x, size, mode=mode, **call_kwargs)
            except Exception as e:
                # The kernel rejects this configuration/geometry. Classify by
                # the extension's RuntimeError contract so genuine harness
                # errors are not silently ranked as 1.0x torch rows.
                msg = str(e)
                if isinstance(e, RuntimeError) and "Falling back to PyTorch" in msg:
                    ams, p95 = torch_ref, torch_ref
                    source = TORCH_FALLBACK_SOURCE
                    mode_writer.writerow([
                        case_name, mode, layout,
                        opt_name,
                        "" if opt_value is None else str(opt_value),
                        args.threads,
                        round(ams, 5), round(p95, 5),
                        round(torch_ref, 5),
                        round(torch_ref / ams, 3) if ams > 0 else 0.0,
                        source,
                    ])
                    continue
                print(f"    ERROR {case_name} [{mode}] {opt_name}: "
                      f"{type(e).__module__}.{type(e).__name__}: {msg[:120]}",
                      file=sys.stderr, flush=True)
                raise SystemExit(f"kernel call failed on {case_name} "
                                 f"[{mode}] {opt_name}")

            # Correctness gate (P1): a config that changes the output must
            # never win the ranking. u8 modes are bit-exact vs torch; f32
            # modes are checked at check_accuracy's f32 tolerance (the
            # measured default-vs-torch worst case is 2.3e-4).
            ref_out = _REF_OUTPUT[(case_name, mode)]
            if kind == "u8":
                ok = torch.equal(got, ref_out)
                tol = None
            else:
                tol = 1e-3
                ok = torch.allclose(got, ref_out, rtol=0.0, atol=tol)
            if not ok:
                d = (got.float() - ref_out.float()).abs().max().item()
                print(f"    WRONG OUTPUT {case_name} [{mode}] "
                      f"{opt_name}: max|diff|={d:.3g}, "
                      f"{'bit-exact required' if tol is None else 'atol=' + str(tol)}",
                      file=sys.stderr, flush=True)
                mode_writer.writerow([
                    case_name, mode, layout,
                    opt_name,
                    "" if opt_value is None else str(opt_value),
                    args.threads,
                    "", "", "", "", "WRONG_OUTPUT",
                ])
                continue

            ams, p95 = _time_fn(
                lambda: avx.resize(x, size, mode=mode, **call_kwargs),
                args.warmup, args.iters)
            source = "kernel"

            mode_writer.writerow([
                case_name, mode, layout,
                opt_name,
                "" if opt_value is None else str(opt_value),
                args.threads,
                round(ams, 5), round(p95, 5),
                round(torch_ref, 5),
                round(torch_ref / ams, 3) if ams > 0 else 0.0,
                source,
            ])

        torch_ref_end = _torch_baseline_ms(x, size, t_mode, args.warmup, args.iters)
        drift = abs(torch_ref_end - torch_ref) / max(torch_ref, 1e-9)
        if drift > 0.10:
            print(f"WARNING baseline drift {case_name} [{mode}]: "
                  f"start={torch_ref:.4f}ms end={torch_ref_end:.4f}ms "
                  f"({drift:.1%})", flush=True)
            if drift_retry == 0:
                print("    Rerunning unstable (case, mode) once", flush=True)
                run_case(case, args, multi_thread, writer, [mode], drift_retry=1)
                continue
            # Keep the data for diagnosis, but exclude it from ranking.
            mode_buffer.seek(0)
            for row in csv.reader(mode_buffer):
                if row and row[-1] == "kernel":
                    row[-1] = "BASELINE_DRIFT"
                writer.writerow(row)
        else:
            mode_buffer.seek(0)
            for row in csv.reader(mode_buffer):
                writer.writerow(row)


def generate_summary(csv_path, summary_path):
    by_case_mode_opt = {}
    best_single = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("test_case") in (None, "test_case"):
                continue   # duplicated header row (parallel appends)
            src = row.get("source", "kernel")
            if src in (TORCH_FALLBACK_SOURCE, "WRONG_OUTPUT", "BASELINE_DRIFT"):
                continue   # fallback rows and failed correctness are excluded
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
        ref_label = "torch-u8" if mode.endswith("_u8") else "torch-f32"
        tag = best[0] if opt_name == "default" else f"{opt_name}={best[0]}"
        lines.append(f"  {case_name:28s} [{mode}] {threads}T  {tag:30s} "
                     f"avg {best[1]:.4f}ms  {best[2]:.2f}x {ref_label}")
    lines.append("")
    lines.append("Best single setting per (case, mode, threads):")
    lines.append("-" * 64)
    for (case_name, mode, threads), (v, on, ov, sp) in sorted(best_single.items()):
        setting = ("auto" if on == "default"
                   else ("defaults" if on == "defaults" else f"{on}={ov}"))
        ref_label = "torch-u8" if mode.endswith("_u8") else "torch-f32"
        lines.append(f"  {case_name:28s} [{mode}] {threads}T -> {setting:30s} "
                     f"avg {v:.4f}ms  {sp:.2f}x {ref_label}")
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
    parser.add_argument("--shard-count", type=int, default=1,
                        help="Number of shards (parallel instances split the "
                             "(case, mode) work units by load-balanced LPT "
                             "packing)")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="This instance's shard index in [0, shard_count)")
    parser.add_argument("--list-shard-count", action="store_true",
                        help="Print the number of (case, mode) work units "
                             "(the max shard count); used by the parallel "
                             "wrapper to decide how many workers to launch")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--csv-out", type=str, default=None,
                        help="Append benchmark rows to this CSV (cumulative "
                             "per-thread runs)")
    parser.add_argument("--summary-out", type=str, default=None,
                        help="Path for the combined summary (regenerated each run)")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Only regenerate the summary from --csv-out")
    parser.add_argument("--no-header", action="store_true",
                        help="Never write the CSV header row (parallel "
                             "workers append into a CSV the parent already "
                             "created with the header)")
    args = parser.parse_args()

    # --summarize-only and --list-shard-count need neither torch nor the
    # extension: return before _load_heavy_imports() so the aggregation
    # (frequent, cheap) never pays the multi-second import cost (P1).
    if args.summarize_only:
        if not args.csv_out:
            parser.error("--summarize-only requires --csv-out")
        generate_summary(args.csv_out,
                         args.summary_out or
                         str(Path(args.csv_out).with_name('summary.txt')))
        return

    # Sweep-parameter sanity (P2): catch degenerate configs before a
    # multi-hour run wastes the machine.
    positive = {"--iters": args.iters, "--threads": args.threads}
    for flag, v in positive.items():
        if v < 1:
            parser.error(f"{flag} must be >= 1 (got {v})")
    if args.warmup < 0:
        parser.error(f"--warmup must be >= 0 (got {args.warmup})")
    if args.shard_count < 1:
        parser.error("--shard-count must be >= 1")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error(f"--shard-index must be in [0, {args.shard_count - 1}]")

    # Warn loudly if the process cannot actually use the labeled thread
    # count on its pinned CPUs (taskset cgroup restrictions would silently
    # mislabel every row). torch's thread pool honours affinity; OpenMP
    # honours OMP_NUM_THREADS, so compare against the affinity width.
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = multiprocessing.cpu_count()
    if avail < args.threads:
        print(f"WARNING: only {avail} CPUs usable by this process but "
              f"--threads={args.threads}; rows would be mislabeled. "
              "Check the taskset/cgroup pinning.", file=sys.stderr, flush=True)
        sys.exit(1)

    results_dir = Path(args.results_dir)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.csv_out:
        # Parallel workers append into the parent-supplied CSV; avoid
        # nesting extra timestamped dirs inside the parent run directory.
        results_dir = results_dir
    else:
        results_dir = results_dir / f"optimal_config_{run_id}"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = Path(args.csv_out) if args.csv_out \
        else results_dir / f"optimal_{run_id}.csv"
    summary_file = Path(args.summary_out) if args.summary_out \
        else results_dir / f"optimal_summary_{run_id}.txt"
    is_new_csv = (not results_file.exists()
                  or results_file.stat().st_size == 0) \
        and not args.no_header

    if args.profile:
        # Profile entries are bench strings "N,C,HIN,WIN,HOUT,WOUT[,layout]";
        # turn each into a named case tuple (profiles may hold geometries that
        # are not rows of the broad TEST_CASES matrix).
        cases = []
        seen = set()
        for prof in args.profile:
            for lbl, case_str, _note in PROFILE_CASES[prof]:
                parts = case_str.split(",")
                vals = [int(v) for v in parts[:6]]
                layout = parts[6] if len(parts) == 7 else "nchw"
                tc = (f"{prof}_{lbl}", *vals, layout)
                if tc not in seen:
                    seen.add(tc)
                    cases.append(tc)
        cases.sort()
    else:
        cases = QUICK_CASES if args.quick else TEST_CASES

    if args.list_shard_count:
        print(len(cases) * len(args.modes))
        return
    _load_heavy_imports()
    torch.set_num_threads(args.threads)

    # ------------------------------------------------------------------
    # Shard the (case, mode) work units. Units are eagerly weighted by
    # their combo count (the dominant cost) and assigned longest-first to
    # shards (LPT bin packing), so the huge bicubic_f32 units spread out
    # and every instance gets a similar total workload.
    # ------------------------------------------------------------------
    multi_thread = args.threads > 1

    def sweep_len(mode):
        return len(list(effective_sweep(mode, multi_thread)))
    units = [(case, mode) for case in cases for mode in args.modes]
    units.sort(key=lambda cm: sweep_len(cm[1]), reverse=True)

    # LPT bin packing (longest-processing-time first, least-loaded shard):
    # the docstring/flag promised this; plain i % n round-robin lets the
    # giant bicubic_f32 units pile onto the same shards (1T 64-shard wave
    # measured 32.9x max/min vs 24.3x with LPT).
    shards = [[] for _ in range(max(1, args.shard_count))]
    heap = [(0, i) for i in range(len(shards))]
    for unit in units:
        w = sweep_len(unit[1])
        load, i = heapq.heappop(heap)
        shards[i].append(unit)
        heapq.heappush(heap, (load + max(w, 1), i))

    if args.shard_count > 1:
        my_units = shards[args.shard_index]
        if not my_units:
            raise SystemExit(f"--shard-index {args.shard_index} selects no "
                             f"work units with shard-count {args.shard_count}")
    else:
        my_units = units

    # Per-case modes for this instance.
    modes_of = {}
    for case, mode in my_units:
        modes_of.setdefault(case, []).append(mode)
    cases = list(modes_of)

    print("=" * 64)
    print("AVX-512 Resize Optimization Search")
    print(f"  extension version : {avx.get_version()}")
    if args.profile:
        print(f"  profiles          : {', '.join(args.profile)} - "
              f"{PROFILE_DOCS[args.profile[0]]}")
    print(f"  OMP threads       : {args.threads}")
    if args.shard_count > 1:
        print(f"  shard             : {args.shard_index + 1}/{args.shard_count} "
              f"({len(shards[args.shard_index])} of {len(units)} "
              f"(case, mode) units)")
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
    my_modes = sorted({mode for modes in modes_of.values() for mode in modes})
    if any(m.endswith("_u8") for m in my_modes):
        avx.set_u8_auto_config(False)
    if "bicubic_f32" in my_modes:
        avx.set_bicubic_f32_auto_config(False)

    if not args.summarize_only:
        with open(results_file, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new_csv:
                writer.writerow(CSV_HEADER)
            for i, case in enumerate(cases, 1):
                print(f"[{i:3d}/{len(cases)}] {case[0]:28s} ... ", end="", flush=True)
                run_case(case, args, multi_thread, writer, modes_of[case])
                print("ok")

    if args.shard_count == 1 and not args.no_header:
        generate_summary(results_file, summary_file)

    # Restore production auto-config state before exiting.
    avx.set_u8_auto_config(True)
    if "bicubic_f32" in my_modes:
        avx.set_bicubic_f32_auto_config(True)

    print("\nSaved:")
    print(f"  CSV     : {results_file}")
    print(f"  Summary : {summary_file}")


if __name__ == "__main__":
    main()
