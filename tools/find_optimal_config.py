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
import heapq
import time
import argparse
import itertools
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
MT_ONLY = {"min_parallel_bytes", "min_work_per_thread", "two_phase"}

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
        # Rule-space Cartesian: the header rule pins opt_flag=3 (bit-exact,
        # never traded for speed), so the only real tuning surface is
        # min_parallel_bytes x min_work_per_thread under that flag. 12 rows
        # let every auto-config rule value be matched end-to-end in one row
        # (single-knob rows cannot expose mpb x mwpt interactions).
        sweep += [[("opt_flag", 3), ("min_parallel_bytes", p),
                   ("min_work_per_thread", w)]
                  for p in (0, 65536) for w in (-1, 0, 65536)]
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
        # opt_flag x mwpt Cartesian (mwpt=-1 rows already exist as the
        # opt_flag x rgb_path combos, whose mwpt default is -1, so only
        # mwpt in {0, 65536} is added here to avoid duplicates). This is
        # what lets the header rule (opt_flag + mwpt band) be measured as
        # one real row instead of composed from single-knob rows.
        sweep += [[("opt_flag", f), ("min_work_per_thread", w)]
                  for f in F32_OPT_FLAGS for w in (0, 65536)]
    return sweep


def bicubic_f32_sweep(multi_thread):
    # Full Cartesian over BICUBIC_F32_VALUES: 384 combos per (case, threads),
    # plus single rows for the knobs kept out of the Cartesian:
    #   c3_split (0, 1)          : measured neutral in the P0 batch-1 run;
    #                              kept out of the 384 to avoid x2 growth
    #   dmr_apx / dmr_prefetchrst2 (-1, 0) : never swept before (blind spot
    #                              closed 12-11); single rows are enough to
    #              detect any effect worth a dedicated study later.
    names = list(BICUBIC_F32_VALUES)
    combos = [list(zip(names, values))
              for values in itertools.product(*BICUBIC_F32_VALUES.values())]
    sweep = [("default", None)] + combos
    sweep += [[("c3_split", v)] for v in (0, 1)]
    sweep += [[("dmr_apx", v)] for v in (-1, 0)]
    sweep += [[("dmr_prefetchrst2", v)] for v in (-1, 0)]
    return sweep


MT_ONLY_DEFAULTS = {
    ("bilinear_u8", "min_parallel_bytes"): BILINEAR_U8_DEFAULT_MIN_PAR,
    ("bilinear_u8", "min_work_per_thread"): BILINEAR_U8_DEFAULT_MWPT,
    ("bicubic_u8", "two_phase"): BICUBIC_U8_DEFAULTS["two_phase"],
    ("bicubic_u8", "min_work_per_thread"): BICUBIC_U8_DEFAULTS["min_work_per_thread"],
    ("bilinear_f32", "min_work_per_thread"): BILINEAR_F32_DEFAULT_MWPT,
    ("bicubic_f32", "min_work_per_thread"): BICUBIC_F32_DEFAULTS["min_work_per_thread"],
}


def _combo_label(entry):
    """(option_name, option_value) columns for a sweep entry.

    Single-pair entries keep the raw value (the summary composes
    "name=value" once from both columns); multi-pair combos already need
    the name embedded, so their value is a "n=v,n=v" list.
    """
    if entry == ("default", None):
        return "default", ""
    if len(entry) == 1:
        n, v = entry[0]
        return n, str(v)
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
def run_case(case, args, multi_thread, writer, modes):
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
        "bilinear_u8": bilinear_u8_sweep(multi_thread),
        "bicubic_u8": bicubic_u8_sweep(multi_thread),
        "bilinear_f32": bilinear_f32_sweep(multi_thread),
        "bicubic_f32": bicubic_f32_sweep(multi_thread),
    }

    # Reference outputs for the correctness gate: **torch itself** is the
    # ground truth, not the extension at its default config (P0 — the default
    # could itself be wrong without anything noticing). u8 modes are
    # documented bit-exact vs torch's native uint8 path; f32 inputs hold
    # 0..255 values, so the gate's absolute tolerance is scaled by the
    # input amplitude (pure fp32 accumulation-order noise is ~2 ulp(255)
    # = 2.4e-2 there, i.e. 2.8e-5 at [0,1] scale).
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

        seen_keys = set()
        for entry in sweeps[mode]:
            if not multi_thread and entry != ("default", None):
                # Pin MT-only knobs to their defaults instead of dropping the
                # combo (dropping would wipe every full-Cartesian entry that
                # carries min_work_per_thread). Pinning creates duplicates
                # (e.g. bicubic_u8's three single mwpt rows all become the
                # default config), so dedupe while preserving order.
                entry = [(n, MT_ONLY_DEFAULTS.get((mode, n), v))
                         if n in MT_ONLY else (n, v)
                         for n, v in entry]
                key = tuple(sorted(entry))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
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
                    continue
                print(f"    ERROR {case_name} [{mode}] {opt_name}: "
                      f"{type(e).__module__}.{type(e).__name__}: {msg[:120]}",
                      file=sys.stderr, flush=True)
                raise SystemExit(f"kernel call failed on {case_name} "
                                 f"[{mode}] {opt_name}")

            # Correctness gate (P1): a config that changes the output must
            # never win the ranking. u8 modes are bit-exact vs torch; f32
            # modes are checked vs torch with an absolute tolerance scaled
            # by the input range: the f32 inputs hold 0..255 values, where
            # pure fp32 accumulation-order differences reach ~2 ulp(255)
            # (measured max 2.4e-2 = 2.8e-5 at [0,1] scale). A fixed 1e-3
            # would flag that rounding noise as WRONG_OUTPUT.
            ref_out = _REF_OUTPUT[(case_name, mode)]
            if kind == "u8":
                ok = torch.equal(got, ref_out)
                tol = None
            else:
                amp = max(1.0, float(x.abs().max()))
                tol = 1e-3 * amp
                ok = torch.allclose(got, ref_out, rtol=0.0, atol=tol)
            if not ok:
                d = (got.float() - ref_out.float()).abs().max().item()
                print(f"    WRONG OUTPUT {case_name} [{mode}] "
                      f"{opt_name}: max|diff|={d:.3g} > {tol:g}",
                      file=sys.stderr, flush=True)
                writer.writerow([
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
    skipped = {"fallback": 0, "wrong": 0, "malformed": 0}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("test_case") in (None, "test_case"):
                continue   # duplicated header row (parallel appends)
            src = row.get("source", "kernel")
            if src == TORCH_FALLBACK_SOURCE:
                skipped["fallback"] += 1
                continue   # kernel-unsupported row: excluded from ranking
            if src == "WRONG_OUTPUT":
                skipped["wrong"] += 1
                continue   # failed correctness: excluded from ranking
            # A killed instance leaves a truncated last line; skip anything
            # that does not fully parse instead of crashing the aggregation.
            try:
                avg = float(row["avg_ms"])
                sp = float(row["speedup_vs_torch"])
            except (KeyError, TypeError, ValueError):
                skipped["malformed"] += 1
                continue
            if not avg > 0:
                skipped["malformed"] += 1
                continue
            k = (row["test_case"], row["mode"], row["option_name"], row["threads"])
            by_case_mode_opt.setdefault(k, []).append(
                (row["option_value"] or "default", avg, sp))
            k2 = (row["test_case"], row["mode"], row["threads"])
            if k2 not in best_single or avg < best_single[k2][0]:
                best_single[k2] = (avg, row["option_name"],
                                   row["option_value"], sp)
    if sum(skipped.values()):
        print(f"(summary skipped rows: {skipped})")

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
        if best[0] == "default":
            tag = "default"
        elif "=" in str(best[0]):
            tag = str(best[0])      # combo rows already carry name=value
        else:
            tag = f"{opt_name}={best[0]}"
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

    _load_heavy_imports()

    # Sweep-parameter sanity (P2): catch degenerate configs before a
    # multi-hour run wastes the machine. Applies to real runs AND
    # --list-shard-count (the wrapper may sanity-probe with these too),
    # but NOT to --summarize-only (handled above).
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
    if not args.csv_out:
        results_dir = results_dir / f"optimal_config_{run_id}"   # own run dir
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
        # Needs neither torch nor the extension (combo counts are static
        # lists): stays cheap so the wrapper's per-wave query is instant.
        print(len(cases) * len(args.modes))
        return

    # ------------------------------------------------------------------
    # Shard the (case, mode) work units. Units are eagerly weighted by
    # their combo count (the dominant cost) and assigned longest-first to
    # shards (LPT bin packing), so the huge bicubic_f32 units spread out
    # and every instance gets a similar total workload.
    # ------------------------------------------------------------------
    multi_thread = args.threads > 1

    def sweep_len(mode):
        # Must match run_case: at 1T, MT-only knobs are pinned to defaults
        # AND the resulting rows are deduped, so the true combo count is
        # the deduped pinned-set size (bicubic_u8: 48 -> 22, not 18).
        s = {
            "bilinear_u8": bilinear_u8_sweep(multi_thread),
            "bicubic_u8": bicubic_u8_sweep(multi_thread),
            "bilinear_f32": bilinear_f32_sweep(multi_thread),
            "bicubic_f32": bicubic_f32_sweep(multi_thread),
        }[mode]
        if multi_thread:
            return len(s) - 1
        seen = set()
        for e in s[1:]:
            pinned = tuple(sorted(
                (n, MT_ONLY_DEFAULTS.get((mode, n), v)) if n in MT_ONLY
                else (n, v) for n, v in e))
            seen.add(pinned)
        return len(seen)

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
