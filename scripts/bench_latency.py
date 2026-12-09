#!/usr/bin/env python3
"""
Latency benchmark: PyTorch native vs AVX-512 kernels.

Takes one or more [in_shape -> out_shape] cases and an iteration count, and
reports average and P99 latency per call for:
  * torch F.interpolate on float32 input (PyTorch's accuracy ground-truth path)
  * torch F.interpolate on uint8 input (PyTorch's native uint8 path)
  * this extension (bilinear_u8 / bicubic_u8 fixed-point kernels, or
    bilinear_f32 / bicubic_f32 float kernels)

Only warm calls are timed: each case and variant is warmed up first (which
also pre-builds the resize plan), tensors are pre-materialized, and the clock
wraps only the resize op itself.

Usage:
    python scripts/bench_latency.py --case 16,3,720,1280,1080,1920 --iters 100
    python scripts/bench_latency.py --case 16,3,1080,1920,540,960,nhwc
    python scripts/bench_latency.py \
        --case 16,3,720,1280,1080,1920,nhwc \
        --case 16,3,1080,1920,540,960,nhwc \
        --case 16,1,720,1280,1080,1920 \
        --iters 200 --modes bilinear_u8 bicubic_u8

Micro-architectural profiles (--profile): hand-picked cases grouped by the
expected bottleneck so kernel path choices can be compared per class:
    load    - contiguous NHWC loads dominate (little interpolation math)
    gather  - non-contiguous access: large horizontal sample strides force
              gathers / data reshuffling
    compute - heavy per-pixel interpolation work (upscale, weights, rounding,
              saturation) dominates memory traffic
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import avx512_resize_extension as avx

# (label, case, modes) - case is N,C,HIN,WIN,HOUT,WOUT[,nchw|nhwc]
PROFILE_CASES = {
    # Load-bound: contiguous data loading limited (NHWC RGB(A) streams)
    "load": [
        ("L1", "1,3,1080,1920,360,640,nhwc",
         ("bilinear_u8", "bicubic_u8")),      # RGB contiguous, little math
        ("L2", "1,4,1080,1920,540,960,nhwc",
         ("bilinear_u8", "bicubic_u8")),      # RGBA contiguous, SIMD loads
    ],
    # Gather-bound: non-contiguous access limited (large horizontal strides)
    "gather": [
        ("G1", "1,1,1080,1920,360,640", ("bilinear_f32",)),          # out px maps to every ~3rd input px
        ("G2", "1,3,1080,1920,224,224", ("bicubic_f32",)),          # wide horizontal span
        ("G3", "1,3,1080,1920,224,224,nhwc",
         ("bilinear_u8", "bicubic_u8")),      # RGB address gaps: gather + repack
        ("G4", "1,1,4096,4096,256,256",
         ("bilinear_f32", "bicubic_f32")),    # ~16 px horizontal stride
    ],
    # Compute-bound: interpolation math limited (upscale)
    "compute": [
        ("C3", "1,4,128,128,512,512,nhwc",
         ("bilinear_u8", "bicubic_u8")),      # fixed-point, round + saturate
        ("C4", "1,1,128,128,512,512", ("bicubic_f32",)),
        # weight computation + 16 taps per output px
    ],
}

PROFILE_DOCS = {
    "load": "Load-bound: contiguous data loading limited "
            "(NHWC RGB(A) streams, little interpolation math)",
    "gather": "Gather-bound: non-contiguous access limited "
              "(large horizontal sample strides force gathers)",
    "compute": "Compute-bound: interpolation math limited "
               "(upscale, weights, rounding/saturation)",
}


def bench(fn, iters):
    """Warm up, then time `iters` calls; returns (avg_ms, p99_ms)."""
    for _ in range(max(2, iters // 10)):
        fn()
    samples = torch.empty(iters, dtype=torch.float64)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples[i] = (time.perf_counter_ns() - t0) / 1e6
    return float(samples.mean()), float(samples.quantile(0.99))


def run_case(n, c, h_in, w_in, h_out, w_out, layout, iters, modes):
    channels_last = layout == "nhwc"
    torch.manual_seed(0)
    x = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    xf = x.float()
    size = (h_out, w_out)

    print(f"\nN{n} C{c} {h_in}x{w_in} -> {h_out}x{w_out} "
          f"{'NHWC' if channels_last else 'NCHW'}   ({iters} iters, warm)")
    print(f"  {'mode':11s} {'variant':10s} {'avg ms':>10s} {'p99 ms':>10s}")
    for mode in modes:
        base_mode = mode.split("_")[0]   # bilinear_u8 / bilinear_f32 -> bilinear
        f32_mode = mode.endswith("_f32")
        torch_f32 = bench(
            lambda: F.interpolate(xf, size=size, mode=base_mode, align_corners=False),
            iters)
        torch_u8 = bench(
            lambda: F.interpolate(x, size=size, mode=base_mode, align_corners=False,
                                  antialias=False),
            iters)
        x_avx = xf if f32_mode else x
        avx512 = bench(
            lambda: avx.resize(x_avx, size, mode=mode, align_corners=False),
            iters)
        for name, (avg, p99) in (("torch-f32", torch_f32),
                                 ("torch-u8", torch_u8),
                                 ("avx512", avx512)):
            print(f"  {mode:11s} {name:10s} {avg:10.3f} {p99:10.3f}")
        for name, cand in (("f32", torch_f32), ("u8", torch_u8)):
            print(f"  {mode:11s} vs torch-{name:<3s} avg "
                  f"{cand[0] / avx512[0]:8.2f}x  p99 {cand[1] / avx512[1]:8.2f}x")


def parse_case(text):
    parts = [p.strip().lower() for p in text.split(",")]
    if len(parts) not in (6, 7):
        raise SystemExit(f"--case needs 'N,C,HIN,WIN,HOUT,WOUT[,nchw|nhwc]': {text!r}")
    n, c, h_in, w_in, h_out, w_out = (int(p) for p in parts[:6])
    layout = parts[6] if len(parts) == 7 else "nchw"
    if layout not in ("nchw", "nhwc"):
        raise SystemExit(f"--case layout must be nchw or nhwc: {text!r}")
    if min(n, c, h_in, w_in, h_out, w_out) < 1 or not (1 <= c <= 4):
        raise SystemExit("all sizes must be positive and channels <= 4")
    return n, c, h_in, w_in, h_out, w_out, layout


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append",
                        metavar="N,C,HIN,WIN,HOUT,WOUT[,nchw|nhwc]",
                        help="one comma-separated case per --case flag, repeatable")
    parser.add_argument("--profile", action="append", metavar="NAME",
                        choices=sorted(PROFILE_CASES),
                        help="run a named micro-arch profile "
                             f"({', '.join(sorted(PROFILE_CASES))}); repeatable, "
                             "cannot be combined with --case/--modes")
    parser.add_argument("--iters", type=int, default=100,
                        help="timed iterations per variant (default 100)")
    parser.add_argument("--modes", nargs="+", default=["bilinear_u8"],
                        choices=("bilinear_u8", "bicubic_u8",
                                 "bilinear_f32", "bicubic_f32"))
    args = parser.parse_args()

    if not avx.is_available():
        raise SystemExit("AVX-512 extension not available on this machine. "
                         "Run scripts/verify_install.py first.")

    if args.profile:
        if args.case or ("--modes" in sys.argv):
            raise SystemExit("--profile cannot be combined with --case/--modes")
        print(f"extension: {avx.get_version()}   iters: {args.iters}   "
              f"torch threads: {torch.get_num_threads()}")
        for name in args.profile:
            print("\n" + "=" * 72)
            print(f"profile {name!r}: {PROFILE_DOCS[name]}")
            print("=" * 72)
            for label, case, modes in PROFILE_CASES[name]:
                print(f"\n[{label}]")
                run_case(*parse_case(case), args.iters, modes)
    else:
        if not args.case:
            raise SystemExit("nothing to run: pass --case or --profile")
        print(f"extension: {avx.get_version()}   iters: {args.iters}   "
              f"torch threads: {torch.get_num_threads()}")
        for text in args.case:
            run_case(*parse_case(text), args.iters, args.modes)
    print()


if __name__ == "__main__":
    main()
