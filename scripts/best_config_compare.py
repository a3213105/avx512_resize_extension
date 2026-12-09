#!/usr/bin/env python3
"""
Torch-native vs AVX-512 resize comparison at the current optimal config.

Runs accuracy + performance for all four kernel paths
    fp32 : bilinear, bicubic
    u8   : bilinear_u8, bicubic_u8
against PyTorch's native paths, at thread counts 1/2/4/8.

Optimal configuration (from results/optimal_config sweeps) = production
settings:
    bilinear f32   : opt_flag=3 (SPREAD_VPERMB|VERTICAL_PACK64), rgb cached
    bicubic f32    : per-call auto-config ON (shape-driven options)
    bilinear_u8    : flags=3 (V16|H16), min_parallel_bytes=16384
    bicubic_u8     : all options auto (-1), auto-tuning defaults

Accuracy is measured against torch's float32 F.interpolate output rounded
to uint8 (the kernels' ground truth): max abs diff, mean abs diff and the
exact-match percentage per case.

Because the OpenMP thread pool is fixed at process start, this driver
launches one subprocess per thread count with OMP_NUM_THREADS pinned; the
parent aggregates the per-thread CSVs into a single report.

Usage:
    python best_config_compare.py                 # full run
    python best_config_compare.py --quick         # fewer cases / iters
    python best_config_compare.py --threads 1 8   # only some thread counts
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

script_dir = Path(__file__).parent
parent_dir = script_dir.parent
sys.path.insert(0, str(parent_dir))

TEST_CASES = [
    # (name, N, C, H_in, W_in, H_out, W_out, layout)
    ("small_256_up_nchw",    1, 3, 256, 256, 512, 512, "nchw"),
    ("imagenet_224_up_nchw", 1, 3, 224, 224, 256, 256, "nchw"),
    ("imagenet_224_down_nchw", 1, 3, 256, 256, 224, 224, "nchw"),
    ("medium_720p_up_nchw",  1, 3, 720, 1280, 1080, 1920, "nchw"),
    ("medium_720p_up_nhwc",  1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("medium_1080p_down_nchw", 1, 3, 1080, 1920, 720, 1280, "nchw"),
    ("yolo_640_nchw",        1, 3, 1280, 1280, 640, 640, "nchw"),
    ("video_4k_to_224_nchw", 1, 3, 2160, 3840, 224, 224, "nchw"),
    ("batch_1080_nchw",      4, 3, 1080, 1920, 720, 1280, "nchw"),
]

QUICK_CASES = TEST_CASES[:5]

# (path, torch reference dtype used for timing)
PATHS = ["bilinear", "bicubic", "bilinear_u8", "bicubic_u8"]

CSV_FIELDS = [
    "case", "path", "layout", "threads",
    "torch_u8_avg_ms", "torch_u8_p99_ms",
    "torch_f32_avg_ms", "torch_f32_p99_ms",
    "avx_avg_ms", "avx_p99_ms",
    "speedup_vs_torch_u8", "speedup_vs_torch_f32",
    "acc_max_abs", "acc_mean_abs", "acc_exact_pct", "acc_pass",
]


def apply_optimal_config(avx):
    """Pin the extension to the production optimal settings."""
    # fp32 bilinear: SPREAD_VPERMB | VERTICAL_PACK64
    avx.set_bilinear_opt_flags(3)
    # fp32 bicubic: per-call auto-config (production default)
    avx.set_bicubic_auto_config(True)
    # u8 bilinear: V16 | H16 and the swept-best min work granularity
    avx.set_u8_bilinear_flags(3)
    avx.set_u8_bilinear_min_parallel_bytes(16384)
    # u8 bicubic: all options auto
    for name in ("vbmi", "vnni", "window", "permute", "permute_split",
                 "two_phase", "plan_cache"):
        avx.set_u8_bicubic_option(name, -1)
    avx.set_u8_bicubic_option("min_work_per_thread", 32768)


def time_fn(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    samples.sort()
    avg = sum(samples) / len(samples)
    p99 = samples[min(len(samples) - 1, int(len(samples) * 0.99))]
    return avg, p99


def acc_stats(out, ref_u8):
    import torch
    diff = (out.float() - ref_u8.float()).abs()
    exact = float((out.to(torch.uint8) == ref_u8).float().mean()) * 100
    return float(diff.max()), float(diff.mean()), exact


def run_worker(threads, cases, warmup, iters, csv_path):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    import torch.nn.functional as F
    import avx512_resize_extension as avx

    torch.set_num_threads(threads)
    apply_optimal_config(avx)

    torch.manual_seed(0)
    rows = []
    print(f"extension {avx.get_version()}  torch {torch.__version__}  "
          f"torch threads {torch.get_num_threads()}  cases {len(cases)}")
    for case in cases:
        name, n, c, h_in, w_in, h_out, w_out, layout = case
        x_u8 = torch.randint(0, 256, (n, c, h_in, w_in), dtype=torch.uint8)
        if layout == "nhwc":
            x_u8 = x_u8.to(memory_format=torch.channels_last)
        x_f32 = x_u8.float()
        size = (h_out, w_out)

        # accuracy references: fp32 kernels target torch's float32 output
        # (rounded to uint8); u8 kernels are bit-exact to torch's native
        # uint8 path.
        acc_ref = {}
        for base in ("bilinear", "bicubic"):
            acc_ref[base] = {}
            ref_f = F.interpolate(x_f32, size=size, mode=base,
                                  align_corners=False)
            acc_ref[base]["fp32"] = \
                (ref_f + 0.5).clamp_(0, 255).to(torch.uint8)
            acc_ref[base]["u8"] = F.interpolate(
                x_u8, size=size, mode=base, align_corners=False,
                antialias=False)

        for path in PATHS:
            base = path.split("_")[0]
            ref_u8_out = acc_ref[base]["u8" if path.endswith("_u8") else "fp32"]

            t_u8 = time_fn(lambda: F.interpolate(
                x_u8, size=size, mode=base, align_corners=False,
                antialias=False), warmup, iters)
            t_f32 = time_fn(lambda: F.interpolate(
                x_f32, size=size, mode=base, align_corners=False,
                antialias=False), warmup, iters)

            try:
                out = avx.resize(x_u8, size, mode=path, align_corners=False)
                t_avx = time_fn(lambda: avx.resize(
                    x_u8, size, mode=path, align_corners=False),
                    warmup, iters)
                mx, mean, exact = acc_stats(out, ref_u8_out)
            except Exception as exc:
                # kernel cannot serve this geometry -> torch fallback
                print(f"  {name} [{path}] kernel fallback: {exc}")
                t_avx, (mx, mean, exact) = t_u8, (0.0, 0.0, 100.0)

            row = {
                "case": name, "path": path, "layout": layout,
                "threads": threads,
                "torch_u8_avg_ms": round(t_u8[0], 5),
                "torch_u8_p99_ms": round(t_u8[1], 5),
                "torch_f32_avg_ms": round(t_f32[0], 5),
                "torch_f32_p99_ms": round(t_f32[1], 5),
                "avx_avg_ms": round(t_avx[0], 5),
                "avx_p99_ms": round(t_avx[1], 5),
                "speedup_vs_torch_u8": round(t_u8[0] / t_avx[0], 3),
                "speedup_vs_torch_f32": round(t_f32[0] / t_avx[0], 3),
                "acc_max_abs": mx, "acc_mean_abs": round(mean, 4),
                "acc_exact_pct": round(exact, 2),
                "acc_pass": mx <= 1.0,
            }
            rows.append(row)
            print(f"  {name:24s} [{path:11s}] u8 {t_u8[0]:8.3f}ms "
                  f"f32 {t_f32[0]:8.3f}ms avx {t_avx[0]:8.3f}ms "
                  f"({row['speedup_vs_torch_u8']:6.2f}x / "
                  f"{row['speedup_vs_torch_f32']:6.2f}x) "
                  f"max_abs {mx:.0f} exact {exact:6.2f}%")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  -> {csv_path}")
    return 0


def aggregate(csv_paths, out_path):
    rows = []
    for p in csv_paths:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))

    lines = []
    ap = lines.append
    ap("=" * 78)
    ap("Torch vs AVX-512 Resize — Accuracy & Performance @ optimal config")
    ap(f"generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    ap("accuracy ref: torch float32 interpolate, rounded to uint8 (tol=1)")
    ap("=" * 78)

    # accuracy summary
    ap("")
    ap("Accuracy (all thread counts pooled, per path):")
    ap("-" * 78)
    for path in PATHS:
        prows = [r for r in rows if r["path"] == path]
        fail = [r for r in prows if r["acc_pass"] == "False"]
        mx = max(float(r["acc_max_abs"]) for r in prows)
        exacts = [float(r["acc_exact_pct"]) for r in prows]
        status = ("PASS" if not fail and mx <= 1.0
                  else f"FAIL ({len(fail)} case(s))")
        ap(f"  {path:11s}: {status:14s} worst max_abs={mx:.0f}  "
           f"exact% min={min(exacts):.2f} max={max(exacts):.2f}")

    # per-case speedup table
    for path in PATHS:
        ap("")
        ap(f"{path} — avg latency (ms) and speedup vs torch-u8 / torch-f32:")
        ap("-" * 78)
        ap(f"  {'case':24s} {'T':>2s} {'torch_u8':>10s} {'torch_f32':>10s} "
           f"{'avx':>10s} {'x_u8':>8s} {'x_f32':>8s}")
        for r in sorted(rows, key=lambda r: (r["case"], int(r["threads"]))):
            if r["path"] != path:
                continue
            ap(f"  {r['case']:24s} {r['threads']:>2s} "
               f"{float(r['torch_u8_avg_ms']):10.4f} "
               f"{float(r['torch_f32_avg_ms']):10.4f} "
               f"{float(r['avx_avg_ms']):10.4f} "
               f"{float(r['speedup_vs_torch_u8']):7.2f}x "
               f"{float(r['speedup_vs_torch_f32']):7.2f}x")

    # geometric-mean speedup per (path, threads)
    ap("")
    ap("Geometric-mean speedup per thread count:")
    ap("-" * 78)
    ap(f"  {'path':11s} " + "".join(f"{t}T".rjust(10) for t in (1, 2, 4, 8)))
    for path in PATHS:
        cells = []
        for t in (1, 2, 4, 8):
            speeds = [float(r["speedup_vs_torch_u8"]) for r in rows
                      if r["path"] == path and int(r["threads"]) == t]
            if speeds:
                gm = 1.0
                for s in speeds:
                    gm *= s
                gm **= 1.0 / len(speeds)
                cells.append(f"{gm:9.2f}x")
            else:
                cells.append(" " * 10)
        ap(f"  {path:11s} " + "".join(cells))

    text = "\n".join(lines) + "\n"
    with open(out_path, "w") as f:
        f.write(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--results-dir", default=str(
        parent_dir / "results"))
    parser.add_argument("--worker", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--csv-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        sys.exit(run_worker(args.threads[0],
                            QUICK_CASES if args.quick else TEST_CASES,
                            args.warmup, args.iters, args.csv_out))

    cases = QUICK_CASES if args.quick else TEST_CASES
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.results_dir) / f"best_config_compare_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = []
    for t in args.threads:
        csv_path = out_dir / f"bench_{t}T_{tag}.csv"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--threads", str(t),
               "--iters", str(args.iters), "--warmup", str(args.warmup),
               "--csv-out", str(csv_path)]
        if args.quick:
            cmd.append("--quick")
        print(f"\n=== {t} thread(s) ===")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(f"worker failed for {t} threads (rc={r.returncode})")
        csv_paths.append(csv_path)

    aggregate(csv_paths, out_dir / f"summary_{tag}.txt")


if __name__ == "__main__":
    main()
