#!/usr/bin/env python3
"""Emit a markdown report: per-case optima (f32+u8) + auto-config analysis."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import importlib.util
spec = importlib.util.spec_from_file_location("foc", HERE / "find_optimal_config.py")
foc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(foc)
TEST = {c[0]: c for c in foc.TEST_CASES}


def bucket(name):
    _, n, _c, hi, wi, ho, wo, lay = TEST[name]
    din, dout = max(hi, wi), max(ho, wo)
    scale = dout / din
    size = "S" if din <= 384 else ("M" if din <= 1280 else "L")
    sc = "down" if scale < 0.75 else ("up" if scale > 1.25 else "1:1")
    lay = "NCHW" if lay == "nchw" else "NHWC"
    if n > 1:
        lay = "NCHWx%d" % n
    return f"{size} {sc} {lay}"


COLS = ("case", "size/scale/layout", "auto(ms)", "best(ms)", "winner knob",
        "Δ auto", "x torch-u8")


def latest_csv():
    """Return (csv_path, run_dir) of the most recent optimal_config_* run."""
    runs = sorted((ROOT / "results").glob("optimal_config_*/optimal_all.csv"))
    if not runs:
        sys.exit("no results found under results/optimal_config_*/optimal_all.csv")
    return runs[-1], runs[-1].parent


def main():
    csv_path, run_dir = latest_csv()
    rows = [r for r in csv.DictReader(open(csv_path))
            if r["mode"] in foc.MODES and r["source"] == "kernel"]
    best, dflt = {}, {}
    for r in rows:
        k = (r["test_case"], r["mode"], r["threads"])
        v = float(r["avg_ms"])
        if r["option_name"] == "default":
            dflt[k] = v
        if k not in best or v < best[k][0]:
            best[k] = (v, r["option_name"], r["option_value"],
                       float(r["speedup_vs_torch_u8"]))

    L = []
    P = L.append
    P("# AVX-512 Resize — per-case optimum & runtime auto-config default analysis")
    P("")
    P("Generates from `" + str(csv_path.relative_to(ROOT)) + "` "
      f"({len(rows)} kernel rows). Methods: for each (case, mode, OMP threads) we")
    P("pin ONE knob at a time (auto-config off for keyed modes) and keep the fastest.")
    P("`auto` = the runtime per-call auto-config value (production default). "
      "`Δ auto` = best-vs-auto (negative = faster). `x torch-u8` = best speedup")
    P("vs PyTorch native uint8 `F.interpolate`. C=3, NCHW/NHWC, align_corners=False.")
    P("")

    order = {"S": 0, "M": 1, "L": 2}
    for mode in foc.MODES:
        P("## mode: `%s`" % mode)
        P("")
        for T in ("1", "8"):
            P("### OMP_NUM_THREADS = %s" % T)
            P("")
            P("| " + " | ".join(COLS) + " |")
            P("|" + "---|" * len(COLS))
            for k in sorted(best, key=lambda k: (order[bucket(k[0])[0]], k[0])):
                if k[1] != mode or k[2] != T:
                    continue
                v, on, ov, sp = best[k]
                d = dflt.get(k, float("nan"))
                gain = (v / d - 1) * 100 if d == d else float("nan")
                tag = "auto (baseline)" if on == "default" else \
                      (on + ("=" + ov if ov != "" else ""))
                P("| %s | %s | %.3f | %.3f | %s | %+.1f%% | %.1f |" % (
                    k[0], bucket(k[0]), d, v, tag, gain, sp))
            P("")
        P("")

    P("---")
    P("")
    P("## Recommended runtime auto-config defaults (per bucket)")
    P("")
    P("Buckets below condense the per-case winners. `T>1` = multi-threaded OpenMP")
    P("pool (the common deployment); `T=1` = single thread. Knobs use the C++/API")
    P("names. `-1` = kernel `auto` (leave to the kernel).")
    P("")

    # ---- f32 bilinear ---------------------------------------------------
    P("### `bilinear` (f32, bit-free float path)")
    P("")
    P("| condition | `opt_flag` | `rgb_path` (NHWC) | rationale |")
    P("|---|---|---|---|")
    P("| always (NCHW or NHWC) | `1` (SPREAD) or `2` (PACK64) — see below | `cached_nosplit` | NHWC cached_nosplit is −17…−70% vs `cached` at 8T, ≈neutral at 1T |")
    P("| `T>1` (any size ≥ small)  | **`2` (VERTICAL_PACK64 only)** | `cached_nosplit` (NHWC) | at 8T flag2 beats the flag3 default by −4…−70% on every NCHW case; spread-VPERMB (bit0) does not parallelise |")
    P("| `T=1` (small/medium NCHW)   | `2` | — | flag2 ≈ within −0.5…−7% of default, never worse |")
    P("| `T=1` (1080p NCHW / batch)  | `3` (default) | — | flag3 is the 1T winner on 1080p/batch (flag2 loses ≤7%) |")
    P("")
    P("Recommended rule: `flag = 2 if (threads>1 or max_dim<1280) else 3`;")
    P("`rgb_path = 'cached_nosplit' if channels_last else 'cached'`.")
    P("")

    # ---- f32 bicubic ----------------------------------------------------
    P("### `bicubic` (f32)")
    P("")
    P("| condition | `vbmi` | `pack64` | `pad_lines` | `plan_cache` | `tile_px` | `min_work/thread` | rationale |")
    P("|---|---|---|---|---|---|---|---|")
    P("| batch (N>1), `T>1` | 1 | 1 | 0 | 1 | 128 | 0 | batch up/down both win with vbmi=1 at 8T (−40%) |")
    P("| small (≤384), down      | 1 | -1 | 0 | 1 | 0 | 32768 | plan_cache small gain; stay serial |")
    P("| small (≤384), up        | 1 | -1 | 0 | 1 | 0 | 0 if `T>1` else 32768 | small up wins plan_cache at 1T, mwt=0 at 8T |")
    P("| medium, down (`T>1`)    | 1 | -1 | 1 | **1** | 128 (NCHW) / 64 (NHWC) | **0** | plan_cache & mwt=0 are the 8T winners (−20…−55%) |")
    P("| medium, up/1:1 (`T>1`)  | **1** | -1 | -1 (NHWC) / 0 (NCHW) | -1 | 128 | **0** | vbmi=1 −52…−67%; medium nhwc tile=128 |")
    P("| large, down (`T>1`)     | 1 | -1 | -1 | **1** | 0 | **0** | plan_cache −54…−82%; video/photo/downscale |")
    P("| large, up/1:1 (`T>1`)   | **1** | **1** | -1 | -1 | 128 | **0** | vbmi=1/pack64=1/tile=128 on 1080p→4K & 768 |")
    P("")
    P("Key principle: **`plan_cache=1` for large heavy-downscale, `vbmi=1` for")
    P("mid/large up(1:1), and `min_work_per_thread=0` whenever the pool is parallel**")
    P("(it was >0 in the old config, which serialised the wide passes). At `T=1`")
    P("keep `min_work_per_thread=32768` to stay mostly serial.")
    P("")

    # ---- u8 bicubic -----------------------------------------------------
    P("### `bicubic_u8` (u8 torch-exact)")
    P("")
    P("| condition | key knob | note |")
    P("|---|---|---|")
    P("| downscale (most) | `two_phase=0` (per-thread ring) | −40…−72% at 8T; the runtime `auto` two-phase is sub-optimal |")
    P("| upscale | `two_phase=1` (global two-phase) | wins on 1080p→224/4K up & 4k→640 up |")
    P("| large map, `T>1`  | `min_work_per_thread=0` | parallelise the wide vertical pass |")
    P("| small map       | `min_work_per_thread=32768` | stay serial; options are near ties |")
    P("")
    P("u8 bicubic `vbmi`/`window`/`permute`/`permute_split` are ≈neutral; leave")
    P("them at `-1` (kernel auto). The meaningful knobs are `two_phase` and")
    P("`min_work_per_thread`.")
    P("")

    # ---- u8 bilinear ----------------------------------------------------
    P("### `bilinear_u8` (u8 torch-exact)")
    P("")
    P("| condition | `opt_flag` | `min_parallel_bytes` | note |")
    P("|---|---|---|---|")
    P("| always | `3` (V16\\|H16) | — | bit-exact + fastest flag across all cases |")
    P("| `T>1`, large out (≥256KB) | 3 | **65536 … 262144** | −40…−72% at 8T (big images need a high row threshold) |")
    P("| `T>1`, medium out       | 3 | **16384** | yolo/720p/1080p family |")
    P("| `T>1`, small out        | 3 | **16384 … 65536** | small favour 65536 |")
    P("")
    P("Recommended rule: `opt_flag=3` always; `mpb = 262144 if out_px*C*N ≥ 2MiB")
    P("else 65536 if ≥ 256KiB else 16384` (and keep 16384 as the T=1 default).")
    P("")
    out = run_dir / "OPTIMAL_CONFIG_ANALYSIS.md"
    out.write_text("\n".join(L) + "\n")
    print("wrote", out, len(L), "lines")


if __name__ == "__main__":
    main()
