#!/usr/bin/env python3
"""Distil the find_optimal_config sweep CSV into auto-config rule candidates.

Groups the sweep winners by the same geometry classes the rule header uses
(small / medium / large x downscale / 1:1-or-up, batch, layout), prints the
per-class winning option histogram and flags every class where the current
avx512_auto_config.h default would pick a non-winner.

Usage:
    python3 tools/gen_rules_draft.py results/optimal_config_XXXX/optimal_all.csv
    python3 tools/gen_rules_draft.py CSV --u8-auto U8AUTOCSV  (unused placeholder)
"""
import csv
import sys
import argparse
import collections

# Geometry classes mirroring avx512_auto_config.h
def classes(case, n, hin, win, hout, wout, layout, threads):
    max_dim = max(hin, win)
    scale = min(hout / hin, wout / win)
    strong_down = scale < 0.6
    downscale = scale < 0.75
    upscale = scale > 1.4
    cls = []
    cls.append("batch" if n > 1 else
               "small" if max_dim < 512 else
               "medium" if max_dim <= 1280 else "large")
    if not (n > 1):
        cls.append("downscale" if downscale else "upscale_1to1")
        cls.append("strong_down" if strong_down else "not_strong_down")
    cls.append("nhwc" if layout == "nhwc" else "nchw")
    return cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--top", type=int, default=3,
                    help="winning combos to show per class")
    ap.add_argument("--tol-pct", type=float, default=3.0,
                    help="wins within this %% of the best count as compatible")
    args = ap.parse_args()

    rows = []
    with open(args.csv_path, newline="") as f:
        for r in csv.reader(f):
            if len(r) != 11 or r[5] == "threads":
                continue
            case, mode, layout, oname, oval, t, avg = r[0], r[1], r[2], r[3], r[4], int(r[5]), float(r[6])
            sp = float(r[9])
            if r[10] != "kernel":
                continue
            rows.append((case, mode, layout, oname, oval, t, avg, sp))
    print(f"rows: {len(rows)}")

    # case name -> geometry
    geos = {}
    src = open(__file__.replace("gen_rules_draft", "find_optimal_config")).read()
    import re
    for m in re.finditer(r'\("(\w+)", (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), "(\w+)"\)',
                         open(__file__.replace("gen_rules_draft.py", "bench_cases.py")
                              .replace("tools/", "scripts/")).read()
                         if False else open("scripts/bench_cases.py").read()):
        geos[m.group(1)] = tuple(int(m.group(i)) for i in range(2, 8)) + (m.group(8),)

    # winner per (case, mode, threads)
    best = collections.defaultdict(list)
    for case, mode, layout, oname, oval, t, avg, sp in rows:
        best[(case, mode, t)].append((avg, oname, oval))
    winners = {k: min(v) for k, v in best.items()}

    # per (mode, class) histogram of winning values per knob
    for mode in ("bilinear_u8", "bicubic_u8", "bilinear_f32", "bicubic_f32"):
        print(f"\n{'='*72}\n{mode}\n{'='*72}")
        clsmap = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
        for (case, m, t), (avg, oname, oval) in winners.items():
            if m != mode or case not in geos:
                continue
            n, c, hin, win, hout, wout, layout = geos[case]
            for cl in classes(case, n, hin, win, hout, wout, layout, t):
                key = f"{cl}@T{t}"
                if oname == "default":
                    clsmap[mode][key]["default"] += 1
                elif "+" in oname:
                    clsmap[mode][key][oval] += 1
                else:
                    clsmap[mode][key][f"{oname}={oval}"] += 1
        for key in sorted(clsmap[mode]):
            hist = clsmap[mode][key]
            tot = sum(hist.values())
            top = ", ".join(f"{v}({n})" for v, n in hist.most_common(3))
            print(f"  {key:22s} n={tot:3d}  {top}")


if __name__ == "__main__":
    main()
