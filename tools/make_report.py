#!/usr/bin/env python3
"""Per-case optimal-config report from the latest results/optimal_config_* run."""
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
def latest_run():
    """Return the most recent optimal_config_* run directory."""
    import sys
    runs = sorted((ROOT / "results").glob("optimal_config_*/optimal_all.csv"))
    if not runs:
        sys.exit("no results found under results/optimal_config_*/optimal_all.csv")
    return runs[-1].parent


CSV = latest_run() / "optimal_all.csv"

spec = importlib.util.spec_from_file_location("foc", HERE / "find_optimal_config.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
TEST = {c[0]: c for c in m.TEST_CASES}


def bucket(name):
    _, n, _c, hi, wi, ho, wo, lay = TEST[name]
    din, dout = max(hi, wi), max(ho, wo)
    scale = dout / din
    size = "S" if din <= 384 else ("M" if din <= 1280 else "L")
    sc = "ds" if scale < 0.75 else ("us" if scale > 1.25 else "11")
    lay = "NCHW" if lay == "nchw" else "NHWC"
    bat = "B" if n > 1 else " "
    return f"{size}{bat}/{sc}/{lay}"


def main():
    rows = [r for r in csv.DictReader(open(CSV))
            if r["mode"] in m.MODES and r["source"] == "kernel"]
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
    P("=" * 100)
    P("AVX-512 RESIZE - PER-CASE OPTIMAL CONFIGURATION (f32 + u8)")
    P("=" * 100)
    P("Columns: case | bucket(size/scale/layout) | default_ms(runtime auto) |")
    P("          best_ms | winning knob | gain vs runtime auto | speedup vs torch-u8")
    P("")
    for T in ("1", "8"):
        P("#" + "#" * 98)
        P(f"THREADS = {T}")
        P("#" * 100)
        for mode in m.MODES:
            P(f"\n--- {mode} @ {T}T ---")
            P(f"{'case':28s} {'bucket':11s} {'default':>10s} {'best':>10s} "
              f"{'winner':26s} {'gain':>8s} {'xT':>7s}")
            for k in sorted(best, key=lambda k: (bucket(k[0]), k[0])):
                if k[1] != mode or k[2] != T:
                    continue
                v, on, ov, sp = best[k]
                d = dflt.get(k, float("nan"))
                gain = (v / d - 1) * 100 if d == d else float("nan")
                tag = "auto" if on == "default" else \
                      (on + ("=" + ov if ov != "" else ""))
                P(f"{k[0]:28s} {bucket(k[0]):11s} "
                  f"{d:10.4f} {v:10.4f} {tag:26s} "
                  f"{gain:+7.1f}% {sp:6.1f}x")
    out = CSV.parent / "REPORT_per_case.txt"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
