#!/usr/bin/env python3
"""
Post-installation verification for the PyTorch Resize AVX-512 Extension.

Checks, in order:
  1. Python package imports and both native modules load.
  2. The CPU + OS support AVX-512 (AVX512BW, plus AVX512VBMI for the fast
     NHWC C3 path).
  3. A real resize runs through both bilinear and bicubic kernels and returns
     sane outputs in both NCHW and NHWC layouts, for every rgb_path variant.

Exit code 0 = everything OK, 1 = something failed (each step prints why).
No other files or arguments needed.

Usage:
    python tests/verify_install.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import avx512_resize_extension as avx


def step_import():
    print("=" * 70)
    print("[1/3] Package import and native modules")
    print("=" * 70)
    print(f"  distribution : pytorch-resize-avx512-extension {avx.__version__}")
    print(f"  torch        : {torch.__version__}")
    ok = True
    for name, ext in (("bilinear", avx._C_bilinear), ("bicubic", avx._C_bicubic)):
        if ext is None:
            print(f"  FAIL  _C_{name} did not import (was the wheel built for "
                  "this platform/python?)")
            ok = False
        else:
            try:
                print(f"  ok    _C_{name} loaded, version {ext.get_version()}")
            except Exception as exc:  # pragma: no cover
                print(f"  FAIL  _C_{name} loaded but is broken: {exc}")
                ok = False
    print()
    return ok


def step_hardware():
    print("=" * 70)
    print("[2/3] CPU / OS AVX-512 support")
    print("=" * 70)
    if avx._C_bilinear is None:
        print("  FAIL  cannot probe hardware without the native module")
        return False
    try:
        info = avx.get_build_info()
        print(info.indent(2, "  "))
    except Exception:
        pass

    has_bw = avx.is_available()
    print(f"  AVX-512BW (required)      : {'yes' if has_bw else 'NO'}")
    # The kernel binding only exposes has_avx512bw(); VBMI support selects the
    # fast NHWC C3 path internally, so report it from /proc/cpuinfo.
    has_vbmi = _cpuinfo_vbmi()
    print(f"  AVX512VBMI (fast NHWC C3) : {'yes' if has_vbmi else 'no (legacy fallback in use)'}")
    print()
    if not has_bw:
        print("  FAIL  this machine cannot run the extension kernels.")
        return False
    return True


def _cpuinfo_vbmi() -> bool:
    try:
        with open("/proc/cpuinfo", "r") as fh:
            for line in fh:
                if line.startswith("flags") and "avx512vbmi" in line:
                    return True
        # One offline cpu was enough; scan siblings only on failure.
        return False
    except OSError:
        return False


def step_smoke():
    print("=" * 70)
    print("[3/3] Kernel smoke test (bilinear + bicubic, both layouts)")
    print("=" * 70)
    x_nchw = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    x_nhwc = x_nchw.to(memory_format=torch.channels_last)
    failures = []

    def run(tag, fn):
        try:
            out = fn()
            assert out.dtype == torch.uint8, "dtype changed"
            assert out.shape[0] == 1 and out.shape[1] == 3, f"bad shape {tuple(out.shape)}"
            print(f"  ok    {tag}: {tuple(out.shape)}")
            if tag.startswith("NHWC"):
                assert out.is_contiguous(memory_format=torch.channels_last), "layout lost"
        except Exception as exc:
            print(f"  FAIL  {tag}: {exc}")
            failures.append(tag)

    for mode in ("bilinear", "bicubic"):
        run(f"NCHW {mode}", lambda m=mode: avx.resize(x_nchw, (128, 96), mode=m))
        run(f"NHWC {mode}", lambda m=mode: avx.resize(x_nhwc, (128, 96), mode=m))

    if avx._C_bilinear is not None:
        for path in ("cached", "cached_nosplit", "legacy"):
            run(f"NHWC bilinear rgb_path={path}",
                lambda p=path: avx._C_bilinear.resize(x_nhwc, (128, 96), False, rgb_path=p))

    print()
    if failures:
        print(f"  {len(failures)} smoke case(s) failed: {', '.join(failures)}")
        return False
    print("  all smoke cases passed")
    return True


def main():
    print("PyTorch Resize AVX-512 Extension - installation check\n")
    ok = step_import() and step_hardware() and step_smoke()
    print("=" * 70)
    if ok:
        print("RESULT: PASS - extension is installed and usable on this machine")
    else:
        print("RESULT: FAIL - see the FAIL lines above")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
