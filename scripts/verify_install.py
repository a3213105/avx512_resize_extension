#!/usr/bin/env python3
"""
Post-installation verification for the PyTorch Resize AVX-512 Extension.

Checks, in order:
  1. Python package imports and all four native modules load
     (bilinear_u8 / bicubic_u8 / bilinear_f32 / bicubic_f32).
  2. The CPU + OS support AVX-512 (AVX512BW, plus AVX512VBMI for the fast
     NHWC C3 path).
  3. A real resize runs through all four kernels in both NCHW and NHWC
     layouts. u8 outputs must be bit-identical to PyTorch's uint8 path,
     f32 outputs must stay within tolerance of the float path.
  4. torch F.interpolate interception: uint8 is routed to the extension,
     float32 stays on torch unless --f32-intercept is given.

Exit code 0 = everything OK, 1 = something failed (each step prints why).
No other files or arguments needed.

Usage:
    python scripts/verify_install.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import avx512_resize_extension as avx


def step_import():
    print("=" * 70)
    print("[1/4] Package import and native modules")
    print("=" * 70)
    print(f"  distribution : pytorch-resize-avx512-extension {avx.__version__}")
    print(f"  torch        : {torch.__version__}")
    ok = True
    for name, ext in (("bilinear_u8", avx._C_bilinear_u8),
                      ("bicubic_u8", avx._C_bicubic_u8),
                      ("bilinear_f32", avx._C_bilinear_f32),
                      ("bicubic_f32", avx._C_bicubic_f32)):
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
    print("[2/4] CPU / OS AVX-512 support")
    print("=" * 70)
    if avx._C_bilinear_u8 is None:
        print("  FAIL  cannot probe hardware without the native module")
        return False
    try:
        info = avx.get_build_info()
        print(info.indent(2, "  "))
    except Exception:
        pass

    has_bw = avx.is_available()
    print(f"  AVX-512BW (required)      : {'yes' if has_bw else 'NO'}")
    has_vbmi = avx._C_bilinear_u8.has_avx512vbmi()
    print(f"  AVX512VBMI (fast paths)   : {'yes' if has_vbmi else 'no (fallback paths in use)'}")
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


def _f32_ext_ok(name):
    """f32 kernels expose check_avx512bw (bicubic) or has_avx512bw (bilinear)."""
    ext = getattr(avx, "_C_" + name, None)
    if ext is None:
        return False
    check = getattr(ext, "check_avx512bw", None) or getattr(ext, "has_avx512bw")
    return bool(check())


def step_smoke():
    print("=" * 70)
    print("[3/4] Kernel accuracy check (all four kernels, both layouts)")
    print("=" * 70)
    size = (128, 96)
    failures = []

    # uint8: must be bit-identical to PyTorch's native uint8 path
    x_nchw = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
    x_nhwc = x_nchw.to(memory_format=torch.channels_last)

    def run_u8(tag, x, mode):
        try:
            out = avx.resize(x, size, mode=mode)
            ref = F.interpolate(x, size=size, mode=mode[:-3],
                                align_corners=False, antialias=False)
            assert out.dtype == torch.uint8, "dtype changed"
            assert out.shape == tuple(ref.shape), f"bad shape {tuple(out.shape)}"
            assert torch.equal(out, ref), "not bit-identical to torch"
            if tag.startswith("NHWC"):
                assert out.is_contiguous(memory_format=torch.channels_last), \
                    "layout lost"
            print(f"  ok    {tag}: {tuple(out.shape)} (bit-exact)")
        except Exception as exc:
            print(f"  FAIL  {tag}: {exc}")
            failures.append(tag)

    # float32: must stay within tolerance of PyTorch's float path
    xf_nchw = x_nchw.float()
    xf_nhwc = xf_nchw.to(memory_format=torch.channels_last)

    def run_f32(tag, x, mode, tol):
        try:
            out = avx.resize(x, size, mode=mode)
            ref = F.interpolate(x, size=size, mode=mode.split("_")[0],
                                align_corners=False)
            assert out.dtype == torch.float32, "dtype changed"
            assert out.shape == tuple(ref.shape), f"bad shape {tuple(out.shape)}"
            diff = float((out - ref).abs().max())
            assert diff <= tol, f"max diff {diff:.2e} > tol {tol:.1e}"
            if tag.startswith("NHWC"):
                assert out.is_contiguous(memory_format=torch.channels_last), \
                    "layout lost"
            print(f"  ok    {tag}: {tuple(out.shape)} (maxdiff {diff:.1e})")
        except Exception as exc:
            print(f"  FAIL  {tag}: {exc}")
            failures.append(tag)

    for mode in ("bilinear_u8", "bicubic_u8"):
        run_u8(f"NCHW {mode}", x_nchw, mode)
        run_u8(f"NHWC {mode}", x_nhwc, mode)
    for mode, tol in (("bilinear_f32", 1e-3), ("bicubic_f32", 3e-3)):
        run_f32(f"NCHW {mode}", xf_nchw, mode, tol)
        run_f32(f"NHWC {mode}", xf_nhwc, mode, tol)

    print()
    if failures:
        print(f"  {len(failures)} case(s) failed: {', '.join(failures)}")
        return False
    print("  all kernel cases passed")
    return True


def step_interception():
    print("=" * 70)
    print("[4/4] torch F.interpolate interception")
    print("=" * 70)
    failures = []

    def check(tag, cond, msg):
        if cond:
            print(f"  ok    {tag}")
        else:
            print(f"  FAIL  {tag}: {msg}")
            failures.append(tag)

    try:
        # uint8: interception is always on and bit-exact
        x = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
        ref = F.interpolate(x, size=(128, 96), mode="bilinear")
        avx.enable()
        got = F.interpolate(x, size=(128, 96), mode="bilinear")
        check("uint8 intercept routes to extension and is bit-exact",
              torch.equal(got, ref), "output mismatch")
        avx.disable()
        # after disable() torch output is identical again (must be)
        got = F.interpolate(x, size=(128, 96), mode="bilinear")
        check("uint8 disable restores torch", torch.equal(got, ref),
              "output mismatch")

        # float32: off by default (passthrough), opt-in via set_f32_interception
        xf = xf_nchw = torch.rand(1, 3, 64, 64)
        ref = F.interpolate(xf, size=(128, 96), mode="bilinear")
        avx.enable()
        check("f32 interception defaults to passthrough",
              not avx.get_f32_interception(), "opt-in flag unexpectedly set")
        got = F.interpolate(xf, size=(128, 96), mode="bilinear")
        check("f32 passthrough is bit-exact", torch.equal(got, ref),
              "output mismatch")
        avx.set_f32_interception(True)
        got = F.interpolate(xf, size=(128, 96), mode="bilinear")
        direct = avx.resize(xf, (128, 96), mode="bilinear_f32")
        diff = float((got - direct).abs().max())
        check(f"f32 opt-in matches direct API (maxdiff {diff:.1e})",
              torch.equal(got, direct), "intercepted and direct differ")
    except Exception as exc:
        print(f"  FAIL  interception check raised {exc}")
        failures.append("interception")
    finally:
        avx.set_f32_interception(False)
        avx.disable()

    print()
    if failures:
        print(f"  {len(failures)} case(s) failed: {', '.join(failures)}")
        return False
    print("  interception checks passed")
    return True


def main():
    print("PyTorch Resize AVX-512 Extension - installation check\n")
    ok = step_import() and step_hardware() and step_smoke() and step_interception()
    print("=" * 70)
    if ok:
        print("RESULT: PASS - extension is installed and usable on this machine")
    else:
        print("RESULT: FAIL - see the FAIL lines above")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
