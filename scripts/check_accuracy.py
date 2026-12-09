#!/usr/bin/env python3
"""
Accuracy check: identical input through PyTorch reference vs AVX-512 kernels.

Input is either a list of images (composed into a batch) or a random tensor
of a given shape; the output size is always given. bilinear_u8 and bicubic_u8
are compared against PyTorch's native uint8 path (they are designed to match
it bit for bit). --f32 additionally checks the float32 kernels against
PyTorch's float path (small ULP-level differences are expected; they only
need to stay within --f32-tolerance, default 1e-4).

Usage (pick one):
    # one image or a directory of images as the batch
    python tests/check_accuracy.py --image img1.png [img2.png ...] --out 512 512
    python tests/check_accuracy.py --image ./images/ --out 512 512

    # random input by shape (N C H W); --layout nchw|nhwc
    python tests/check_accuracy.py --shape 2 3 720 1280 --out 1080 1920
    python tests/check_accuracy.py --shape 2 3 720 1280 --out 1080 1920 --layout nhwc

    # optionally pin the interpolation parameters
    ... --align-corners        # default is align_corners=False
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

import avx512_resize_extension as avx


def run_interception(x, size, align_corners):
    """Compare intercepted F.interpolate against the direct avx.resize API.

    uint8 is checked bit-exact (interception is always on); float32 is
    checked after opting in via set_f32_interception(True).
    Returns True on success.
    """
    print("\n=== interception checks ===")
    ok = True
    xf = x.float()
    try:
        for mode in ("bilinear", "bicubic"):
            ref = F.interpolate(x, size=size, mode=mode,
                                align_corners=align_corners)
            avx.enable()
            got = F.interpolate(x, size=size, mode=mode,
                                align_corners=align_corners)
            avx.disable()
            tag = f"u8 {mode} intercepted"
            if torch.equal(got, ref):
                print(f"  ok    {tag} (bit-exact)")
            else:
                print(f"  FAIL  {tag}: output differs from torch")
                ok = False

            direct = avx.resize(x, size, mode=mode + "_u8",
                                align_corners=align_corners)
            tag = f"u8 {mode} intercepted == direct"
            if torch.equal(got, direct):
                print(f"  ok    {tag}")
            else:
                print(f"  FAIL  {tag}")
                ok = False

        avx.set_f32_interception(True)
        for mode in ("bilinear", "bicubic"):
            direct = avx.resize(xf, size, mode=mode + "_f32",
                                align_corners=align_corners)
            got = F.interpolate(xf, size=size, mode=mode,
                                align_corners=align_corners)
            tag = f"f32 {mode} opt-in == direct"
            if torch.equal(got, direct):
                print(f"  ok    {tag}")
            else:
                print(f"  FAIL  {tag}")
                ok = False
    except Exception as exc:
        print(f"  FAIL  interception raised {exc}")
        ok = False
    finally:
        avx.set_f32_interception(False)
        avx.disable()
    return ok

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def load_batch(paths, layout):
    """Load image files into one uint8 batch in the requested layout."""
    frames = []
    for path in paths:
        try:
            import cv2  # optional
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(f"cv2 could not decode {path}")
            frame = torch.from_numpy(img[..., ::-1].copy())  # BGR -> RGB
        except ImportError:
            from PIL import Image  # optional
            frame = torch.from_numpy(
                np.array(Image.open(path).convert("RGB")))
        frames.append(frame)
    if len(set(tuple(f.shape) for f in frames)) != 1:
        raise SystemExit("all images in one batch must share the same size")
    batch = torch.stack(frames, 0).permute(0, 3, 1, 2).contiguous()  # NHWC->NCHW
    return to_layout(batch, layout)


def to_layout(batch_nchw, layout):
    return (batch_nchw.to(memory_format=torch.channels_last)
            if layout == "nhwc" else batch_nchw.contiguous())


def per_channel_stats(ours, ref):
    C = ours.shape[1]
    rows = []
    for c in range(min(C, 4)):
        a = ours[:, c].float()
        b = ref[:, c].float()
        diff = (a - b).abs()
        rows.append((c, float(diff.max()), float(diff.mean()),
                     float((diff == 0).float().mean()) * 100))
    return rows


def compare(tag, out_ext, out_ref, tolerance):
    ref_u8 = out_ref.round_().clamp_(0, 255).to(torch.uint8)
    print(f"\n--- {tag} ---")
    print(f"  {'ch':>2s} {'max_abs':>8s} {'mean_abs':>9s} {'exact %':>8s}")
    worst = 0.0
    for ch, mx, mean, exact in per_channel_stats(out_ext, ref_u8):
        print(f"  {ch:2d} {mx:8.0f} {mean:9.4f} {exact:7.2f}%")
        worst = max(worst, mx)
    status = "PASS" if worst <= tolerance else "FAIL"
    print(f"  -> {status} (max_abs={worst:.0f}, tolerance={tolerance})")
    return status == "PASS"


def compare_f32(out_ext, out_ref, tolerance):
    print(f"\n--- f32 (torch.float32 ref) ---")
    diff = (out_ext - out_ref).abs()
    mx, mean = float(diff.max()), float(diff.mean())
    print(f"  max_abs={mx:.3e}  mean_abs={mean:.3e}")
    status = "PASS" if mx <= tolerance else "FAIL"
    print(f"  -> {status} (tolerance={tolerance:.1e})")
    return status == "PASS"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", nargs="+", metavar="PATH",
                     help="image file(s) or a directory; batch = the images")
    src.add_argument("--shape", nargs=4, type=int, metavar=("N", "C", "H", "W"),
                     help="random uint8 input shape")
    parser.add_argument("--out", nargs=2, type=int, required=True,
                        metavar=("H", "W"), help="output size")
    parser.add_argument("--layout", choices=("nchw", "nhwc"), default="nchw",
                        help="input/output layout (default nchw)")
    parser.add_argument("--align-corners", action="store_true")
    parser.add_argument("--tolerance", type=int, default=1,
                        help="max allowed abs diff vs the rounded reference")
    parser.add_argument("--f32", action="store_true",
                        help="also check the bilinear_f32 / bicubic_f32 "
                             "float kernels against the torch float path")
    parser.add_argument("--f32-tolerance", type=float, default=1e-3,
                        help="max allowed abs diff for the f32 kernels "
                             "vs torch float reference (default 1e-3)")
    parser.add_argument("--interception", action="store_true",
                        help="also check F.interpolate interception "
                             "(u8 bit-exact, f32 opt-in == direct API)")
    args = parser.parse_args()

    if not avx.is_available():
        raise SystemExit("AVX-512 extension not available on this machine. "
                         "Run tests/verify_install.py first.")

    size = (args.out[0], args.out[1])
    seed = int.from_bytes(os.urandom(4), "little")
    torch.manual_seed(seed)

    if args.image:
        paths = sorted(
            os.path.join(args.image, f) for f in os.listdir(args.image)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS) \
            if os.path.isdir(args.image) else args.image
        print(f"input: {len(paths)} image(s) from {paths[0]!r}"
              f"{'' if len(paths) == 1 else f' ... {paths[-1]!r}'}")
        x = load_batch(paths, args.layout)
        src_desc = f"{len(paths)} image(s)"
    else:
        n, c, h, w = args.shape
        if not 1 <= c <= 4:
            raise SystemExit("--shape must have 1-4 channels")
        x = torch.randint(0, 256, (n, c, h, w), dtype=torch.uint8)
        x = to_layout(x, args.layout)
        src_desc = f"random shape ({n},{c},{h},{w}), seed={seed}"
    print(f"layout: {args.layout.upper()}, out: {size}, "
          f"align_corners: {args.align_corners}")
    print(f"extension: {avx.get_version()}")

    all_ok = True
    for mode in ("bilinear_u8", "bicubic_u8"):
        ref = F.interpolate(x, size=size, mode=mode[:-3],
                            align_corners=args.align_corners, antialias=False)
        try:
            ours = avx.resize(x, size, mode=mode,
                              align_corners=args.align_corners)
        except Exception as exc:
            print(f"\n--- {mode} ---\n  -> FAIL: extension raised {exc}")
            all_ok = False
            continue
        all_ok &= compare(mode, ours, ref, args.tolerance)

    if args.f32:
        xf = x.float()
        for mode in ("bilinear_f32", "bicubic_f32"):
            ref = F.interpolate(xf, size=size, mode=mode.split("_")[0],
                                align_corners=args.align_corners)
            try:
                ours = avx.resize(xf, size, mode=mode,
                                  align_corners=args.align_corners)
            except Exception as exc:
                print(f"\n--- {mode} ---\n  -> FAIL: extension raised {exc}")
                all_ok = False
                continue
            print(f"\n--- {mode} ---")
            all_ok &= compare_f32(ours, ref, args.f32_tolerance)

    if args.interception:
        all_ok &= run_interception(x, size, args.align_corners)

    print("\n" + ("ALL MODES PASS" if all_ok else "FAILURE DETECTED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
