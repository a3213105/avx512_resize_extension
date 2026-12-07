#!/usr/bin/env python3
"""
Accuracy check: identical input through PyTorch reference vs AVX-512 kernels.

Input is either a list of images (composed into a batch) or a random tensor
of a given shape; the output size is always given. Bilinear and bicubic are
both compared against the PyTorch float32 reference (the ground truth the
kernels are designed to match bitwise after rounding).

Usage (pick one):
    # one image or a directory of images as the batch
    python tests/check_accuracy.py --image img1.png [img2.png ...] --out 512 512
    python tests/check_accuracy.py --image ./images/ --out 512 512

    # random input by shape (N C H W); --layout nchw|nhwc
    python tests/check_accuracy.py --shape 2 3 720 1280 --out 1080 1920
    python tests/check_accuracy.py --shape 2 3 720 1280 --out 1080 1920 --layout nhwc

    # both axes only; optionally pin the interpolation parameters
    ... --align-corners        # default is align_corners=False
    ... --rgb-path legacy      # bilinear NHWC C3 path selection
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F

import avx512_resize_extension as avx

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
    parser.add_argument("--rgb-path", choices=("cached", "cached_nosplit", "legacy"),
                        default="cached")
    parser.add_argument("--tolerance", type=int, default=1,
                        help="max allowed abs diff vs the rounded reference")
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
          f"align_corners: {args.align_corners}, rgb_path: {args.rgb_path}")
    print(f"extension: {avx.get_version()}")

    xf = x.float()
    all_ok = True
    for mode in ("bilinear", "bicubic"):
        ref = F.interpolate(xf, size=size, mode=mode,
                            align_corners=args.align_corners)
        try:
            ours = avx.resize(x, size, mode=mode,
                              align_corners=args.align_corners,
                              rgb_path=args.rgb_path)
        except Exception as exc:
            print(f"\n--- {mode} ---\n  -> FAIL: extension raised {exc}")
            all_ok = False
            continue
        all_ok &= compare(mode, ours, ref, args.tolerance)

    print("\n" + ("ALL MODES PASS" if all_ok else "FAILURE DETECTED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
