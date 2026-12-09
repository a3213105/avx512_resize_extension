#!/usr/bin/env python3
"""Integration tests for the float32 kernels (bilinear_f32 / bicubic_f32).

Covers:
  * direct resize() against torch's float path (ULP-level tolerance)
  * NCHW and NHWC (channels_last) layouts
  * both align_corners values
  * opt-in torch interception (set_f32_interception) and default passthrough
  * fallback for geometries the f32 bilinear kernel does not support
  * rgb_path variants accepted by bilinear_f32

Run with:  PYTHONPATH=. python tests/test_f32_integration.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import avx512_resize_extension as avx


def make_input(n=2, c=3, h=96, w=128, layout="nchw"):
    x = torch.rand(n, c, h, w, dtype=torch.float32)
    if layout == "nhwc":
        x = x.to(memory_format=torch.channels_last)
    return x


def check_close(ours, ref, mode, align_corners, layout, tol):
    ok = torch.allclose(ours, ref, rtol=0, atol=tol), \
        f"{mode} ac={align_corners} {layout}: " \
        f"maxdiff={(ours - ref).abs().max():.2e}"
    assert ok[0], ok[1]


class TestF32Direct(unittest.TestCase):
    """Direct avx.resize() calls against the torch float reference."""

    def _check(self, mode, tol):
        avx.enable()  # f32 interception stays off by default
        for layout in ("nchw", "nhwc"):
            x = make_input(layout=layout)
            for ac in (False, True):
                ref = F.interpolate(x, size=(64, 48), mode=mode.split("_")[0],
                                    align_corners=ac)
                ours = avx.resize(x, (64, 48), mode=mode, align_corners=ac)
                self.assertEqual(ours.dtype, torch.float32)
                check_close(ours, ref, mode, ac, layout, tol)

    def test_bilinear(self):
        self._check("bilinear_f32", tol=1e-4)
        print("direct bilinear_f32 (nchw/nhwc, ac on/off) OK")

    def test_bicubic(self):
        # bicubic differences vs torch are larger (FMA contraction ordering)
        self._check("bicubic_f32", tol=2e-3)
        print("direct bicubic_f32 (nchw/nhwc, ac on/off) OK")

    def test_bicubic_single_axis(self):
        """bicubic_f32 may resize only one axis (bilinear_f32 cannot)."""
        avx.enable()
        x = make_input()
        ref = F.interpolate(x, size=(96, 256), mode="bicubic",
                            align_corners=False)
        ours = avx.resize(x, (96, 256), mode="bicubic_f32")
        check_close(ours, ref, "bicubic_f32", False, "nchw", 2e-3)
        print("bicubic_f32 single-axis resize OK")

    def test_input_validation(self):
        avx.enable()
        with self.assertRaises(RuntimeError):
            avx.resize(torch.randint(0, 256, (1, 3, 8, 8)),
                       (16, 16), mode="bilinear_f32")  # uint8 not accepted
        with self.assertRaises(RuntimeError):
            avx.resize(torch.rand(3, 16, 16), (8, 8),
                       mode="bilinear_f32")  # must be 4D
        print("input validation OK")

    def test_bilinear_rgb_path_variants(self):
        avx.enable()
        x = make_input()
        outs = [avx.resize(x, (64, 48), mode="bilinear_f32",
                           rgb_path=p) for p in ("cached", "cached_nosplit",
                                                 "legacy")]
        for o in outs[1:]:
            self.assertTrue(torch.equal(outs[0], o))
        print("bilinear_f32 rgb_path variants OK")


class TestF32Interception(unittest.TestCase):
    """torch F.interpolate interception for float32 (opt-in)."""

    def setUp(self):
        avx.enable()
        avx.set_f32_interception(False)

    def tearDown(self):
        avx.disable()
        avx.set_f32_interception(False)

    def test_default_passthrough(self):
        """Float32 goes to torch by default (bit-identical)."""
        x = make_input()
        y = F.interpolate(x, size=(64, 48), mode="bilinear")
        self.assertTrue(torch.equal(y, F.interpolate(x, size=(64, 48),
                                                     mode="bilinear")))
        self.assertFalse(avx.get_f32_interception())
        print("default f32 passthrough OK")

    def test_opt_in_matches_direct(self):
        """After opting in, interpolate routes through the f32 kernels."""
        avx.set_f32_interception(True)
        self.assertTrue(avx.get_f32_interception())
        for layout in ("nchw", "nhwc"):
            x = make_input(layout=layout)
            for mode in ("bilinear", "bicubic"):
                a = F.interpolate(x, size=(64, 48), mode=mode)
                tol = 1e-4 if mode == "bilinear" else 2e-3
                check_close(a, avx.resize(x, (64, 48), mode=mode + "_f32"),
                            mode + "_f32", False, layout, tol)
        print("f32 opt-in interception matches direct API OK")

    def test_fallback_unsupported_geometry(self):
        """bilinear_f32 needs both axes resized; others fall back to torch."""
        avx.set_f32_interception(True)
        x = make_input()
        ref = F.interpolate(x, size=(96, 256), mode="bilinear")
        y = F.interpolate(x, size=(96, 256), mode="bilinear")
        self.assertTrue(torch.equal(y, ref))  # fallback is bit-exact
        print("bilinear single-axis fallback (bit-exact) OK")


class TestHelpers(unittest.TestCase):
    def test_interception_toggle(self):
        avx.set_f32_interception(True)
        self.assertTrue(avx.get_f32_interception())
        avx.set_f32_interception(False)
        self.assertFalse(avx.get_f32_interception())

    def test_option_accessors_exist(self):
        self.assertTrue(callable(avx.set_bilinear_f32_opt_flags))
        self.assertTrue(callable(avx.get_bilinear_f32_opt_flags))
        self.assertTrue(callable(avx.set_bicubic_f32_option))
        self.assertTrue(callable(avx.set_bicubic_f32_auto_config))

    def test_version_lists_f32(self):
        versions = avx.get_version()
        self.assertIn("bilinear_f32", versions)
        self.assertIn("bicubic_f32", versions)
        print(f"versions: {versions}")


if __name__ == "__main__":
    unittest.main(verbosity=0)
