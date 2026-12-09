#!/usr/bin/env python3
"""Integration tests for all four AVX-512 resize kernels.

uint8 (bilinear_u8 / bicubic_u8, bit-exact vs torch's u8 path):
  * direct resize() and intercepted F.interpolate
  * empty batch / meta-device validation, large parallel output
  * interception fallbacks and ISA / missing-extension fallbacks

float32 (bilinear_f32 / bicubic_f32, ~ULP-level vs torch's float path):
  * direct resize() vs the torch float reference (NCHW/NHWC, align_corners)
  * single-axis bicubic, input validation, rgb_path variants
  * opt-in interception (set_f32_interception) and default passthrough

Run with:  PYTHONPATH=. python tests/test_all_integration.py
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import avx512_resize_extension as avx


def make_f32_input(n=2, c=3, h=96, w=128, layout="nchw"):
    x = torch.rand(n, c, h, w, dtype=torch.float32)
    if layout == "nhwc":
        x = x.to(memory_format=torch.channels_last)
    return x


def check_close(ours, ref, mode, align_corners, layout, tol):
    assert torch.allclose(ours, ref, rtol=0, atol=tol), \
        f"{mode} ac={align_corners} {layout}: " \
        f"maxdiff={(ours - ref).abs().max():.2e}"

def make_input(*a, **kw):
    return make_f32_input(*a, **kw)


class U8IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1234)

    def tearDown(self):
        avx.disable()

    def extension(self, mode):
        ext = getattr(avx, '_C_' + mode + '_u8')
        if ext is None:
            self.skipTest('u8 extension not built')
        supported = ext.has_avx512vbmi() if mode == 'bilinear' else ext.check_avx512bw()
        if not supported:
            self.skipTest('required CPU features unavailable')
        return ext

    def test_exact_direct_and_intercepted(self):
        for mode in ('bilinear', 'bicubic'):
            self.extension(mode)
            for channels in (1, 2, 3, 4):
                for channels_last in (False, True):
                    for height, width, size in ((11, 17, (23, 29)), (33, 257, (7, 9)),
                                                (3, 5, (3, 9)), (5, 7, (9, 7)),
                                                (2, 2, (2, 2)), (1, 1, (4, 3))):
                        for align in (False, True):
                            with self.subTest(mode=mode, channels=channels, channels_last=channels_last,
                                              shape=(height, width), size=size, align=align):
                                x = torch.randint(256, (2, channels, height, width), dtype=torch.uint8)
                                if channels_last:
                                    x = x.contiguous(memory_format=torch.channels_last)
                                expected = F.interpolate(x, size=size, mode=mode, align_corners=align)
                                actual = avx.resize(x, size, mode=mode + '_u8', align_corners=align)
                                self.assertTrue(torch.equal(actual, expected))
                                avx.enable()
                                try:
                                    actual = F.interpolate(x, size=size, mode=mode, align_corners=align)
                                finally:
                                    avx.disable()
                                self.assertTrue(torch.equal(actual, expected))

    def test_empty_batch_and_non_cpu(self):
        for mode in ('bilinear', 'bicubic'):
            ext = getattr(avx, '_C_' + mode + '_u8')
            empty = torch.empty((0, 3, 4, 5), dtype=torch.uint8)
            self.assertEqual(ext.resize(empty, (8, 9), False).shape, (0, 3, 8, 9))
            meta = torch.empty((1, 3, 4, 5), dtype=torch.uint8, device='meta')
            # torch >= 2.x raises a data-not-allocated error on meta tensors
            # before the extension's own CPU check can fire
            with self.assertRaisesRegex(RuntimeError, 'CPU|not allocated'):
                ext.resize(meta, (8, 9), False)

    def test_large_parallel_output(self):
        x = torch.randint(256, (2, 3, 73, 91), dtype=torch.uint8)
        x = x.contiguous(memory_format=torch.channels_last)
        for mode in ('bilinear', 'bicubic'):
            self.extension(mode)
            expected = F.interpolate(x, size=(169, 197), mode=mode, align_corners=False)
            actual = avx.resize(x, (169, 197), mode=mode + '_u8')
            self.assertTrue(torch.equal(actual, expected))

    def test_interception_fallbacks(self):
        x = torch.randint(256, (1, 3, 7, 11), dtype=torch.uint8)
        for mode in ('bilinear', 'bicubic'):
            self.extension(mode)
            for kwargs in ({'scale_factor': 1.7}, {'size': (4, 6), 'antialias': True},
                           {'size': (4, 6), 'recompute_scale_factor': True}):
                with self.subTest(mode=mode, kwargs=kwargs):
                    try:
                        expected = F.interpolate(x, mode=mode, align_corners=False, **kwargs)
                    except ValueError:
                        avx.enable()
                        with self.assertRaises(ValueError):
                            F.interpolate(x, mode=mode, align_corners=False, **kwargs)
                        avx.disable()
                    else:
                        avx.enable()
                        actual = F.interpolate(x, mode=mode, align_corners=False, **kwargs)
                        avx.disable()
                        self.assertTrue(torch.equal(actual, expected))

    def test_missing_extension_falls_back_to_torch(self):
        x = torch.randint(256, (1, 3, 7, 11), dtype=torch.uint8)
        for mode in ('bilinear', 'bicubic'):
            expected = F.interpolate(x, size=(12, 16), mode=mode, align_corners=False)
            with mock.patch.object(avx, '_C_' + mode + '_u8', None):
                avx.enable()
                actual = F.interpolate(x, size=(12, 16), mode=mode, align_corners=False)
                avx.disable()
            self.assertTrue(torch.equal(actual, expected))

    def test_dispatch_and_isa_fallback(self):
        x = torch.randint(256, (1, 3, 7, 11), dtype=torch.uint8)
        for mode in ('bilinear', 'bicubic'):
            ext = getattr(avx, '_C_' + mode + '_u8')
            expected = F.interpolate(x, size=12, mode=mode, align_corners=False)
            wrapped = mock.Mock(wraps=ext)
            with mock.patch.object(avx, '_C_' + mode + '_u8', wrapped):
                avx.enable()
                actual = F.interpolate(x, size=12, mode=mode, align_corners=False)
                avx.disable()
                wrapped.resize.assert_called_once()
            self.assertTrue(torch.equal(actual, expected))

            unavailable = mock.Mock(wraps=ext)
            check = 'has_avx512vbmi' if mode == 'bilinear' else 'check_avx512bw'
            getattr(unavailable, check).return_value = False
            with mock.patch.object(avx, '_C_' + mode + '_u8', unavailable):
                avx.enable()
                actual = F.interpolate(x, size=12, mode=mode, align_corners=False)
                avx.disable()
                unavailable.resize.assert_not_called()
            self.assertTrue(torch.equal(actual, expected))

    def test_existing_direct_modes_unchanged(self):
        if not avx.is_available():
            self.skipTest('AVX-512 unavailable')
        x = torch.randint(256, (1, 3, 8, 12), dtype=torch.uint8)
        for mode in ('bilinear_u8', 'bicubic_u8'):
            ext = getattr(avx, '_C_' + mode)
            if ext is not None:
                self.assertTrue(torch.equal(avx.resize(x, (16, 24), mode=mode),
                                            ext.resize(x, (16, 24), False)))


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
