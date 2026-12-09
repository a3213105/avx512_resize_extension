import unittest
from unittest import mock

import torch
import torch.nn.functional as F

import avx512_resize_extension as avx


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
            with self.assertRaisesRegex(RuntimeError, 'CPU'):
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


if __name__ == '__main__':
    unittest.main()