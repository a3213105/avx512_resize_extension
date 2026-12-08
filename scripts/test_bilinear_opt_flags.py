#!/usr/bin/env python3
"""
Test bilinear opt_flags.
"""

import sys
import torch
import avx512_resize_extension as avx
import time


def test_bilinear_opt_flags():
    """Test bilinear opt_flags."""
    # Enable extension
    avx.enable()

    # Prepare NCHW C3 tensor
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, 3, 720, 1280), dtype=torch.uint8)
    size = (1080, 1920)

    flag_names = {0: 'none', 1: 'SPREAD_VPERMB', 2: 'VERTICAL_PACK64', 3: 'ALL'}

    for flag in [0, 1, 2, 3]:
        avx._C_bilinear.set_opt_flags(flag)

        # Warm up
        for _ in range(10):
            avx.resize(x, size, mode='bilinear', align_corners=False)

        # Benchmark
        iters = 50
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            avx.resize(x, size, mode='bilinear', align_corners=False)
            samples.append((time.perf_counter_ns() - t0) / 1e6)

        avg_ms = sum(samples) / len(samples)
        samples.sort()
        p99_ms = samples[int(len(samples) * 0.99)]

        print(f'opt_flag={flag_names[flag]:15s} ({flag}) avg: {avg_ms:7.3f}ms  p99: {p99_ms:7.3f}ms')


if __name__ == '__main__':
    test_bilinear_opt_flags()
