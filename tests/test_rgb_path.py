#!/usr/bin/env python3
"""
Test rgb_path variants for NHWC C3 bilinear resize.
"""

import sys
import torch
import avx512_resize_extension as avx
import time


def test_rgb_path():
    """Test rgb_path variants."""
    # Enable extension
    avx.enable()

    # Prepare NHWC C3 tensor
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, 3, 720, 1280), dtype=torch.uint8)
    x = x.to(memory_format=torch.channels_last)
    size = (1080, 1920)

    for rgb_path in ['cached', 'cached_nosplit', 'legacy']:
        # Warm up
        for _ in range(10):
            avx.resize(x, size, mode='bilinear', align_corners=False, rgb_path=rgb_path)

        # Benchmark
        iters = 50
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            avx.resize(x, size, mode='bilinear', align_corners=False, rgb_path=rgb_path)
            samples.append((time.perf_counter_ns() - t0) / 1e6)

        avg_ms = sum(samples) / len(samples)
        samples.sort()
        p99_ms = samples[int(len(samples) * 0.99)]

        print(f'rgb_path={rgb_path:15s} avg: {avg_ms:7.3f}ms  p99: {p99_ms:7.3f}ms')


if __name__ == '__main__':
    test_rgb_path()
