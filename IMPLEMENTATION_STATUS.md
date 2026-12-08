# PyTorch Resize AVX-512 Extension: Current Status

**Updated:** 2026-12-07

Both resize modes now have extension-owned AVX-512 kernels. This replaces the earlier framework-only status in this document.

## Kernels

- **Bilinear (v0.3.0):** `src/avx512_bilinear.cpp` builds per-output byte-offset/weight lookup tables once per call, processes contiguous output-row chunks per thread, and caches two horizontal float rows keyed by input row. NCHW and NHWC C3 use dword gathers with per-lane variable shifts; NHWC C4 gathers packed RGBA pixels. NHWC C3 uses the optional VBMI V7 block planner (PERMB/PERMT2B/SPLIT8/GATHER), falling back to legacy gathers without VBMI.
- **Bicubic:** `src/avx512_bicubic.cpp` follows the v2 gather-specialized horizontal/vertical design. It builds per-lane tables, uses NCHW/C1 variable-shift, NHWC C2 per-tap, C3 RGB compaction, and C4 packed-pixel paths, and keeps a four-row per-thread cache instead of a full-image float intermediate. Unsafe tail gathers use scalar loads. Rows are parallelized with OpenMP.
- **Shared dispatch:** `src/avx512_resize_common.h` checks CPUID features and OS-enabled XCR0 state. AVX-512 target attributes are applied only to kernel functions; the whole extension is not compiled with global AVX-512 flags.

Supported inputs remain CPU `uint8`, 4D contiguous NCHW or channels-last, 1-4 channels, and positive 2D input/output sizes. Channels-last supports 3 or 4 channels.

## Correctness

Reference used by the existing suite:

```python
F.interpolate(input.float(), size=size, mode=mode, align_corners=align).to(torch.uint8)
```

`OMP_NUM_THREADS=4 python tests/check_accuracy.py --shape 2,3,128,128 --out 256 256` passes both modes. Additional matrices passed with maximum byte difference 1: 20 Bilinear cases across supported layouts/channels, 28 Bicubic cases including NHWC C2, and 24 NHWC C3 V7 path/alignment cases that compare `cached`, `cached_nosplit`, and `legacy` byte-for-byte.

The Bicubic output conversion intentionally follows the suite's float-to-uint8 cast behavior for overshoot values. PyTorch's direct uint8 Bicubic path uses a separate fixed-point implementation and can differ substantially; this extension does not currently promise bit-identical output to that direct uint8 kernel.

## ISA Evidence

The built `_C_bilinear` and `_C_bicubic` shared libraries were inspected with `objdump`. The Bilinear row kernel and both Bicubic passes contain ZMM arithmetic; the byte-pack paths use `vpmovuswb`, an AVX-512BW instruction. Compiler flags in `setup.py` do not enable AVX-512 globally.

## Performance Snapshot

Measured on the current host with `OMP_NUM_THREADS=4`, input `(1, 3, 256, 256)`, output `(512, 512)`:

| Mode | Extension | PyTorch | Ratio |
|---|---:|---:|---:|
| Bilinear | 0.161 ms | 0.596 ms | 3.70x |
| Bicubic | 0.348 ms | 2.248 ms | 6.46x |

These are a single-host quick benchmark, not a performance guarantee. Bicubic's four-row cache avoids materializing a full horizontal intermediate image.

NHWC C3 V7 path on the same host, compared with float interpolation followed by uint8 conversion:

| Input → Output | V7 cached | PyTorch | Ratio |
|---|---:|---:|---:|
| 256² → 512² | 0.104 ms | 0.999 ms | 9.63x |
| 512² → 256² | 0.072 ms | 0.883 ms | 12.33x |
| 1024² → 256² | 0.079 ms | 0.584 ms | 7.43x |
| 1024² → 64² | 0.023 ms | 0.314 ms | 13.87x |

Direct Bilinear calls accept `rgb_path="cached"` (default), `"cached_nosplit"`, or `"legacy"` for comparison. Non-VBMI CPUs use the existing gather path.

## Build and Verify

```bash
python setup.py build_ext --inplace
OMP_NUM_THREADS=4 python tests/check_accuracy.py --shape 2,3,128,128 --out 256 256
OMP_NUM_THREADS=4 python tests/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```