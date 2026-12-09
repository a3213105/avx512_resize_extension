# PyTorch Resize AVX-512 Extension: Current Status

**Updated:** 2026-12-09

The package ships two kernel families: the fixed-point uint8 kernels (`_C_bilinear_u8`, `_C_bicubic_u8`, bit-exact to PyTorch's native uint8 path) and the float kernels (`_C_bilinear_f32`, `_C_bicubic_f32`, within ~ULP of PyTorch's float path; torch interception for float32 is opt-in via `set_f32_interception(True)`). Torch interception and the direct API dispatch by dtype, and unsupported inputs fall back to PyTorch.

## Kernels

- **Bilinear (u8, v0.3.0):** `src/avx512_bilinear_u8.cpp` quantizes the two-tap weights to int16 per axis and computes the horizontal/vertical passes with a `VPMULHRSW` 16-bit form (a 32-bit `VPMADDWD` kernel is the fallback). Output is bit-exact to PyTorch's CPU uint8 bilinear path (`antialias=False`).
- **Bilinear (f32, v0.5.1):** `src/avx512_bilinear_fp32.cpp` float32 in/out with NHWC fast paths; requires both spatial axes to be resized; accepts `rgb_path="cached" | "cached_nosplit" | "legacy"`.
- **Bicubic (f32, v0.4.1):** `src/avx512_bicubic_fp32.cpp` float32 in/out with VBMI/pack64/tile options and per-shape auto-config; may resize a single axis.
- **Shared dispatch:** `src/avx512_resize_common.h` checks CPUID features and OS-enabled XCR0 state. AVX-512 target attributes are applied only to kernel functions; the whole extension is not compiled with global AVX-512 flags.

Supported inputs remain CPU `uint8`, 4D contiguous NCHW or channels-last, 1-4 channels, and positive 2D input/output sizes. Channels-last supports 3 or 4 channels.

## Correctness

Reference used by the existing suite:

```python
F.interpolate(input.float(), size=size, mode=mode, align_corners=align).to(torch.uint8)
```

`OMP_NUM_THREADS=4 python scripts/check_accuracy.py --shape 2,3,128,128 --out 256 256` passes both modes. Additional matrices passed with maximum byte difference 1: 20 Bilinear cases across supported layouts/channels, 28 Bicubic cases including NHWC C2, and 24 NHWC C3 V7 path/alignment cases that compare `cached`, `cached_nosplit`, and `legacy` byte-for-byte.

The Bicubic output conversion intentionally follows the suite's float-to-uint8 cast behavior for overshoot values. PyTorch's direct uint8 Bicubic path uses a separate fixed-point implementation and can differ substantially; this extension does not currently promise bit-identical output to that direct uint8 kernel.

## ISA Evidence

The built `_C_bilinear_u8` and `_C_bicubic_u8` shared libraries were inspected with `objdump`. The Bilinear row kernel and both Bicubic passes contain ZMM arithmetic; the byte-pack paths use `vpmovuswb`, an AVX-512BW instruction. Compiler flags in `setup.py` do not enable AVX-512 globally.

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
OMP_NUM_THREADS=4 python scripts/check_accuracy.py --shape 2,3,128,128 --out 256 256
OMP_NUM_THREADS=4 python scripts/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```