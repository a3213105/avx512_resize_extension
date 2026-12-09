# PyTorch Resize AVX-512 Extension Verification

## Build

From the extension directory:

```bash
python setup.py build_ext --inplace
```

The AVX-512 kernels use target-specific compiler attributes and runtime CPUID/XCR0 checks. The module itself is built without global `-mavx512*` flags so non-kernel code remains baseline-safe.

## Correctness

Run the existing reference suite:

```bash
OMP_NUM_THREADS=4 python scripts/check_accuracy.py --shape 2,3,128,128 --out 256 256
```

It compares both modes to `torch.nn.functional.interpolate` on float input followed by `.to(torch.uint8)`. Current result: 5/5 Bilinear and 5/5 Bicubic cases pass, with maximum difference 1.

Additional development matrices passed with maximum difference 1: 20 Bilinear cases across supported layouts/channels, 28 Bicubic cases including NHWC C2, and 24 NHWC C3 V7 path/alignment cases. The three RGB paths also match one another byte-for-byte.

Note: PyTorch's direct uint8 Bicubic path uses a separate fixed-point implementation. The extension's current byte conversion follows the existing float-reference tests, so direct uint8 output is not guaranteed to be bit-identical.

## Performance

Run the quick benchmark:

```bash
OMP_NUM_THREADS=4 python scripts/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```

Latest snapshot for `(1, 3, 256, 256) -> (512, 512)`:

| Mode | Extension | PyTorch | Ratio |
|---|---:|---:|---:|
| Bilinear | 0.161 ms | 0.596 ms | 3.70x |
| Bicubic | 0.348 ms | 2.248 ms | 6.46x |

Benchmark results depend on CPU, compiler, threading, and system load. Bilinear uses precomputed byte offsets/weights, per-thread two-row caching, and layout-specific gathers. Bicubic uses a four-row cache and avoids a full-image intermediate.

For NHWC RGB (C=3), the V7 VBMI `cached` path measured 9.63x, 12.33x, 7.43x, and 13.87x on 256→512, 512→256, 1024→256, and 1024→64 respectively on this host. These short measurements are workload-specific; the legacy and `cached_nosplit` selectors are available for comparison.

## Confirm ISA Instructions

Locate the built extension shared objects and inspect the resize kernels:

```bash
nm -S -C avx512_resize_extension/_C_bilinear_u8*.so | grep -E 'resize|madd'
nm -S -C avx512_resize_extension/_C_bicubic_u8*.so | grep -E 'resize|vertical'
nm -S -C avx512_resize_extension/_C_bilinear_f32*.so | grep -E 'resize|bilinear'
nm -S -C avx512_resize_extension/_C_bicubic_f32*.so | grep -E 'resize|bicubic'
objdump -d -M intel avx512_resize_extension/_C_bilinear_u8*.so | grep -E 'zmm|vpmulhrsw|vpmaddwd'
objdump -d -M intel avx512_resize_extension/_C_bicubic_u8*.so | grep -E 'zmm|vpmovuswb'
objdump -d -M intel avx512_resize_extension/_C_bilinear_f32*.so | grep -E 'zmm|vgatherdps'
objdump -d -M intel avx512_resize_extension/_C_bicubic_f32*.so | grep -E 'zmm|vgatherdps'
```

The Bilinear row kernel and both Bicubic passes should contain ZMM arithmetic; the byte-pack paths use `vpmovuswb` (AVX-512BW). `has_avx512bw()` reports hardware and OS-state availability; it is separate from checking the compiled machine code.