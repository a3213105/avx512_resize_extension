# PyTorch Resize AVX-512 Extension

This package provides AVX-512 Bilinear and Bicubic resize kernels for CPU `uint8` tensors. The kernels are target-attributed and guarded by runtime CPU and OS-state detection. It does not currently promise a speedup for every mode or input shape.

The distribution name is `pytorch-resize-avx512-extension`. The Python import remains `avx512_resize_extension` for compatibility.

## Supported Inputs

- 4D CPU `uint8` tensors in contiguous NCHW or channels-last format
- 1-4 channels for NCHW; 3-4 channels for channels-last
- Positive input and output spatial dimensions
- Automatic interception requires both spatial dimensions to change
- Bilinear and Bicubic modes only

## Install and Build

```bash
python -m pip install -e ".[test]" --no-build-isolation
python setup.py build_ext --inplace
```

To install a published release, use `python -m pip install pytorch-resize-avx512-extension`.
When upgrading from releases distributed as `avx512_resize_extension`, uninstall that old distribution first; the Python import name remains unchanged.

Install the PyTorch build you intend to use before this step. AVX-512 compiler options are applied only to kernel functions; runtime dispatch checks CPUID and XCR0. The `test` extra installs NumPy for the validation scripts.

## Usage

```python
import avx512_resize_extension as resize_ext

# Direct call
result = resize_ext.resize(input_tensor, size=(512, 512), mode="bilinear")

# Or optionally intercept torch.nn.functional.interpolate
resize_ext.enable()
result = torch.nn.functional.interpolate(
    input_tensor, size=(512, 512), mode="bicubic", align_corners=False
)
resize_ext.disable()
```

The direct API supports `mode="bilinear"` and `mode="bicubic"`. The automatic wrapper falls back to PyTorch when an input does not meet its supported conditions.

For direct Bilinear calls on NHWC RGB tensors, `rgb_path` selects the implementation: `"cached"` (default, includes SPLIT8), `"cached_nosplit"` (A/B comparison), or `"legacy"` (dword-gather baseline). Other layouts and channel counts use their existing paths.

## Correctness

Run the existing accuracy suite:

```bash
OMP_NUM_THREADS=4 python tests/check_accuracy.py --shape 2,3,128,128 --out 256 256
```

It compares against float interpolation followed by conversion to `uint8`. Both modes pass all 5 existing cases with maximum byte difference 1. Additional matrices passed with maximum difference 1: 20 Bilinear cases, 28 Bicubic cases including NHWC C2, and 24 NHWC C3 V7 path/alignment cases. All RGB path variants match byte-for-byte.

PyTorch's direct uint8 Bicubic implementation uses a separate fixed-point path. The current Bicubic kernel follows the float-reference conversion semantics and is not guaranteed to match that direct uint8 implementation bit-for-bit.

## Performance Snapshot

Quick benchmark on the current host with `OMP_NUM_THREADS=4`, input `(1, 3, 256, 256)`, output `(512, 512)`:

| Mode | Extension | PyTorch | Ratio |
|---|---:|---:|---:|
| Bilinear | 0.161 ms | 0.596 ms | 3.70x |
| Bicubic | 0.348 ms | 2.248 ms | 6.46x |

These are single-host measurements, not guarantees. Bilinear uses lookup tables, two-row caching, and AVX-512 gathers; Bicubic uses gather-specialized paths and a four-row cache without a full-image intermediate.

V7 NHWC RGB (C=3) path timings on this AVX-512VBMI host, measured against the same float-interpolation reference:

| Input → Output | V7 cached | PyTorch | Ratio |
|---|---:|---:|---:|
| 256² → 512² | 0.104 ms | 0.999 ms | 9.63x |
| 512² → 256² | 0.072 ms | 0.883 ms | 12.33x |
| 1024² → 256² | 0.079 ms | 0.584 ms | 7.43x |
| 1024² → 64² | 0.023 ms | 0.314 ms | 13.87x |

These are short single-host measurements; gains vary with scale and block mix. On non-VBMI CPUs the RGB path falls back to the existing gather implementation.

Run the benchmark with:

```bash
OMP_NUM_THREADS=4 python tests/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and [VERIFICATION_GUIDE.md](VERIFICATION_GUIDE.md) for implementation and verification details.