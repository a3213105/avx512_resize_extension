# PyTorch Resize AVX-512 Extension

This package provides AVX-512 Bilinear and Bicubic resize kernels for CPU `uint8` tensors. The kernels are target-attributed and guarded by runtime CPU and OS-state detection. It does not currently promise a speedup for every mode or input shape.

The distribution name is `pytorch-resize-avx512-extension`. The Python import remains `avx512_resize_extension` for compatibility.

## Supported Inputs

- 4D CPU tensors in contiguous NCHW or channels-last format, dtype `uint8` (fixed-point kernels) or `float32` (float kernels)
- 1-4 channels in either layout
- Positive input and output spatial dimensions
- Automatic interception supports explicit output sizes without antialiasing (`scale_factor` and antialias calls stay on PyTorch)
- Fixed-point bilinear requires AVX-512VBMI; all other kernels require AVX-512BW
- `bilinear_f32` resizes both spatial axes; one unchanged axis falls back to PyTorch. `bicubic_f32` may resize a single axis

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

# Direct calls
x_u8 = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
result_u8 = resize_ext.resize(x_u8, size=(512, 512), mode="bilinear_u8")   # bit-exact

x_f32 = x_u8.float()
result_f32 = resize_ext.resize(x_f32, size=(512, 512), mode="bicubic_f32") # ~ULP

# Or optionally intercept torch.nn.functional.interpolate
resize_ext.enable()
result_u8 = torch.nn.functional.interpolate(
    x_u8, size=(512, 512), mode="bicubic", align_corners=False
)   # routed to the u8 kernels by default

resize_ext.set_f32_interception(True)   # opt-in for float32 (off by default)
result_f32 = torch.nn.functional.interpolate(
    x_f32, size=(512, 512), mode="bicubic", align_corners=False
)   # routed to the f32 kernels
resize_ext.disable()
```

The direct API supports four modes: `mode="bilinear_u8"` / `mode="bicubic_u8"` (uint8 input/output, bit-exact to PyTorch's native uint8 path) and `mode="bilinear_f32"` / `mode="bicubic_f32"` (float32 input/output, within tolerance of the float path). Automatic interception uses the fixed-point kernels for eligible uint8 calls by default, and the float kernels for float32 calls only after `set_f32_interception(True)`. Unsupported inputs, missing CPU features, `scale_factor`, or antialiasing fall back to PyTorch.

Float32 option helpers: `set_bilinear_f32_opt_flags(flags)` (V16|H16 bit mask), `set_bicubic_f32_option(name, value)` for `vbmi` / `pack64` / `pad_lines` / `plan_cache` / `tile_pixels` / `min_work_per_thread`, `set_bicubic_f32_auto_config(enabled)`, and `resize(..., mode="bilinear_f32", rgb_path="cached"|"cached_nosplit"|"legacy")`.

## Correctness

Run the existing accuracy suite:

```bash
OMP_NUM_THREADS=4 python scripts/check_accuracy.py --shape 2,3,128,128 --out 256 256
```

It compares against float interpolation followed by conversion to `uint8`. Both modes pass all 5 existing cases with maximum byte difference 1. Additional matrices passed with maximum difference 1: 20 Bilinear cases, 28 Bicubic cases including NHWC C2, and 24 NHWC C3 V7 path/alignment cases. All RGB path variants match byte-for-byte.

The original kernels follow float-reference conversion semantics and are not guaranteed to match PyTorch's direct uint8 path. The fixed-point kernels target the native PyTorch uint8 path for `antialias=False`; verify against the PyTorch version in use with:

```bash
./scripts/run_verification.sh
```

This combines `scripts/verify_install.py` (import, CPU ISA, kernel accuracy
and interception checks for all four kernels) with `scripts/check_accuracy.py`
(per-channel error statistics, `--f32` / `--interception` included).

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
OMP_NUM_THREADS=4 python scripts/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```

## Optimization Configuration Search

The extension provides a tool to find the optimal configuration for your specific hardware and use cases. It tests different combinations of optimization flags and options to find the best performance.

### Bilinear Optimization Options

- **rgb_path**: Implementation path for NHWC RGB tensors (3 channels)
  - `cached`: Default, includes SPLIT8 optimization
  - `cached_nosplit`: Alternative path without SPLIT8
  - `legacy`: Baseline dword-gather implementation

- **opt_flag**: Bilinear optimization flags
  - `0` (none): No optimizations
  - `1` (SPREAD_VPERMB): VPERMB-based spread optimization
  - `2` (VERTICAL_PACK64): Vertical pack64 optimization
  - `3` (ALL): All optimizations enabled

### Bicubic Optimization Options

- **vbmi**: VBMI instruction usage (0 or 1)
- **pack64**: Pack64 optimization (0 or 1)
- **pad_lines**: Line padding strategy (0 or 1)
- **plan_cache**: Cache planning strategy (0 or 1)
- **tile_pixels**: Tile size in pixels (0, 64, or 128)
- **min_work_per_thread**: Minimum work per thread (0, 32768, or 65536)

### Running the Optimization Search

```bash
# Quick test (independent options only)
./tools/find_optimal_config.sh

# Full combinatorial search (all option combinations)
./tools/find_optimal_config.sh --quick --modes bicubic_u8 bicubic_f32
```

The search tests multiple tensor shapes and layouts with 1C, 4C, and 8C thread counts:

**Small images (upsampling):**
- CIFAR: (1, 3, 32, 32) → (64, 64)
- Small: (1, 3, 64, 64) → (128, 128)
- Small: (1, 3, 256, 256) → (512, 512)

**Small images (downsampling):**
- CIFAR: (1, 3, 64, 64) → (32, 32)
- Small: (1, 3, 128, 128) → (64, 64)
- Small: (1, 3, 512, 512) → (256, 256)

**ImageNet sizes (classification models) - downsampling:**
- ImageNet 224: (1, 3, 256, 256) → (224, 224)
- ImageNet 299: (1, 3, 320, 320) → (299, 299)
- ImageNet 224 NHWC: (1, 3, 256, 256) → (224, 224)

**ImageNet sizes (classification models) - upsampling:**
- ImageNet 224: (1, 3, 224, 224) → (256, 256)
- ImageNet 299: (1, 3, 299, 299) → (320, 320)
- ImageNet 224 NHWC: (1, 3, 224, 224) → (256, 256)

**Medium sizes (downsampling):**
- Medium 384: (1, 3, 512, 512) → (384, 384)

**Medium sizes (upsampling):**
- Medium: (1, 3, 720, 1280) → (1080, 1920)
- Medium NHWC: (1, 3, 720, 1280) → (1080, 1920)

**Medium sizes (downsampling):**
- Medium: (1, 3, 1080, 1920) → (720, 1280)
- Medium NHWC: (1, 3, 1080, 1920) → (720, 1280)

**Large sizes (downsampling):**
- Large 768: (1, 3, 1024, 1024) → (768, 768)

**Large sizes (upsampling):**
- Large: (1, 3, 1080, 1920) → (2160, 3840)

**Large sizes (downsampling):**
- Large: (1, 3, 2160, 3840) → (1080, 1920)

**Detection/segmentation sizes (downsampling):**
- YOLO 640: (1, 3, 1280, 1280) → (640, 640)
- Detection 800: (1, 3, 1024, 1333) → (800, 1333)

**Detection/segmentation sizes (upsampling):**
- YOLO 640: (1, 3, 640, 640) → (1280, 1280)
- Detection 800: (1, 3, 800, 1333) → (1024, 1333)

**Batch processing (upsampling):**
- Batch: (4, 3, 720, 1280) → (1080, 1920)

**Batch processing (downsampling):**
- Batch: (4, 3, 1080, 1920) → (720, 1280)

**Video resolutions to model sizes:**
- 720p (1280×720) to ImageNet 224/299/384
- 720p to detection 640/800
- 1080p (1920×1080) to ImageNet 224/299/384
- 1080p to detection 640/800
- 4K (3840×2160) to ImageNet 224/299/384
- 4K to detection 640/800

**Photo sizes to model sizes:**
- 4:3 aspect ratio: 640×480, 800×600, 1024×768, 1600×1200 → 224×224
- 3:2 aspect ratio: 800×533, 1024×683, 1600×1067 → 224×224
- 16:9 aspect ratio: 1280×720, 1920×1080 → 224×224
- Photo to detection: 1600×1200, 1920×1080 → 640×640

**Mobile phone photos to model sizes:**
- 1080×1920 → 224×224
- 2160×3840 → 224×224
- 2160×3840 → 640×640

Results are saved to `results/optimal_config_<timestamp>/` with:
- CSV file with detailed measurements including thread count
- Summary file with optimal configurations per test case and thread count

### Test Counts

- **Bilinear**: 36 tests per NHWC C3 case (3 rgb_path × 4 opt_flag × 3 thread counts), 12 tests for other cases (4 opt_flag × 3 thread counts)
- **Bicubic (independent)**: 42 tests per case (14 options × 3 thread counts)
- **Bicubic (full combinations)**: 432 tests per case (144 combinations × 3 thread counts)

**Total tests (40 test cases):**
- Bilinear: 492 tests (2 NHWC × 36 + 38 other × 12)
- Bicubic (independent): 1680 tests (40 × 42)
- Bicubic (full combinations): 17280 tests (40 × 432)

See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and [VERIFICATION_GUIDE.md](VERIFICATION_GUIDE.md) for implementation and verification details.