# AVX-512 Resize Extension - Auto-Configuration Guide

## Overview

The AVX-512 Resize Extension now includes automatic optimization configuration that selects the best kernel paths based on input dimensions and layout. This eliminates the need for manual tuning and ensures optimal performance across different use cases.

## How It Works

The extension automatically analyzes each resize operation and selects optimal configuration:

1. **Image Size Detection**: Categorizes images as Small (< 512px), Medium (512-1280px), or Large (> 1280px)
2. **Layout Detection**: Identifies NCHW or NHWC (channels-last) layout
3. **Batch Detection**: Checks if processing multiple images (N > 1)
4. **Auto-Configuration**: Applies optimal settings based on the detected characteristics

## Bilinear Interpolation Auto-Configuration

### Configuration Rules

| Image Size | Layout | opt_flags | rgb_path | Description |
|------------|--------|-----------|----------|-------------|
| Small (< 512px) | NCHW | 1 (SPREAD_VPERMB) | N/A | Optimized for small images |
| Medium/Large (≥ 512px) | NCHW | 2 (VERTICAL_PACK64) | N/A | Optimized for medium/large images |
| Any | NHWC | 3 (ALL) | cached | Optimized for channels-last layout |

### opt_flags Meaning

- **0 (NONE)**: No optimizations enabled
- **1 (SPREAD_VPERMB)**: Lanes 1/2 widening via zero-masked VPERMB
- **2 (VERTICAL_PACK64)**: 64-wide vertical pass with one 64-byte store
- **3 (ALL)**: All optimizations enabled

### rgb_path (NHWC C3 only)

- **cached**: Optimized cached path (default, recommended)
- **cached_nosplit**: Cached path without split optimization
- **legacy**: Legacy implementation

## Bicubic Interpolation Auto-Configuration

### Configuration Rules

#### Small Images (< 512px)

```cpp
vbmi = 1
pack64 = -1 (auto)
pad_lines = 0
plan_cache = -1 (auto)
tile_pixels = 0
min_work_per_thread = 32768
```

#### Medium Images NCHW (512-1280px)

```cpp
vbmi = 0
pack64 = 0
pad_lines = 1
plan_cache = -1 (auto)
tile_pixels = 128
min_work_per_thread = 65536
```

#### Medium Images NHWC (512-1280px)

```cpp
vbmi = 1
pack64 = 1
pad_lines = -1 (auto)
plan_cache = -1 (auto)
tile_pixels = 64
min_work_per_thread = 65536
```

#### Large Images NCHW (> 1280px)

```cpp
vbmi = 1
pack64 = -1 (auto)
pad_lines = -1 (auto)
plan_cache = 1
tile_pixels = 0
min_work_per_thread = 65536
```

#### Batch Processing (N > 1)

```cpp
vbmi = 1
pack64 = 1
pad_lines = 0
plan_cache = 1
tile_pixels = 128
min_work_per_thread = 0
```

### Option Meanings

- **vbmi**: Use AVX512-VBMI paths if CPU supports (-1 = auto, 0 = off, 1 = on)
- **pack64**: 64-wide vertical store (-1 = auto, 0 = off, 1 = on)
- **pad_lines**: Odd-cache-line strides (-1 = auto, 0 = off, 1 = on)
- **plan_cache**: Reuse tables across calls (-1 = auto, 0 = off, 1 = on)
- **tile_pixels**: Column tile width in pixels (0 = full row, 64/128 = tiled)
- **min_work_per_thread**: Minimum output bytes per thread (0 = all threads, 32768/65536 = limited)

## Usage

### Basic Usage (Auto-Config Enabled)

```python
import torch
import avx512_resize_extension as avx

# Enable the extension
avx.enable()

# Create input tensor
x = torch.randint(0, 256, (1, 3, 720, 1280), dtype=torch.uint8)

# Resize - auto-config will select optimal settings
output = torch.nn.functional.interpolate(x, size=(1080, 1920), mode='bilinear')
```

### Direct Resize Function

```python
import torch
import avx512_resize_extension as avx

# Create input tensor
x = torch.randint(0, 256, (1, 3, 720, 1280), dtype=torch.uint8)

# Direct resize - auto-config will select optimal settings
output = avx.resize(x, size=(1080, 1920), mode='bilinear')
```

### Checking Auto-Configuration

```python
import avx512_resize_extension as avx

# Get auto-config info
info = avx.get_auto_config_info()
print(info)
# Output: {'auto_config_enabled': True, 'bilinear': {'opt_flags': 2}, 'bicubic': {'auto_configured': True}}

# Print auto-config info
avx.print_auto_config_info()
```

### Manual Override (Still Supported)

```python
import avx512_resize_extension as avx

# Manually set bilinear opt_flags (u8 fixed-point family)
avx.set_u8_bilinear_flags(2)            # VERTICAL_PACK64

# Manually set bicubic options (u8 fixed-point family)
avx.set_u8_bicubic_option('vbmi', 1)
avx.set_u8_bicubic_option('pack64', 1)
avx.set_u8_bicubic_option('pad_lines', 0)

# Float32 family has separate helpers:
avx.set_bilinear_f32_opt_flags(2)
avx.set_bicubic_f32_option('pack64', 1)
```

## Performance Impact

Based on comprehensive benchmarking:

| Use Case | Speedup vs torch-f32 |
|----------|---------------------|
| Small images (bilinear) | 3.51x |
| Small images (bicubic) | 32.88x |
| Medium images (bilinear) | 6.77x |
| Medium images (bicubic) | 18.26x |
| Large images (bilinear) | 121.69x |
| Large images (bicubic) | 137.49x |
| NHWC (bilinear) | 77.84x |
| NHWC (bicubic) | 23.14x |
| Batch processing (bilinear) | 110.32x |
| Batch processing (bicubic) | 180.64x |

## Testing

Auto-config behavior is exercised by the installation check and the accuracy suite:

```bash
./scripts/run_verification.sh
```

This will verify:
- Bilinear auto-configuration for different image sizes and layouts
- Bicubic auto-configuration for different use cases
- Auto-config API functions

## Implementation Details

### Bilinear Auto-Configuration

Location: [src/avx512_bilinear_u8.cpp](src/avx512_bilinear_u8.cpp) (`auto_configure_bilinear_optimization`)

The `auto_configure_bilinear_optimization()` function:
1. Determines image size category
2. Checks if layout is NHWC
3. Sets optimal opt_flags and rgb_path
4. Called automatically before each resize operation

### Bicubic Auto-Configuration

Location: [src/avx512_bicubic_u8.cpp](src/avx512_bicubic_u8.cpp) (`auto_configure_bicubic_optimization`); the f32 family has its own rules in [src/avx512_bicubic_fp32.cpp](src/avx512_bicubic_fp32.cpp) (see `auto_config` in `set_option`)

The `auto_configure_bicubic_optimization()` function:
1. Determines image size category
2. Checks if layout is NHWC
3. Checks if processing batch (N > 1)
4. Sets optimal options for all bicubic parameters
5. Called automatically before each resize operation

### Python API

Location: [avx512_resize_extension/__init__.py](avx512_resize_extension/__init__.py#L440-L480)

Provides:
- `set_auto_config(enabled)`: Enable/disable auto-config (always enabled)
- `get_auto_config_info()`: Get current configuration info
- `print_auto_config_info()`: Print configuration info

## Migration Guide

### From Manual Configuration

**Before (Manual):**
```python
import avx512_resize_extension as avx

# Manually configure for large images
avx.set_u8_bilinear_flags(2)
avx.set_u8_bicubic_option('vbmi', 1)
avx.set_u8_bicubic_option('plan_cache', 1)

# Resize
output = avx.resize(x, size=(H_out, W_out), mode='bilinear_u8')
```

**After (Auto-Config):**
```python
import avx512_resize_extension as avx

# Just resize - auto-config handles everything
output = avx.resize(x, size=(H_out, W_out), mode='bilinear')
```

### Benefits of Auto-Configuration

1. **No Manual Tuning**: Automatically selects optimal settings
2. **Adaptive Performance**: Adjusts to different image sizes and layouts
3. **Future-Proof**: Automatically benefits from future optimizations
4. **Simpler Code**: No need to manage configuration state
5. **Better Defaults**: Based on comprehensive benchmarking

## Troubleshooting

### Auto-Config Not Working

If you suspect auto-configuration is not working:

1. Check if extension is loaded:
   ```python
   import avx512_resize_extension as avx
   print(avx.is_available())
   ```

2. Check current configuration:
   ```python
   avx.print_auto_config_info()
   ```

3. Verify with the check script:
   ```bash
   ./scripts/run_verification.sh
   ```

### Manual Override Still Works

If you need to manually override auto-config:

```python
# Set manual configuration after resize (will be overridden on next resize)
avx.set_u8_bilinear_flags(2)
```

Note: Manual configuration will be overridden by auto-config on the next resize operation. Disable it first with `avx.set_u8_auto_config(False)` (u8) or `avx.set_bicubic_f32_auto_config(False)` (f32 bicubic) if you need a manual setting to stick.

## Version History

- **v0.4.0 / v0.3.0**: Added automatic optimization configuration
- Auto-config is always enabled by default
- Manual configuration still supported for advanced use cases