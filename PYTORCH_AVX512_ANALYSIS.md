# PyTorch Resize AVX512 支持详细分析

> 状态说明（2026-12-07）：前半部分记录 PyTorch 2.17.0a0 的上游源码分析。此前关于“本扩展尚未实现 AVX-512”以及旧性能预测的内容已过期；扩展当前实现和实测数据以 [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) 为准。

## 概述

本文档详细分析了 PyTorch 2.17.0a0 源码中 resize 操作各个插值模式的 AVX512 支持情况，并说明了为什么需要本扩展。

## 分析方法

通过检查以下源码文件：
- `aten/src/ATen/native/cpu/UpSampleKernel.cpp` - 主要的 resize 实现文件
- `aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h` - AVX 优化的 antialias 实现
- `aten/src/ATen/cpu/vec/vec.h` - 向量化基础设施
- `aten/src/ATen/cpu/vec/vec512/` - AVX512 向量化实现

## 各插值模式的 AVX512 支持情况

### 1. Nearest (最近邻插值)

**AVX512 支持**: ✅ **完全支持**

**实现方式**:
- 使用 `vec::Vectorized<scalar_t>` 进行向量化
- 通过 `upsample_nearest_channels_last()` 函数实现
- 使用 `Vec::loadu()` 和 `Vec::store()` 进行向量加载和存储

**代码位置**:
- [UpSampleKernel.cpp#L470-550](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L470-L550)

**关键代码**:
```cpp
using Vec = vec::Vectorized<scalar_t>;
auto copy = [](scalar_t* out, const scalar_t* in, int64_t size) {
  int64_t d = 0;
  for (; d < size - (size % Vec::size()); d += Vec::size()) {
    Vec out_vec = Vec::loadu(in + d);
    out_vec.store(out + d);
  }
  for (; d < size; d++) {
    out[d] = in[d];
  }
};
```

**说明**:
- 当 `CPU_CAPABILITY_AVX512` 定义时，`vec::Vectorized` 会使用 AVX512 实现
- 向量宽度为 512 位，可以同时处理 16 个 float32 或 64 个 uint8
- 支持 channels_last 内存格式优化
- 性能提升显著，向量化效果最好

---

### 2. Bilinear (双线性插值)

**AVX512 支持**: ⚠️ **部分支持**

**实现方式**:
- **uint8 类型**: 使用 `upsample_avx_bilinear_bicubic_uint8()` 函数（AVX2 优化）
- **float 类型**: 使用 `upsample_non_separable_Nd_kernel_impl()` 或 `upsample_bilinear2d_kernel_impl_float()`

**代码位置**:
- AVX2 优化: [UpSampleKernel.cpp#L2063-2077](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2063-L2077)
- Float 实现: [UpSampleKernel.cpp#L2033-2082](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2033-L2082)

**关键代码**:
```cpp
// uint8 类型，使用 AVX2 优化
if (input.dtype() == at::kByte) {
  #ifdef CPU_CAPABILITY_AVX2
    if (input.size(1) <= 4) {
      return upsample_avx_bilinear_bicubic_uint8<scale_t, HelperInterpLinear>(
        input, output, align_corners, {scales_h, scales_w},
        /*antialias=*/false);
    }
  #endif  // CPU_CAPABILITY_AVX2
}
```

**说明**:
- **uint8 类型**: 仅使用 AVX2 优化，**不使用 AVX512**
- **float 类型**: 使用通用向量化框架，当 `CPU_CAPABILITY_AVX512` 定义时会自动使用 AVX512
- AVX2 优化仅适用于 channels <= 4 的 uint8 输入
- 这是本扩展主要优化的模式之一

---

### 3. Bicubic (双三次插值)

**AVX512 支持**: ⚠️ **有限支持**

**实现方式**:
- **uint8 类型**: 使用 `upsample_avx_bilinear_bicubic_uint8()` 函数（AVX2 优化）
- **float 类型**: 使用 `upsample_non_separable_Nd_kernel_impl()`

**代码位置**:
- AVX2 优化: [UpSampleKernel.cpp#L2199-2213](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2199-L2213)
- Float 实现: [UpSampleKernel.cpp#L2158-2198](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2158-L2198)

**关键代码**:
```cpp
// uint8 类型，使用 AVX2 优化
if (input.dtype() == at::kByte) {
  #ifdef CPU_CAPABILITY_AVX2
    if (input.size(1) <= 4) {
      return upsample_avx_bilinear_bicubic_uint8<scale_t, HelperInterpCubic>(
        input, output, align_corners, {scales_h, scales_w},
        /*antialias=*/false);
    }
  #endif  // CPU_CAPABILITY_AVX2
}
return upsample_non_separable_Nd_kernel_impl<2, scale_t, HelperInterpCubic>(
  output, input, align_corners, scales_h, scales_w);
```

**说明**:
- **uint8 类型**: 仅使用 AVX2 优化，**不使用 AVX512**
- **float 类型**: 使用通用向量化框架，当 `CPU_CAPABILITY_AVX512` 定义时会自动使用 AVX512
- Bicubic 计算复杂度高（4x4 卷积核），即使使用 AVX512 性能提升有限
- 这是本扩展主要优化的模式之一

---

### 4. Area (区域插值)

**AVX512 支持**: ✅ **完全支持**

**实现方式**:
- 使用 `upsample_separable_Nd_kernel_impl()` 函数
- 通过 `HelperInterpInterArea` 类实现

**代码位置**:
- [UpSampleKernel.cpp#L1528-1664](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L1528-L1664)
- [UpSampleKernel.cpp#L2236-2255](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2236-L2255)

**关键代码**:
```cpp
struct HelperInterpInterArea : public HelperInterpBase {
  static constexpr int interp_size = 0;
  // ... 实现代码
};

// 使用通用向量化框架
upsample_separable_Nd_kernel_impl<2, scale_t, HelperInterpInterArea>(
  output, input, align_corners, scales_h, scales_w);
```

**说明**:
- 使用通用向量化框架，当 `CPU_CAPABILITY_AVX512` 定义时会自动使用 AVX512
- Area 模式涉及像素平均计算，向量化效果较好
- 性能提升显著

---

### 5. Lanczos (Lanczos 插值)

**AVX512 支持**: ✅ **部分支持**

**实现方式**:
- 使用 `upsample_avx_bilinear_bicubic_uint8()` 函数（AVX2 优化，uint8）
- 使用 `upsample_separable_Nd_kernel_impl()` 函数（float）

**代码位置**:
- AVX2 优化: [UpSampleKernel.cpp#L2201-2215](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/native/cpu/UpSampleKernel.cpp#L2201-L2215)

**关键代码**:
```cpp
if (input.dtype() == at::kByte) {
  #ifdef CPU_CAPABILITY_AVX2
    if (input.size(1) <= 4) {
      return upsample_avx_bilinear_bicubic_uint8<scale_t, HelperInterpLanczos>(
        input, output, align_corners, {scales_h, scales_w},
        /*antialias=*/false);
    }
  #endif  // CPU_CAPABILITY_AVX2
}
```

**说明**:
- **uint8 类型**: 仅使用 AVX2 优化，**不使用 AVX512**
- **float 类型**: 使用通用向量化框架，当 `CPU_CAPABILITY_AVX512` 定义时会自动使用 AVX512
- Lanczos 计算非常复杂（8x8 卷积核），性能瓶颈主要在计算而非内存访问
- 本扩展暂不支持 Lanczos 模式

---

## 向量化基础设施

### Vectorized 类

PyTorch 使用 `vec::Vectorized<T>` 模板类实现跨架构的向量化：

**代码位置**: [vec.h#L3-11](https://github.com/pytorch/pytorch/blob/v2.17.0a0/aten/src/ATen/cpu/vec/vec.h#L3-L11)

```cpp
#if defined(CPU_CAPABILITY_AVX512)
#include <ATen/cpu/vec/vec512/vec512.h>
#else
#include <ATen/cpu/vec/vec128/vec128.h>
#include <ATen/cpu/vec/vec256/vec256.h>
#endif
```

**说明**:
- 当 `CPU_CAPABILITY_AVX512` 定义时，使用 512 位向量（vec512）
- 否则使用 256 位向量（vec256，AVX2）或 128 位向量（vec128，SSE）
- 编译时会根据 CPU 能力选择最优实现

### AVX512 向量实现

**文件列表**:
- `vec512.h` - 基础向量类定义
- `vec512_float.h` - float32 类型向量操作
- `vec512_double.h` - float64 类型向量操作
- `vec512_int.h` - 整数类型向量操作
- `vec512_bfloat16.h` - bfloat16 类型向量操作
- `vec512_half.h` - float16 类型向量操作
- `vec512_complex_float.h` - 复数 float32 类型向量操作
- `vec512_complex_double.h` - 复数 float64 类型向量操作
- `vec512_mask.h` - 向量掩码操作
- `vec512_convert.h` - 类型转换操作

**向量宽度**:
- float32: 16 个元素 (512 bits / 32 bits)
- float64: 8 个元素 (512 bits / 64 bits)
- int8/uint8: 64 个元素 (512 bits / 8 bits)
- int16/uint16: 32 个元素 (512 bits / 16 bits)
- int32/uint32: 16 个元素 (512 bits / 32 bits)
- bfloat16/float16: 32 个元素 (512 bits / 16 bits)

---

## 关键发现

### 1. AVX512 支持情况总结

| 模式 | uint8 类型 | float 类型 |
|------|-----------|-----------|
| Nearest | ✅ AVX512 | ✅ AVX512 |
| Bilinear | ⚠️ AVX2 | ✅ AVX512 |
| Bicubic | ⚠️ AVX2 | ✅ AVX512 |
| Area | ✅ AVX512 | ✅ AVX512 |
| Lanczos | ⚠️ AVX2 | ✅ AVX512 |

**说明**：
- ✅ **AVX512**: 使用 512 位向量（16 个 float32 或 64 个 uint8）
- ⚠️ **AVX2**: 使用 256 位向量（8 个 float32 或 32 个 uint8）

### 2. 重要发现

1. **uint8 类型限制**:
   - Bilinear、Bicubic、Lanczos 的 uint8 类型仅使用 AVX2 优化
   - AVX2 优化仅适用于 channels <= 4 的情况
   - **没有专门的 AVX512 优化代码**
   - 这是本扩展主要解决的问题

2. **float 类型通用向量化**:
   - 所有模式的 float 类型都使用通用向量化框架
   - 当 `CPU_CAPABILITY_AVX512` 定义时会自动使用 AVX512
   - 性能提升取决于计算密集度和内存访问模式

3. **AVX2 专用优化**:
   - `upsample_avx_bilinear_bicubic_uint8()` 函数专门为 AVX2 优化
   - 位于 `UpSampleKernelAVXAntialias.h` 文件
   - 使用 AVX2 intrinsics（`_mm256_*` 指令）
   - **没有对应的 AVX512 版本**

4. **编译时选择**:
   - PyTorch 使用 `CPU_CAPABILITY_*` 宏在编译时选择实现
   - 同一个二进制文件可以包含多个版本的代码
   - 运行时根据 CPU 能力选择最优实现

### 3. 性能影响因素

1. **计算复杂度**:
   - Nearest: O(1) - 简单复制，向量化效果最好
   - Bilinear: O(4) - 2x2 插值，向量化效果较好
   - Bicubic: O(16) - 4x4 插值，计算密集，向量化效果有限
   - Area: O(N) - 像素平均，向量化效果较好
   - Lanczos: O(64) - 8x8 插值，计算非常密集，向量化效果有限

2. **内存访问模式**:
   - Channels last 格式: 内存访问更连续，向量化效果更好
   - Channels first 格式: 内存访问不连续，向量化效果较差

3. **数据类型**:
   - uint8: 数据量小，内存带宽不是瓶颈
   - float32: 数据量大，内存带宽可能是瓶颈
   - float64: 数据量更大，内存带宽通常是瓶颈

---

## 当前扩展状态

扩展当前只实现 CPU `uint8` Bilinear 和 Bicubic；Nearest、Area、Lanczos 不属于本包的 API。

- Bilinear：AVX-512 gather、预计算横向表和双行缓存。
- Bicubic：PyTorch v2 风格的 layout-specialized gather 与每线程四行缓存。
- 运行时检查 CPUID 和 OS 的 XCR0 状态；AVX-512 仅在目标 kernel 中启用。
- 准确性测试以 float 插值后转换为 uint8 为参考。PyTorch 原生 uint8 Bicubic 使用独立定点路径，不保证逐位一致。

当前主机 quick benchmark（OMP_NUM_THREADS=4，输入 `(1,3,256,256)`，输出 `(512,512)`）：

| 模式 | 扩展 | PyTorch | 加速比 |
|---|---:|---:|---:|
| Bilinear | 0.161 ms | 0.596 ms | 3.70x |
| Bicubic | 0.348 ms | 2.248 ms | 6.46x |

这是单主机的快速测量，不是性能保证。可复现命令和当前限制见 [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)。

---

## 附录：测试方法

### 检查 PyTorch 是否使用 AVX512

```python
import torch

# 检查 CPU 能力
print(torch.backends.cpu.get_cpu_capability())  # 应该返回 'AVX512'

# 检查编译选项
print(torch.__config__.show())
```

### 性能测试脚本

```python
import torch
import time

# 测试各个模式的性能
modes = ['nearest', 'bilinear', 'bicubic', 'area']
input_tensor = torch.randint(0, 256, (1, 3, 1024, 1024), dtype=torch.uint8)

for mode in modes:
    start = time.time()
    for _ in range(100):
        output = torch.nn.functional.interpolate(
            input_tensor, size=(512, 512), mode=mode
        )
    end = time.time()
    print(f"{mode}: {(end-start)/100*1000:.2f} ms")
```

### 使用本扩展进行对比测试

```python
import torch
import time

# 测试 PyTorch 原生实现
input_tensor = torch.randint(0, 256, (1, 3, 1024, 1024), dtype=torch.uint8)
start = time.time()
for _ in range(100):
    output = torch.nn.functional.interpolate(
        input_tensor, size=(512, 512), mode='bilinear'
    )
end = time.time()
pytorch_time = (end-start)/100*1000
print(f"PyTorch native: {pytorch_time:.2f} ms")

# 测试本扩展
import avx512_resize_extension
avx512_resize_extension.enable()

start = time.time()
for _ in range(100):
    output = torch.nn.functional.interpolate(
        input_tensor, size=(512, 512), mode='bilinear'
    )
end = time.time()
extension_time = (end-start)/100*1000
print(f"This extension: {extension_time:.2f} ms")
print(f"Speedup: {pytorch_time/extension_time:.2f}x")
```

---

## 参考资料

- [PyTorch 源码](https://github.com/pytorch/pytorch)
- [AVX-512 Intel 指令集指南](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- [PyTorch Resize AVX512 支持分析](PYTORCH_AVX512_ANALYSIS.md)
- [本扩展 README](README.md)
- [本扩展 中文 README](README_CN.md)

---

**文档版本**: 1.0
**最后更新**: 2026-12-07
**PyTorch 版本**: 2.17.0a0+gitff6cc28
**分析工具**: 源码静态分析
