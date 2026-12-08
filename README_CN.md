# PyTorch Resize AVX-512 Extension

本包为 CPU `uint8` 张量提供 Bilinear 和 Bicubic AVX-512 resize kernel。Kernel 使用目标函数属性，并在运行时检查 CPU 特性和 OS 状态；不承诺所有模式和尺寸都能获得加速。

PyPI distribution 名为 `pytorch-resize-avx512-extension`；Python import 名保持 `avx512_resize_extension`，以兼容现有代码。

## 支持的输入

- 4D CPU `uint8` 张量，连续 NCHW 或 channels-last 布局
- 定点路径的 NCHW 和 channels-last 均支持 1-4 个通道
- 输入和输出的空间尺寸必须大于 0
- 自动拦截支持显式输出尺寸且不启用 antialias 的调用
- 定点 Bilinear 需要 AVX-512VBMI；定点 Bicubic 需要 AVX-512BW

## 安装和构建

```bash
python -m pip install -e ".[test]" --no-build-isolation
python setup.py build_ext --inplace
```

安装已发布版本：`python -m pip install pytorch-resize-avx512-extension`。
从旧发行名 `avx512_resize_extension` 升级时，请先卸载旧 distribution；Python import 名保持不变。

请先安装要使用的 PyTorch 构建。AVX-512 编译属性只应用于 kernel 函数，执行前会检查 CPUID 和 XCR0。`test` 扩展会安装验证脚本需要的 NumPy。

## 使用

```python
import avx512_resize_extension as resize_ext

# 直接调用
result = resize_ext.resize(input_tensor, size=(512, 512), mode="bilinear")
result_u8 = resize_ext.resize(input_tensor, size=(512, 512), mode="bilinear_u8")

# 或可选地拦截 torch.nn.functional.interpolate
resize_ext.enable()
result = torch.nn.functional.interpolate(
    input_tensor, size=(512, 512), mode="bicubic", align_corners=False
)
resize_ext.disable()
```

直接调用的 `mode="bilinear"` 和 `mode="bicubic"` 保留原浮点内核；`mode="bilinear_u8"` 和 `mode="bicubic_u8"` 使用新的定点内核。自动拦截符合条件的 uint8 调用时使用定点内核；输入不支持、CPU 指令不可用、使用 `scale_factor` 或 antialias 时回退到 PyTorch。`rgb_path` 仅用于原 Bilinear 内核。

NHWC RGB（C=3）的直接 Bilinear 调用可通过 `rgb_path` 选择路径：`"cached"`（默认，含 SPLIT8）、`"cached_nosplit"`（A/B 对照）或 `"legacy"`（原 dword gather 路径）。其它布局和通道数继续使用现有路径。

## 正确性

运行已有准确性测试：

```bash
OMP_NUM_THREADS=4 python tests/check_accuracy.py --shape 2,3,128,128 --out 256 256
```

测试参考为 float 插值后转换成 `uint8`。两个 mode 均通过已有的 5 个测试，最大字节差异为 1。额外矩阵最大差异为 1：Bilinear 20 组；Bicubic 28 组（含 NHWC C2）；NHWC C3 V7 路径/对齐组合 24 组。三种 RGB 路径逐字节一致。

原浮点内核遵循 float 参考的转换语义，不保证与 PyTorch 原生 uint8 路径逐位一致。新定点内核以 `antialias=False` 的 PyTorch 原生 uint8 路径为目标，可针对当前 PyTorch 版本验证：

```bash
OMP_NUM_THREADS=4 python -m unittest discover -s tests -p test_u8_integration.py -v
```

## 性能快照

当前主机 `OMP_NUM_THREADS=4`，输入 `(1, 3, 256, 256)`，输出 `(512, 512)`：

| 模式 | 扩展 | PyTorch | 比值 |
|---|---:|---:|---:|
| Bilinear | 0.161 ms | 0.596 ms | 3.70x |
| Bicubic | 0.348 ms | 2.248 ms | 6.46x |

这是单主机测量，不代表性能保证。Bilinear 使用预计算查表、双行缓存和 AVX-512 gather；Bicubic 使用专用 gather 路径和四行缓存，不再分配整幅 float 中间图。

本机 AVX-512VBMI 的 NHWC RGB（C=3）路径测试，参考为 float 插值后转 uint8：

| 输入 → 输出 | V7 cached | PyTorch | 比值 |
|---|---:|---:|---:|
| 256² → 512² | 0.104 ms | 0.999 ms | 9.63x |
| 512² → 256² | 0.072 ms | 0.883 ms | 12.33x |
| 1024² → 256² | 0.079 ms | 0.584 ms | 7.43x |
| 1024² → 64² | 0.023 ms | 0.314 ms | 13.87x |

这些是单主机短时测量，实际收益随比例和 block 分布变化。非 VBMI CPU 会回退到原 gather 路径。

运行 benchmark：

```bash
OMP_NUM_THREADS=4 python tests/bench_latency.py --case 2,3,128,128,256,256 --iters 100
```

实现和验证细节见 [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) 与 [VERIFICATION_GUIDE.md](VERIFICATION_GUIDE.md)。