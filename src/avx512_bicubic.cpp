/*
 * AVX-512BW Bicubic Resize for PyTorch
 *
 * Separable horizontal/vertical interpolation with layout-specific gathers
 * and a per-thread four-row cache.
 */

#include <torch/extension.h>
#include "avx512_resize_common.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// PyTorch's cubic interpolation uses a = -0.75.
static inline float cubic_kernel_float(float x) {
    float abs_x = std::abs(x);
    if (abs_x <= 1.0f) {
        return ((1.25f * abs_x - 2.25f) * abs_x) * abs_x + 1.0f;
    } else if (abs_x < 2.0f) {
        return ((-0.75f * abs_x + 3.75f) * abs_x - 6.0f) * abs_x + 3.0f;
    }
    return 0.0f;
}

// Pre-compute the clamped source coordinates and cubic weights for one axis.
void precompute_weights(
    float scale,
    int64_t out_size,
    int64_t in_size,
    std::vector<std::array<float, 4>>& weights,
    std::vector<std::array<int64_t, 4>>& coords,
    bool align_corners) {

    weights.resize(out_size);
    coords.resize(out_size);

    for (int64_t i = 0; i < out_size; ++i) {
        float in_pos;
        if (align_corners) {
            in_pos = static_cast<float>(i) * scale;
        } else {
            in_pos = (static_cast<float>(i) + 0.5f) * scale - 0.5f;
        }

        int64_t in_idx = std::min(
            static_cast<int64_t>(std::floor(in_pos)), in_size - 1);
        float frac = std::clamp(in_pos - static_cast<float>(in_idx), 0.0f, 1.0f);

        // Pre-compute weights
        for (int j = 0; j < 4; ++j) {
            weights[i][j] = cubic_kernel_float(frac - static_cast<float>(j - 1));
        }

        // Pre-compute boundary-safe coordinates
        for (int j = 0; j < 4; ++j) {
            coords[i][j] = std::clamp(in_idx + j - 1, static_cast<int64_t>(0), in_size - 1);
        }
    }
}

enum class HPath { SingleChannel, Rgb, Rgba, PerTap };

struct BicubicTable {
    int64_t row_work = 0;
    int64_t padded_work = 0;
    HPath path = HPath::PerTap;
    std::vector<int32_t> offsets[4];
    std::vector<int32_t> shifts[4];
    std::vector<float> weights[4];
    int64_t max_gather_offset = 0;
};

BicubicTable build_bicubic_table(
    int64_t channels,
    int64_t width_out,
    bool channels_last,
    const std::vector<std::array<float, 4>>& x_weights,
    const std::vector<std::array<int64_t, 4>>& x_coords) {
    BicubicTable table;
    const int64_t channels_per_pixel = channels_last ? channels : 1;
    table.row_work = width_out * channels_per_pixel;
    if (channels_per_pixel == 1) {
        table.path = HPath::SingleChannel;
    } else if (channels_per_pixel == 4) {
        table.path = HPath::Rgba;
    } else if (channels_per_pixel == 3) {
        table.path = HPath::Rgb;
    } else {
        table.path = HPath::PerTap;
    }

    const int64_t block = table.path == HPath::Rgba ? 64
        : (table.path == HPath::Rgb ? 48 : 16);
    table.padded_work = (table.row_work + block - 1) / block * block;
    for (int tap = 0; tap < 4; ++tap) {
        table.weights[tap].resize(table.padded_work);
    }
    for (int64_t i = 0; i < table.padded_work; ++i) {
        const int64_t valid = std::min(i, table.row_work - 1);
        for (int tap = 0; tap < 4; ++tap) {
            table.weights[tap][i] = x_weights[valid / channels_per_pixel][tap];
        }
    }

    if (table.path == HPath::Rgba) {
        const int64_t padded_pixels = table.padded_work / 4;
        for (int tap = 0; tap < 4; ++tap) {
            table.offsets[tap].resize(padded_pixels);
        }
        for (int64_t x = 0; x < padded_pixels; ++x) {
            const int64_t valid_x = std::min(x, width_out - 1);
            for (int tap = 0; tap < 4; ++tap) {
                table.offsets[tap][x] = static_cast<int32_t>(x_coords[valid_x][tap] * 4);
            }
        }
        return table;
    }

    if (table.path == HPath::Rgb) {
        const int64_t padded_pixels = table.padded_work / 3;
        for (int tap = 0; tap < 4; ++tap) {
            table.shifts[tap].resize(padded_pixels);
            table.offsets[tap].resize(table.padded_work);
        }
        for (int64_t x = 0; x < padded_pixels; ++x) {
            const int64_t valid_x = std::min(x, width_out - 1);
            for (int tap = 0; tap < 4; ++tap) {
                const int32_t offset = static_cast<int32_t>(x_coords[valid_x][tap] * 3);
                table.shifts[tap][x] = offset;
                table.max_gather_offset = std::max<int64_t>(table.max_gather_offset, offset);
            }
        }
        for (int64_t i = 0; i < table.padded_work; ++i) {
            const int64_t valid = std::min(i, table.row_work - 1);
            for (int tap = 0; tap < 4; ++tap) {
                table.offsets[tap][i] = static_cast<int32_t>(
                    x_coords[valid / 3][tap] * 3 + valid % 3);
            }
        }
        return table;
    }

    for (int tap = 0; tap < 4; ++tap) {
        table.offsets[tap].resize(table.padded_work);
        if (table.path == HPath::SingleChannel) {
            table.shifts[tap].resize(table.padded_work);
        }
    }
    for (int64_t i = 0; i < table.padded_work; ++i) {
        const int64_t valid = std::min(i, table.row_work - 1);
        const int64_t x = valid / channels_per_pixel;
        const int64_t channel = valid % channels_per_pixel;
        for (int tap = 0; tap < 4; ++tap) {
            table.offsets[tap][i] = static_cast<int32_t>(
                x_coords[x][tap] * channels_per_pixel + channel);
            table.max_gather_offset = std::max<int64_t>(
                table.max_gather_offset, table.offsets[tap][i]);
        }
        if (table.path == HPath::SingleChannel) {
            for (int tap = 0; tap < 4; ++tap) {
                table.shifts[tap][i] = static_cast<int32_t>(
                    (x_coords[x][tap] - x_coords[x][0]) * 8);
            }
        }
    }
    if (table.path == HPath::SingleChannel) {
        table.max_gather_offset = 0;
        for (int64_t i = 0; i < table.padded_work; ++i) {
            table.max_gather_offset = std::max<int64_t>(
                table.max_gather_offset, table.offsets[0][i]);
        }
    }
    return table;
}

AVX512_TARGET static inline __m512 madd(__m512 sum, __m512 pixels, __m512 weights) {
    return _mm512_add_ps(sum, _mm512_mul_ps(pixels, weights));
}

AVX512_TARGET static void bicubic_horizontal_row(
    const uint8_t* source_row,
    int64_t remaining_bytes,
    const BicubicTable& table,
    float* destination_row) {
    const __m512i byte_mask = _mm512_set1_epi32(0xFF);

    if (table.path == HPath::Rgba) {
        for (int64_t pixel = 0, i = 0; i < table.padded_work; pixel += 16, i += 64) {
            __m512i packed[4];
            for (int tap = 0; tap < 4; ++tap) {
                packed[tap] = _mm512_i32gather_epi32(
                    _mm512_loadu_si512(table.offsets[tap].data() + pixel), source_row, 1);
            }
            for (int channel_group = 0; channel_group < 4; ++channel_group) {
                __m512 sum = _mm512_setzero_ps();
                for (int tap = 0; tap < 4; ++tap) {
                    const __m128i bytes = _mm512_extracti32x4_epi32(packed[tap], channel_group);
                    const __m512 pixels = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                    sum = madd(sum, pixels,
                               _mm512_loadu_ps(table.weights[tap].data() + i + 16 * channel_group));
                }
                _mm512_storeu_ps(destination_row + i + 16 * channel_group, sum);
            }
        }
        return;
    }

    const bool gather_safe = table.max_gather_offset + 4 <= remaining_bytes;
    if (gather_safe && table.path == HPath::Rgb) {
        const __m512i compact = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1));
        alignas(64) uint8_t packed[4][64];
        for (int64_t pixel = 0, i = 0; i < table.padded_work; pixel += 16, i += 48) {
            for (int tap = 0; tap < 4; ++tap) {
                const __m512i gathered = _mm512_i32gather_epi32(
                    _mm512_loadu_si512(table.shifts[tap].data() + pixel), source_row, 1);
                const __m512i rgb = _mm512_shuffle_epi8(gathered, compact);
                for (int lane = 0; lane < 4; ++lane) {
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(packed[tap] + 12 * lane),
                        _mm512_extracti32x4_epi32(rgb, lane));
                }
            }
            for (int group = 0; group < 3; ++group) {
                __m512 sum = _mm512_setzero_ps();
                for (int tap = 0; tap < 4; ++tap) {
                    const __m128i bytes = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(packed[tap] + 16 * group));
                    const __m512 pixels = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
                    sum = madd(sum, pixels,
                               _mm512_loadu_ps(table.weights[tap].data() + i + 16 * group));
                }
                _mm512_storeu_ps(destination_row + i + 16 * group, sum);
            }
        }
        return;
    }

    if (gather_safe && table.path == HPath::SingleChannel) {
        for (int64_t i = 0; i < table.padded_work; i += 16) {
            const __m512i gathered = _mm512_i32gather_epi32(
                _mm512_loadu_si512(table.offsets[0].data() + i), source_row, 1);
            __m512 sum = _mm512_setzero_ps();
            const __m512 first = _mm512_cvtepi32_ps(
                _mm512_and_si512(gathered, byte_mask));
            sum = madd(sum, first, _mm512_loadu_ps(table.weights[0].data() + i));
            for (int tap = 1; tap < 4; ++tap) {
                const __m512i shifts = _mm512_loadu_si512(table.shifts[tap].data() + i);
                const __m512 pixels = _mm512_cvtepi32_ps(_mm512_and_si512(
                    _mm512_srlv_epi32(gathered, shifts), byte_mask));
                sum = madd(sum, pixels, _mm512_loadu_ps(table.weights[tap].data() + i));
            }
            _mm512_storeu_ps(destination_row + i, sum);
        }
        return;
    }

    if (gather_safe && table.path == HPath::PerTap) {
        for (int64_t i = 0; i < table.padded_work; i += 16) {
            __m512 sum = _mm512_setzero_ps();
            for (int tap = 0; tap < 4; ++tap) {
                const __m512i gathered = _mm512_i32gather_epi32(
                    _mm512_loadu_si512(table.offsets[tap].data() + i), source_row, 1);
                const __m512 pixels = _mm512_cvtepi32_ps(
                    _mm512_and_si512(gathered, byte_mask));
                sum = madd(sum, pixels, _mm512_loadu_ps(table.weights[tap].data() + i));
            }
            _mm512_storeu_ps(destination_row + i, sum);
        }
        return;
    }

    alignas(64) int32_t pixels[16];
    for (int64_t i = 0; i < table.padded_work; i += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int tap = 0; tap < 4; ++tap) {
            for (int lane = 0; lane < 16; ++lane) {
                pixels[lane] = source_row[table.offsets[tap][i + lane]];
            }
            sum = madd(sum, _mm512_cvtepi32_ps(_mm512_load_si512(pixels)),
                       _mm512_loadu_ps(table.weights[tap].data() + i));
        }
        _mm512_storeu_ps(destination_row + i, sum);
    }
}

AVX512_TARGET static void bicubic_vertical_row(
    const float* const horizontal_rows[4],
    const std::array<float, 4>& y_weights,
    int64_t row_work,
    uint8_t* output_row) {
    const __m512 weights[4] = {
        _mm512_set1_ps(y_weights[0]), _mm512_set1_ps(y_weights[1]),
        _mm512_set1_ps(y_weights[2]), _mm512_set1_ps(y_weights[3])};
    for (int64_t i = 0; i < row_work; i += 16) {
        const int count = static_cast<int>(std::min<int64_t>(16, row_work - i));
        __m512 sum = _mm512_setzero_ps();
        for (int tap = 0; tap < 4; ++tap) {
            sum = madd(sum, _mm512_loadu_ps(horizontal_rows[tap] + i), weights[tap]);
        }
        avx512_resize::store_u8x16_wrap(sum, output_row + i, count);
    }
}

void bicubic_resize_avx512(
    const uint8_t* input_data,
    uint8_t* output_data,
    int64_t batches,
    int64_t channels,
    int64_t height_in,
    int64_t width_in,
    int64_t height_out,
    int64_t width_out,
    bool channels_last,
    bool align_corners) {
    const float scale_h = static_cast<float>(
        avx512_resize::compute_scale(height_in, height_out, align_corners));
    const float scale_w = static_cast<float>(
        avx512_resize::compute_scale(width_in, width_out, align_corners));
    std::vector<std::array<float, 4>> y_weights, x_weights;
    std::vector<std::array<int64_t, 4>> y_coords, x_coords;
    precompute_weights(scale_h, height_out, height_in, y_weights, y_coords, align_corners);
    precompute_weights(scale_w, width_out, width_in, x_weights, x_coords, align_corners);

    const BicubicTable table =
        build_bicubic_table(channels, width_out, channels_last, x_weights, x_coords);
    const int64_t planes = channels_last ? 1 : channels;
    const int64_t row_count = batches * planes * height_out;
    const int64_t input_row_bytes = channels_last ? width_in * channels : width_in;
    const int64_t total_input_bytes = batches * channels * height_in * width_in;
    const int64_t cache_stride = (table.padded_work + 15) / 16 * 16;

    #pragma omp parallel if (row_count > 8)
    {
        int thread_count = 1;
        int thread_id = 0;
#ifdef _OPENMP
        thread_count = omp_get_num_threads();
        thread_id = omp_get_thread_num();
#endif
        const int64_t chunk = (row_count + thread_count - 1) / thread_count;
        const int64_t begin = std::min<int64_t>(row_count, thread_id * chunk);
        const int64_t end = std::min<int64_t>(row_count, begin + chunk);

        if (begin < end) {
            constexpr int cache_slots = 4;
            std::vector<float> storage(cache_slots * cache_stride + 16);
            float* aligned = reinterpret_cast<float*>(
                (reinterpret_cast<uintptr_t>(storage.data()) + 63) & ~uintptr_t{63});
            float* rows[cache_slots];
            int64_t row_keys[cache_slots];
            for (int slot = 0; slot < cache_slots; ++slot) {
                rows[slot] = aligned + slot * cache_stride;
                row_keys[slot] = -1;
            }

            for (int64_t row = begin; row < end; ++row) {
                const int64_t y = row % height_out;
                const int64_t plane_index = row / height_out;
                int64_t required_rows[4];
                for (int tap = 0; tap < 4; ++tap) {
                    required_rows[tap] = plane_index * height_in + y_coords[y][tap];
                }

                const float* horizontal_rows[4];
                for (int tap = 0; tap < 4; ++tap) {
                    int slot = -1;
                    for (int candidate = 0; candidate < cache_slots; ++candidate) {
                        if (row_keys[candidate] == required_rows[tap]) {
                            slot = candidate;
                            break;
                        }
                    }
                    if (slot < 0) {
                        for (int candidate = 0; candidate < cache_slots && slot < 0; ++candidate) {
                            bool used_by_row = false;
                            for (int other = 0; other < 4; ++other) {
                                used_by_row |= row_keys[candidate] == required_rows[other];
                            }
                            if (!used_by_row) slot = candidate;
                        }
                        const int64_t input_offset = required_rows[tap] * input_row_bytes;
                        bicubic_horizontal_row(
                            input_data + input_offset,
                            total_input_bytes - input_offset,
                            table,
                            rows[slot]);
                        row_keys[slot] = required_rows[tap];
                    }
                    horizontal_rows[tap] = rows[slot];
                }

                bicubic_vertical_row(
                    horizontal_rows, y_weights[y], table.row_work,
                    output_data + row * table.row_work);
            }
        }
    }
}

void bicubic_resize_nchw_fixed(
    const uint8_t* input_data,
    uint8_t* output_data,
    int64_t batches, int64_t channels, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    bicubic_resize_avx512(input_data, output_data, batches, channels,
                          height_in, width_in, height_out, width_out, false, align_corners);
}

void bicubic_resize_nhwc_fixed(
    const uint8_t* input_data,
    uint8_t* output_data,
    int64_t batches, int64_t channels, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    bicubic_resize_avx512(input_data, output_data, batches, channels,
                          height_in, width_in, height_out, width_out, true, align_corners);
}

// Main bicubic resize function
torch::Tensor avx512_bicubic_resize(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners) {

    // Check if AVX512BW is available
    if (!avx512_resize::has_avx512bw()) {
        throw std::runtime_error(
            "AVX512BW is not available on this CPU or OS. "
            "This extension requires AVX-512BW hardware support and OS support for AVX-512 state saving. "
            "Falling back to PyTorch's default implementation.");
    }

    // Validate input
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
    TORCH_CHECK(input.dtype() == torch::kByte, "Input tensor must be uint8");
    TORCH_CHECK(output_size.size() == 2, "Output size must be 2D (H, W)");

    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    int64_t H_out = output_size[0];
    int64_t W_out = output_size[1];
    TORCH_CHECK(H_in > 0 && W_in > 0 && H_out > 0 && W_out > 0,
                "Input and output spatial dimensions must be positive");

    // Check channel count
    if (C < 1 || C > 4) {
        throw std::runtime_error(
            "AVX512BW optimization supports 1-4 channels. "
            "Falling back to PyTorch's default implementation.");
    }

    // Determine layout
    bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);

    TORCH_CHECK(is_channels_last || input.is_contiguous(),
                "Input must be contiguous NCHW or channels-last");

    // Create output tensor
    torch::Tensor output;
    if (is_channels_last) {
        output = torch::empty({N, C, H_out, W_out}, input.options(),
                          torch::MemoryFormat::ChannelsLast);
    } else {
        output = torch::empty({N, C, H_out, W_out}, input.options());
    }

    // Get data pointers
    const uint8_t* input_data = input.data_ptr<uint8_t>();
    uint8_t* output_data = output.data_ptr<uint8_t>();

    // Call appropriate implementation
    if (is_channels_last) {
        bicubic_resize_nhwc_fixed(input_data, output_data,
                                   N, C, H_in, W_in, H_out, W_out, align_corners);
    } else {
        bicubic_resize_nchw_fixed(input_data, output_data,
                                   N, C, H_in, W_in, H_out, W_out, align_corners);
    }

    return output;
}

// Python binding for the resize function
torch::Tensor avx512_bicubic_resize_py(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners) {

    return avx512_bicubic_resize(input, output_size, align_corners);
}

// Check if AVX512BW is available
bool check_avx512bw() {
    return avx512_resize::has_avx512bw();
}

// Get version information
std::string get_version() {
    return "0.2.0";
}

// Get build information
std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bicubic) v0.2.0\n";
    info += "AVX-512BW kernels: target-attributed and runtime-dispatched\n";

#if defined(__GNUC__)
    info += "Compiler: GCC " + std::to_string(__GNUC__) + "." +
            std::to_string(__GNUC_MINOR__) + "." +
            std::to_string(__GNUC_PATCHLEVEL__) + "\n";
#endif

    return info;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "PyTorch Resize AVX-512 Extension: Bicubic kernel";

    m.def("resize", &avx512_bicubic_resize_py,
          "AVX-512BW optimized bicubic resize for uint8 tensors",
          py::arg("input"),
          py::arg("output_size"),
          py::arg("align_corners"));

    m.def("check_avx512bw", &check_avx512bw,
          "Check if AVX512BW is available");

    m.def("get_version", &get_version,
          "Get version information");

    m.def("get_build_info", &get_build_info,
          "Get build information");
}