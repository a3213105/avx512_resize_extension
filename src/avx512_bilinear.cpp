/*
 * AVX-512BW Optimized Bilinear Resize for PyTorch
 *
 * This module provides AVX-512 Bilinear kernels for CPU uint8 tensors, with an
 * optional runtime-dispatched AVX-512VBMI path for channels-last RGB inputs.
 *
 * Features:
 * - Supports NCHW and NHWC (channels-last) layouts
 * - Supports 1-4 channels
 * - Runtime CPU detection for AVX512BW support
 * - Automatic fallback to PyTorch's implementation when not applicable
 */

#include <torch/extension.h>
#include "avx512_resize_common.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace {

// 64-byte aligned vector allocator so hot lookup tables can use aligned
// AVX-512 loads and each 16-lane block starts at a cache-line boundary.
template <typename T, size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    static_assert(Alignment >= alignof(T));
    AlignedAllocator() = default;
    template <typename U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
    template <typename U> AlignedAllocator(const AlignedAllocator<U, Alignment>&) {}
    T* allocate(std::size_t n) {
        void* ptr = ::operator new[](n * sizeof(T) + Alignment + sizeof(void*),
                                     std::align_val_t{Alignment});
        return static_cast<T*>(ptr);
    }
    void deallocate(T* ptr, std::size_t) noexcept {
        ::operator delete[](ptr, std::align_val_t{Alignment});
    }
    template <typename U> bool operator==(const AlignedAllocator<U, Alignment>&) const { return true; }
    template <typename U> bool operator!=(const AlignedAllocator<U, Alignment>&) const { return false; }
};

template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T>>;

// Per-thread two-row horizontal-interpolation cache. The buffer is allocated
// once and reused across calls: OpenMP threads come from a pool, so after the
// first call there is no allocation at all. aligned_alloc gives
// uninitialized memory (no useless zero-fill; the horizontal pass overwrites
// the whole row), the two rows live in one allocation at 64B stride and the
// extra 64B gap guarantees the store/read address pair between cache0 and
// cache1 is never exactly 4 KB apart, which avoids 4K-aliasing stalls.
struct ThreadRowCache {
    float* base = nullptr;
    int64_t floats = 0;
    ~ThreadRowCache() { std::free(base); }
};

struct BilinearXLookup {
    std::vector<int64_t> left_byte;
    std::vector<int64_t> right_byte;
    AlignedVec<int32_t> left_dword;
    AlignedVec<int32_t> right_dword;
    AlignedVec<int32_t> left_shift;
    AlignedVec<int32_t> right_shift;
    AlignedVec<float> weight_right;
    int64_t max_gather_end;
    bool rgba_pixels;
};

AVX512_TARGET void bilinear_horizontal_row(
    const uint8_t* input_row,
    float* output_row,
    int64_t row_work,
    const BilinearXLookup& lookup,
    bool gather_safe) {
    const __m512i byte_mask = _mm512_set1_epi32(0xFF);

    if (lookup.rgba_pixels) {
        alignas(64) float channel_values[4][16];
        alignas(64) uint32_t left_words[16], right_words[16];
        const int64_t pixel_count = row_work / 4;
        for (int64_t base = 0; base < pixel_count; base += 16) {
            const int count = static_cast<int>(std::min<int64_t>(16, pixel_count - base));
            const __m512i left_index = _mm512_load_si512(lookup.left_dword.data() + base);
            const __m512i right_index = _mm512_load_si512(lookup.right_dword.data() + base);
            __m512i left_packed;
            __m512i right_packed;
            if (gather_safe) {
                left_packed = _mm512_i32gather_epi32(left_index, input_row, 4);
                right_packed = _mm512_i32gather_epi32(right_index, input_row, 4);
            } else {
                for (int lane = 0; lane < 16; ++lane) {
                    const int64_t index = base + lane;
                    std::memcpy(&left_words[lane], input_row + lookup.left_byte[index], sizeof(uint32_t));
                    std::memcpy(&right_words[lane], input_row + lookup.right_byte[index], sizeof(uint32_t));
                }
                left_packed = _mm512_load_si512(left_words);
                right_packed = _mm512_load_si512(right_words);
            }

            const __m512 weight_right = _mm512_load_ps(lookup.weight_right.data() + base);
            // weight_left = 1 - weight_right computed in SIMD; bitwise identical
            // to the scalar 1.0f - weight_right used to build the tables.
            const __m512 weight_left = _mm512_sub_ps(_mm512_set1_ps(1.0f), weight_right);
            for (int channel = 0; channel < 4; ++channel) {
                const __m512i shift = _mm512_set1_epi32(channel * 8);
                const __m512 left = _mm512_cvtepi32_ps(
                    _mm512_and_si512(_mm512_srlv_epi32(left_packed, shift), byte_mask));
                const __m512 right = _mm512_cvtepi32_ps(
                    _mm512_and_si512(_mm512_srlv_epi32(right_packed, shift), byte_mask));
                const __m512 horizontal = _mm512_add_ps(
                    _mm512_mul_ps(left, weight_left),
                    _mm512_mul_ps(right, weight_right));
                _mm512_store_ps(channel_values[channel], horizontal);
            }
            for (int lane = 0; lane < count; ++lane) {
                for (int channel = 0; channel < 4; ++channel) {
                    output_row[(base + lane) * 4 + channel] = channel_values[channel][lane];
                }
            }
        }
        return;
    }

    alignas(64) int32_t left_words[16], right_words[16];
    for (int64_t base = 0; base < row_work; base += 16) {
        const __m512i left_index = _mm512_load_si512(lookup.left_dword.data() + base);
        const __m512i right_index = _mm512_load_si512(lookup.right_dword.data() + base);
        __m512i left_shift = _mm512_load_si512(lookup.left_shift.data() + base);
        __m512i right_shift = _mm512_load_si512(lookup.right_shift.data() + base);
        __m512i left_packed;
        __m512i right_packed;
        if (gather_safe) {
            left_packed = _mm512_i32gather_epi32(left_index, input_row, 4);
            const __mmask16 right_crosses_word =
                _mm512_cmpneq_epi32_mask(left_index, right_index);
            right_packed = _mm512_mask_i32gather_epi32(
                left_packed, right_crosses_word, right_index, input_row, 4);
        } else {
            for (int lane = 0; lane < 16; ++lane) {
                const int64_t index = base + lane;
                left_words[lane] = input_row[lookup.left_byte[index]];
                right_words[lane] = input_row[lookup.right_byte[index]];
            }
            left_packed = _mm512_load_si512(left_words);
            right_packed = _mm512_load_si512(right_words);
            left_shift = _mm512_setzero_si512();
            right_shift = _mm512_setzero_si512();
        }

        const __m512 left = _mm512_cvtepi32_ps(
            _mm512_and_si512(_mm512_srlv_epi32(left_packed, left_shift), byte_mask));
        const __m512 right = _mm512_cvtepi32_ps(
            _mm512_and_si512(_mm512_srlv_epi32(right_packed, right_shift), byte_mask));
        const __m512 weight_right = _mm512_load_ps(lookup.weight_right.data() + base);
        const __m512 weight_left = _mm512_sub_ps(_mm512_set1_ps(1.0f), weight_right);
        const __m512 horizontal = _mm512_add_ps(
            _mm512_mul_ps(left, weight_left),
            _mm512_mul_ps(right, weight_right));
        if (base + 16 <= row_work) {
            _mm512_store_ps(output_row + base, horizontal);
        } else {
            alignas(64) float tail[16];
            _mm512_store_ps(tail, horizontal);
            const size_t count = static_cast<size_t>(row_work - base);
            std::memcpy(output_row + base, tail, count * sizeof(float));
        }
    }
}

AVX512_TARGET void bilinear_vertical_row(
    const float* row0,
    const float* row1,
    uint8_t* output,
    int64_t output_offset,
    int64_t row_work,
    float weight_top,
    float weight_bottom) {
    for (int64_t base = 0; base < row_work; base += 16) {
        const int count = static_cast<int>(std::min<int64_t>(16, row_work - base));
        const __mmask16 mask = count == 16
            ? static_cast<__mmask16>(0xFFFF)
            : static_cast<__mmask16>((uint32_t{1} << count) - 1);
        const __m512 top = _mm512_maskz_load_ps(mask, row0 + base);
        const __m512 bottom = _mm512_maskz_load_ps(mask, row1 + base);
        const __m512 result = _mm512_add_ps(
            _mm512_mul_ps(top, _mm512_set1_ps(weight_top)),
            _mm512_mul_ps(bottom, _mm512_set1_ps(weight_bottom)));
        avx512_resize::store_u8x16(result, output + output_offset + base, count);
    }
}

#if defined(__GNUC__) || defined(__clang__)
#define AVX512_VBMI_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
#else
#define AVX512_VBMI_TARGET
#endif

enum RgbPath : int { RGB_PATH_LEGACY = 0, RGB_PATH_CACHED = 1, RGB_PATH_CACHED_NOSPLIT = 2 };
enum RgbBlockMode : uint8_t {
    RGB_BLOCK_PERMB = 0,
    RGB_BLOCK_PERMT2B = 1,
    RGB_BLOCK_SPLIT8 = 2,
    RGB_BLOCK_GATHER = 3
};

bool cpu_has_avx512vbmi() {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return avx512_resize::has_avx512bw() && __builtin_cpu_supports("avx512vbmi");
#else
    return false;
#endif
}

int parse_rgb_path(const std::string& path) {
    if (path == "cached") return RGB_PATH_CACHED;
    if (path == "cached_nosplit") return RGB_PATH_CACHED_NOSPLIT;
    if (path == "legacy") return RGB_PATH_LEGACY;
    throw std::invalid_argument("rgb_path must be 'cached', 'cached_nosplit', or 'legacy'");
}

// Per-block AoS record so the kernel touches one memory stream per block
// instead of seven parallel arrays. Large arrays are laid out first so each
// one starts on a cache-line boundary (struct is 64B aligned, total size is
// a multiple of 64B). weight_left is not stored: it is computed as
// 1 - weight_right in SIMD, which is bitwise identical to the scalar form
// used when building the table.
struct alignas(64) RgbBlock {
    uint8_t index_left[128];
    uint8_t index_right[128];
    int32_t gather_left[16];
    int32_t gather_right[16];
    // Padded to 64 floats (256B) so each block's weights start on a
    // cache-line boundary; the tail is unused padding.
    float weight_right[64];
    // A default-constructed std::array<uint8_t, N> is zero-initialized here
    // because we always value-initialize RgbBlock below.
    uint8_t mode = RGB_BLOCK_GATHER;
    uint8_t window_two[2] = {0, 0};
    int32_t window_byte[2] = {0, 0};
};

static_assert(sizeof(RgbBlock) % 64 == 0, "kept 64B so every block stays aligned");

struct RgbBlockLookup {
    int64_t blocks = 0;
    int64_t row_bytes = 0;
    int64_t row_work = 0;
    int64_t max_gather_end = 0;
    AlignedVec<RgbBlock> block;
    int64_t count_permb = 0;
    int64_t count_permt2b = 0;
    int64_t count_split8 = 0;
    int64_t count_gather = 0;
};

RgbBlockLookup build_rgb_block_lookup(
    const BilinearXLookup& lookup,
    int64_t width_in,
    int64_t width_out,
    bool allow_split8 = true) {
    RgbBlockLookup blocks;
    blocks.blocks = (width_out + 15) / 16;
    blocks.row_bytes = width_in * 3;
    blocks.row_work = width_out * 3;
    blocks.block.assign(static_cast<size_t>(blocks.blocks), RgbBlock{});

    const auto left_pixel = [&](int64_t pixel) { return lookup.left_byte[pixel * 3] / 3; };
    const auto right_pixel = [&](int64_t pixel) { return lookup.right_byte[pixel * 3] / 3; };
    const auto window = [&](int64_t first, int count, int64_t& start, int64_t& end) {
        start = left_pixel(first);
        end = right_pixel(first);
        for (int i = 0; i < count; ++i) {
            start = std::min({start, left_pixel(first + i), right_pixel(first + i)});
            end = std::max({end, left_pixel(first + i), right_pixel(first + i)});
        }
        return (end - start + 1) * 3;
    };

    for (int64_t block = 0; block < blocks.blocks; ++block) {
        RgbBlock& blk = blocks.block[static_cast<size_t>(block)];
        const int64_t first_pixel = block * 16;
        const int pixel_count = static_cast<int>(
            std::min<int64_t>(16, width_out - first_pixel));
        int64_t start, end;
        const int64_t span = window(first_pixel, pixel_count, start, end);
        int64_t half_start[2] = {start, start};
        int64_t half_span[2] = {0, 0};
        const int half_count[2] = {std::min(pixel_count, 8), std::max(pixel_count - 8, 0)};
        for (int half = 0; half < 2; ++half) {
            if (half_count[half] > 0) {
                int64_t half_end;
                half_span[half] = window(
                    first_pixel + half * 8, half_count[half], half_start[half], half_end);
            } else {
                half_start[half] = half_start[0];
                half_span[half] = half_span[0];
            }
        }

        uint8_t mode = RGB_BLOCK_GATHER;
        if (span <= 64) mode = RGB_BLOCK_PERMB;
        else if (span <= 128) mode = RGB_BLOCK_PERMT2B;
        else if (allow_split8 && half_span[0] <= 128 && half_span[1] <= 128) {
            mode = RGB_BLOCK_SPLIT8;
        }
        blk.mode = mode;
        if (mode == RGB_BLOCK_PERMB) ++blocks.count_permb;
        else if (mode == RGB_BLOCK_PERMT2B) ++blocks.count_permt2b;
        else if (mode == RGB_BLOCK_SPLIT8) ++blocks.count_split8;
        else ++blocks.count_gather;

        if (mode == RGB_BLOCK_SPLIT8) {
            for (int half = 0; half < 2; ++half) {
                blk.window_byte[half] = static_cast<int32_t>(half_start[half] * 3);
                blk.window_two[half] = half_span[half] > 64;
            }
        } else {
            blk.window_byte[0] = static_cast<int32_t>(start * 3);
            blk.window_two[0] = span > 64;
        }

        for (int lane = 0; lane < 16; ++lane) {
            const int64_t pixel = first_pixel + std::min(lane, pixel_count - 1);
            const int64_t left = left_pixel(pixel);
            const int64_t right = right_pixel(pixel);
            blk.gather_left[lane] = static_cast<int32_t>(left * 3);
            blk.gather_right[lane] = static_cast<int32_t>(right * 3);
            blocks.max_gather_end = std::max<int64_t>(
                blocks.max_gather_end, std::max(left, right) * 3 + 4);
        }

        for (int byte = 0; byte < 3 * pixel_count; ++byte) {
            const int64_t pixel = first_pixel + byte / 3;
            const int channel = byte % 3;
            int64_t left_base = start;
            int64_t right_base = start;
            if (mode == RGB_BLOCK_SPLIT8) {
                const int half = byte / 24;
                left_base = right_base = half_start[half];
            }
            const int half = mode == RGB_BLOCK_SPLIT8 ? byte / 24 : 0;
            const size_t index = static_cast<size_t>(half) * 64 + byte;
            if (mode != RGB_BLOCK_GATHER) {
                blk.index_left[index] = static_cast<uint8_t>(
                    (left_pixel(pixel) - left_base) * 3 + channel);
                blk.index_right[index] = static_cast<uint8_t>(
                    (right_pixel(pixel) - right_base) * 3 + channel);
            }
            blk.weight_right[static_cast<size_t>(byte)] =
                lookup.weight_right[pixel * 3 + channel];
        }
    }
    return blocks;
}

AVX512_VBMI_TARGET static inline void rgb_load_window(
    const uint8_t* row,
    int64_t row_bytes,
    int64_t start,
    bool load_second,
    __m512i& first,
    __m512i& second) {
    const int64_t available = row_bytes - start;
    const __mmask64 first_mask = available >= 64
        ? ~__mmask64{0}
        : ((__mmask64{1} << available) - 1);
    first = _mm512_maskz_loadu_epi8(first_mask, row + start);
    second = _mm512_setzero_si512();
    if (load_second && available > 64) {
        const int64_t second_available = available - 64;
        const __mmask64 second_mask = second_available >= 64
            ? ~__mmask64{0}
            : ((__mmask64{1} << second_available) - 1);
        second = _mm512_maskz_loadu_epi8(second_mask, row + start + 64);
    }
}

AVX512_VBMI_TARGET static inline void rgb_load_block(
    const uint8_t* row,
    const RgbBlockLookup& blocks,
    const RgbBlock& blk,
    bool gather_safe,
    __m512i& left,
    __m512i& right) {
    const uint8_t mode = blk.mode;
    const uint8_t* index_left = blk.index_left;
    const uint8_t* index_right = blk.index_right;

    if (mode == RGB_BLOCK_PERMB || mode == RGB_BLOCK_PERMT2B) {
        __m512i first, second;
        rgb_load_window(row, blocks.row_bytes, blk.window_byte[0],
                        mode == RGB_BLOCK_PERMT2B, first, second);
        if (mode == RGB_BLOCK_PERMB) {
            left = _mm512_permutexvar_epi8(_mm512_load_si512(index_left), first);
            right = _mm512_permutexvar_epi8(_mm512_load_si512(index_right), first);
        } else {
            left = _mm512_permutex2var_epi8(first, _mm512_load_si512(index_left), second);
            right = _mm512_permutex2var_epi8(first, _mm512_load_si512(index_right), second);
        }
        return;
    }

    if (mode == RGB_BLOCK_SPLIT8) {
        constexpr __mmask64 first_half = (__mmask64{1} << 24) - 1;
        constexpr __mmask64 second_half = ((__mmask64{1} << 48) - 1) & ~first_half;
        __m512i a0, a1, b0, b1;
        rgb_load_window(row, blocks.row_bytes, blk.window_byte[0],
                        blk.window_two[0], a0, a1);
        rgb_load_window(row, blocks.row_bytes, blk.window_byte[1],
                        blk.window_two[1], b0, b1);
        left = _mm512_or_si512(
            _mm512_maskz_permutex2var_epi8(
                first_half, a0, _mm512_load_si512(index_left), a1),
            _mm512_maskz_permutex2var_epi8(
                second_half, b0, _mm512_load_si512(index_left + 64), b1));
        right = _mm512_or_si512(
            _mm512_maskz_permutex2var_epi8(
                first_half, a0, _mm512_load_si512(index_right), a1),
            _mm512_maskz_permutex2var_epi8(
                second_half, b0, _mm512_load_si512(index_right + 64), b1));
        return;
    }

    const __m512i compact = _mm512_set_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        62, 61, 60, 58, 57, 56, 54, 53, 52, 50, 49, 48, 46, 45, 44, 42,
        41, 40, 38, 37, 36, 34, 33, 32, 30, 29, 28, 26, 25, 24, 22, 21,
        20, 18, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0);
    __m512i gathered_left, gathered_right;
    if (gather_safe) {
        const __m512i left_offsets = _mm512_load_si512(blk.gather_left);
        const __m512i right_offsets = _mm512_load_si512(blk.gather_right);
        gathered_left = _mm512_i32gather_epi32(left_offsets, row, 1);
        const __mmask16 different = _mm512_cmpneq_epi32_mask(left_offsets, right_offsets);
        gathered_right = _mm512_mask_i32gather_epi32(
            gathered_left, different, right_offsets, row, 1);
    } else {
        alignas(64) uint8_t left_bytes[64] = {}, right_bytes[64] = {};
        for (int lane = 0; lane < 16; ++lane) {
            const int32_t left_offset = blk.gather_left[lane];
            const int32_t right_offset = blk.gather_right[lane];
            for (int channel = 0; channel < 3; ++channel) {
                left_bytes[lane * 4 + channel] = row[left_offset + channel];
                right_bytes[lane * 4 + channel] = row[right_offset + channel];
            }
        }
        gathered_left = _mm512_load_si512(left_bytes);
        gathered_right = _mm512_load_si512(right_bytes);
    }
    left = _mm512_permutexvar_epi8(compact, gathered_left);
    right = _mm512_permutexvar_epi8(compact, gathered_right);
}

template <int Lane>
AVX512_VBMI_TARGET static inline __m512 rgb_horizontal16(
    __m512i left,
    __m512i right,
    const float* weight_right) {
    const __m512 left_pixels = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
        _mm512_extracti32x4_epi32(left, Lane)));
    const __m512 right_pixels = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
        _mm512_extracti32x4_epi32(right, Lane)));
    const __m512 wr = _mm512_load_ps(weight_right + Lane * 16);
    return _mm512_add_ps(
        _mm512_mul_ps(left_pixels, _mm512_sub_ps(_mm512_set1_ps(1.0f), wr)),
        _mm512_mul_ps(right_pixels, wr));
}

AVX512_VBMI_TARGET static void rgb_horizontal_row_v7(
    const uint8_t* row,
    float* output,
    const RgbBlockLookup& blocks,
    bool gather_safe) {
    for (int64_t block = 0; block < blocks.blocks; ++block) {
        const RgbBlock& blk = blocks.block[static_cast<size_t>(block)];
        // Prefetch the next block's window while processing the current one.
        if (block + 1 < blocks.blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(
                row + blocks.block[static_cast<size_t>(block + 1)].window_byte[0]),
                _MM_HINT_T0);
        }
        __m512i left, right;
        rgb_load_block(row, blocks, blk, gather_safe, left, right);
        const __m512 values[3] = {
            rgb_horizontal16<0>(left, right, blk.weight_right),
            rgb_horizontal16<1>(left, right, blk.weight_right),
            rgb_horizontal16<2>(left, right, blk.weight_right)};
        const int64_t output_base = block * 48;
        const int64_t remaining = blocks.row_work - output_base;
        for (int lane = 0; lane < 3; ++lane) {
            const int64_t count = std::min<int64_t>(16, remaining - lane * 16);
            if (count <= 0) break;
            const __mmask16 mask = count == 16
                ? static_cast<__mmask16>(0xFFFF)
                : static_cast<__mmask16>((uint32_t{1} << count) - 1);
            _mm512_mask_storeu_ps(output + output_base + lane * 16, mask, values[lane]);
        }
    }
}

// Identifies everything that shapes the precomputed lookup tables. The
// scales are compared by their exact double bit patterns because they may
// come from user-supplied scales_h/scales_w: the same spatial size can map
// to different scales and therefore different tables.
struct ResizeKey {
    int64_t channels = 0;
    int64_t h_in = 0;
    int64_t w_in = 0;
    int64_t h_out = 0;
    int64_t w_out = 0;
    uint64_t scale_h_bits = 0;
    uint64_t scale_w_bits = 0;
    uint8_t channels_last = 0;
    uint8_t align_corners = 0;
    uint8_t rgb_path = 0;

    bool operator==(const ResizeKey& other) const {
        return channels == other.channels && h_in == other.h_in &&
               w_in == other.w_in && h_out == other.h_out &&
               w_out == other.w_out && scale_h_bits == other.scale_h_bits &&
               scale_w_bits == other.scale_w_bits &&
               channels_last == other.channels_last &&
               align_corners == other.align_corners &&
               rgb_path == other.rgb_path;
    }
};

// Immutable precomputation for one resize configuration. Held behind
// shared_ptr<const> so worker threads only ever read it. Batch count N is
// deliberately excluded: per-row metadata covers a single image (H_out rows)
// and the batch offset is a multiply-add at run time, so the plan size is
// independent of N and changing batch sizes still hit the cache.
struct ResizePlan {
    ResizeKey key;
    int64_t channels = 0;
    int64_t h_out = 0;
    int64_t row_work = 0;
    int64_t plane_in_bytes = 0;
    int64_t plane_out_work = 0;
    bool channels_last = false;
    bool use_cached_rgb = false;
    BilinearXLookup x_lookup;
    RgbBlockLookup rgb_lookup;
    // Single-image per-output-row metadata (H_out entries). Input offsets are
    // byte offsets within one input stream's plane; the stream (batch, or
    // batch*channels + plane for NCHW) contributes stream * plane_in_bytes.
    std::vector<int64_t> top_off;
    std::vector<int64_t> bottom_off;
    std::vector<float> weight_top;
    std::vector<float> weight_bottom;
};

ResizePlan build_resize_plan(
    const ResizeKey& key,
    int64_t height_in,
    int64_t width_in,
    double scale_h,
    double scale_w) {
    const int64_t channels = key.channels;
    const int64_t height_out = key.h_out;
    const int64_t width_out = key.w_out;
    const bool channels_last = key.channels_last != 0;
    const bool align_corners = key.align_corners != 0;
    const int rgb_path = key.rgb_path;

    ResizePlan plan;
    plan.key = key;
    plan.channels = channels;
    plan.h_out = height_out;
    plan.channels_last = channels_last;
    plan.row_work = channels_last ? width_out * channels : width_out;
    const bool rgba_pixels = channels_last && channels == 4;
    const int64_t lookup_work = rgba_pixels ? width_out : plan.row_work;
    const int64_t padded_work = ((lookup_work + 15) / 16) * 16;
    plan.x_lookup = BilinearXLookup{
        std::vector<int64_t>(padded_work),
        std::vector<int64_t>(padded_work),
        AlignedVec<int32_t>(padded_work),
        AlignedVec<int32_t>(padded_work),
        AlignedVec<int32_t>(padded_work),
        AlignedVec<int32_t>(padded_work),
        AlignedVec<float>(padded_work),
        0,
        rgba_pixels};

    for (int64_t work = 0; work < padded_work; ++work) {
        const int64_t valid_work = std::min(work, lookup_work - 1);
        const int64_t x = rgba_pixels ? valid_work
            : (channels_last ? valid_work / channels : valid_work);
        const int64_t channel = channels_last && !rgba_pixels ? valid_work % channels : 0;
        const double source = align_corners
            ? static_cast<double>(x) * scale_w
            : std::max((static_cast<double>(x) + 0.5) * scale_w - 0.5, 0.0);
        const double floor_source = std::floor(source);
        const int64_t left = std::clamp(
            static_cast<int64_t>(floor_source), int64_t{0}, width_in - 1);
        const int64_t right = std::min(left + 1, width_in - 1);
        const int64_t left_byte = channels_last ? left * channels + channel : left;
        const int64_t right_byte = channels_last ? right * channels + channel : right;
        const float weight_right = static_cast<float>(source - floor_source);
        plan.x_lookup.left_byte[work] = left_byte;
        plan.x_lookup.right_byte[work] = right_byte;
        plan.x_lookup.left_dword[work] = static_cast<int32_t>(left_byte / 4);
        plan.x_lookup.right_dword[work] = static_cast<int32_t>(right_byte / 4);
        plan.x_lookup.left_shift[work] = static_cast<int32_t>((left_byte % 4) * 8);
        plan.x_lookup.right_shift[work] = static_cast<int32_t>((right_byte % 4) * 8);
        plan.x_lookup.weight_right[work] = weight_right;
        const int64_t gather_end =
            static_cast<int64_t>(std::max(plan.x_lookup.left_dword[work], plan.x_lookup.right_dword[work])) * 4 + 4;
        plan.x_lookup.max_gather_end = std::max(plan.x_lookup.max_gather_end, gather_end);
    }

    const bool use_cached_rgb = channels_last && channels == 3 &&
        rgb_path != RGB_PATH_LEGACY && cpu_has_avx512vbmi();
    plan.use_cached_rgb = use_cached_rgb;
    if (use_cached_rgb) {
        plan.rgb_lookup = build_rgb_block_lookup(
            plan.x_lookup, width_in, width_out, rgb_path != RGB_PATH_CACHED_NOSPLIT);
    }

    const int64_t input_row_bytes = width_in * (channels_last ? channels : 1);
    plan.plane_in_bytes = height_in * input_row_bytes;
    plan.plane_out_work = height_out * plan.row_work;
    plan.top_off.resize(static_cast<size_t>(height_out));
    plan.bottom_off.resize(static_cast<size_t>(height_out));
    plan.weight_top.resize(static_cast<size_t>(height_out));
    plan.weight_bottom.resize(static_cast<size_t>(height_out));

    for (int64_t y = 0; y < height_out; ++y) {
        const double source = align_corners
            ? static_cast<double>(y) * scale_h
            : std::max((static_cast<double>(y) + 0.5) * scale_h - 0.5, 0.0);
        const double floor_source = std::floor(source);
        const int64_t top = std::clamp(
            static_cast<int64_t>(floor_source), int64_t{0}, height_in - 1);
        const int64_t bottom = std::min(top + 1, height_in - 1);
        const float bottom_weight = static_cast<float>(source - floor_source);
        plan.top_off[y] = top * input_row_bytes;
        plan.bottom_off[y] = bottom * input_row_bytes;
        plan.weight_top[y] = 1.0f - bottom_weight;
        plan.weight_bottom[y] = bottom_weight;
    }
    return plan;
}

// Thread-local small MRU cache of plans. Real pipelines almost always resize
// at a fixed set of sizes, so after the first call per size the plan is
// reused with no rebuilding at all. Each Python-facing thread has its own
// cache, so no locking is needed; the same size may be planned once per
// thread, which is exactly the trade-off we want. The plan is fetched or
// built outside the omp parallel region and handed to workers read-only.
std::shared_ptr<const ResizePlan> get_resize_plan(
    const ResizeKey& key,
    int64_t height_in,
    int64_t width_in,
    double scale_h,
    double scale_w) {
    constexpr size_t kLruSize = 8;
    static thread_local std::array<std::shared_ptr<const ResizePlan>, kLruSize> lru{};
    size_t hit = kLruSize;
    for (size_t i = 0; i < kLruSize; ++i) {
        if (lru[i] && lru[i]->key == key) {
            hit = i;
            break;
        }
    }
    if (hit != 0) {
        std::shared_ptr<const ResizePlan> plan = hit < kLruSize
            ? lru[hit]
            : std::make_shared<const ResizePlan>(build_resize_plan(
                key, height_in, width_in, scale_h, scale_w));
        for (size_t i = std::min(hit, kLruSize - 1); i > 0; --i) {
            lru[i] = std::move(lru[i - 1]);
        }
        lru[0] = std::move(plan);
    }
    return lru[0];
}

void bilinear_resize_kernel(
    const ResizePlan& plan,
    const uint8_t* input,
    uint8_t* output,
    int64_t batches,
    bool channels_last) {
    const int64_t row_work = plan.row_work;
    const int64_t height_out = plan.h_out;
    // Output rows are enumerated as stream * H_out + y, where a stream is one
    // image for channels-last and one (batch, channel) plane for NCHW.
    const int64_t stream_count =
        channels_last ? batches : batches * plan.channels;
    const int64_t row_count = stream_count * height_out;
    const int64_t total_input_bytes = stream_count * plan.plane_in_bytes;
    // gather_safe depends on the tensor's total size (which includes N), so
    // it stays a per-row runtime comparison and never enters the plan.
    const int64_t max_gather_end = plan.use_cached_rgb
        ? plan.rgb_lookup.max_gather_end
        : plan.x_lookup.max_gather_end;

    #pragma omp parallel if (row_count > 8)
    {
        const int thread_id = omp_get_thread_num();
        const int thread_count = omp_get_num_threads();
        const int64_t begin = row_count * thread_id / thread_count;
        const int64_t end = row_count * (thread_id + 1) / thread_count;
        // Row stride rounded up to 16 floats (one cache line) plus one extra
        // line so cache0/cache1 address differences are never multiples of 4 KB.
        static thread_local ThreadRowCache row_cache;
        const int64_t row_stride = (row_work + 15) / 16 * 16 + 16;
        const int64_t needed_floats = row_stride * 2;
        if (row_cache.floats < needed_floats) {
            float* fresh = static_cast<float*>(std::aligned_alloc(
                64, static_cast<size_t>(needed_floats) * sizeof(float)));
            if (fresh == nullptr) throw std::bad_alloc();
            std::free(row_cache.base);
            row_cache.base = fresh;
            row_cache.floats = needed_floats;
        }
        float* const cache0 = row_cache.base;
        float* const cache1 = row_cache.base + row_stride;
        // Each call must invalidate cached content: the keys hold byte offsets
        // into the input tensor, not pointers, so a reused buffer from a
        // previous resize must not look like a hit.
        int64_t cache_key0 = -1;
        int64_t cache_key1 = -1;

        auto ensure_cached_row = [&](int64_t input_offset, int64_t preserve_key,
                                     bool gather_safe) {
            if (cache_key0 == input_offset) return 0;
            if (cache_key1 == input_offset) return 1;
            const int slot = cache_key0 != preserve_key ? 0 : 1;
            float* cache = slot == 0 ? cache0 : cache1;
            bilinear_horizontal_row(
                input + input_offset, cache, row_work, plan.x_lookup, gather_safe);
            if (slot == 0) cache_key0 = input_offset;
            else cache_key1 = input_offset;
            return slot;
        };

        if (plan.use_cached_rgb) {
            auto ensure_rgb_row = [&](int64_t input_offset, int64_t preserve_key,
                                      bool gather_safe) {
                if (cache_key0 == input_offset) return 0;
                if (cache_key1 == input_offset) return 1;
                const int slot = cache_key0 != preserve_key ? 0 : 1;
                float* cache = slot == 0 ? cache0 : cache1;
                rgb_horizontal_row_v7(
                    input + input_offset, cache, plan.rgb_lookup, gather_safe);
                if (slot == 0) cache_key0 = input_offset;
                else cache_key1 = input_offset;
                return slot;
            };

            for (int64_t row = begin; row < end; ++row) {
                const int64_t stream = row / height_out;
                const int64_t y = row - stream * height_out;
                const int64_t in0 = stream * plan.plane_in_bytes + plan.top_off[y];
                const int64_t in1 = stream * plan.plane_in_bytes + plan.bottom_off[y];
                const int64_t out = stream * plan.plane_out_work + y * row_work;
                const bool same_row = in0 == in1;
                const int slot_top = ensure_rgb_row(
                    in0, in1, in0 + max_gather_end <= total_input_bytes);
                const int slot_bottom = same_row
                    ? slot_top
                    : ensure_rgb_row(in1, in0,
                        in1 + max_gather_end <= total_input_bytes);
                const float* top = slot_top == 0 ? cache0 : cache1;
                const float* bottom = slot_bottom == 0 ? cache0 : cache1;
                bilinear_vertical_row(
                    top, bottom, output, out, row_work,
                    plan.weight_top[y], plan.weight_bottom[y]);
            }
        } else {
            for (int64_t row = begin; row < end; ++row) {
                const int64_t stream = row / height_out;
                const int64_t y = row - stream * height_out;
                const int64_t in0 = stream * plan.plane_in_bytes + plan.top_off[y];
                const int64_t in1 = stream * plan.plane_in_bytes + plan.bottom_off[y];
                const int64_t out = stream * plan.plane_out_work + y * row_work;
                const int slot0 = ensure_cached_row(
                    in0, in1, in0 + max_gather_end <= total_input_bytes);
                const int slot1 = ensure_cached_row(
                    in1, in0, in1 + max_gather_end <= total_input_bytes);
                const float* top = slot0 == 0 ? cache0 : cache1;
                const float* bottom = slot1 == 0 ? cache0 : cache1;
                bilinear_vertical_row(
                    top, bottom, output, out, row_work,
                    plan.weight_top[y], plan.weight_bottom[y]);
            }
        }
    }
}

// Main AVX512BW resize function
torch::Tensor avx512_bilinear_resize(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    int rgb_path) {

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

    // Check if both axes are being resized
    bool both_axes = (H_in != H_out) && (W_in != W_out);
    if (!both_axes) {
        throw std::runtime_error(
            "AVX512BW optimization requires both spatial axes to be resized. "
            "Falling back to PyTorch's default implementation.");
    }

    // Check channel count
    if (C < 1 || C > 4) {
        throw std::runtime_error(
            "AVX512BW optimization supports 1-4 channels. "
            "Falling back to PyTorch's default implementation.");
    }

    // Determine layout
    bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);

    // For channels-last, check if it's valid
    if (is_channels_last) {
        if (C != 3 && C != 4) {
            throw std::runtime_error(
                "Channels-last layout requires 3 or 4 channels. "
                "Falling back to PyTorch's default implementation.");
        }
        if (C * W_in < 8) {
            throw std::runtime_error(
                "Channels-last layout requires width * channels >= 8. "
                "Falling back to PyTorch's default implementation.");
        }
    } else {
        // For contiguous layout, check if it's valid
        if (!input.is_contiguous()) {
            throw std::runtime_error(
                "Input tensor must be contiguous. "
                "Falling back to PyTorch's default implementation.");
        }
        if (W_in < 4) {
            throw std::runtime_error(
                "Contiguous layout requires width >= 4. "
                "Falling back to PyTorch's default implementation.");
        }
    }

    // Create output tensor
    torch::Tensor output;
    if (is_channels_last) {
        output = torch::empty({N, C, H_out, W_out}, input.options(),
                          torch::MemoryFormat::ChannelsLast);
    } else {
        output = torch::empty({N, C, H_out, W_out}, input.options());
    }

    const double scale_h = avx512_resize::compute_scale(H_in, H_out, align_corners, scales_h);
    const double scale_w = avx512_resize::compute_scale(W_in, W_out, align_corners, scales_w);
    // Scales enter the key by bit pattern so user-supplied scales_* variants
    // of the same spatial size map to distinct plans.
    const ResizeKey key{
        C, H_in, W_in, H_out, W_out,
        std::bit_cast<uint64_t>(scale_h), std::bit_cast<uint64_t>(scale_w),
        static_cast<uint8_t>(is_channels_last), static_cast<uint8_t>(align_corners),
        static_cast<uint8_t>(rgb_path)};
    const std::shared_ptr<const ResizePlan> plan = get_resize_plan(
        key, H_in, W_in, scale_h, scale_w);
    bilinear_resize_kernel(
        *plan, input.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(),
        N, is_channels_last);

    return output;
}

// Python binding for the resize function
torch::Tensor avx512_bilinear_resize_py(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners = false,
    std::optional<double> scales_h = std::nullopt,
    std::optional<double> scales_w = std::nullopt,
    const std::string& rgb_path = "cached") {

    return avx512_bilinear_resize(
        input, output_size, align_corners, scales_h, scales_w,
        parse_rgb_path(rgb_path));
}

// Check if AVX512BW is available
bool check_avx512bw() {
    return avx512_resize::has_avx512bw();
}

// Get version information
std::string get_version() {
    return "0.3.0";
}

// Get build information
std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bilinear) v0.3.0\n";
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
    m.doc() = "PyTorch Resize AVX-512 Extension: Bilinear kernel";

    m.def("resize", &avx512_bilinear_resize_py,
          "AVX-512BW optimized bilinear resize for uint8 tensors",
          py::arg("input"),
          py::arg("output_size"),
          py::arg("align_corners") = false,
          py::arg("scales_h") = py::none(),
            py::arg("scales_w") = py::none(),
            py::arg("rgb_path") = "cached");

    m.def("has_avx512bw", &check_avx512bw,
          "Check if AVX-512BW is available at runtime");

    m.def("get_version", &get_version,
          "Get extension version");

    m.def("get_build_info", &get_build_info,
          "Get build information");
}
