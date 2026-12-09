/*
 * AVX-512BW Optimized Bilinear Resize for PyTorch  (v0.6.0, FP32 in/out)
 *
 * v0.6.0 (FP32): NHWC fast horizontal paths, selected by rgb_path != "legacy":
 *   C=4 256-bit pair load + lane transpose, C=2 128-bit pair load + vpermt2pd,
 *   C=3 window load + vpermps/vpermt2ps (gather fallback for windows > 48 floats).
 *   rgb_path="legacy" keeps the generic per-element FP32 gather for A/B tests.
 *
 * AVX-512 bilinear kernels for CPU uint8 tensors.
 *
 * Features:
 * - NCHW (C = 1..4) and NHWC / channels-last (C = 2..4) layouts
 * - NHWC C=3: runtime-dispatched AVX-512VBMI block path (PERMB/PERMT2B/SPLIT8/gather)
 * - NHWC C=2: pair-gather path (new in v0.4.1, AVX-512BW only)
 * - NHWC C=4: RGBA gather path with in-register interleave
 * - Runtime CPU detection; the Python wrapper throws when not applicable so the
 *   caller can fall back to PyTorch.
 *
 * v0.4.1: NHWC C=2 pair-gather path.
 *   For each output pixel the right source pixel is left or left + 1, so one
 *   4-byte gather at byte 2*left returns [L0 L1 R0 R1]: one gather per 16
 *   output pixels (32 elements) instead of 2-4 gathers in the generic path.
 *   At the clamped right edge (right == left == W_in-1) the window starts one
 *   pixel earlier and the left pixel is taken from the high word, so every
 *   gather stays inside the input row (no scalar fallback on the last row).
 *   Per-element arithmetic is the same as the generic path -> bit-identical.
 *
 * v0.4.0 (all bit-identical in output):
 * - RGB block table 704 B -> 320 B per 16-pixel block (right indices derived
 *   from a per-block step mask, gather offsets share storage with indices).
 * - Lanes 1/2 u8 -> u32 widening via one zero-masked VPERMB.
 * - Vertical pass: 64 outputs per iteration with one 64-byte store.
 * - Row-cache stride never a multiple of 4 KB (no 4K aliasing).
 * - set_opt_flags() exposes the two compute changes for A/B measurement.
 */
#ifndef AVX512_BILINEAR_STANDALONE_TEST
#include <torch/extension.h>
#endif
#include "avx512_resize_common.h"
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

namespace {

// Optimization switches for A/B measurement (both on by default).
enum OptFlags : int {
    OPT_SPREAD_VPERMB = 1,   // lanes 1/2 widening via zero-masked VPERMB (C=3 path)
    OPT_VERTICAL_PACK64 = 2, // 64-wide vertical pass with one 64-byte store (all paths)
    OPT_ALL = 3,
};
std::atomic<int> g_opt_flags{OPT_ALL};

template <typename T, size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    static_assert(Alignment >= alignof(T));
    AlignedAllocator() = default;
    template <typename U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
    template <typename U> AlignedAllocator(const AlignedAllocator<U, Alignment>&) {}
    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new[](n * sizeof(T), std::align_val_t{Alignment}));
    }
    void deallocate(T* ptr, std::size_t) noexcept {
        ::operator delete[](ptr, std::align_val_t{Alignment});
    }
    template <typename U> bool operator==(const AlignedAllocator<U, Alignment>&) const { return true; }
    template <typename U> bool operator!=(const AlignedAllocator<U, Alignment>&) const { return false; }
};
template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T>>;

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
            // RGBA interleave in registers: 4 x 16 planar floats -> 64 interleaved.
            const __m512i pair_index = _mm512_setr_epi32(
                0, 16, 0, 16, 1, 17, 1, 17, 2, 18, 2, 18, 3, 19, 3, 19);
            const __m512 c0 = _mm512_load_ps(channel_values[0]);
            const __m512 c1 = _mm512_load_ps(channel_values[1]);
            const __m512 c2 = _mm512_load_ps(channel_values[2]);
            const __m512 c3 = _mm512_load_ps(channel_values[3]);
            const int64_t remaining = static_cast<int64_t>(count) * 4;
            for (int chunk = 0; chunk < 4 && chunk * 16 < remaining; ++chunk) {
                const __m512i idx = _mm512_add_epi32(pair_index, _mm512_set1_epi32(chunk * 4));
                const __m512 rgba = _mm512_mask_blend_ps(
                    0xCCCC, _mm512_permutex2var_ps(c0, idx, c1), _mm512_permutex2var_ps(c2, idx, c3));
                const __mmask16 mask = static_cast<__mmask16>(_bzhi_u32(
                    0xFFFFu, static_cast<unsigned>(std::min<int64_t>(16, remaining - chunk * 16))));
                _mm512_mask_storeu_ps(output_row + base * 4 + chunk * 16, mask, rgba);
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
            const __mmask16 right_crosses_word = _mm512_cmpneq_epi32_mask(left_index, right_index);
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
            const __mmask16 mask = static_cast<__mmask16>(
                _bzhi_u32(0xFFFFu, static_cast<unsigned>(row_work - base)));
            _mm512_mask_store_ps(output_row + base, mask, horizontal);
        }
    }
}

// FP32 NHWC C=2/3/4: precomputed element offsets, pixel-block unrolling.
// No division/modulo or address generation in the hot loop.
template<int C>
AVX512_TARGET static void fp32_horizontal_nhwc(const float* src, float* dst,
    int64_t n, const BilinearXLookup& lk) {
    constexpr int block = 16*C;
    const __m512 one = _mm512_set1_ps(1.f);
    for (int64_t base=0; base<n; base+=block) {
        for (int j=0;j<C;++j) {
            const int64_t i=base+j*16;
            if(i>=n) break;
            const int count=static_cast<int>(std::min<int64_t>(16,n-i));
            const __mmask16 m=static_cast<__mmask16>((1u<<count)-1u);
            const __m512i li=_mm512_load_si512(lk.left_dword.data()+i);
            const __m512i ri=_mm512_load_si512(lk.right_dword.data()+i);
            const __m512 l=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,li,src,4);
            const __m512 r=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,ri,src,4);
            const __m512 wr=_mm512_load_ps(lk.weight_right.data()+i);
            const __m512 v=_mm512_add_ps(_mm512_mul_ps(l,_mm512_sub_ps(one,wr)),_mm512_mul_ps(r,wr));
            _mm512_mask_storeu_ps(dst+i,m,v);
        }
    }
}

// ============================================================================
// FP32 NHWC fast paths (v0.6.0)
//   C=4: one 256-bit load per output pixel ([L R] adjacent RGBA pixels),
//        128-bit lane transpose, no gather.
//   C=2: 64-bit pixel pairs: 128-bit [L R] loads + vpermt2pd, no gather
//        (8-lane qword gathers only when W_in < 2).
//   C=3: per 16-element chunk, 1-3 masked contiguous window loads + vpermps /
//        vpermt2ps; chunks whose window exceeds 48 floats fall back to gather.
// Arithmetic per element is identical to the generic path (l*(1-wr) + r*wr),
// so output is bit-identical.
// ============================================================================
struct Fp32NhwcLookup {
    int path = 0;                    // 0 = generic gather, else C
    int64_t row_floats = 0;
    AlignedVec<int32_t> c4_off;      // [padded px] float offset of the 8-float window
    AlignedVec<uint16_t> c4_edge;    // [groups of 4 px] element lanes taking left from high half
    AlignedVec<int32_t> c2_left;     // [padded px] left pixel index
    AlignedVec<int32_t> c2_right;    // [padded px] right pixel index
    AlignedVec<int32_t> c2_off;      // [padded px] float offset of the 4-float [L R] window
    AlignedVec<uint8_t> c2_edge;     // [groups of 8 px] qword lanes taking left from high half
    AlignedVec<int32_t> c3_idx;      // [chunks][16] left index relative to window start
    AlignedVec<int32_t> c3_start;    // [chunks] window start (float offset)
    AlignedVec<uint16_t> c3_step;    // [chunks] lanes whose right = left + 3
    AlignedVec<uint16_t> c3_mask0;   // [chunks] load masks
    AlignedVec<uint16_t> c3_mask1;
    AlignedVec<uint16_t> c3_mask2;
    AlignedVec<uint8_t> c3_mode;     // 0 gather, 1/2/3 = number of 16-float windows
    int64_t c3_perm1 = 0, c3_perm2 = 0, c3_gather = 0;
};

static inline uint16_t lane_mask16(int64_t avail) {
    if (avail >= 16) return 0xFFFFu;
    if (avail <= 0) return 0;
    return static_cast<uint16_t>((1u << avail) - 1u);
}

Fp32NhwcLookup build_fp32_nhwc_lookup(const BilinearXLookup& lk, int64_t channels,
                                      int64_t width_in, int64_t width_out, int64_t padded_work) {
    Fp32NhwcLookup f;
    f.row_floats = width_in * channels;
    const int64_t padded_px = padded_work / channels + 16;
    auto left_px = [&](int64_t e) { return lk.left_byte[e] / channels; };
    auto right_px = [&](int64_t e) { return lk.right_byte[e] / channels; };
    if (channels == 4 && width_in >= 2) {
        f.path = 4;
        f.c4_off.assign(static_cast<size_t>(padded_px), 0);
        f.c4_edge.assign(static_cast<size_t>(padded_px / 4 + 1), 0);
        for (int64_t p = 0; p < padded_px; ++p) {
            const int64_t e = std::min(p * 4, padded_work - 4);
            const int64_t l = left_px(e), r = right_px(e);
            if (r == l + 1) {
                f.c4_off[p] = static_cast<int32_t>(l * 4);
            } else if (r == l && l >= 1) {
                f.c4_off[p] = static_cast<int32_t>((l - 1) * 4);
                f.c4_edge[p / 4] = static_cast<uint16_t>(f.c4_edge[p / 4] | (0xFu << ((p % 4) * 4)));
            } else {
                throw std::logic_error("C=4 path: right pixel must be left or left + 1");
            }
            if (f.c4_off[p] + 8 > f.row_floats) throw std::logic_error("C=4 window exceeds row");
        }
    } else if (channels == 2) {
        f.path = 2;
        f.c2_left.assign(static_cast<size_t>(padded_px), 0);
        f.c2_right.assign(static_cast<size_t>(padded_px), 0);
        for (int64_t p = 0; p < padded_px; ++p) {
            const int64_t e = std::min(p * 2, padded_work - 2);
            f.c2_left[p] = static_cast<int32_t>(left_px(e));
            f.c2_right[p] = static_cast<int32_t>(right_px(e));
        }
        if (width_in >= 2) {   // pair-load variant: no gather at all
            f.c2_off.assign(static_cast<size_t>(padded_px), 0);
            f.c2_edge.assign(static_cast<size_t>(padded_px / 8 + 1), 0);
            for (int64_t p = 0; p < padded_px; ++p) {
                const int64_t l = f.c2_left[p], r = f.c2_right[p];
                if (r == l + 1) f.c2_off[p] = static_cast<int32_t>(l * 2);
                else if (r == l && l >= 1) {
                    f.c2_off[p] = static_cast<int32_t>((l - 1) * 2);
                    f.c2_edge[p / 8] = static_cast<uint8_t>(f.c2_edge[p / 8] | (1u << (p % 8)));
                } else throw std::logic_error("C=2 path: right pixel must be left or left + 1");
                if (f.c2_off[p] + 4 > f.row_floats) throw std::logic_error("C=2 window exceeds row");
            }
        }
    } else if (channels == 3) {
        f.path = 3;
        const int64_t chunks = padded_work / 16;
        f.c3_idx.assign(static_cast<size_t>(chunks * 16), 0);
        f.c3_start.assign(static_cast<size_t>(chunks), 0);
        f.c3_step.assign(static_cast<size_t>(chunks), 0);
        f.c3_mask0.assign(static_cast<size_t>(chunks), 0);
        f.c3_mask1.assign(static_cast<size_t>(chunks), 0);
        f.c3_mask2.assign(static_cast<size_t>(chunks), 0);
        f.c3_mode.assign(static_cast<size_t>(chunks), 0);
        for (int64_t g = 0; g < chunks; ++g) {
            int64_t lo = INT64_MAX, hi = -1;
            for (int lane = 0; lane < 16; ++lane) {
                const int64_t e = g * 16 + lane;
                lo = std::min({lo, lk.left_byte[e], lk.right_byte[e]});
                hi = std::max({hi, lk.left_byte[e], lk.right_byte[e]});
            }
            const int64_t span = hi - lo + 1;
            uint8_t mode = span <= 16 ? 1 : (span <= 32 ? 2 : (span <= 48 ? 3 : 0));
            f.c3_mode[g] = mode;
            if (mode == 1) ++f.c3_perm1; else if (mode >= 2) ++f.c3_perm2; else ++f.c3_gather;
            f.c3_start[g] = static_cast<int32_t>(lo);
            const int64_t avail = f.row_floats - lo;
            f.c3_mask0[g] = lane_mask16(avail);
            f.c3_mask1[g] = mode >= 2 ? lane_mask16(avail - 16) : 0;
            f.c3_mask2[g] = mode == 3 ? lane_mask16(avail - 32) : 0;
            uint16_t step = 0;
            for (int lane = 0; lane < 16; ++lane) {
                const int64_t e = g * 16 + lane;
                const int64_t d = lk.right_byte[e] - lk.left_byte[e];
                if (d != 0 && d != 3) throw std::logic_error("C=3 path: right must be left or left + 3");
                if (d == 3) step = static_cast<uint16_t>(step | (1u << lane));
                f.c3_idx[g * 16 + lane] = static_cast<int32_t>(lk.left_byte[e] - lo);
            }
            f.c3_step[g] = step;
        }
        if (f.c3_perm1 + f.c3_perm2 == 0) f.path = 0;   // all-gather: use the generic kernel
    }
    return f;
}

AVX512_TARGET static inline __m512 bl_lerp(__m512 l, __m512 r, const float* wr_ptr) {
    const __m512 wr = _mm512_load_ps(wr_ptr);
    const __m512 wl = _mm512_sub_ps(_mm512_set1_ps(1.f), wr);
    return _mm512_add_ps(_mm512_mul_ps(l, wl), _mm512_mul_ps(r, wr));
}

AVX512_TARGET static inline void bl_store(float* dst, int64_t i, int64_t n, __m512 v) {
    if (i + 16 <= n) _mm512_storeu_ps(dst + i, v);
    else _mm512_mask_storeu_ps(dst + i, lane_mask16(n - i), v);
}

AVX512_TARGET static inline __m512 load_pair256(const float* a, const float* b) {
    const __m512d lo = _mm512_castpd256_pd512(_mm256_loadu_pd(reinterpret_cast<const double*>(a)));
    return _mm512_castpd_ps(_mm512_insertf64x4(lo, _mm256_loadu_pd(reinterpret_cast<const double*>(b)), 1));
}

// C=4: 4 output pixels (16 floats) per iteration, 4 x 256-bit loads.
AVX512_TARGET static void bl_c4_row(const float* src, float* dst, int64_t n,
                                    const BilinearXLookup& lk, const Fp32NhwcLookup& f) {
    const int32_t* off = f.c4_off.data();
    const uint16_t* edge = f.c4_edge.data();
    for (int64_t i = 0; i < n; i += 16) {
        const int64_t px = i >> 2;
        const __m512 a = load_pair256(src + off[px], src + off[px + 1]);     // [L0 R0 L1 R1]
        const __m512 b = load_pair256(src + off[px + 2], src + off[px + 3]); // [L2 R2 L3 R3]
        __m512 left = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(2, 0, 2, 0));
        const __m512 right = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(3, 1, 3, 1));
        left = _mm512_mask_blend_ps(static_cast<__mmask16>(edge[px >> 2]), left, right);
        bl_store(dst, i, n, bl_lerp(left, right, lk.weight_right.data() + i));
    }
}

// C=2: 8 output pixels (16 floats) per iteration.
// Pair load: the right pixel is left or left + 1, so one 128-bit load at the
// left pixel gives [L0 L1 R0 R1] (one qword per pixel side). 8 x 128-bit loads
// + 2 x vpermt2pd split left/right; clamped-edge pixels load one pixel earlier
// and take left from the high qword. W_in < 2: 8-lane qword gathers.
AVX512_TARGET static inline __m512d load4x128d(const float* s, const int32_t* o) {
    __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(s + o[0]));
    v = _mm512_insertf32x4(v, _mm_loadu_ps(s + o[1]), 1);   // AVX512F (no DQ needed)
    v = _mm512_insertf32x4(v, _mm_loadu_ps(s + o[2]), 2);
    return _mm512_castps_pd(_mm512_insertf32x4(v, _mm_loadu_ps(s + o[3]), 3));
}

AVX512_TARGET static void bl_c2_row(const float* src, float* dst, int64_t n,
                                    const BilinearXLookup& lk, const Fp32NhwcLookup& f) {
    if (!f.c2_off.empty()) {
        const __m512i even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        const __m512i odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        for (int64_t i = 0; i < n; i += 16) {
            const int64_t px = i >> 1;
            const __m512d a = load4x128d(src, f.c2_off.data() + px);       // [L R] p0..p3
            const __m512d b = load4x128d(src, f.c2_off.data() + px + 4);   // [L R] p4..p7
            const __m512d r = _mm512_permutex2var_pd(a, odd, b);
            const __m512d l = _mm512_mask_blend_pd(f.c2_edge[px >> 3], _mm512_permutex2var_pd(a, even, b), r);
            bl_store(dst, i, n, bl_lerp(_mm512_castpd_ps(l), _mm512_castpd_ps(r), lk.weight_right.data() + i));
        }
        return;
    }
    const double* base = reinterpret_cast<const double*>(src);
    for (int64_t i = 0; i < n; i += 16) {
        const int64_t px = i >> 1;
        const __m256i li = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.c2_left.data() + px));
        const __m256i ri = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.c2_right.data() + px));
        const __m512 left = _mm512_castpd_ps(_mm512_i32gather_pd(li, base, 8));
        const __m512 right = _mm512_castpd_ps(_mm512_i32gather_pd(ri, base, 8));
        bl_store(dst, i, n, bl_lerp(left, right, lk.weight_right.data() + i));
    }
}

// C=3: per 16-element chunk, contiguous window load + permute.
AVX512_TARGET static void bl_c3_row(const float* src, float* dst, int64_t n,
                                    const BilinearXLookup& lk, const Fp32NhwcLookup& f) {
    const __m512i three = _mm512_set1_epi32(3);
    for (int64_t i = 0, g = 0; i < n; i += 16, ++g) {
        __m512 left, right;
        const uint8_t mode = f.c3_mode[g];
        if (mode != 0) {
            const float* w = src + f.c3_start[g];
            const __m512i il = _mm512_load_si512(f.c3_idx.data() + g * 16);
            const __m512i ir = _mm512_mask_add_epi32(il, f.c3_step[g], il, three);
            const __m512 w0 = _mm512_maskz_loadu_ps(f.c3_mask0[g], w);
            if (mode == 1) {
                left = _mm512_permutexvar_ps(il, w0);
                right = _mm512_permutexvar_ps(ir, w0);
            } else {
                const __m512 w1 = _mm512_maskz_loadu_ps(f.c3_mask1[g], w + 16);
                left = _mm512_permutex2var_ps(w0, il, w1);
                right = _mm512_permutex2var_ps(w0, ir, w1);
                if (mode == 3) {   // indices 32..47 come from the third window
                    const __m512 w2 = _mm512_maskz_loadu_ps(f.c3_mask2[g], w + 32);
                    const __m512i k32 = _mm512_set1_epi32(32);
                    left = _mm512_mask_permutexvar_ps(left, _mm512_cmpge_epi32_mask(il, k32), il, w2);
                    right = _mm512_mask_permutexvar_ps(right, _mm512_cmpge_epi32_mask(ir, k32), ir, w2);
                }
            }
        } else {
            left = _mm512_i32gather_ps(_mm512_load_si512(lk.left_dword.data() + i), src, 4);
            right = _mm512_i32gather_ps(_mm512_load_si512(lk.right_dword.data() + i), src, 4);
        }
        bl_store(dst, i, n, bl_lerp(left, right, lk.weight_right.data() + i));
    }
}

AVX512_TARGET static void fp32_horizontal_row(const float* src, float* dst,
    int64_t n, const BilinearXLookup& lk, int channels, const Fp32NhwcLookup& fast) {
    switch (fast.path) {
        case 4: bl_c4_row(src, dst, n, lk, fast); return;
        case 3: bl_c3_row(src, dst, n, lk, fast); return;
        case 2: bl_c2_row(src, dst, n, lk, fast); return;
        default: break;
    }
    switch(channels) {
        case 2: fp32_horizontal_nhwc<2>(src,dst,n,lk);return;
        case 3: fp32_horizontal_nhwc<3>(src,dst,n,lk);return;
        case 4: fp32_horizontal_nhwc<4>(src,dst,n,lk);return;
        default: fp32_horizontal_nhwc<1>(src,dst,n,lk);return;
    }
}
// ============================================================================
// NHWC C=2 pair-gather path (v0.4.1)
// ============================================================================
//
// Per output pixel p: left source pixel l, right source pixel r in {l, l+1}.
//  - r == l + 1: gather 4 bytes at 2*l -> [L0 L1 R0 R1]; left = low word.
//  - r == l     (only at the clamped right edge, l = W_in-1 >= 3):
//                gather 4 bytes at 2*(l-1) -> [x x L0 L1]; left = right = high word.
// Every gather therefore ends at or before byte 2*W_in (the row end).
struct C2Lookup {
    int64_t blocks = 0;               // ceil(W_out / 16)
    AlignedVec<int32_t> offset;       // [blocks*16] byte offset of the 4-byte window
    AlignedVec<float> weight_right;   // [blocks*16] per output pixel
    AlignedVec<uint16_t> edge;        // [blocks] bit i set -> lane i is a clamped-edge pixel
};

C2Lookup build_c2_lookup(const BilinearXLookup& lookup, int64_t width_in, int64_t width_out) {
    C2Lookup lk;
    lk.blocks = (width_out + 15) / 16;
    const int64_t padded = lk.blocks * 16;
    lk.offset.assign(static_cast<size_t>(padded), 0);
    lk.weight_right.assign(static_cast<size_t>(padded), 0.0f);
    lk.edge.assign(static_cast<size_t>(lk.blocks), 0);
    for (int64_t p = 0; p < padded; ++p) {
        const int64_t q = std::min(p, width_out - 1);   // pad with the last valid pixel
        const int64_t left = lookup.left_byte[q * 2] / 2;
        const int64_t right = lookup.right_byte[q * 2] / 2;
        if (right == left + 1) {
            lk.offset[p] = static_cast<int32_t>(left * 2);
        } else if (right == left && left >= 1) {
            lk.offset[p] = static_cast<int32_t>((left - 1) * 2);
            lk.edge[p / 16] = static_cast<uint16_t>(lk.edge[p / 16] | (1u << (p % 16)));
        } else {
            throw std::logic_error("C=2 path: right pixel must be left or left + 1");
        }
        if (lk.offset[p] + 4 > width_in * 2) {
            throw std::logic_error("C=2 path: gather window exceeds the input row");
        }
        // Both channels of a pixel share the same x weight.
        if (std::bit_cast<uint32_t>(lookup.weight_right[q * 2]) !=
            std::bit_cast<uint32_t>(lookup.weight_right[q * 2 + 1])) {
            throw std::logic_error("C=2 path: channel weights differ");
        }
        lk.weight_right[p] = lookup.weight_right[q * 2];
    }
    return lk;
}

// Horizontal pass for one NHWC C=2 row: 16 output pixels (32 floats) per
// iteration. Writes whole 32-float blocks; the row-cache stride covers them.
AVX512_TARGET static void c2_horizontal_row(const uint8_t* row, float* output, const C2Lookup& lk) {
    const __m512i byte_mask = _mm512_set1_epi32(0xFF);
    const __m512 one = _mm512_set1_ps(1.0f);
    // interleave planar ch0 / ch1 (16 pixels each) -> [p0c0 p0c1 p1c0 p1c1 ...]
    const __m512i lo_index = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i hi_index = _mm512_add_epi32(lo_index, _mm512_set1_epi32(8));
    const int32_t* offset = lk.offset.data();
    const float* weights = lk.weight_right.data();
    const uint16_t* edge = lk.edge.data();
    for (int64_t block = 0; block < lk.blocks; ++block) {
        const __m512i window = _mm512_i32gather_epi32(
            _mm512_load_si512(offset + block * 16), row, 1);          // [L0 L1 R0 R1] per lane
        const __m512i left_word = _mm512_mask_srli_epi32(
            window, static_cast<__mmask16>(edge[block]), window, 16); // edge lanes: high word
        const __m512 left0 = _mm512_cvtepi32_ps(_mm512_and_si512(left_word, byte_mask));
        const __m512 left1 = _mm512_cvtepi32_ps(
            _mm512_and_si512(_mm512_srli_epi32(left_word, 8), byte_mask));
        const __m512 right0 = _mm512_cvtepi32_ps(
            _mm512_and_si512(_mm512_srli_epi32(window, 16), byte_mask));
        const __m512 right1 = _mm512_cvtepi32_ps(_mm512_srli_epi32(window, 24));
        const __m512 wr = _mm512_load_ps(weights + block * 16);
        const __m512 wl = _mm512_sub_ps(one, wr);
        const __m512 h0 = _mm512_add_ps(_mm512_mul_ps(left0, wl), _mm512_mul_ps(right0, wr));
        const __m512 h1 = _mm512_add_ps(_mm512_mul_ps(left1, wl), _mm512_mul_ps(right1, wr));
        float* out = output + block * 32;
        _mm512_store_ps(out, _mm512_permutex2var_ps(h0, lo_index, h1));
        _mm512_store_ps(out + 16, _mm512_permutex2var_ps(h0, hi_index, h1));
    }
}

// Vertical pass. Pack64 = true: 64 outputs per iteration, one 64-byte store.
template <bool Pack64>
AVX512_TARGET void bilinear_vertical_row(
    const float* row0,
    const float* row1,
    float* output,
    int64_t row_work,
    float weight_top,
    float weight_bottom) {
    const __m512 wt = _mm512_set1_ps(weight_top);
    const __m512 wb = _mm512_set1_ps(weight_bottom);
    int64_t base = 0;
    if constexpr (Pack64) {
        for (; base + 64 <= row_work; base += 64) {
            __m512 v[4];
            for (int k = 0; k < 4; ++k) {
                v[k] = _mm512_add_ps(
                    _mm512_mul_ps(_mm512_load_ps(row0 + base + k * 16), wt),
                    _mm512_mul_ps(_mm512_load_ps(row1 + base + k * 16), wb));
            }
            for (int k = 0; k < 4; ++k) _mm512_storeu_ps(output + base + k*16, v[k]);
        }
    }
    for (; base < row_work; base += 16) {
        const int count = static_cast<int>(std::min<int64_t>(16, row_work - base));
        const __mmask16 mask = static_cast<__mmask16>(_bzhi_u32(0xFFFFu, static_cast<unsigned>(count)));
        const __m512 top = _mm512_maskz_load_ps(mask, row0 + base);
        const __m512 bottom = _mm512_maskz_load_ps(mask, row1 + base);
        const __m512 result = _mm512_add_ps(_mm512_mul_ps(top, wt), _mm512_mul_ps(bottom, wb));
        _mm512_mask_storeu_ps(output + base, mask, result);
    }
}

// rgb_path selects the NHWC specialised paths:
//   CACHED          : C=3 VBMI block path (with SPLIT8), C=2 pair-gather path
//   CACHED_NOSPLIT  : as CACHED but without SPLIT8 (A/B only)
//   LEGACY          : generic per-element gather path for every C
enum RgbPath : int { RGB_PATH_LEGACY = 0, RGB_PATH_CACHED = 1, RGB_PATH_CACHED_NOSPLIT = 2 };
enum RgbBlockMode : uint8_t {
    RGB_BLOCK_PERMB = 0,
    RGB_BLOCK_PERMT2B = 1,
    RGB_BLOCK_SPLIT8 = 2,
    RGB_BLOCK_GATHER = 3
};

// Per-block hot data: 5 cache lines.
struct alignas(64) RgbBlock {
    union {
        uint8_t index_left[128];
        int32_t gather_left[16];
    };
    float weight_right[48];
};
static_assert(sizeof(RgbBlock) == 320, "RgbBlock must stay 5 cache lines");

// Per-block metadata, 32 B (two blocks per cache line).
struct alignas(32) RgbBlockMeta {
    uint64_t step = 0;
    int32_t window_byte[2] = {0, 0};
    uint8_t mode = RGB_BLOCK_GATHER;
    uint8_t window_two[2] = {0, 0};
};
static_assert(sizeof(RgbBlockMeta) == 32, "two metadata records per cache line");

struct RgbBlockLookup {
    int64_t blocks = 0;
    int64_t row_bytes = 0;
    int64_t row_work = 0;
    int64_t max_gather_end = 0;
    AlignedVec<RgbBlock> block;
    AlignedVec<RgbBlockMeta> meta;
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
    blocks.block.resize(static_cast<size_t>(blocks.blocks));
    blocks.meta.assign(static_cast<size_t>(blocks.blocks), RgbBlockMeta{});
    std::memset(static_cast<void*>(blocks.block.data()), 0, blocks.block.size() * sizeof(RgbBlock));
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
        RgbBlockMeta& meta = blocks.meta[static_cast<size_t>(block)];
        const int64_t first_pixel = block * 16;
        const int pixel_count = static_cast<int>(std::min<int64_t>(16, width_out - first_pixel));
        int64_t start, end;
        const int64_t span = window(first_pixel, pixel_count, start, end);
        int64_t half_start[2] = {start, start};
        int64_t half_span[2] = {0, 0};
        const int half_count[2] = {std::min(pixel_count, 8), std::max(pixel_count - 8, 0)};
        for (int half = 0; half < 2; ++half) {
            if (half_count[half] > 0) {
                int64_t half_end;
                half_span[half] = window(first_pixel + half * 8, half_count[half], half_start[half], half_end);
            } else {
                half_start[half] = half_start[0];
                half_span[half] = half_span[0];
            }
        }
        uint8_t mode = RGB_BLOCK_GATHER;
        if (span <= 64) mode = RGB_BLOCK_PERMB;
        else if (span <= 128) mode = RGB_BLOCK_PERMT2B;
        else if (allow_split8 && half_span[0] <= 128 && half_span[1] <= 128) mode = RGB_BLOCK_SPLIT8;
        meta.mode = mode;
        if (mode == RGB_BLOCK_PERMB) ++blocks.count_permb;
        else if (mode == RGB_BLOCK_PERMT2B) ++blocks.count_permt2b;
        else if (mode == RGB_BLOCK_SPLIT8) ++blocks.count_split8;
        else ++blocks.count_gather;
        if (mode == RGB_BLOCK_SPLIT8) {
            for (int half = 0; half < 2; ++half) {
                meta.window_byte[half] = static_cast<int32_t>(half_start[half] * 3);
                meta.window_two[half] = half_span[half] > 64;
            }
        } else {
            meta.window_byte[0] = static_cast<int32_t>(start * 3);
            meta.window_two[0] = span > 64;
        }
        uint64_t step = 0;
        for (int lane = 0; lane < 16; ++lane) {
            const int64_t pixel = first_pixel + std::min(lane, pixel_count - 1);
            const int64_t left = left_pixel(pixel);
            const int64_t right = right_pixel(pixel);
            if (right - left != 0 && right - left != 1) {
                throw std::logic_error("bilinear right pixel must be left or left + 1");
            }
            if (mode == RGB_BLOCK_GATHER) {
                blk.gather_left[lane] = static_cast<int32_t>(left * 3);
                if (right != left) step |= uint64_t{1} << lane;
            }
            blocks.max_gather_end = std::max<int64_t>(blocks.max_gather_end, std::max(left, right) * 3 + 4);
        }
        for (int byte = 0; byte < 3 * pixel_count; ++byte) {
            const int64_t pixel = first_pixel + byte / 3;
            const int channel = byte % 3;
            if (mode != RGB_BLOCK_GATHER) {
                const int half = mode == RGB_BLOCK_SPLIT8 ? byte / 24 : 0;
                const int64_t base = mode == RGB_BLOCK_SPLIT8 ? half_start[half] : start;
                blk.index_left[static_cast<size_t>(half) * 64 + byte] =
                    static_cast<uint8_t>((left_pixel(pixel) - base) * 3 + channel);
                if (right_pixel(pixel) != left_pixel(pixel)) step |= uint64_t{1} << byte;
            }
            blk.weight_right[byte] = lookup.weight_right[pixel * 3 + channel];
        }
        meta.step = step;
    }
    return blocks;
}

AVX512_VBMI_TARGET static inline void rgb_load_window(
    const uint8_t* row, int64_t row_bytes, int64_t start, bool load_second,
    __m512i& first, __m512i& second) {
    const int64_t available = row_bytes - start;
    const __mmask64 first_mask = available >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, available);
    first = _mm512_maskz_loadu_epi8(first_mask, row + start);
    second = _mm512_setzero_si512();
    if (load_second && available > 64) {
        const int64_t second_available = available - 64;
        const __mmask64 second_mask = second_available >= 64
            ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, second_available);
        second = _mm512_maskz_loadu_epi8(second_mask, row + start + 64);
    }
}

// Produce 48 interleaved left bytes and 48 right bytes (bytes 48..63 unused).
AVX512_VBMI_TARGET static inline void rgb_load_block(
    const uint8_t* row, const RgbBlockLookup& blocks, const RgbBlock& blk,
    const RgbBlockMeta& meta, bool gather_safe, __m512i& left, __m512i& right) {
    const uint8_t mode = meta.mode;
    const __m512i three = _mm512_set1_epi8(3);
    const __mmask64 step = meta.step;
    if (mode == RGB_BLOCK_PERMB || mode == RGB_BLOCK_PERMT2B) {
        __m512i first, second;
        rgb_load_window(row, blocks.row_bytes, meta.window_byte[0], mode == RGB_BLOCK_PERMT2B, first, second);
        const __m512i il = _mm512_load_si512(blk.index_left);
        const __m512i ir = _mm512_mask_add_epi8(il, step, il, three);
        if (mode == RGB_BLOCK_PERMB) {
            left = _mm512_permutexvar_epi8(il, first);
            right = _mm512_permutexvar_epi8(ir, first);
        } else {
            left = _mm512_permutex2var_epi8(first, il, second);
            right = _mm512_permutex2var_epi8(first, ir, second);
        }
        return;
    }
    if (mode == RGB_BLOCK_SPLIT8) {
        constexpr __mmask64 first_half = (__mmask64{1} << 24) - 1;
        constexpr __mmask64 second_half = ((__mmask64{1} << 48) - 1) & ~first_half;
        __m512i a0, a1, b0, b1;
        rgb_load_window(row, blocks.row_bytes, meta.window_byte[0], meta.window_two[0], a0, a1);
        rgb_load_window(row, blocks.row_bytes, meta.window_byte[1], meta.window_two[1], b0, b1);
        const __m512i il0 = _mm512_load_si512(blk.index_left);
        const __m512i il1 = _mm512_load_si512(blk.index_left + 64);
        const __m512i ir0 = _mm512_mask_add_epi8(il0, step, il0, three);
        const __m512i ir1 = _mm512_mask_add_epi8(il1, step, il1, three);
        left = _mm512_or_si512(
            _mm512_maskz_permutex2var_epi8(first_half, a0, il0, a1),
            _mm512_maskz_permutex2var_epi8(second_half, b0, il1, b1));
        right = _mm512_or_si512(
            _mm512_maskz_permutex2var_epi8(first_half, a0, ir0, a1),
            _mm512_maskz_permutex2var_epi8(second_half, b0, ir1, b1));
        return;
    }
    const __m512i compact = _mm512_set_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        62, 61, 60, 58, 57, 56, 54, 53, 52, 50, 49, 48, 46, 45, 44, 42,
        41, 40, 38, 37, 36, 34, 33, 32, 30, 29, 28, 26, 25, 24, 22, 21,
        20, 18, 17, 16, 14, 13, 12, 10, 9, 8, 6, 5, 4, 2, 1, 0);
    const __mmask16 step16 = static_cast<__mmask16>(meta.step);
    __m512i gathered_left, gathered_right;
    if (gather_safe) {
        const __m512i left_offsets = _mm512_load_si512(blk.gather_left);
        const __m512i right_offsets = _mm512_mask_add_epi32(
            left_offsets, step16, left_offsets, _mm512_set1_epi32(3));
        gathered_left = _mm512_i32gather_epi32(left_offsets, row, 1);
        gathered_right = _mm512_mask_i32gather_epi32(gathered_left, step16, right_offsets, row, 1);
    } else {
        alignas(64) uint8_t left_bytes[64] = {}, right_bytes[64] = {};
        for (int lane = 0; lane < 16; ++lane) {
            const int32_t left_offset = blk.gather_left[lane];
            const int32_t right_offset = left_offset + (((step16 >> lane) & 1) ? 3 : 0);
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

// Widen bytes [16*Lane, 16*Lane+16) of v to 16 floats.
template <int Lane, bool Spread>
AVX512_VBMI_TARGET static inline __m512 rgb_widen16(__m512i v) {
    if constexpr (Lane == 0) {
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(v)));
    } else if constexpr (Spread) {
        const __m512i spread = _mm512_add_epi32(
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            _mm512_set1_epi32(16 * Lane));
        return _mm512_cvtepi32_ps(
            _mm512_maskz_permutexvar_epi8(__mmask64{0x1111111111111111ULL}, spread, v));
    } else {
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, Lane)));
    }
}

template <int Lane, bool Spread>
AVX512_VBMI_TARGET static inline __m512 rgb_horizontal16(
    __m512i left, __m512i right, const float* weight_right) {
    const __m512 wr = _mm512_load_ps(weight_right + Lane * 16);
    return _mm512_add_ps(
        _mm512_mul_ps(rgb_widen16<Lane, Spread>(left), _mm512_sub_ps(_mm512_set1_ps(1.0f), wr)),
        _mm512_mul_ps(rgb_widen16<Lane, Spread>(right), wr));
}

template <bool Spread>
AVX512_VBMI_TARGET static void rgb_horizontal_row(
    const uint8_t* row, float* output, const RgbBlockLookup& blocks, bool gather_safe) {
    const RgbBlock* blk = blocks.block.data();
    const RgbBlockMeta* meta = blocks.meta.data();
    for (int64_t block = 0; block < blocks.blocks; ++block) {
        if (block + 1 < blocks.blocks) {
            _mm_prefetch(reinterpret_cast<const char*>(row + meta[block + 1].window_byte[0]), _MM_HINT_T0);
        }
        __m512i left, right;
        rgb_load_block(row, blocks, blk[block], meta[block], gather_safe, left, right);
        float* out = output + block * 48;
        _mm512_store_ps(out, rgb_horizontal16<0, Spread>(left, right, blk[block].weight_right));
        _mm512_store_ps(out + 16, rgb_horizontal16<1, Spread>(left, right, blk[block].weight_right));
        _mm512_store_ps(out + 32, rgb_horizontal16<2, Spread>(left, right, blk[block].weight_right));
    }
}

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

struct ResizePlan {
    ResizeKey key;
    int64_t channels = 0;
    int64_t h_out = 0;
    int64_t row_work = 0;
    int64_t row_stride = 0;       // floats between cache0 and cache1
    int64_t plane_in_bytes = 0;
    int64_t plane_out_work = 0;
    bool channels_last = false;
    bool use_cached_rgb = false;  // NHWC C=3 VBMI block path
    bool use_c2 = false;          // NHWC C=2 pair-gather path
    BilinearXLookup x_lookup;
    RgbBlockLookup rgb_lookup;
    C2Lookup c2_lookup;
    Fp32NhwcLookup fast;          // FP32 NHWC C=2/3/4 fast paths
    std::vector<int64_t> top_off;
    std::vector<int64_t> bottom_off;
    std::vector<float> weight_top;
    std::vector<float> weight_bottom;
};

// Floats between the two cached rows. Covers `cols` (whole blocks written by
// the specialised horizontal passes), is a multiple of 16 floats (64 B), and is
// never a multiple of 1024 floats (4 KB), so cache0/cache1 never 4K-alias.
int64_t compute_row_stride(int64_t cols) {
    int64_t stride = (cols + 15) / 16 * 16 + 16;
    if (stride % 1024 == 0) stride += 16;
    return stride;
}

ResizePlan build_resize_plan(
    const ResizeKey& key, int64_t height_in, int64_t width_in, double scale_h, double scale_w,
    float scale_h_f, float scale_w_f) {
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
    const bool rgba_pixels = false; // FP32 generic per-element lookup
    const int64_t lookup_work = rgba_pixels ? width_out : plan.row_work;
    const int64_t padded_work = ((lookup_work + 15) / 16) * 16;
    plan.x_lookup = BilinearXLookup{
        std::vector<int64_t>(padded_work), std::vector<int64_t>(padded_work),
        AlignedVec<int32_t>(padded_work), AlignedVec<int32_t>(padded_work),
        AlignedVec<int32_t>(padded_work), AlignedVec<int32_t>(padded_work),
        AlignedVec<float>(padded_work), 0, rgba_pixels};
    for (int64_t work = 0; work < padded_work; ++work) {
        const int64_t valid_work = std::min(work, lookup_work - 1);
        const int64_t x = rgba_pixels ? valid_work : (channels_last ? valid_work / channels : valid_work);
        const int64_t channel = channels_last && !rgba_pixels ? valid_work % channels : 0;
        // torch float pipeline: area_pixel_compute_source_index<float> with the
        // linear-mode negative clamp; float source/floor gives bit-exact weights.
        const float source = align_corners
            ? static_cast<float>(x) * scale_w_f
            : std::max((static_cast<float>(x) + 0.5f) * scale_w_f - 0.5f, 0.0f);
        const float floor_source = std::floor(source);
        const int64_t left = std::clamp(static_cast<int64_t>(floor_source), int64_t{0}, width_in - 1);
        const int64_t right = std::min(left + 1, width_in - 1);
        const int64_t left_byte = channels_last ? left * channels + channel : left;
        const int64_t right_byte = channels_last ? right * channels + channel : right;
        const float weight_right = source - floor_source;
        plan.x_lookup.left_byte[work] = left_byte;
        plan.x_lookup.right_byte[work] = right_byte;
        plan.x_lookup.left_dword[work] = static_cast<int32_t>(left_byte);
        plan.x_lookup.right_dword[work] = static_cast<int32_t>(right_byte);
        plan.x_lookup.left_shift[work] = static_cast<int32_t>((left_byte % 4) * 8);
        plan.x_lookup.right_shift[work] = static_cast<int32_t>((right_byte % 4) * 8);
        plan.x_lookup.weight_right[work] = weight_right;
        const int64_t gather_end = std::max(left_byte, right_byte) + 1;
        plan.x_lookup.max_gather_end = std::max(plan.x_lookup.max_gather_end, gather_end);
    }
    plan.use_cached_rgb = false && channels_last && channels == 3 &&
        rgb_path != RGB_PATH_LEGACY && avx512_resize::has_avx512vbmi();
    plan.use_c2 = false && channels_last && channels == 2 && rgb_path != RGB_PATH_LEGACY;
    int64_t cols = plan.row_work;
    if (plan.use_cached_rgb) {
        plan.rgb_lookup = build_rgb_block_lookup(
            plan.x_lookup, width_in, width_out, rgb_path != RGB_PATH_CACHED_NOSPLIT);
        cols = std::max(cols, plan.rgb_lookup.blocks * 48);
    }
    if (plan.use_c2) {
        plan.c2_lookup = build_c2_lookup(plan.x_lookup, width_in, width_out);
        cols = std::max(cols, plan.c2_lookup.blocks * 32);
    }
    if (channels_last && rgb_path != RGB_PATH_LEGACY && channels >= 2 && channels <= 4) {
        plan.fast = build_fp32_nhwc_lookup(plan.x_lookup, channels, width_in, width_out, padded_work);
    }
    plan.row_stride = compute_row_stride(cols);
    const int64_t input_row_bytes = width_in * (channels_last ? channels : 1);
    plan.plane_in_bytes = height_in * input_row_bytes;
    plan.plane_out_work = height_out * plan.row_work;
    plan.top_off.resize(static_cast<size_t>(height_out));
    plan.bottom_off.resize(static_cast<size_t>(height_out));
    plan.weight_top.resize(static_cast<size_t>(height_out));
    plan.weight_bottom.resize(static_cast<size_t>(height_out));
    for (int64_t y = 0; y < height_out; ++y) {
        const float source = align_corners
            ? static_cast<float>(y) * scale_h_f
            : std::max((static_cast<float>(y) + 0.5f) * scale_h_f - 0.5f, 0.0f);
        const float floor_source = std::floor(source);
        const int64_t top = std::clamp(static_cast<int64_t>(floor_source), int64_t{0}, height_in - 1);
        const int64_t bottom = std::min(top + 1, height_in - 1);
        const float bottom_weight = source - floor_source;
        plan.top_off[y] = top * input_row_bytes;
        plan.bottom_off[y] = bottom * input_row_bytes;
        plan.weight_top[y] = 1.0f - bottom_weight;
        plan.weight_bottom[y] = bottom_weight;
    }
    return plan;
}

std::shared_ptr<const ResizePlan> get_resize_plan(
    const ResizeKey& key, int64_t height_in, int64_t width_in, double scale_h, double scale_w,
    float scale_h_f, float scale_w_f) {
    constexpr size_t kLruSize = 8;
    static thread_local std::array<std::shared_ptr<const ResizePlan>, kLruSize> lru{};
    size_t hit = kLruSize;
    for (size_t i = 0; i < kLruSize; ++i) {
        if (lru[i] && lru[i]->key == key) { hit = i; break; }
    }
    if (hit != 0) {
        std::shared_ptr<const ResizePlan> plan = hit < kLruSize
            ? lru[hit]
            : std::make_shared<const ResizePlan>(build_resize_plan(
                  key, height_in, width_in, scale_h, scale_w, scale_h_f, scale_w_f));
        for (size_t i = std::min(hit, kLruSize - 1); i > 0; --i) lru[i] = std::move(lru[i - 1]);
        lru[0] = std::move(plan);
    }
    return lru[0];
}

template <bool Spread, bool Pack64>
void bilinear_resize_kernel_impl(
    const ResizePlan& plan, const float* input, float* output, int64_t batches, bool channels_last) {
    const int64_t row_work = plan.row_work;
    const int64_t height_out = plan.h_out;
    const int64_t stream_count = channels_last ? batches : batches * plan.channels;
    const int64_t row_count = stream_count * height_out;
    const int64_t total_input_bytes = stream_count * plan.plane_in_bytes;
    const int64_t max_gather_end = plan.use_cached_rgb
        ? plan.rgb_lookup.max_gather_end : plan.x_lookup.max_gather_end;
    const int64_t row_stride = plan.row_stride;

    #pragma omp parallel if (row_count > 8)
    {
        const int thread_id = omp_get_thread_num();
        const int thread_count = omp_get_num_threads();
        const int64_t begin = row_count * thread_id / thread_count;
        const int64_t end = row_count * (thread_id + 1) / thread_count;
        static thread_local ThreadRowCache row_cache;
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
        int64_t cache_key0 = -1;
        int64_t cache_key1 = -1;
        auto ensure_row = [&](int64_t input_offset, int64_t preserve_key, bool gather_safe) {
            if (cache_key0 == input_offset) return 0;
            if (cache_key1 == input_offset) return 1;
            const int slot = cache_key0 != preserve_key ? 0 : 1;
            float* cache = slot == 0 ? cache0 : cache1;
              fp32_horizontal_row(input + input_offset, cache, row_work, plan.x_lookup, channels_last ? static_cast<int>(plan.channels) : 1, plan.fast);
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
            const int slot_top = ensure_row(in0, in1, in0 + max_gather_end <= total_input_bytes);
            const int slot_bottom = in0 == in1
                ? slot_top
                : ensure_row(in1, in0, in1 + max_gather_end <= total_input_bytes);
            bilinear_vertical_row<Pack64>(
                slot_top == 0 ? cache0 : cache1, slot_bottom == 0 ? cache0 : cache1,
                output + out, row_work, plan.weight_top[y], plan.weight_bottom[y]);
        }
    }
}

void bilinear_resize_kernel(
    const ResizePlan& plan, const float* input, float* output, int64_t batches, bool channels_last) {
    const int flags = g_opt_flags.load(std::memory_order_relaxed);
    const bool spread = (flags & OPT_SPREAD_VPERMB) != 0;
    const bool pack = (flags & OPT_VERTICAL_PACK64) != 0;
    if (spread && pack) bilinear_resize_kernel_impl<true, true>(plan, input, output, batches, channels_last);
    else if (spread) bilinear_resize_kernel_impl<true, false>(plan, input, output, batches, channels_last);
    else if (pack) bilinear_resize_kernel_impl<false, true>(plan, input, output, batches, channels_last);
    else bilinear_resize_kernel_impl<false, false>(plan, input, output, batches, channels_last);
}

#ifndef AVX512_BILINEAR_STANDALONE_TEST

int parse_rgb_path(const std::string& path) {
    if (path == "cached") return RGB_PATH_CACHED;
    if (path == "cached_nosplit") return RGB_PATH_CACHED_NOSPLIT;
    if (path == "legacy") return RGB_PATH_LEGACY;
    throw std::invalid_argument("rgb_path must be 'cached', 'cached_nosplit', or 'legacy'");
}

torch::Tensor avx512_bilinear_resize(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    int rgb_path) {
    if (!avx512_resize::has_avx512bw()) {
        throw std::runtime_error(
            "AVX512BW is not available on this CPU or OS. "
            "This extension requires AVX-512BW hardware support and OS support for AVX-512 state saving. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(output_size.size() == 2, "Output size must be 2D (H, W)");
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    int64_t H_out = output_size[0];
    int64_t W_out = output_size[1];
    TORCH_CHECK(H_in > 0 && W_in > 0 && H_out > 0 && W_out > 0,
                "Input and output spatial dimensions must be positive");
    bool both_axes = (H_in != H_out) && (W_in != W_out);
    if (!both_axes) {
        throw std::runtime_error(
            "AVX512BW optimization requires both spatial axes to be resized. "
            "Falling back to PyTorch's default implementation.");
    }
    if (C < 1 || C > 4) {
        throw std::runtime_error(
            "AVX512BW optimization supports 1-4 channels. "
            "Falling back to PyTorch's default implementation.");
    }
    bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);
    if (is_channels_last) {
        if (C < 2 || C > 4) {
            throw std::runtime_error(
                "Channels-last layout requires 2-4 channels. "
                "Falling back to PyTorch's default implementation.");
        }
        if (C * W_in < 8) {
            throw std::runtime_error(
                "Channels-last layout requires width * channels >= 8. "
                "Falling back to PyTorch's default implementation.");
        }
    } else {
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
    TORCH_CHECK(W_in * C <= std::numeric_limits<int32_t>::max() - 64,
                "Input row too wide for 32-bit gather indices");
    torch::Tensor output;
    if (is_channels_last) {
        output = torch::empty({N, C, H_out, W_out}, input.options(), torch::MemoryFormat::ChannelsLast);
    } else {
        output = torch::empty({N, C, H_out, W_out}, input.options());
    }
    const double scale_h = avx512_resize::compute_scale(H_in, H_out, align_corners, scales_h);
    const double scale_w = avx512_resize::compute_scale(W_in, W_out, align_corners, scales_w);
    // torch float-path scale (float division); the double values above are
    // kept only for the plan-cache key.
    const float scale_h_f = avx512_resize::torch_scale_f32(H_in, H_out, align_corners, scales_h);
    const float scale_w_f = avx512_resize::torch_scale_f32(W_in, W_out, align_corners, scales_w);
    const ResizeKey key{
        C, H_in, W_in, H_out, W_out,
        std::bit_cast<uint64_t>(scale_h), std::bit_cast<uint64_t>(scale_w),
        static_cast<uint8_t>(is_channels_last), static_cast<uint8_t>(align_corners),
        static_cast<uint8_t>(rgb_path)};
    const std::shared_ptr<const ResizePlan> plan =
        get_resize_plan(key, H_in, W_in, scale_h, scale_w, scale_h_f, scale_w_f);
    bilinear_resize_kernel(*plan, input.data_ptr<float>(), output.data_ptr<float>(), N, is_channels_last);
    return output;
}

torch::Tensor avx512_bilinear_resize_py(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners = false,
    std::optional<double> scales_h = std::nullopt,
    std::optional<double> scales_w = std::nullopt,
    const std::string& rgb_path = "cached") {
    return avx512_bilinear_resize(input, output_size, align_corners, scales_h, scales_w,
                                  parse_rgb_path(rgb_path));
}

bool check_avx512bw() { return avx512_resize::has_avx512bw(); }

void set_opt_flags(int flags) { g_opt_flags.store(flags & OPT_ALL, std::memory_order_relaxed); }
int get_opt_flags() { return g_opt_flags.load(std::memory_order_relaxed); }

std::string get_version() { return "0.6.0-fp32-nhwc"; }

std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bilinear) v0.6.0-fp32\n";
    info += "AVX-512BW kernels: target-attributed and runtime-dispatched\n";
#if defined(__GNUC__)
    info += "Compiler: GCC " + std::to_string(__GNUC__) + "." +
            std::to_string(__GNUC_MINOR__) + "." + std::to_string(__GNUC_PATCHLEVEL__) + "\n";
#endif
    return info;
}

#endif  // AVX512_BILINEAR_STANDALONE_TEST

}  // namespace

#ifndef AVX512_BILINEAR_STANDALONE_TEST
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "PyTorch Resize AVX-512 Extension: Bilinear kernel";
    m.def("resize", &avx512_bilinear_resize_py,
          "AVX-512BW optimized bilinear resize for float32 tensors",
          py::arg("input"), py::arg("output_size"), py::arg("align_corners") = false,
          py::arg("scales_h") = py::none(), py::arg("scales_w") = py::none(),
          py::arg("rgb_path") = "cached");
    m.def("set_opt_flags", &set_opt_flags,
          "A/B switches: bit0 = VPERMB widening, bit1 = 64-wide vertical store (default 3)",
          py::arg("flags"));
    m.def("get_opt_flags", &get_opt_flags, "Current optimization flags");
    m.def("has_avx512bw", &check_avx512bw, "Check if AVX-512BW is available at runtime");
    m.def("get_version", &get_version, "Get extension version");
    m.def("get_build_info", &get_build_info, "Get build information");
}
#endif

#ifdef AVX512_BILINEAR_STANDALONE_TEST
// Entry point for the standalone test harness.
void v8_run(const float* in, float* out, int64_t N, int64_t C, int64_t Hi, int64_t Wi,
            int64_t Ho, int64_t Wo, bool cl, bool ac, int rgb_path, int flags) {
    g_opt_flags.store(flags);
    const double sh = avx512_resize::compute_scale(Hi, Ho, ac, std::nullopt);
    const double sw = avx512_resize::compute_scale(Wi, Wo, ac, std::nullopt);
    const ResizeKey key{C, Hi, Wi, Ho, Wo, std::bit_cast<uint64_t>(sh), std::bit_cast<uint64_t>(sw),
                        (uint8_t)cl, (uint8_t)ac, (uint8_t)rgb_path};
    auto plan = get_resize_plan(key, Hi, Wi, sh, sw,
        avx512_resize::torch_scale_f32(Hi,Ho,ac), avx512_resize::torch_scale_f32(Wi,Wo,ac));
    bilinear_resize_kernel(*plan, in, out, N, cl);
}
#endif
