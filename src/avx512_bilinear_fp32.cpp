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
 * - NHWC C=2/3/4: FP32 fast horizontal paths with precomputed element offsets
 * - Runtime CPU detection; the Python wrapper throws when not applicable so the
 *   caller can fall back to PyTorch.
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
#include "avx512_auto_config.h"
#include <array>
#include <atomic>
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

// Plan item: Horizontal/Vertical fusion for low row-reuse geometry.
// -1 auto (decide from the plan's shared-row fraction), 0 never, 1 always.
std::atomic<int> g_fusion_opt{-1};

// Plan item: Work-aware OpenMP Scheduling. Fork-width cap in output bytes per
// thread; -1 = legacy full-pool fork, 0 = always the whole pool.
std::atomic<int64_t> g_min_work_per_thread{-1};

// Per-call auto-configure master switch (rules in avx512_auto_config.h).
// Any explicit set_opt_flags call (e.g. from the tuning harness) disables it
// so pinned values are kept.
std::atomic<bool> g_auto_config_enabled{true};
void set_auto_config_enabled(bool enabled) {
    g_auto_config_enabled.store(enabled, std::memory_order_relaxed);
}

// 64B-aligned plan lookup vectors (avx512_resize_common.h).
using avx512_resize::AlignedVec;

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
    AlignedVec<float> weight_right;
};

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
        // The entry checks guarantee W_in >= 4 for channels-last C=2, so the
        // pair-load variant is always available (no gather fallback).
        f.path = 2;
        f.c2_off.assign(static_cast<size_t>(padded_px), 0);
        f.c2_edge.assign(static_cast<size_t>(padded_px / 8 + 1), 0);
        for (int64_t p = 0; p < padded_px; ++p) {
            const int64_t e = std::min(p * 2, padded_work - 2);
            const int64_t l = left_px(e), r = right_px(e);
            if (r == l + 1) f.c2_off[p] = static_cast<int32_t>(l * 2);
            else if (r == l && l >= 1) {
                f.c2_off[p] = static_cast<int32_t>((l - 1) * 2);
                f.c2_edge[p / 8] = static_cast<uint8_t>(f.c2_edge[p / 8] | (1u << (p % 8)));
            } else throw std::logic_error("C=2 path: right pixel must be left or left + 1");
            if (f.c2_off[p] + 4 > f.row_floats) throw std::logic_error("C=2 window exceeds row");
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

// rgb_path selects the NHWC fast horizontal paths (C=2/3/4):
//   CACHED / CACHED_NOSPLIT : use the FP32 NHWC fast lookups
//   LEGACY                  : generic per-element gather for every C
enum RgbPath : int { RGB_PATH_LEGACY = 0, RGB_PATH_CACHED = 1, RGB_PATH_CACHED_NOSPLIT = 2 };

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
    BilinearXLookup x_lookup;
    Fp32NhwcLookup fast;          // FP32 NHWC C=2/3/4 fast paths
    std::vector<int64_t> top_off;
    std::vector<int64_t> bottom_off;
    std::vector<float> weight_top;
    std::vector<float> weight_bottom;
    float v_shared = 0.0f;   // fraction of vertical tap rows shared between
                             // consecutive output rows (high = row cache wins)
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
    const int64_t padded_work = ((plan.row_work + 15) / 16) * 16;
    plan.x_lookup = BilinearXLookup{
        std::vector<int64_t>(padded_work), std::vector<int64_t>(padded_work),
        AlignedVec<int32_t>(padded_work), AlignedVec<int32_t>(padded_work),
        AlignedVec<float>(padded_work)};
    for (int64_t work = 0; work < padded_work; ++work) {
        const int64_t valid_work = std::min(work, plan.row_work - 1);
        const int64_t x = channels_last ? valid_work / channels : valid_work;
        const int64_t channel = channels_last ? valid_work % channels : 0;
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
        plan.x_lookup.weight_right[work] = weight_right;
    }
    if (channels_last && rgb_path != RGB_PATH_LEGACY && channels >= 2 && channels <= 4) {
        plan.fast = build_fp32_nhwc_lookup(plan.x_lookup, channels, width_in, width_out, padded_work);
    }
    plan.row_stride = compute_row_stride(plan.row_work);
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
    // Row-reuse statistics: consecutive output rows y, y+1 share a tap row when
    // top_off[y+1] == bottom_off[y] (bottom_off = top_off + 1 row). Scalar scan,
    // height_out entries.
    {
        int64_t distinct = 0, prev_top = -1, prev_bottom = -1;
        for (int64_t y = 0; y < height_out; ++y) {
            const int64_t top = plan.top_off[y], bottom = plan.bottom_off[y];
            distinct += top != prev_top && top != prev_bottom ? 1 : 0;
            distinct += bottom != prev_top && bottom != prev_bottom ? 1 : 0;
            prev_top = top; prev_bottom = bottom;
        }
        plan.v_shared = 1.0f - static_cast<float>(distinct) / (2.0f * static_cast<float>(height_out));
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

// Plan item: Horizontal/Vertical fusion. One output row, both tap rows, in
// registers: for each 16-float block the two horizontal lerps and the vertical
// lerp run back-to-back and only the result is stored — the intermediate row
// never reaches the cache.
// Bit-exact: exactly the same mul/add sequence as (horizontal into cache) +
// (vertical), in the same order per element.
template <int C>
AVX512_TARGET static void fused_rows_impl(const float* s0, const float* s1, float* dst,
    int64_t n, const BilinearXLookup& lk, float wt, float wb) {
    constexpr int block = 16*C;
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 wvt = _mm512_set1_ps(wt), wvb = _mm512_set1_ps(wb);
    for (int64_t base=0; base<n; base+=block) {
        for (int j=0;j<C;++j) {
            const int64_t i=base+j*16;
            if(i>=n) break;
            const int count=static_cast<int>(std::min<int64_t>(16,n-i));
            const __mmask16 m=static_cast<__mmask16>((1u<<count)-1u);
            const __m512i li=_mm512_load_si512(lk.left_dword.data()+i);
            const __m512i ri=_mm512_load_si512(lk.right_dword.data()+i);
            const __m512 wr=_mm512_load_ps(lk.weight_right.data()+i);
            const __m512 wl=_mm512_sub_ps(one,wr);
            const __m512 l0=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,li,s0,4);
            const __m512 r0=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,ri,s0,4);
            const __m512 t=_mm512_add_ps(_mm512_mul_ps(l0,wl),_mm512_mul_ps(r0,wr));
            const __m512 l1=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,li,s1,4);
            const __m512 r1=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),m,ri,s1,4);
            const __m512 b=_mm512_add_ps(_mm512_mul_ps(l1,wl),_mm512_mul_ps(r1,wr));
            _mm512_mask_storeu_ps(dst+i,m,_mm512_add_ps(_mm512_mul_ps(t,wvt),_mm512_mul_ps(b,wvb)));
        }
    }
}

AVX512_TARGET static void fused_rows(const float* s0, const float* s1, float* dst,
    int64_t n, const BilinearXLookup& lk, int channels, float wt, float wb) {
    switch(channels) {
        case 4: fused_rows_impl<4>(s0,s1,dst,n,lk,wt,wb);return;
        case 3: fused_rows_impl<3>(s0,s1,dst,n,lk,wt,wb);return;
        case 2: fused_rows_impl<2>(s0,s1,dst,n,lk,wt,wb);return;
        default: fused_rows_impl<1>(s0,s1,dst,n,lk,wt,wb);return;
    }
}

template <bool Spread, bool Pack64>
void bilinear_resize_kernel_impl(
    const ResizePlan& plan, const float* input, float* output, int64_t batches, bool channels_last) {
    const int64_t row_work = plan.row_work;
    const int64_t height_out = plan.h_out;
    const int64_t stream_count = channels_last ? batches : batches * plan.channels;
    const int64_t row_count = stream_count * height_out;
    const int64_t row_stride = plan.row_stride;

    // Fusion decision: the plan's shared-row fraction; low reuse = the ring
    // cache rarely hits and the intermediate round-trip is pure overhead.
    // Threshold tuned by measurement: fuse when < 10% of tap rows are shared.
    const int fusion_opt = g_fusion_opt.load(std::memory_order_relaxed);
    const bool fuse = row_count > 8 &&
        (fusion_opt > 0 || (fusion_opt == -1 && plan.v_shared < 0.10f));

    // Work-aware fork width (plan item: Adaptive Thread Selection); capped by
    // the output bytes each thread would be handed and by the row count.
    const int64_t mwpt = g_min_work_per_thread.load(std::memory_order_relaxed);
    const int thread_count = fuse
        ? avx512_resize::runtime_thread_count()               // fused: one pass, no cap (except rows)
        : avx512_resize::clamp_threads_by_work(
              row_count * row_work * static_cast<int64_t>(sizeof(float)),
              row_count, mwpt);

    #pragma omp parallel if (row_count > 8) num_threads(thread_count)
    {
        const int thread_id = omp_get_thread_num();
        const int thread_count = omp_get_num_threads();
        const int64_t begin = row_count * thread_id / thread_count;
        const int64_t end = row_count * (thread_id + 1) / thread_count;

        if (fuse) {
            for (int64_t row = begin; row < end; ++row) {
                const int64_t stream = row / height_out;
                const int64_t y = row - stream * height_out;
                const int64_t in0 = stream * plan.plane_in_bytes + plan.top_off[y];
                const int64_t in1 = stream * plan.plane_in_bytes + plan.bottom_off[y];
                const int64_t out = stream * plan.plane_out_work + y * row_work;
                fused_rows(input + in0, input + in1, output + out, row_work,
                           plan.x_lookup, channels_last ? static_cast<int>(plan.channels) : 1,
                           plan.weight_top[y], plan.weight_bottom[y]);
            }
        } else {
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
        auto ensure_row = [&](int64_t input_offset, int64_t preserve_key) {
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
            const int slot_top = ensure_row(in0, in1);
            const int slot_bottom = in0 == in1 ? slot_top : ensure_row(in1, in0);
            bilinear_vertical_row<Pack64>(
                slot_top == 0 ? cache0 : cache1, slot_bottom == 0 ? cache0 : cache1,
                output + out, row_work, plan.weight_top[y], plan.weight_bottom[y]);
        }
        }   // fused vs row-cache branch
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
    // Single-axis resize (H_in == H_out or W_in == W_out) is supported: the
    // scale becomes exactly 1.0, every source index lands on its own pixel
    // with tap weight 0.0, so the plan degenerates to a row-wise copy and
    // stays bit-exact vs torch (which is also the identity there). The
    // former "requires both spatial axes" guard rejected these geometries;
    // detection-style same-width crops need them.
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
    // Auto-configure (rule table in avx512_auto_config.h; constant for this
    // kernel but kept central). Skipped when the harness pins explicit values.
    if (g_auto_config_enabled.load(std::memory_order_relaxed)) {
        const auto cfg = avx512_resize::auto_configure_bilinear_f32(
            N, H_in, W_in, H_out, W_out, is_channels_last);
        g_opt_flags.store(cfg.opt_flag, std::memory_order_relaxed);
        g_min_work_per_thread.store(cfg.min_work_per_thread,
                                    std::memory_order_relaxed);
    }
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
        avx512_resize::double_to_bits(scale_h), avx512_resize::double_to_bits(scale_w),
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

void set_opt_flags(int flags) {
    g_auto_config_enabled.store(false, std::memory_order_relaxed);
    g_opt_flags.store(flags & OPT_ALL, std::memory_order_relaxed);
}
int get_opt_flags() { return g_opt_flags.load(std::memory_order_relaxed); }

// -1 auto, 0 never, 1 always (plan item: Horizontal/Vertical Fusion)
void set_fusion(int mode) { g_fusion_opt.store(mode, std::memory_order_relaxed); }
int get_fusion() { return g_fusion_opt.load(std::memory_order_relaxed); }

// Plan item: Work-aware OpenMP Scheduling (-1 legacy full pool, 0 uncapped,
// >0 cap bytes per thread); an explicit pin disables the auto-configure.
void set_min_work_per_thread(int64_t bytes) {
    g_auto_config_enabled.store(false, std::memory_order_relaxed);
    g_min_work_per_thread.store(bytes, std::memory_order_relaxed);
}
int64_t get_min_work_per_thread() {
    return g_min_work_per_thread.load(std::memory_order_relaxed);
}

std::string get_version() { return "1.0.0-fp32-nhwc"; }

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
    m.def("set_auto_config", &set_auto_config_enabled,
          "Enable/disable the per-call auto-configure (sweeps disable it)",
          py::arg("enabled"));
    m.def("get_opt_flags", &get_opt_flags, "Current optimization flags");
    m.def("set_fusion", &set_fusion, "-1 auto, 0 never, 1 always: H/V row fusion",
          py::arg("mode"));
    m.def("get_fusion", &get_fusion, "Current fusion mode");
    m.def("set_min_work_per_thread", &set_min_work_per_thread,
          "Fork-width cap in output bytes per thread (-1 full pool, 0 uncapped)",
          py::arg("bytes"));
    m.def("get_min_work_per_thread", &get_min_work_per_thread,
          "Current per-thread work cap");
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
    const ResizeKey key{C, Hi, Wi, Ho, Wo, avx512_resize::double_to_bits(sh), avx512_resize::double_to_bits(sw),
                        (uint8_t)cl, (uint8_t)ac, (uint8_t)rgb_path};
    auto plan = get_resize_plan(key, Hi, Wi, sh, sw,
        avx512_resize::torch_scale_f32(Hi,Ho,ac), avx512_resize::torch_scale_f32(Wi,Wo,ac));
    bilinear_resize_kernel(*plan, in, out, N, cl);
}
#endif
