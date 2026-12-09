/*
 * AVX-512BW Bicubic Resize for PyTorch (uint8), v0.3.0
 *
 * Separable horizontal/vertical interpolation with layout-specific gathers
 * and a per-thread four-row cache.
 *
 * v0.3.0 vs v0.2.0. Arithmetic is unchanged: same weights, same per-tap
 * accumulation order, same round-half-up store. Output is bit-identical to
 * v0.2.0.
 *   1. NHWC RGB: the 16 gathered dwords are compacted to 48 bytes with one
 *      vpermb (AVX512-VBMI) and consumed from registers. v0.2.0 went through
 *      pshufb -> 4x 16B stores to a stack buffer -> 3x 16B reloads per tap,
 *      which caused store-forwarding stalls. Without VBMI, the v0.2.0 path is
 *      kept.
 *   2. NHWC C=2: pixel gather (one dword per output pixel, vpermb compaction).
 *      This needs 2 gathers per 16 outputs instead of 4.
 *   3. Rows where a 4-byte gather could read past the input tensor (the last
 *      rows of the tensor): the row is copied into a padded per-thread buffer
 *      and the vector path is used. v0.2.0 fell back to a scalar per-lane path
 *      (64 scalar loads per 16 outputs) for these rows.
 *   4. Vertical pass: 64 outputs per iteration with one 64-byte store
 *      (avx512_resize::store_u8x64). Ring rows are 64B aligned, so loads are
 *      aligned.
 *   5. Tables: one 64B-aligned allocation. Each per-tap stream is padded to an
 *      odd number of cache lines, so the 4 streams never alias modulo 4 KiB.
 *      Ring rows are padded the same way. Tables are cached across calls
 *      (MRU list of 8 geometries).
 *   6. Per-thread scratch (ring and pad row) is thread_local and grow-only.
 *      v0.2.0 allocated and zero-filled a std::vector per call per thread.
 *   7. Column tiling (option, default off): see tile_pixels below.
 *   8. Thread count is capped by work (>= ~32K output bytes per thread), so
 *      small images no longer wake up every OpenMP thread.
 */
#ifndef AVX512_BICUBIC_NO_TORCH
#include <torch/extension.h>
#endif
#include "avx512_resize_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bicubic {

// ---------------------------------------------------------------------------
// Options (ablation). -1 / >0 = on, 0 = off.
// ---------------------------------------------------------------------------
struct Options {
    int vbmi = -1;          // use VBMI paths (RGB vpermb, C=2 pixel gather) if CPU supports
    int pack64 = -1;        // 64-wide vertical store
    int pad_lines = -1;     // odd-cache-line strides
    int plan_cache = -1;    // reuse tables across calls
    int tile_pixels = 0;    // column tile width in pixels (multiple of 64); 0 = full row
    int min_work_per_thread = 32768;  // output bytes; 0 = always use all threads
};
static Options g_opt;

// Master switch for the per-call auto-configure (production default: on).
// The tuning harness turns it off and pins explicit option values instead.
static std::atomic<bool> g_auto_config_enabled{true};
void set_auto_config_enabled(bool enabled) {
    g_auto_config_enabled.store(enabled, std::memory_order_relaxed);
}
bool is_auto_config_enabled() {
    return g_auto_config_enabled.load(std::memory_order_relaxed);
}

// PyTorch-exact cubic coefficients (UpSample.h, scalar_t=float):
// evaluated unconditionally with the torch sign pattern (cc2 at (t+1) /
// (x2+1), cc1 at t / x2=1-t), so results match torch bit-for-bit. Evaluating
// the piecewise kernel with negated distances is NOT bit-identical.
static inline float cubic_convolution1(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}
static inline float cubic_convolution2(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}

// Same as v0.2.0: clamped source coordinates and cubic weights for one axis.
static void precompute_weights(
    float scale, int64_t out_size, int64_t in_size,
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
        int64_t in_idx = std::min(static_cast<int64_t>(std::floor(in_pos)), in_size - 1);
        float frac = std::clamp(in_pos - static_cast<float>(in_idx), 0.0f, 1.0f);
        // Torch get_cubic_upsample_coefficients: x2 = 1 - t, and cc2 inputs are
        // (t + 1) and (x2 + 1) — evaluated in this exact float order.
        const float x2 = 1.0f - frac;
        weights[i][0] = cubic_convolution2(frac + 1.0f);
        weights[i][1] = cubic_convolution1(frac);
        weights[i][2] = cubic_convolution1(x2);
        weights[i][3] = cubic_convolution2(x2 + 1.0f);
        for (int j = 0; j < 4; ++j) {
            coords[i][j] = std::clamp(in_idx + j - 1, static_cast<int64_t>(0), in_size - 1);
        }
    }
}

// Whole cache lines, odd count when padding is enabled (k*stride, k=1..3, is
// then never a multiple of 4 KiB).
static inline int64_t line_stride(int64_t elems4, bool pad) {
    int64_t lines = std::max<int64_t>(1, (elems4 + 15) / 16);
    if (pad && (lines & 1) == 0) ++lines;
    return lines * 16;
}

static inline int64_t round_up(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

// Grow-only, 64B-aligned, uninitialised buffer.
struct AlignedBuffer {
    std::unique_ptr<uint8_t[]> raw;
    size_t capacity = 0;
    uint8_t* ptr = nullptr;
    uint8_t* get(size_t bytes) {
        bytes = round_up(static_cast<int64_t>(bytes), 64);
        if (bytes > capacity) {
            raw.reset(new uint8_t[bytes + 64]);
            capacity = bytes;
            ptr = reinterpret_cast<uint8_t*>(
                (reinterpret_cast<uintptr_t>(raw.get()) + 63) & ~uintptr_t{63});
        }
        return ptr;
    }
};

// ---------------------------------------------------------------------------
// Plan: tables that depend only on geometry + options.
// ---------------------------------------------------------------------------
enum class HPath { SingleChannel, Rgb, RgbVbmi, Rgba, TwoChannelVbmi, PerTap };

struct Plan {
    std::array<int64_t, 10> key{};
    HPath path = HPath::PerTap;
    int64_t ce = 1;              // channels per pixel in a row (NHWC: C, NCHW: 1)
    int64_t width_in = 0, width_out = 0;
    int64_t row_work = 0;        // output elements per row
    int64_t px_block = 16;       // pixels per horizontal iteration
    int64_t ws = 0;              // weight stream stride (floats), per tap
    int64_t os = 0;              // offset stream stride (int32), per tap
    float* weights = nullptr;    // [4][ws], indexed by output element
    int32_t* offsets = nullptr;  // [4][os], meaning depends on path
    int32_t* shifts = nullptr;   // [4][ws], SingleChannel only
    int64_t max_read_end = 0;    // max byte index (exclusive) read by the gather path in a row
    std::vector<std::array<float, 4>> y_weights;
    std::vector<std::array<int64_t, 4>> y_coords;
    int64_t tile_px = 0;         // pixels per column tile (multiple of px_block)
    int64_t ring_stride = 0;     // floats per ring row
    std::unique_ptr<uint8_t[]> storage;
};

static std::shared_ptr<const Plan> build_plan(
    const std::array<int64_t, 10>& key, int64_t channels, bool channels_last,
    int64_t height_in, int64_t width_in, int64_t height_out, int64_t width_out,
    bool align_corners) {
    auto plan = std::make_shared<Plan>();
    Plan& p = *plan;
    p.key = key;
    p.ce = channels_last ? channels : 1;
    p.width_in = width_in;
    p.width_out = width_out;
    p.row_work = width_out * p.ce;
    const bool vbmi = g_opt.vbmi != 0 && avx512_resize::has_avx512vbmi();
    const bool pad = g_opt.pad_lines != 0;

    switch (p.ce) {
        case 1: p.path = HPath::SingleChannel; break;
        case 2: p.path = vbmi ? HPath::TwoChannelVbmi : HPath::PerTap; break;
        case 3: p.path = vbmi ? HPath::RgbVbmi : HPath::Rgb; break;
        default: p.path = HPath::Rgba; break;
    }
    p.px_block = 16;

    // torch float path: float division (area_pixel_compute_scale<float>).
    // NOTE: experiments show the remaining rare ±1 rounding ties (frac within
    // ~2 ULP of .5, ~4-18 px per multi-MP image) come from compiler-level FMA
    // contraction inside torch's scalar loops, not from these formulas.
    const float scale_h = avx512_resize::torch_scale_f32(
        height_in, height_out, align_corners);
    const float scale_w = avx512_resize::torch_scale_f32(
        width_in, width_out, align_corners);
    std::vector<std::array<float, 4>> x_weights;
    std::vector<std::array<int64_t, 4>> x_coords;
    precompute_weights(scale_h, height_out, height_in, p.y_weights, p.y_coords, align_corners);
    precompute_weights(scale_w, width_out, width_in, x_weights, x_coords, align_corners);

    const int64_t padded_px = round_up(width_out, p.px_block);
    const int64_t padded_work = padded_px * p.ce;
    p.ws = line_stride(padded_work, pad);
    const bool per_pixel_offsets =
        p.path == HPath::Rgba || p.path == HPath::Rgb || p.path == HPath::RgbVbmi ||
        p.path == HPath::TwoChannelVbmi;
    p.os = line_stride(per_pixel_offsets ? padded_px : padded_work, pad);
    const bool need_shifts = p.path == HPath::SingleChannel;

    const size_t n4 = static_cast<size_t>(4 * p.ws + 4 * p.os + (need_shifts ? 4 * p.ws : 0));
    p.storage.reset(new uint8_t[n4 * 4 + 64]);
    const uintptr_t base = (reinterpret_cast<uintptr_t>(p.storage.get()) + 63) & ~uintptr_t{63};
    p.weights = reinterpret_cast<float*>(base);
    p.offsets = reinterpret_cast<int32_t*>(p.weights + 4 * p.ws);
    p.shifts = need_shifts ? p.offsets + 4 * p.os : nullptr;

    for (int64_t i = 0; i < p.ws; ++i) {
        const int64_t valid = std::min(i, p.row_work - 1);
        for (int tap = 0; tap < 4; ++tap) {
            p.weights[tap * p.ws + i] = x_weights[valid / p.ce][tap];
        }
    }

    p.max_read_end = 0;
    if (per_pixel_offsets) {
        // One dword per output pixel at the first byte of the source pixel.
        for (int64_t x = 0; x < p.os; ++x) {
            const int64_t vx = std::min(x, width_out - 1);
            for (int tap = 0; tap < 4; ++tap) {
                const int64_t off = x_coords[vx][tap] * p.ce;
                p.offsets[tap * p.os + x] = static_cast<int32_t>(off);
                p.max_read_end = std::max<int64_t>(p.max_read_end, off + 4);
            }
        }
    } else if (p.path == HPath::SingleChannel) {
        // One dword at the first tap, the other taps are selected by shift.
        for (int64_t i = 0; i < p.os; ++i) {
            const int64_t vx = std::min(i, width_out - 1);
            p.offsets[i] = static_cast<int32_t>(x_coords[vx][0]);
            p.max_read_end = std::max<int64_t>(p.max_read_end, x_coords[vx][0] + 4);
            for (int tap = 0; tap < 4; ++tap) {
                p.shifts[tap * p.ws + i] = static_cast<int32_t>((x_coords[vx][tap] - x_coords[vx][0]) * 8);
            }
        }
    } else {  // PerTap (NHWC C=2 without VBMI): one dword per output element per tap
        for (int64_t i = 0; i < p.os; ++i) {
            const int64_t valid = std::min(i, p.row_work - 1);
            const int64_t x = valid / p.ce, ch = valid % p.ce;
            for (int tap = 0; tap < 4; ++tap) {
                const int64_t off = x_coords[x][tap] * p.ce + ch;
                p.offsets[tap * p.os + i] = static_cast<int32_t>(off);
                p.max_read_end = std::max<int64_t>(p.max_read_end, off + 4);
            }
        }
    }

    // Column tiles: multiple of 64 pixels (so each tile's output starts on a 64B
    // boundary relative to the row start, and is a multiple of every px_block).
    int64_t tile = width_out;
    if (g_opt.tile_pixels > 0) {
        tile = std::max<int64_t>(64, g_opt.tile_pixels / 64 * 64);
        tile = std::min<int64_t>(tile, width_out);
    }
    p.tile_px = tile;
    p.ring_stride = line_stride(round_up(tile, p.px_block) * p.ce, pad);
    return plan;
}

static std::shared_ptr<const Plan> get_plan(
    int64_t channels, bool channels_last, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    const std::array<int64_t, 10> key = {
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners,
        g_opt.vbmi, g_opt.pad_lines, g_opt.tile_pixels};
    if (g_opt.plan_cache == 0) {
        return build_plan(key, channels, channels_last, height_in, width_in,
                          height_out, width_out, align_corners);
    }
    static std::mutex mu;
    static std::vector<std::shared_ptr<const Plan>> mru;
    {
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < mru.size(); ++i) {
            if (mru[i]->key == key) {
                auto hit = mru[i];
                mru.erase(mru.begin() + static_cast<std::ptrdiff_t>(i));
                mru.insert(mru.begin(), hit);
                return hit;
            }
        }
    }
    auto plan = build_plan(key, channels, channels_last, height_in, width_in,
                           height_out, width_out, align_corners);
    std::lock_guard<std::mutex> lock(mu);
    mru.insert(mru.begin(), plan);
    if (mru.size() > 8) mru.pop_back();
    return plan;
}

// ---------------------------------------------------------------------------
// Horizontal kernels: compute output pixels [px0, px1) (px1 - px0 multiple of
// 16) of one row into dst (dst[0] = element px0 * ce). Accumulation order is
// sum = ((((0 + p0*w0) + p1*w1) + p2*w2) + p3*w3), as in v0.2.0.
// ---------------------------------------------------------------------------
AVX512_TARGET static inline __m512 madd(__m512 sum, __m512 pixels, __m512 weights) {
    return _mm512_add_ps(sum, _mm512_mul_ps(pixels, weights));
}

AVX512_TARGET static inline __m512 u8_to_ps(__m128i bytes) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
}

// 128-bit lane k (switch keeps the immediate valid at any -O level).
AVX512_TARGET static inline __m128i lane128(__m512i v, int k) {
    switch (k) {
        case 0: return _mm512_castsi512_si128(v);
        case 1: return _mm512_extracti32x4_epi32(v, 1);
        case 2: return _mm512_extracti32x4_epi32(v, 2);
        default: return _mm512_extracti32x4_epi32(v, 3);
    }
}

AVX512_TARGET static void h_single(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const __m512i byte_mask = _mm512_set1_epi32(0xFF);
    const float* w = p.weights;
    const int32_t* sh = p.shifts;
    const int64_t ws = p.ws;
    for (int64_t i = px0; i < px1; i += 16) {
        const __m512i g = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + i), src, 1);
        __m512 sum = _mm512_setzero_ps();
        sum = madd(sum, _mm512_cvtepi32_ps(_mm512_and_si512(g, byte_mask)), _mm512_load_ps(w + i));
        sum = madd(sum, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srlv_epi32(g, _mm512_load_si512(sh + ws + i)), byte_mask)),
                   _mm512_load_ps(w + ws + i));
        sum = madd(sum, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srlv_epi32(g, _mm512_load_si512(sh + 2 * ws + i)), byte_mask)),
                   _mm512_load_ps(w + 2 * ws + i));
        sum = madd(sum, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srlv_epi32(g, _mm512_load_si512(sh + 3 * ws + i)), byte_mask)),
                   _mm512_load_ps(w + 3 * ws + i));
        _mm512_store_ps(dst + (i - px0), sum);
    }
}

AVX512_TARGET static void h_rgba(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const float* w = p.weights;
    const int64_t ws = p.ws, os = p.os;
    for (int64_t px = px0; px < px1; px += 16) {
        const __m512i g0 = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + px), src, 1);
        const __m512i g1 = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + os + px), src, 1);
        const __m512i g2 = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + 2 * os + px), src, 1);
        const __m512i g3 = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + 3 * os + px), src, 1);
        const int64_t e = px * 4;
        float* d = dst + (px - px0) * 4;
        for (int k = 0; k < 4; ++k) {
            const float* wk = w + e + 16 * k;
            __m512 sum = _mm512_setzero_ps();
            sum = madd(sum, u8_to_ps(lane128(g0, k)), _mm512_load_ps(wk));
            sum = madd(sum, u8_to_ps(lane128(g1, k)), _mm512_load_ps(wk + ws));
            sum = madd(sum, u8_to_ps(lane128(g2, k)), _mm512_load_ps(wk + 2 * ws));
            sum = madd(sum, u8_to_ps(lane128(g3, k)), _mm512_load_ps(wk + 3 * ws));
            _mm512_store_ps(d + 16 * k, sum);
        }
    }
}

// NHWC C=2/3 with VBMI: one dword per source pixel, vpermb compacts the C used
// bytes of the 16 dwords into 16*C contiguous bytes (= output element order).
template <int C>
AVX512_VBMI_TARGET static void h_pix_vbmi(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    alignas(64) static const uint8_t kPerm[64] = {
#define PB(j) static_cast<uint8_t>(((j) / C) * 4 + (j) % C)
        PB(0), PB(1), PB(2), PB(3), PB(4), PB(5), PB(6), PB(7), PB(8), PB(9), PB(10), PB(11), PB(12), PB(13), PB(14), PB(15),
        PB(16), PB(17), PB(18), PB(19), PB(20), PB(21), PB(22), PB(23), PB(24), PB(25), PB(26), PB(27), PB(28), PB(29), PB(30), PB(31),
        PB(32), PB(33), PB(34), PB(35), PB(36), PB(37), PB(38), PB(39), PB(40), PB(41), PB(42), PB(43), PB(44), PB(45), PB(46), PB(47),
        PB(48), PB(49), PB(50), PB(51), PB(52), PB(53), PB(54), PB(55), PB(56), PB(57), PB(58), PB(59), PB(60), PB(61), PB(62), PB(63)
#undef PB
    };
    const __m512i perm = _mm512_load_si512(kPerm);
    const float* w = p.weights;
    const int64_t ws = p.ws, os = p.os;
    for (int64_t px = px0; px < px1; px += 16) {
        const __m512i g0 = _mm512_permutexvar_epi8(perm, _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + px), src, 1));
        const __m512i g1 = _mm512_permutexvar_epi8(perm, _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + os + px), src, 1));
        const __m512i g2 = _mm512_permutexvar_epi8(perm, _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + 2 * os + px), src, 1));
        const __m512i g3 = _mm512_permutexvar_epi8(perm, _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + 3 * os + px), src, 1));
        const int64_t e = px * C;
        float* d = dst + (px - px0) * C;
        for (int k = 0; k < C; ++k) {
            const float* wk = w + e + 16 * k;
            __m512 sum = _mm512_setzero_ps();
            sum = madd(sum, u8_to_ps(lane128(g0, k)), _mm512_load_ps(wk));
            sum = madd(sum, u8_to_ps(lane128(g1, k)), _mm512_load_ps(wk + ws));
            sum = madd(sum, u8_to_ps(lane128(g2, k)), _mm512_load_ps(wk + 2 * ws));
            sum = madd(sum, u8_to_ps(lane128(g3, k)), _mm512_load_ps(wk + 3 * ws));
            _mm512_store_ps(d + 16 * k, sum);
        }
    }
}

// NHWC RGB without VBMI (v0.2.0 method): pshufb inside 128-bit lanes, then
// stitch the 4x12 bytes through a small stack buffer.
AVX512_TARGET static void h_rgb_pshufb(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const __m512i compact = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1));
    alignas(64) uint8_t packed[4][64];
    const float* w = p.weights;
    const int64_t ws = p.ws, os = p.os;
    for (int64_t px = px0; px < px1; px += 16) {
        for (int tap = 0; tap < 4; ++tap) {
            const __m512i rgb = _mm512_shuffle_epi8(
                _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + tap * os + px), src, 1), compact);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(packed[tap] + 0), lane128(rgb, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(packed[tap] + 12), lane128(rgb, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(packed[tap] + 24), lane128(rgb, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(packed[tap] + 36), lane128(rgb, 3));
        }
        const int64_t e = px * 3;
        float* d = dst + (px - px0) * 3;
        for (int k = 0; k < 3; ++k) {
            const float* wk = w + e + 16 * k;
            __m512 sum = _mm512_setzero_ps();
            for (int tap = 0; tap < 4; ++tap) {
                sum = madd(sum, u8_to_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed[tap] + 16 * k))),
                           _mm512_load_ps(wk + tap * ws));
            }
            _mm512_store_ps(d + 16 * k, sum);
        }
    }
}

// Generic: one dword gather per output element per tap (NHWC C=2 without VBMI).
AVX512_TARGET static void h_per_tap(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const __m512i byte_mask = _mm512_set1_epi32(0xFF);
    const float* w = p.weights;
    const int64_t ws = p.ws, os = p.os;
    for (int64_t i = px0 * p.ce; i < px1 * p.ce; i += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int tap = 0; tap < 4; ++tap) {
            const __m512i g = _mm512_i32gather_epi32(_mm512_load_si512(p.offsets + tap * os + i), src, 1);
            sum = madd(sum, _mm512_cvtepi32_ps(_mm512_and_si512(g, byte_mask)), _mm512_load_ps(w + tap * ws + i));
        }
        _mm512_store_ps(dst + (i - px0 * p.ce), sum);
    }
}

static void horizontal(const uint8_t* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    switch (p.path) {
        case HPath::SingleChannel: h_single(src, p, dst, px0, px1); break;
        case HPath::Rgba: h_rgba(src, p, dst, px0, px1); break;
        case HPath::RgbVbmi: h_pix_vbmi<3>(src, p, dst, px0, px1); break;
        case HPath::TwoChannelVbmi: h_pix_vbmi<2>(src, p, dst, px0, px1); break;
        case HPath::Rgb: h_rgb_pshufb(src, p, dst, px0, px1); break;
        default: h_per_tap(src, p, dst, px0, px1); break;
    }
}

// ---------------------------------------------------------------------------
// Vertical pass: n outputs from 4 ring rows (64B aligned).
// ---------------------------------------------------------------------------
AVX512_TARGET static inline __m512 vsum(const float* r0, const float* r1, const float* r2, const float* r3,
                                        __m512 w0, __m512 w1, __m512 w2, __m512 w3, int64_t x) {
    __m512 s = _mm512_setzero_ps();
    s = madd(s, _mm512_load_ps(r0 + x), w0);
    s = madd(s, _mm512_load_ps(r1 + x), w1);
    s = madd(s, _mm512_load_ps(r2 + x), w2);
    s = madd(s, _mm512_load_ps(r3 + x), w3);
    return s;
}

AVX512_TARGET static void vertical(const float* r0, const float* r1, const float* r2, const float* r3,
                                   const std::array<float, 4>& yw, uint8_t* out, int64_t n, bool pack64) {
    const __m512 w0 = _mm512_set1_ps(yw[0]);
    const __m512 w1 = _mm512_set1_ps(yw[1]);
    const __m512 w2 = _mm512_set1_ps(yw[2]);
    const __m512 w3 = _mm512_set1_ps(yw[3]);
    int64_t x = 0;
    if (pack64) {
        for (; x + 64 <= n; x += 64) {
            avx512_resize::store_u8x64(vsum(r0, r1, r2, r3, w0, w1, w2, w3, x),
                                       vsum(r0, r1, r2, r3, w0, w1, w2, w3, x + 16),
                                       vsum(r0, r1, r2, r3, w0, w1, w2, w3, x + 32),
                                       vsum(r0, r1, r2, r3, w0, w1, w2, w3, x + 48), out + x);
        }
    }
    for (; x < n; x += 16) {
        avx512_resize::store_u8x16(vsum(r0, r1, r2, r3, w0, w1, w2, w3, x), out + x,
                                   static_cast<int>(std::min<int64_t>(16, n - x)));
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
struct ThreadScratch {
    AlignedBuffer ring;
    AlignedBuffer pad;
};

void bicubic_resize_avx512(
    const uint8_t* input_data, uint8_t* output_data,
    int64_t batches, int64_t channels,
    int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out,
    bool channels_last, bool align_corners) {
    const std::shared_ptr<const Plan> plan_ptr = get_plan(
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners);
    const Plan& p = *plan_ptr;
    const bool pack64 = g_opt.pack64 != 0;

    const int64_t planes = channels_last ? 1 : channels;
    const int64_t row_count = batches * planes * height_out;
    const int64_t in_row_bytes = width_in * p.ce;
    const int64_t total_input_bytes = batches * channels * height_in * width_in;
    const int64_t rs = p.ring_stride;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (g_opt.min_work_per_thread > 0) {
        const int64_t work = row_count * p.row_work;
        threads = static_cast<int>(std::max<int64_t>(
            1, std::min<int64_t>(threads, work / g_opt.min_work_per_thread)));
    }
    threads = static_cast<int>(std::min<int64_t>(threads, row_count));
#endif

    #pragma omp parallel num_threads(threads) if (threads > 1)
    {
        int thread_count = 1, thread_id = 0;
#ifdef _OPENMP
        thread_count = omp_get_num_threads();
        thread_id = omp_get_thread_num();
#endif
        const int64_t begin = row_count * thread_id / thread_count;
        const int64_t end = row_count * (thread_id + 1) / thread_count;

        static thread_local ThreadScratch ts;
        float* ring = reinterpret_cast<float*>(ts.ring.get(static_cast<size_t>(4 * rs) * sizeof(float)));

        for (int64_t px0 = 0; px0 < width_out && begin < end; px0 += p.tile_px) {
            const int64_t px1 = std::min(px0 + p.tile_px, width_out);
            const int64_t px1_pad = px0 + round_up(px1 - px0, p.px_block);
            const int64_t e0 = px0 * p.ce;
            const int64_t n_out = (px1 - px0) * p.ce;

            float* rows[4] = {ring, ring + rs, ring + 2 * rs, ring + 3 * rs};
            int64_t keys[4] = {-1, -1, -1, -1};

            for (int64_t row = begin; row < end; ++row) {
                const int64_t y = row % height_out;
                const int64_t plane = row / height_out;
                int64_t req[4];
                for (int t = 0; t < 4; ++t) req[t] = plane * height_in + p.y_coords[y][t];

                const float* hr[4];
                for (int t = 0; t < 4; ++t) {
                    int slot = -1;
                    for (int c = 0; c < 4; ++c) {
                        if (keys[c] == req[t]) { slot = c; break; }
                    }
                    if (slot < 0) {
                        for (int c = 0; c < 4 && slot < 0; ++c) {
                            bool used = false;
                            for (int o = 0; o < 4; ++o) used |= keys[c] == req[o];
                            if (!used) slot = c;
                        }
                        const int64_t off = req[t] * in_row_bytes;
                        const uint8_t* src = input_data + off;
                        if (p.max_read_end > total_input_bytes - off) {
                            // Tensor tail: a 4-byte gather could leave the buffer.
                            uint8_t* padded = ts.pad.get(static_cast<size_t>(in_row_bytes + 4));
                            std::memcpy(padded, src, static_cast<size_t>(in_row_bytes));
                            std::memset(padded + in_row_bytes, 0, 4);
                            src = padded;
                        }
                        horizontal(src, p, rows[slot], px0, px1_pad);
                        keys[slot] = req[t];
                    }
                    hr[t] = rows[slot];
                }
                vertical(hr[0], hr[1], hr[2], hr[3], p.y_weights[y],
                         output_data + row * p.row_work + e0, n_out, pack64);
            }
        }
    }
}

// name -> option, for Python-side ablation. Returns false for unknown names.
bool set_option(const std::string& name, int value) {
    if (name == "vbmi") g_opt.vbmi = value;
    else if (name == "pack64") g_opt.pack64 = value;
    else if (name == "pad_lines") g_opt.pad_lines = value;
    else if (name == "plan_cache") g_opt.plan_cache = value;
    else if (name == "tile_pixels") g_opt.tile_pixels = value;
    else if (name == "min_work_per_thread") g_opt.min_work_per_thread = value;
    else if (name == "auto_config") {
        g_auto_config_enabled.store(value != 0, std::memory_order_relaxed);
    }
    else return false;
    return true;
}

}  // namespace bicubic

#ifndef AVX512_BICUBIC_NO_TORCH
namespace {

// Number of OpenMP worker threads in the current process. The pool is fixed at
// process start (OMP_NUM_THREADS), so this is stable for the life of the
// process and can drive per-shape option selection without a lock.
static int runtime_thread_count() {
#ifdef _OPENMP
    int t = omp_get_max_threads();
    if (t > 0) return t;
#endif
    return 1;
}

// Auto-configure bicubic optimization per call.
//
// The rule table below is derived from the per-case single-knob sweep in
// scripts/find_optimal_config.py (results/optimal_config/optimal_all.csv).
// With the master switch off (tuning) g_opt is left to explicit set_option
// values; with it on (production) this picks the empirically-greedy knob set
// for the current (size, scale, layout, batch, threads) shape. `-1` = leave the
// knob to the kernel's own auto decision.
static void auto_configure_bicubic_optimization(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {

    const int64_t max_dim = std::max(h_in, w_in);
    const double scale_h = static_cast<double>(h_out) / static_cast<double>(h_in);
    const double scale_w = static_cast<double>(w_out) / static_cast<double>(w_in);
    const double scale = std::min(scale_h, scale_w);   // worst-axis contraction
    const bool downscale = scale < 0.75;
    const bool is_small = max_dim < 512;
    const bool is_medium = max_dim >= 512 && max_dim <= 1280;
    const bool is_batch = batch_size > 1;
    const bool mt = runtime_thread_count() > 1;

    // min_work_per_thread: 0 = split as fine as possible (best once the pool
    // is actually parallel); otherwise keep work chunks large to stay mostly
    // serial on a single worker.
    int mwt = mt ? 0 : 32768;

    if (is_batch) {
        // Batch (N > 1): always parallelise; vbmi+pack64 win at 8T on both
        // the upscale and downscale batch cases.
        bicubic::g_opt.vbmi = 1;
        bicubic::g_opt.pack64 = 1;
        bicubic::g_opt.pad_lines = 0;
        bicubic::g_opt.plan_cache = 1;
        bicubic::g_opt.tile_pixels = 128;
        bicubic::g_opt.min_work_per_thread = 0;
    } else if (is_small) {
        // Small: cheap plan_cache reuse helps; vbmi=1 for the up/1:1 cases.
        bicubic::g_opt.vbmi = 1;
        bicubic::g_opt.pack64 = -1;
        bicubic::g_opt.pad_lines = 0;
        bicubic::g_opt.plan_cache = 1;
        bicubic::g_opt.tile_pixels = 0;
        bicubic::g_opt.min_work_per_thread = mwt;
    } else if (is_medium) {
        // Medium: vbmi=1 on the 1:1/upscale family; plan_cache + pad_lines=1
        // and full parallelism on the downscale family.
        bicubic::g_opt.vbmi = 1;
        bicubic::g_opt.pack64 = -1;
        bicubic::g_opt.pad_lines = is_channels_last ? -1 : (downscale ? 1 : 0);
        bicubic::g_opt.plan_cache = (downscale && mt) ? 1 : -1;
        bicubic::g_opt.tile_pixels = !downscale && (is_channels_last || mt) ? 128 : 0;
        bicubic::g_opt.min_work_per_thread = mwt;
    } else {
        // Large: heavy downscale (video/photo) is dominated by plan_cache;
        // upscale/1:1 by vbmi + pack64 (+ tile=128 once the pool is wide).
        if (downscale) {
            bicubic::g_opt.vbmi = 1;
            bicubic::g_opt.pack64 = -1;
            bicubic::g_opt.pad_lines = -1;
            bicubic::g_opt.plan_cache = 1;
            bicubic::g_opt.tile_pixels = 0;
        } else {
            bicubic::g_opt.vbmi = 1;
            bicubic::g_opt.pack64 = 1;
            bicubic::g_opt.pad_lines = -1;
            bicubic::g_opt.plan_cache = -1;
            bicubic::g_opt.tile_pixels = mt ? 128 : 0;
        }
        bicubic::g_opt.min_work_per_thread = mwt;
    }
}

torch::Tensor avx512_bicubic_resize(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners) {
    if (!avx512_resize::has_avx512bw()) {
        throw std::runtime_error(
            "AVX512BW is not available on this CPU or OS. "
            "This extension requires AVX-512BW hardware support and OS support for AVX-512 state saving. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
    TORCH_CHECK(input.dtype() == torch::kByte, "Input tensor must be uint8");
    TORCH_CHECK(output_size.size() == 2, "Output size must be 2D (H, W)");

    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);
    const int64_t H_out = output_size[0];
    const int64_t W_out = output_size[1];
    TORCH_CHECK(H_in > 0 && W_in > 0 && H_out > 0 && W_out > 0,
                "Input and output spatial dimensions must be positive");
    if (C < 1 || C > 4) {
        throw std::runtime_error(
            "AVX512BW optimization supports 1-4 channels. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(W_in * C + 4 < (int64_t{1} << 31) && W_out * C < (int64_t{1} << 31),
                "Row too large for int32 gather offsets");

    const bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);
    TORCH_CHECK(is_channels_last || input.is_contiguous(),
                "Input must be contiguous NCHW or channels-last");

    // Auto-configure optimization based on input dimensions (skipped when the
    // harness pins explicit option values via set_option / set_auto_config).
    if (bicubic::is_auto_config_enabled())
        auto_configure_bicubic_optimization(N, H_in, W_in, H_out, W_out, is_channels_last);

    torch::Tensor output = is_channels_last
        ? torch::empty({N, C, H_out, W_out}, input.options(), torch::MemoryFormat::ChannelsLast)
        : torch::empty({N, C, H_out, W_out}, input.options());

    bicubic::bicubic_resize_avx512(
        input.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(),
        N, C, H_in, W_in, H_out, W_out, is_channels_last, align_corners);
    return output;
}

torch::Tensor avx512_bicubic_resize_py(
    const torch::Tensor& input, torch::IntArrayRef output_size, bool align_corners) {
    return avx512_bicubic_resize(input, output_size, align_corners);
}

bool check_avx512bw() { return avx512_resize::has_avx512bw(); }

std::string get_version() { return "0.3.1"; }

std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bicubic) v0.3.1\n";
    info += "AVX-512BW kernels: target-attributed and runtime-dispatched\n";
    info += std::string("AVX512-VBMI paths: ") + (avx512_resize::has_avx512vbmi() ? "available" : "not available") + "\n";
#if defined(__GNUC__)
    info += "Compiler: GCC " + std::to_string(__GNUC__) + "." +
            std::to_string(__GNUC_MINOR__) + "." +
            std::to_string(__GNUC_PATCHLEVEL__) + "\n";
#endif
    return info;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "PyTorch Resize AVX-512 Extension: Bicubic kernel";
    m.def("resize", &avx512_bicubic_resize_py,
          "AVX-512BW optimized bicubic resize for uint8 tensors",
          py::arg("input"), py::arg("output_size"), py::arg("align_corners"));
    m.def("set_option", &bicubic::set_option,
          "Ablation: vbmi | pack64 | pad_lines | plan_cache | tile_pixels | min_work_per_thread | auto_config",
          py::arg("name"), py::arg("value"));
    m.def("set_auto_config", &bicubic::set_auto_config_enabled,
          "Enable/disable the per-call auto-configure (sweeps disable it)",
          py::arg("enabled"));
    m.def("check_avx512bw", &check_avx512bw, "Check if AVX512BW is available");
    m.def("get_version", &get_version, "Get version information");
    m.def("get_build_info", &get_build_info, "Get build information");
}
#endif  // AVX512_BICUBIC_NO_TORCH
