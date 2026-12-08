/*
 * AVX-512 uint8 Bicubic Resize, bit-exact with PyTorch's native uint8 path
 * (F.interpolate(x_uint8, mode="bicubic", antialias=False), CPU).
 *
 * Arithmetic model (validated bit-exactly against torch 2.15.0, see
 * test_u8_vs_torch.py):
 *   - scale / source index in double; source index is NOT clamped at 0
 *     (area_pixel_compute_source_index with cubic=true), then
 *     input_index = min(floor(src), in-1), lambda = clamp(src - input_index, 0, 1).
 *   - taps at input_index-1 .. input_index+2 with Keys cubic a = -0.75 (double).
 *     Out-of-range taps are folded into the edge pixel; the window is stored
 *     as (xmin, xsize <= 4) like torch.
 *   - weights are normalised by their sum, then quantised to int16 with
 *     precision p = first p in [0,22) such that
 *     int(0.5 + wt_max * 2^(p+1)) >= 2^15, where wt_max is the maximum over
 *     BOTH the raw tap weights and the folded weights. Quantisation is
 *     round-half-away-from-zero.
 *   - horizontal pass first, then vertical. Each pass:
 *       out = clamp((2^(p-1) + sum_j w_j * in_j) >> p, 0, 255)   (int32, arithmetic shift)
 *     and the intermediate image is uint8 (rounded twice, like torch).
 *   - a pass is skipped when that dimension is unchanged; both unchanged = copy.
 *
 * Kernels (all integer, order of accumulation irrelevant):
 *   - Horizontal, 1 channel per row (NCHW any C, NHWC C=1): the 4 taps of one
 *     output are 4 consecutive bytes -> ONE dword gather per output.
 *     (t0,t2) = g & 0x00FF00FF and (t1,t3) = (g >> 8) & 0x00FF00FF are int16
 *     pairs; two vpmaddwd with (w0,w2) / (w1,w3) give the full sum.
 *   - Horizontal, NHWC C=2..4: one dword gather per tap per output pixel
 *     (the whole source pixel). Even/odd bytes are split with AND / shift,
 *     taps are paired with vpunpck[l|h]wd, vpmaddwd with per-pixel weight pairs,
 *     then packs/packus + one byte permute restores pixel order (vpermb also
 *     compacts C=3/C=2; without VBMI an in-lane pshufb + 4 lane stores).
 *   - Vertical: same even/odd + vpmaddwd scheme on 4 uint8 rows, 64 outputs
 *     per iteration, masked loads/stores at the row tail.
 *   - Per-thread 4-row uint8 ring cache (64B aligned): horizontal work is done
 *     only for input rows that are actually needed, once per thread.
 *   - Optional AVX512-VNNI (vpdpwssd) for the multiply-accumulate.
 */
#ifndef AVX512_BICUBIC_NO_TORCH
#include <torch/extension.h>
#endif
#include "avx512_resize_common.h"

#include <algorithm>
#include <array>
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

#if defined(__GNUC__) || defined(__clang__)
#define U8_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,bmi2")))
#define U8_TARGET_VBMI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")))
#else
#define U8_TARGET
#define U8_TARGET_VBMI
#endif

namespace bicubic_u8 {

struct Options {
    int vbmi = -1;                    // use vpermb compaction for NHWC C=2/3 when available
    int window = -1;                  // NHWC C>=2: 16-byte window loads (else per-tap pixel gathers)
    int permute = -1;                 // 1 byte/elem rows: 2x64B loads + vpermt2b instead of a gather (VBMI)
    int plan_cache = -1;              // reuse tables across calls
    int min_work_per_thread = 32768;  // output bytes per thread; 0 = all threads
};
static Options g_opt;

// ---------------------------------------------------------------------------
// Weights: exact model of torch's uint8 (antialias=False) bicubic tables.
// ---------------------------------------------------------------------------
static inline double cubic_conv1(double x, double A) { return ((A + 2) * x - (A + 3)) * x * x + 1; }
static inline double cubic_conv2(double x, double A) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; }
static inline double cubic_filter(double x) {
    const double A = -0.75;
    x = std::abs(x);
    if (x < 1.0) return cubic_conv1(x, A);
    if (x < 2.0) return cubic_conv2(x, A);
    return 0.0;
}

struct AxisTable {
    int64_t out = 0;
    unsigned precision = 0;
    std::vector<int64_t> xmin;               // first source index of the window
    std::vector<int64_t> xsize;              // window length (1..4)
    std::vector<std::array<int16_t, 4>> w;   // int16 weights, 0 for j >= xsize
};

static AxisTable build_axis(int64_t in, int64_t out, bool align_corners) {
    constexpr int K = 4;
    AxisTable t;
    t.out = out;
    t.xmin.resize(out);
    t.xsize.resize(out);
    t.w.resize(out);
    const double scale = avx512_resize::compute_scale(in, out, align_corners);
    std::vector<double> wd(static_cast<size_t>(out) * K, 0.0);
    double wt_max = 0.0;
    for (int64_t i = 0; i < out; ++i) {
        const double src = align_corners ? scale * static_cast<double>(i)
                                         : scale * (static_cast<double>(i) + 0.5) - 0.5;
        const int64_t idx = std::min(static_cast<int64_t>(std::floor(src)), in - 1);
        const double lambda = std::min(std::max(src - static_cast<double>(idx), 0.0), 1.0);
        const int64_t unbound_min = idx - K / 2 + 1;
        const int64_t unbound_max = idx + K / 2 + 1;
        const int64_t xmin = std::max<int64_t>(unbound_min, 0);
        const int64_t xsize = std::clamp<int64_t>(std::min(unbound_max, in) - xmin, 0, K);
        double* w = &wd[static_cast<size_t>(i) * K];
        for (int j = 0; j < K; ++j) {
            const double v = cubic_filter(static_cast<double>(j + unbound_min - idx) - lambda);
            wt_max = std::max(wt_max, v);
            const int64_t pos = std::clamp<int64_t>(j + unbound_min, 0, in - 1) - xmin;
            w[pos] += v;
        }
        double total = 0.0;
        for (int64_t j = 0; j < xsize; ++j) total += w[j];
        if (total != 0.0) {
            for (int64_t j = 0; j < xsize; ++j) w[j] /= total;
        }
        for (int64_t j = 0; j < xsize; ++j) wt_max = std::max(wt_max, w[j]);
        t.xmin[i] = xmin;
        t.xsize[i] = xsize;
    }
    unsigned p = 0;
    for (p = 0; p < 22; ++p) {
        const int next_value = static_cast<int>(0.5 + wt_max * (1 << (p + 1)));
        if (next_value >= (1 << 15)) break;
    }
    t.precision = std::max(p, 1u);
    for (int64_t i = 0; i < out; ++i) {
        for (int j = 0; j < K; ++j) {
            const double v = wd[static_cast<size_t>(i) * K + j] * (1 << p);
            t.w[i][j] = static_cast<int16_t>((v < 0) ? static_cast<int>(-0.5 + v)
                                                     : static_cast<int>(0.5 + v));
        }
    }
    return t;
}

static inline int32_t pair16(int16_t lo, int16_t hi) {
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(lo)) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16));
}

static inline int64_t round_up(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

// Grow-only, 64B-aligned, uninitialised buffer.
struct AlignedBuffer {
    std::unique_ptr<uint8_t[]> raw;
    size_t capacity = 0;
    uint8_t* ptr = nullptr;
    uint8_t* get(size_t bytes) {
        bytes = static_cast<size_t>(round_up(static_cast<int64_t>(bytes), 64));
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
// Plan
// ---------------------------------------------------------------------------
enum class HPath { None, Single, Pixel, Window };

struct Plan {
    std::array<int64_t, 9> key{};
    int64_t channels = 1, ce = 1;  // ce: bytes per pixel within a row (NHWC: C, NCHW: 1)
    int64_t width_in = 0, width_out = 0, height_in = 0, height_out = 0;
    int64_t in_row = 0, out_row = 0;  // bytes per row
    bool vbmi = false;

    // Horizontal
    HPath hpath = HPath::None;
    unsigned hprec = 0;
    int64_t padded_px = 0;       // width_out rounded up to 16 (Single: 64)
    int64_t max_read_end = 0;    // max byte index (exclusive) read from a source row
    int32_t* h_idx = nullptr;    // Single: [padded_px] byte offset of tap 0
    int32_t* h_w02 = nullptr;    // Single: [padded_px] (w0,w2)
    int32_t* h_w13 = nullptr;    // Single: [padded_px] (w1,w3)
    bool h_permute = false;      // Single: every 16-output block reads <= 128 bytes from h_idx[block]
    uint8_t* h_perm = nullptr;   // Single+permute: [padded_px * 4] vpermt2b byte indices
    int32_t* p_off = nullptr;    // Pixel: [4][padded_px] byte offset of tap j's pixel
    int32_t* p_w = nullptr;      // Pixel: per 16-px block 4 vectors x 16 dwords: lo01, hi01, lo23, hi23
    int32_t* w_off = nullptr;    // Window: [padded_px] byte offset of the 4-pixel window (xmin * C)
    int32_t* w_w = nullptr;      // Window: per 16-px block 8 vectors: W01_k, W23_k (k = 0..3)
    std::unique_ptr<uint8_t[]> storage;

    // Vertical
    bool need_v = false;
    unsigned vprec = 0;
    std::vector<std::array<int64_t, 4>> v_rows;  // clamped source rows (weight 0 beyond xsize)
    std::vector<int32_t> v_w01, v_w23;

    int64_t ring_stride = 0;  // bytes per ring row
};

static std::shared_ptr<const Plan> build_plan(
    const std::array<int64_t, 9>& key, int64_t channels, bool channels_last,
    int64_t height_in, int64_t width_in, int64_t height_out, int64_t width_out,
    bool align_corners) {
    auto plan = std::make_shared<Plan>();
    Plan& p = *plan;
    p.key = key;
    p.channels = channels;
    p.ce = channels_last ? channels : 1;
    p.width_in = width_in;
    p.width_out = width_out;
    p.height_in = height_in;
    p.height_out = height_out;
    p.in_row = width_in * p.ce;
    p.out_row = width_out * p.ce;
    p.vbmi = g_opt.vbmi != 0 && avx512_resize::has_avx512vbmi();

    if (width_in != width_out) {
        const AxisTable ax = build_axis(width_in, width_out, align_corners);
        p.hprec = ax.precision;
        p.hpath = p.ce == 1 ? HPath::Single : (g_opt.window != 0 ? HPath::Window : HPath::Pixel);
        p.padded_px = round_up(width_out, p.hpath == HPath::Single ? 64 : 16);
        const int64_t P = p.padded_px;
        const size_t n32 = p.hpath == HPath::Single ? static_cast<size_t>(3 * P + P)
                         : p.hpath == HPath::Window ? static_cast<size_t>(P + 8 * P)
                                                   : static_cast<size_t>(4 * P + 4 * P);
        p.storage.reset(new uint8_t[n32 * 4 + 64]);
        int32_t* base = reinterpret_cast<int32_t*>(
            (reinterpret_cast<uintptr_t>(p.storage.get()) + 63) & ~uintptr_t{63});
        p.max_read_end = 0;
        if (p.hpath == HPath::Single) {
            p.h_idx = base;
            p.h_w02 = base + P;
            p.h_w13 = base + 2 * P;
            for (int64_t x = 0; x < P; ++x) {
                const int64_t vx = std::min(x, width_out - 1);
                const auto& w = ax.w[vx];
                p.h_idx[x] = static_cast<int32_t>(ax.xmin[vx]);
                p.h_w02[x] = pair16(w[0], w[2]);
                p.h_w13[x] = pair16(w[1], w[3]);
                p.max_read_end = std::max<int64_t>(p.max_read_end, ax.xmin[vx] + 4);
            }
            // vpermt2b path: block b (16 outputs) loads 128 bytes at h_idx[16b]
            // (xmin is non-decreasing), needs every tap inside that window.
            p.h_permute = p.vbmi && g_opt.permute != 0;
            for (int64_t blk = 0; blk < P && p.h_permute; blk += 16) {
                p.h_permute = p.h_idx[blk + 15] + 4 - p.h_idx[blk] <= 128;
            }
            if (p.h_permute) {
                p.h_perm = reinterpret_cast<uint8_t*>(base + 3 * P);
                for (int64_t x = 0; x < P; ++x) {
                    const int64_t b0 = p.h_idx[x / 16 * 16];
                    for (int t = 0; t < 4; ++t) {
                        p.h_perm[x * 4 + t] = static_cast<uint8_t>(p.h_idx[x] + t - b0);
                    }
                }
                for (int64_t blk = 0; blk < P; blk += 16) {
                    p.max_read_end = std::max<int64_t>(p.max_read_end, p.h_idx[blk] + 128);
                }
            }
        } else if (p.hpath == HPath::Window) {
            // zmm "k" of a 16-pixel block holds, in 128-bit lane L, the 16-byte
            // window of pixel 4L+k. After packs/packus lane L = pixels 4L..4L+3.
            p.w_off = base;
            p.w_w = base + P;
            for (int64_t x = 0; x < P; ++x) {
                const int64_t vx = std::min(x, width_out - 1);
                p.w_off[x] = static_cast<int32_t>(ax.xmin[vx] * p.ce);
                p.max_read_end = std::max<int64_t>(p.max_read_end, ax.xmin[vx] * p.ce + 16);
            }
            for (int64_t blk = 0; blk < P; blk += 16) {
                int32_t* v = p.w_w + blk * 8;  // 8 vectors x 16 dwords
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 16; ++i) {
                        const int64_t px = std::min<int64_t>(blk + 4 * (i / 4) + k, width_out - 1);
                        v[(2 * k) * 16 + i] = pair16(ax.w[px][0], ax.w[px][1]);
                        v[(2 * k + 1) * 16 + i] = pair16(ax.w[px][2], ax.w[px][3]);
                    }
                }
            }
        } else {
            p.p_off = base;
            p.p_w = base + 4 * P;
            for (int64_t x = 0; x < P; ++x) {
                const int64_t vx = std::min(x, width_out - 1);
                for (int j = 0; j < 4; ++j) {
                    const int64_t src = std::min<int64_t>(ax.xmin[vx] + j, width_in - 1) * p.ce;
                    p.p_off[j * P + x] = static_cast<int32_t>(src);
                    p.max_read_end = std::max<int64_t>(p.max_read_end, src + 4);
                }
            }
            // Weight vectors per 16-pixel block, in the order produced by the
            // even/odd + unpack scheme: 128-bit lane L holds pixels 4L..4L+3;
            // "lo" dwords = pixels 4L+0,4L+0,4L+1,4L+1; "hi" = 4L+2,4L+2,4L+3,4L+3.
            for (int64_t blk = 0; blk < P; blk += 16) {
                int32_t* v = p.p_w + blk * 4;  // 4 vectors x 16 dwords
                for (int i = 0; i < 16; ++i) {
                    const int L = i / 4, k = (i % 4) / 2;
                    const int64_t plo = std::min(blk + 4 * L + k, width_out - 1);
                    const int64_t phi = std::min(blk + 4 * L + 2 + k, width_out - 1);
                    v[0 * 16 + i] = pair16(ax.w[plo][0], ax.w[plo][1]);
                    v[1 * 16 + i] = pair16(ax.w[phi][0], ax.w[phi][1]);
                    v[2 * 16 + i] = pair16(ax.w[plo][2], ax.w[plo][3]);
                    v[3 * 16 + i] = pair16(ax.w[phi][2], ax.w[phi][3]);
                }
            }
        }
    }

    p.need_v = height_in != height_out;
    if (p.need_v) {
        const AxisTable ay = build_axis(height_in, height_out, align_corners);
        p.vprec = ay.precision;
        p.v_rows.resize(height_out);
        p.v_w01.resize(height_out);
        p.v_w23.resize(height_out);
        for (int64_t y = 0; y < height_out; ++y) {
            for (int j = 0; j < 4; ++j) {
                p.v_rows[y][j] = std::min<int64_t>(ay.xmin[y] + j, height_in - 1);
            }
            p.v_w01[y] = pair16(ay.w[y][0], ay.w[y][1]);
            p.v_w23[y] = pair16(ay.w[y][2], ay.w[y][3]);
        }
    }
    // Horizontal kernels write whole 64B blocks (C<4 pixel path overshoots by
    // up to 64 - 16*C bytes), so keep >= 64 bytes of slack.
    const int64_t hbytes = p.hpath == HPath::None ? p.out_row : p.padded_px * p.ce;
    p.ring_stride = round_up(hbytes + 64, 64);
    return plan;
}

static std::shared_ptr<const Plan> get_plan(
    int64_t channels, bool channels_last, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    const std::array<int64_t, 9> key = {
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners,
        g_opt.vbmi, g_opt.window * 4 + g_opt.permute};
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
// Kernels
// ---------------------------------------------------------------------------
U8_TARGET static inline __m512i mac(__m512i acc, __m512i pairs, __m512i w) {
    return _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, w));
}

// In-lane byte order fix after packs(e_lo,o_lo) / packs(e_hi,o_hi) / packus:
// lane bytes are [b0 b2 b4 b6 b1 b3 b5 b7 b8 b10 b12 b14 b9 b11 b13 b15].
alignas(64) static const int8_t kFix16[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};

// Pack 4 accumulators (even-lo, even-hi, odd-lo, odd-hi) after >> prec into
// 64 bytes whose in-lane order still needs kFix16.
U8_TARGET static inline __m512i pack_eo(__m512i el, __m512i eh, __m512i ol, __m512i oh, __m128i shift) {
    el = _mm512_sra_epi32(el, shift);
    eh = _mm512_sra_epi32(eh, shift);
    ol = _mm512_sra_epi32(ol, shift);
    oh = _mm512_sra_epi32(oh, shift);
    // packs (int32 -> int16, signed sat) + packus (int16 -> uint8, unsigned sat)
    // == clamp(x, 0, 255) for every int32 x, exactly as torch.
    return _mm512_packus_epi16(_mm512_packs_epi32(el, ol), _mm512_packs_epi32(eh, oh));
}

// Horizontal, one byte per output element (NCHW, NHWC C=1). n_px multiple of 64.
U8_TARGET static void h_single(const uint8_t* src, const Plan& p, uint8_t* dst) {
    const __m512i m = _mm512_set1_epi32(0x00FF00FF);
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    auto block = [&](int64_t xb) U8_TARGET {
        const __m512i g = _mm512_i32gather_epi32(_mm512_load_si512(p.h_idx + xb), src, 1);
        __m512i acc = mac(rnd, _mm512_and_si512(g, m), _mm512_load_si512(p.h_w02 + xb));
        acc = mac(acc, _mm512_and_si512(_mm512_srli_epi32(g, 8), m), _mm512_load_si512(p.h_w13 + xb));
        return _mm512_sra_epi32(acc, sh);
    };
    for (int64_t x = 0; x < p.padded_px; x += 64) {
        // named registers (no __m512i arrays on the stack)
        const __m512i r0 = block(x), r1 = block(x + 16), r2 = block(x + 32), r3 = block(x + 48);
        const __m512i packed = _mm512_packus_epi16(_mm512_packs_epi32(r0, r1),
                                                   _mm512_packs_epi32(r2, r3));
        _mm512_store_si512(dst + x, _mm512_permutexvar_epi32(order, packed));
    }
}

// Same as h_single, but the 16 dwords of a block come from two 64-byte loads
// and one vpermt2b (needs VBMI and every block's taps within 128 bytes).
U8_TARGET_VBMI static void h_single_permute(const uint8_t* src, const Plan& p, uint8_t* dst) {
    const __m512i m = _mm512_set1_epi32(0x00FF00FF);
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    auto block = [&](int64_t xb) U8_TARGET_VBMI {
        const uint8_t* b = src + p.h_idx[xb];
        const __m512i g = _mm512_permutex2var_epi8(_mm512_loadu_si512(b), _mm512_load_si512(p.h_perm + xb * 4),
                                                   _mm512_loadu_si512(b + 64));
        __m512i acc = mac(rnd, _mm512_and_si512(g, m), _mm512_load_si512(p.h_w02 + xb));
        acc = mac(acc, _mm512_and_si512(_mm512_srli_epi32(g, 8), m), _mm512_load_si512(p.h_w13 + xb));
        return _mm512_sra_epi32(acc, sh);
    };
    for (int64_t x = 0; x < p.padded_px; x += 64) {
        const __m512i r0 = block(x), r1 = block(x + 16), r2 = block(x + 32), r3 = block(x + 48);
        const __m512i packed = _mm512_packus_epi16(_mm512_packs_epi32(r0, r1), _mm512_packs_epi32(r2, r3));
        _mm512_store_si512(dst + x, _mm512_permutexvar_epi32(order, packed));
    }
}

// Horizontal, NHWC C=2..4 pixel gather. Returns 64 bytes = 16 pixels x 4 bytes
// (bytes for channels >= C are don't-care) in pixel order after kFix16.
U8_TARGET static inline __m512i h_pixel_block(const uint8_t* src, const Plan& p, int64_t px,
                                             __m512i rnd, __m128i sh) {
    const int64_t P = p.padded_px;
    const __m512i m = _mm512_set1_epi16(0x00FF);
    const __m512i g0 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + px), src, 1);
    const __m512i g1 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + P + px), src, 1);
    const __m512i g2 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + 2 * P + px), src, 1);
    const __m512i g3 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + 3 * P + px), src, 1);
    const int32_t* wv = p.p_w + px * 4;
    const __m512i wlo01 = _mm512_load_si512(wv);
    const __m512i whi01 = _mm512_load_si512(wv + 16);
    const __m512i wlo23 = _mm512_load_si512(wv + 32);
    const __m512i whi23 = _mm512_load_si512(wv + 48);
    // even bytes (c0,c2) and odd bytes (c1,c3) as int16
    const __m512i e0 = _mm512_and_si512(g0, m), o0 = _mm512_srli_epi16(g0, 8);
    const __m512i e1 = _mm512_and_si512(g1, m), o1 = _mm512_srli_epi16(g1, 8);
    const __m512i e2 = _mm512_and_si512(g2, m), o2 = _mm512_srli_epi16(g2, 8);
    const __m512i e3 = _mm512_and_si512(g3, m), o3 = _mm512_srli_epi16(g3, 8);
    __m512i el = mac(rnd, _mm512_unpacklo_epi16(e0, e1), wlo01);
    __m512i eh = mac(rnd, _mm512_unpackhi_epi16(e0, e1), whi01);
    __m512i ol = mac(rnd, _mm512_unpacklo_epi16(o0, o1), wlo01);
    __m512i oh = mac(rnd, _mm512_unpackhi_epi16(o0, o1), whi01);
    el = mac(el, _mm512_unpacklo_epi16(e2, e3), wlo23);
    eh = mac(eh, _mm512_unpackhi_epi16(e2, e3), whi23);
    ol = mac(ol, _mm512_unpacklo_epi16(o2, o3), wlo23);
    oh = mac(oh, _mm512_unpackhi_epi16(o2, o3), whi23);
    return pack_eo(el, eh, ol, oh, sh);
}

// With VBMI: one vpermb fixes the order and compacts C=2/3 to 16*C bytes.
template <int C>
U8_TARGET_VBMI static void h_pixel_vbmi(const uint8_t* src, const Plan& p, uint8_t* dst) {
    alignas(64) uint8_t perm[64];
    for (int j = 0; j < 64; ++j) {
        const int pix = std::min(j / C, 15), c = j % C;  // pixel within block, channel
        const int L = pix / 4, k = pix % 4;
        perm[j] = static_cast<uint8_t>(L * 16 + kFix16[k * 4 + c]);
    }
    const __m512i vperm = _mm512_load_si512(perm);
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    for (int64_t px = 0; px < p.padded_px; px += 16) {
        const __m512i v = h_pixel_block(src, p, px, rnd, sh);
        _mm512_storeu_si512(dst + px * C, _mm512_permutexvar_epi8(vperm, v));  // ring has slack
    }
}

// Without VBMI: in-lane pshufb, then lane stores (overlapping, increasing).
template <int C>
U8_TARGET static void h_pixel_pshufb(const uint8_t* src, const Plan& p, uint8_t* dst) {
    alignas(16) int8_t lane[16];
    for (int j = 0; j < 16; ++j) {
        const int k = std::min(j / C, 3), c = j % C;
        lane[j] = (j < 4 * C) ? kFix16[k * 4 + c] : static_cast<int8_t>(-1);
    }
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lane)));
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    for (int64_t px = 0; px < p.padded_px; px += 16) {
        const __m512i v = _mm512_shuffle_epi8(h_pixel_block(src, p, px, rnd, sh), shuf);
        uint8_t* d = dst + px * C;
        if (C == 4) {
            _mm512_storeu_si512(d, v);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm512_castsi512_si128(v));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 4 * C), _mm512_extracti32x4_epi32(v, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 8 * C), _mm512_extracti32x4_epi32(v, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 12 * C), _mm512_extracti32x4_epi32(v, 3));
        }
    }
}

// NHWC C=2..4, window loads: the 4 taps of an output pixel are 4 adjacent
// source pixels = one 16-byte load at xmin*C. Per lane, pshufb builds int16
// pairs (t0c,t1c) / (t2c,t3c) for c = 0..3, vpmaddwd with the pixel's weights.
template <int C, bool Vbmi>
U8_TARGET_VBMI static void h_window(const uint8_t* src, const Plan& p, uint8_t* dst) {
    alignas(16) int8_t ta[16], tb[16], comp[16];
    for (int i = 0; i < 8; ++i) {
        const int c = i / 2, t = i % 2;
        ta[2 * i] = c < C ? static_cast<int8_t>(t * C + c) : static_cast<int8_t>(-1);
        tb[2 * i] = c < C ? static_cast<int8_t>((t + 2) * C + c) : static_cast<int8_t>(-1);
        ta[2 * i + 1] = tb[2 * i + 1] = -1;
    }
    for (int j = 0; j < 16; ++j) {  // in-lane compaction: 4 pixels x 4 bytes -> 4 x C
        comp[j] = j < 4 * C ? static_cast<int8_t>((j / C) * 4 + j % C) : static_cast<int8_t>(-1);
    }
    alignas(64) uint8_t perm[64];   // cross-lane compaction (VBMI)
    for (int j = 0; j < 64; ++j) {
        const int pix = std::min(j / C, 15);
        perm[j] = static_cast<uint8_t>((pix / 4) * 16 + (pix % 4) * 4 + j % C);
    }
    const __m512i sa = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(ta)));
    const __m512i sb = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tb)));
    const __m512i sc = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(comp)));
    const __m512i vperm = _mm512_load_si512(perm);
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    const int32_t* off = p.w_off;
    auto win4 = [&](int64_t px) U8_TARGET {  // lanes: windows of px, px+4, px+8, px+12
        __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[px])));
        v = _mm512_mask_broadcast_i32x4(v, 0x00F0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[px + 4])));
        v = _mm512_mask_broadcast_i32x4(v, 0x0F00, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[px + 8])));
        v = _mm512_mask_broadcast_i32x4(v, 0xF000, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[px + 12])));
        return v;
    };
    auto acc4 = [&](__m512i v, const int32_t* w) U8_TARGET {
        __m512i acc = mac(rnd, _mm512_shuffle_epi8(v, sa), _mm512_load_si512(w));
        acc = mac(acc, _mm512_shuffle_epi8(v, sb), _mm512_load_si512(w + 16));
        return _mm512_sra_epi32(acc, sh);
    };
    for (int64_t px = 0; px < p.padded_px; px += 16) {
        const int32_t* w = p.w_w + px * 8;
        const __m512i a0 = acc4(win4(px + 0), w);
        const __m512i a1 = acc4(win4(px + 1), w + 32);
        const __m512i a2 = acc4(win4(px + 2), w + 64);
        const __m512i a3 = acc4(win4(px + 3), w + 96);
        // lane L -> pixels 4L..4L+3, 4 bytes each (clamp to [0,255] like torch)
        const __m512i v = _mm512_packus_epi16(_mm512_packs_epi32(a0, a1), _mm512_packs_epi32(a2, a3));
        uint8_t* d = dst + px * C;
        if (C == 4) {
            _mm512_storeu_si512(d, v);
        } else if (Vbmi) {
            _mm512_storeu_si512(d, _mm512_permutexvar_epi8(vperm, v));  // ring has slack
        } else {
            const __m512i c = _mm512_shuffle_epi8(v, sc);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm512_castsi512_si128(c));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 4 * C), _mm512_extracti32x4_epi32(c, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 8 * C), _mm512_extracti32x4_epi32(c, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 12 * C), _mm512_extracti32x4_epi32(c, 3));
        }
    }
}

static void horizontal(const uint8_t* src, const Plan& p, uint8_t* dst) {
    if (p.hpath == HPath::Window) {
        switch (p.ce) {
            case 2: p.vbmi ? h_window<2, true>(src, p, dst) : h_window<2, false>(src, p, dst); break;
            case 3: p.vbmi ? h_window<3, true>(src, p, dst) : h_window<3, false>(src, p, dst); break;
            default: h_window<4, false>(src, p, dst); break;
        }
        return;
    }
    if (p.hpath == HPath::Single) {
        p.h_permute ? h_single_permute(src, p, dst) : h_single(src, p, dst);
        return;
    }
    switch (p.ce) {
        case 2: p.vbmi ? h_pixel_vbmi<2>(src, p, dst) : h_pixel_pshufb<2>(src, p, dst); break;
        case 3: p.vbmi ? h_pixel_vbmi<3>(src, p, dst) : h_pixel_pshufb<3>(src, p, dst); break;
        default: h_pixel_pshufb<4>(src, p, dst); break;
    }
}

// Vertical: n bytes from 4 uint8 rows. Rows may be input rows (not padded), so
// the tail is handled with masked (fault-suppressing) loads and stores.
U8_TARGET static inline __m512i v_block(__m512i a, __m512i b, __m512i c, __m512i d,
                                        __m512i w01, __m512i w23, __m512i rnd, __m128i sh,
                                        __m512i fix) {
    const __m512i m = _mm512_set1_epi16(0x00FF);
    const __m512i ea = _mm512_and_si512(a, m), oa = _mm512_srli_epi16(a, 8);
    const __m512i eb = _mm512_and_si512(b, m), ob = _mm512_srli_epi16(b, 8);
    const __m512i ec = _mm512_and_si512(c, m), oc = _mm512_srli_epi16(c, 8);
    const __m512i ed = _mm512_and_si512(d, m), od = _mm512_srli_epi16(d, 8);
    __m512i el = mac(rnd, _mm512_unpacklo_epi16(ea, eb), w01);
    __m512i eh = mac(rnd, _mm512_unpackhi_epi16(ea, eb), w01);
    __m512i ol = mac(rnd, _mm512_unpacklo_epi16(oa, ob), w01);
    __m512i oh = mac(rnd, _mm512_unpackhi_epi16(oa, ob), w01);
    el = mac(el, _mm512_unpacklo_epi16(ec, ed), w23);
    eh = mac(eh, _mm512_unpackhi_epi16(ec, ed), w23);
    ol = mac(ol, _mm512_unpacklo_epi16(oc, od), w23);
    oh = mac(oh, _mm512_unpackhi_epi16(oc, od), w23);
    return _mm512_shuffle_epi8(pack_eo(el, eh, ol, oh, sh), fix);
}

U8_TARGET static void vertical(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
                               int32_t w01, int32_t w23, unsigned prec, uint8_t* out, int64_t n) {
    const __m512i vw01 = _mm512_set1_epi32(w01);
    const __m512i vw23 = _mm512_set1_epi32(w23);
    const __m512i rnd = _mm512_set1_epi32(1 << (prec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(prec));
    const __m512i fix = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(kFix16)));
    int64_t x = 0;
    for (; x + 64 <= n; x += 64) {
        const __m512i v = v_block(_mm512_loadu_si512(r0 + x), _mm512_loadu_si512(r1 + x),
                                  _mm512_loadu_si512(r2 + x), _mm512_loadu_si512(r3 + x),
                                  vw01, vw23, rnd, sh, fix);
        _mm512_storeu_si512(out + x, v);
    }
    if (x < n) {
        const __mmask64 k = _bzhi_u64(~0ull, static_cast<unsigned>(n - x));
        const __m512i v = v_block(_mm512_maskz_loadu_epi8(k, r0 + x), _mm512_maskz_loadu_epi8(k, r1 + x),
                                  _mm512_maskz_loadu_epi8(k, r2 + x), _mm512_maskz_loadu_epi8(k, r3 + x),
                                  vw01, vw23, rnd, sh, fix);
        _mm512_mask_storeu_epi8(out + x, k, v);
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
struct ThreadScratch {
    AlignedBuffer ring;
    AlignedBuffer pad;
};

void bicubic_resize_u8(
    const uint8_t* input, uint8_t* output,
    int64_t batches, int64_t channels,
    int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out,
    bool channels_last, bool align_corners) {
    if (height_in == height_out && width_in == width_out) {
        std::memcpy(output, input, static_cast<size_t>(batches * channels * height_in * width_in));
        return;
    }
    const std::shared_ptr<const Plan> plan_ptr = get_plan(
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners);
    const Plan& p = *plan_ptr;

    const int64_t planes = channels_last ? 1 : channels;
    const int64_t rows = batches * planes * height_out;
    const int64_t total_in = batches * channels * height_in * width_in;
    const int64_t rs = p.ring_stride;
    const bool need_h = p.hpath != HPath::None;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (g_opt.min_work_per_thread > 0) {
        threads = static_cast<int>(std::max<int64_t>(
            1, std::min<int64_t>(threads, rows * p.out_row / g_opt.min_work_per_thread)));
    }
    threads = static_cast<int>(std::min<int64_t>(threads, rows));
#endif

    #pragma omp parallel num_threads(threads) if (threads > 1)
    {
        int tc = 1, tid = 0;
#ifdef _OPENMP
        tc = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        const int64_t begin = rows * tid / tc;
        const int64_t end = rows * (tid + 1) / tc;

        static thread_local ThreadScratch ts;
        uint8_t* ring = ts.ring.get(static_cast<size_t>(4 * rs));
        uint8_t* slots[4] = {ring, ring + rs, ring + 2 * rs, ring + 3 * rs};
        int64_t keys[4] = {-1, -1, -1, -1};

        // Horizontally resampled source row `key` (= plane * H_in + y_in).
        auto h_row = [&](int64_t key, const int64_t* keep, int nkeep) -> const uint8_t* {
            const uint8_t* src = input + key * p.in_row;
            if (!need_h) return src;
            for (int c = 0; c < 4; ++c) {
                if (keys[c] == key) return slots[c];
            }
            int slot = 0;
            for (int c = 0; c < 4; ++c) {
                bool used = false;
                for (int o = 0; o < nkeep; ++o) used |= keys[c] == keep[o];
                if (!used) { slot = c; break; }
            }
            if (key * p.in_row + p.max_read_end > total_in) {
                // tensor tail: the 4-byte gathers could read past the input
                // (the copy must cover everything a kernel may read: max_read_end)
                const int64_t padded_len = std::max<int64_t>(p.in_row, p.max_read_end);
                uint8_t* padded = ts.pad.get(static_cast<size_t>(padded_len));
                std::memcpy(padded, src, static_cast<size_t>(p.in_row));
                std::memset(padded + p.in_row, 0, static_cast<size_t>(padded_len - p.in_row));
                src = padded;
            }
            horizontal(src, p, slots[slot]);
            keys[slot] = key;
            return slots[slot];
        };

        for (int64_t row = begin; row < end; ++row) {
            const int64_t y = row % height_out;
            const int64_t plane = row / height_out;
            uint8_t* out_row = output + row * p.out_row;
            if (!p.need_v) {
                const int64_t key = plane * height_in + y;
                std::memcpy(out_row, h_row(key, &key, 1), static_cast<size_t>(p.out_row));
                continue;
            }
            int64_t need[4];
            for (int j = 0; j < 4; ++j) need[j] = plane * height_in + p.v_rows[y][j];
            const uint8_t* r[4];
            for (int j = 0; j < 4; ++j) r[j] = h_row(need[j], need, 4);
            vertical(r[0], r[1], r[2], r[3], p.v_w01[y], p.v_w23[y], p.vprec, out_row, p.out_row);
        }
    }
}

bool set_option(const std::string& name, int value) {
    if (name == "vbmi") g_opt.vbmi = value;
    else if (name == "window") g_opt.window = value;
    else if (name == "permute") g_opt.permute = value;
    else if (name == "plan_cache") g_opt.plan_cache = value;
    else if (name == "min_work_per_thread") g_opt.min_work_per_thread = value;
    else return false;
    return true;
}

}  // namespace bicubic_u8

#ifndef AVX512_BICUBIC_NO_TORCH
namespace {

torch::Tensor avx512_bicubic_u8_resize(
    const torch::Tensor& input, torch::IntArrayRef output_size, bool align_corners) {
    if (!avx512_resize::has_avx512bw()) {
        throw std::runtime_error(
            "AVX512BW is not available on this CPU or OS. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
    TORCH_CHECK(input.device().is_cpu(), "Input tensor must be on CPU");
    TORCH_CHECK(input.dtype() == torch::kByte, "Input tensor must be uint8");
    TORCH_CHECK(output_size.size() == 2, "Output size must be 2D (H, W)");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H_in = input.size(2), W_in = input.size(3);
    const int64_t H_out = output_size[0], W_out = output_size[1];
    TORCH_CHECK(H_in > 0 && W_in > 0 && H_out > 0 && W_out > 0,
                "Input and output spatial dimensions must be positive");
    if (C < 1 || C > 4) {
        throw std::runtime_error(
            "AVX512 uint8 bicubic supports 1-4 channels. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(W_in * C + 4 < (int64_t{1} << 31), "Row too large for int32 gather offsets");
    const bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);
    TORCH_CHECK(is_channels_last || input.is_contiguous(),
                "Input must be contiguous NCHW or channels-last");
    torch::Tensor output = is_channels_last
        ? torch::empty({N, C, H_out, W_out}, input.options(), torch::MemoryFormat::ChannelsLast)
        : torch::empty({N, C, H_out, W_out}, input.options());
    if (N == 0) return output;
    bicubic_u8::bicubic_resize_u8(input.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(),
                                  N, C, H_in, W_in, H_out, W_out, is_channels_last, align_corners);
    return output;
}

bool check_avx512bw() { return avx512_resize::has_avx512bw(); }
std::string get_version() { return "0.1.0-u8-torch-exact"; }
std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bicubic, uint8 fixed-point, torch-exact) v0.1.0\n";
    info += std::string("AVX512-VBMI: ") + (avx512_resize::has_avx512vbmi() ? "yes" : "no") + "\n";
#if defined(__GNUC__)
    info += "Compiler: GCC " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
            std::to_string(__GNUC_PATCHLEVEL__) + "\n";
#endif
    return info;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "AVX-512 uint8 bicubic resize, bit-exact with torch's native uint8 path";
    m.def("resize", &avx512_bicubic_u8_resize,
          "AVX-512 uint8 bicubic resize (antialias=False), bit-exact with torch",
          py::arg("input"), py::arg("output_size"), py::arg("align_corners"));
    m.def("set_option", &bicubic_u8::set_option, "Ablation: vbmi | window | permute | plan_cache | min_work_per_thread",
          py::arg("name"), py::arg("value"));
    m.def("check_avx512bw", &check_avx512bw, "Check if AVX512BW is available");
    m.def("get_version", &get_version, "Get version information");
    m.def("get_build_info", &get_build_info, "Get build information");
}
#endif  // AVX512_BICUBIC_NO_TORCH
