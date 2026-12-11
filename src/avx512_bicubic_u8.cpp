/*
 * AVX-512 uint8 Bicubic Resize, bit-exact with PyTorch's native uint8 path
 * (F.interpolate(x_uint8, mode="bicubic", antialias=False), CPU), v0.2.1.
 *
 * Single source file (same layout as the fp32 avx512_bicubic.cpp):
 *   avx512_bicubic_u8.cpp + avx512_resize_common.h
 *
 * Arithmetic model (bit-exact with torch; validated against torch 2.15.0):
 *   - scale / source index in double; source index NOT clamped at 0;
 *     idx = min(floor(src), in-1), lambda = clamp(src - idx, 0, 1).
 *   - taps idx-1 .. idx+2, Keys cubic a = -0.75 (double); out-of-range taps
 *     folded into the edge pixel; window stored as (xmin, xsize <= 4).
 *   - weights normalised by their sum, quantised to int16 with precision p =
 *     first p in [0,22) with int(0.5 + wt_max * 2^(p+1)) >= 2^15, where wt_max
 *     is the max over BOTH raw and folded weights; round half away from zero.
 *   - horizontal pass, then vertical; each pass
 *       out = clamp((2^(p-1) + sum_j w_j * in_j) >> p, 0, 255)
 *     with a uint8 intermediate image. A pass is skipped if that size is unchanged.
 *
 * Optimizations (all bit-exact, each switchable with set_option):
 *   "vnni"          AVX512-VNNI vpdpwssd instead of vpmaddwd + vpaddd.
 *   "permute"       1 byte/elem rows (NCHW, NHWC C=1): 2x64B loads + vpermt2b
 *                   instead of a dword gather when 16 outputs span <= 128 bytes.
 *   "permute_split" strong downscale: each 8-output half gets its own 128-byte
 *                   window (4 loads + 2 vpermt2b + blend). Gather beyond ~17x.
 *   "window"        NHWC C=2..4: one 16-byte load = the 4 tap pixels of an output.
 *   "two_phase"     multi-threaded: horizontal rows computed once into a shared
 *                   uint8 image, barrier, then vertical. Auto (-1) when the
 *                   per-thread ring scheme would redo > 20% of horizontal rows.
 *
 * How one file holds several ISA versions of the same kernels:
 *   GCC only emits vpdpwssd / vpermt2b inside functions whose target attribute
 *   enables VNNI / VBMI, and a target attribute cannot depend on a template
 *   parameter. The kernel section below (between the BICUBIC_U8_KERNEL_PASS
 *   guards) is therefore compiled four times by having this file include
 *   itself, each time with a different namespace / target / feature macros:
 *     k_base (AVX512BW), k_vbmi, k_vnni, k_vbmi_vnni.
 *   build_plan() picks one at run time from CPUID and the options, so a CPU
 *   without VBMI/VNNI never executes those instructions. No -march is needed.
 */

// ===========================================================================
// Part 1 (first pass only): includes, options, weight tables, Plan
// ===========================================================================
#ifndef BICUBIC_U8_KERNEL_PASS

#ifndef AVX512_BICUBIC_NO_TORCH
#include <torch/extension.h>
#endif
#include "avx512_resize_common.h"
#include "avx512_auto_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define U8_TARGET_BASE __attribute__((target("avx512f,avx512bw,avx512vl,bmi2")))
#define U8_TARGET_VBMI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")))
#define U8_TARGET_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,bmi2")))
#define U8_TARGET_VBMI_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,bmi2")))
#else
#define U8_TARGET_BASE
#define U8_TARGET_VBMI
#define U8_TARGET_VNNI
#define U8_TARGET_VBMI_VNNI
#endif

// File name used for the self-include (robust to renaming and build dirs).
#if defined(__FILE_NAME__)
#define BICUBIC_U8_SELF __FILE_NAME__
#else
#define BICUBIC_U8_SELF "avx512_bicubic_u8.cpp"
#endif

namespace bicubic_u8 {

// ---------------------------------------------------------------------------
// Options (-1 = auto/on, 0 = off)
// ---------------------------------------------------------------------------
struct Options {
    int vbmi = -1;                    // vpermb / vpermt2b paths (if the CPU has VBMI)
    int vnni = -1;                    // vpdpwssd (if the CPU has VNNI)
    int window = -1;                  // NHWC C>=2: 16-byte window loads (0: per-tap pixel gathers)
    int permute = -1;                 // 1 byte/elem rows: vpermt2b instead of gather (needs VBMI)
    int permute_split = -1;           // allow the 8+8 split permute for strong downscale
    int two_phase = -1;               // -1 auto, 0 never, 1 always (when >1 thread and both passes)
    int compact_two_phase = -1;       // 0: two-phase tmp has all height_in rows (legacy layout),
                                      // -1/1: only the rows_needed rows per plane (compact layout)
    int plan_cache = -1;              // reuse tables across calls
    int min_work_per_thread = 32768;  // output bytes per thread; 0 = all threads
};
// Global config: stored atomically as a whole so a concurrent set_option /
// auto-configure can never be observed half-applied. Readers take one
// consistent snapshot per call (called once per resize, not per row).
static std::atomic<Options> g_opt{Options{}};
static Options opt_snapshot() {
    return g_opt.load(std::memory_order_relaxed);
}
static void opt_store(const Options& o) {
    g_opt.store(o, std::memory_order_relaxed);
}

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
    unsigned precision = 0;
    std::vector<int64_t> xmin;               // first source index of the window
    std::vector<int64_t> xsize;              // window length (1..4)
    std::vector<std::array<int16_t, 4>> w;   // int16 weights, 0 for j >= xsize
};

static AxisTable build_axis(int64_t in, int64_t out, bool align_corners) {
    constexpr int K = 4;
    AxisTable t;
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

// Grow-only scratch buffers and round_up come from avx512_resize_common.h.
using avx512_resize::round_up;
using avx512_resize::AlignedBuffer;

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------
enum class HPath { None, Single, Pixel, Window };
enum class HMode { Gather, Perm16, Perm8 };

struct Plan;
using HorizontalFn = void (*)(const uint8_t*, const Plan&, uint8_t*);
using VerticalFn = void (*)(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                            int32_t, int32_t, unsigned, uint8_t*, int64_t);

struct Plan {
    std::array<int64_t, 13> key{};
    int64_t ce = 1;  // bytes per pixel within a row (NHWC: C, NCHW: 1)
    int64_t width_in = 0, width_out = 0, height_in = 0, height_out = 0;
    int64_t in_row = 0, out_row = 0;  // bytes per row
    bool vbmi = false, vnni = false;
    HorizontalFn horizontal = nullptr;
    VerticalFn vertical = nullptr;

    // Horizontal
    HPath hpath = HPath::None;
    HMode h_mode = HMode::Gather;
    unsigned hprec = 0;
    int64_t padded_px = 0;       // width_out rounded up (Single: 64, else 16)
    int64_t max_read_end = 0;    // max byte index (exclusive) read from a source row
    int32_t* h_idx = nullptr;    // Single: [P] byte offset of tap 0
    int32_t* h_w02 = nullptr;    // Single: [P] (w0,w2)
    int32_t* h_w13 = nullptr;    // Single: [P] (w1,w3)
    int32_t* h_base = nullptr;   // Single+permute: [P/8] 128-byte window start per 8 outputs
    uint8_t* h_perm = nullptr;   // Single+permute: [P*4] vpermt2b byte indices
    int32_t* p_off = nullptr;    // Pixel: [4][P] byte offset of tap j's pixel
    int32_t* p_w = nullptr;      // Pixel: per 16-px block 4 vectors: lo01, hi01, lo23, hi23
    int32_t* w_off = nullptr;    // Window: [P] byte offset of the 4-pixel window (xmin * C)
    int32_t* w_w = nullptr;      // Window: per 16-px block 8 vectors: W01_k, W23_k (k = 0..3)
    avx512_resize::AlignedBuffer storage;   // 64B-aligned plan table arena

    // Vertical
    bool need_v = false;
    unsigned vprec = 0;
    std::vector<std::array<int64_t, 4>> v_rows;  // clamped source rows (weight 0 beyond xsize)
    std::vector<int32_t> v_w01, v_w23;
    std::vector<int64_t> rows_needed;  // sorted distinct source rows used by the vertical pass
    std::vector<int32_t> compact_of;   // [height_in] source row -> compact two-phase slot (-1 unused)

    int64_t ring_stride = 0;  // bytes per horizontally resampled row (>= 64B slack)
};

}  // namespace bicubic_u8

#endif  // !BICUBIC_U8_KERNEL_PASS (Part 1)

// ===========================================================================
// Part 2 (kernel passes only): SIMD kernels, compiled once per ISA variant.
//   U8K_NS      namespace for this variant
//   U8K_TARGET  target attribute for every function here
//   U8K_VBMI    1 if AVX512-VBMI may be used (vpermb / vpermt2b)
//   U8K_VNNI    1 if AVX512-VNNI may be used (vpdpwssd)
// All arithmetic is integer. vpdpwssd == vpmaddwd + vpaddd here (no saturation;
// a pixel is <= 255, so a product pair can never overflow int32).
// ===========================================================================
#ifdef BICUBIC_U8_KERNEL_PASS

namespace bicubic_u8 {
namespace U8K_NS {

U8K_TARGET static inline __m512i mac(__m512i acc, __m512i pairs, __m512i w) {
#if U8K_VNNI
    return _mm512_dpwssd_epi32(acc, pairs, w);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, w));
#endif
}

// In-lane byte order fix after packs(e_lo,o_lo) / packs(e_hi,o_hi) / packus.
alignas(64) static const int8_t kFix16[16] = {0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15};

// >> prec, then packs (int32->int16, signed sat) + packus (int16->uint8):
// == clamp(x, 0, 255) for every int32 x, exactly as torch.
U8K_TARGET static inline __m512i pack_eo(__m512i el, __m512i eh, __m512i ol, __m512i oh, __m128i shift) {
    el = _mm512_sra_epi32(el, shift);
    eh = _mm512_sra_epi32(eh, shift);
    ol = _mm512_sra_epi32(ol, shift);
    oh = _mm512_sra_epi32(oh, shift);
    return _mm512_packus_epi16(_mm512_packs_epi32(el, ol), _mm512_packs_epi32(eh, oh));
}

// ---------------------------------------------------------------------------
// Horizontal, one byte per output element (NCHW, NHWC C=1).
// The 4 taps of output x are the 4 bytes at h_idx[x]; the dword is split into
// int16 pairs (t0,t2) and (t1,t3) and multiplied with (w0,w2) / (w1,w3).
// ---------------------------------------------------------------------------
U8K_TARGET static inline __m512i single_acc(__m512i g, const Plan& p, int64_t xb, __m512i rnd, __m128i sh) {
    const __m512i m = _mm512_set1_epi32(0x00FF00FF);
    __m512i acc = mac(rnd, _mm512_and_si512(g, m), _mm512_load_si512(p.h_w02 + xb));
    acc = mac(acc, _mm512_and_si512(_mm512_srli_epi32(g, 8), m), _mm512_load_si512(p.h_w13 + xb));
    return _mm512_sra_epi32(acc, sh);
}

U8K_TARGET static inline void single_store64(uint8_t* dst, __m512i r0, __m512i r1, __m512i r2, __m512i r3) {
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i packed = _mm512_packus_epi16(_mm512_packs_epi32(r0, r1), _mm512_packs_epi32(r2, r3));
    _mm512_store_si512(dst, _mm512_permutexvar_epi32(order, packed));
}

U8K_TARGET static void h_single_gather(const uint8_t* src, const Plan& p, uint8_t* dst) {
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    for (int64_t x = 0; x < p.padded_px; x += 64) {
        const __m512i r0 = single_acc(_mm512_i32gather_epi32(_mm512_load_si512(p.h_idx + x), src, 1), p, x, rnd, sh);
        const __m512i r1 = single_acc(_mm512_i32gather_epi32(_mm512_load_si512(p.h_idx + x + 16), src, 1), p, x + 16, rnd, sh);
        const __m512i r2 = single_acc(_mm512_i32gather_epi32(_mm512_load_si512(p.h_idx + x + 32), src, 1), p, x + 32, rnd, sh);
        const __m512i r3 = single_acc(_mm512_i32gather_epi32(_mm512_load_si512(p.h_idx + x + 48), src, 1), p, x + 48, rnd, sh);
        single_store64(dst + x, r0, r1, r2, r3);
    }
}

#if U8K_VBMI
// Gather replaced by byte permutes from 64B loads.
//   Perm16: 16 outputs read <= 128 bytes from h_base[2k]: 2 loads + 1 vpermt2b.
//   Perm8 : each 8-output half reads <= 128 bytes from its own base h_base[2k+h]:
//           4 loads + 2 vpermt2b + 1 blend (covers downscale up to ~17x).
template <bool Split>
U8K_TARGET static inline __m512i perm_dwords(const uint8_t* src, const Plan& p, int64_t xb) {
    const __m512i idx = _mm512_load_si512(p.h_perm + xb * 4);
    const uint8_t* b0 = src + p.h_base[xb / 8];
    const __m512i g0 = _mm512_permutex2var_epi8(_mm512_loadu_si512(b0), idx, _mm512_loadu_si512(b0 + 64));
    if (!Split) return g0;
    const uint8_t* b1 = src + p.h_base[xb / 8 + 1];
    const __m512i g1 = _mm512_permutex2var_epi8(_mm512_loadu_si512(b1), idx, _mm512_loadu_si512(b1 + 64));
    return _mm512_mask_mov_epi32(g0, static_cast<__mmask16>(0xFF00), g1);
}

template <bool Split>
U8K_TARGET static void h_single_permute(const uint8_t* src, const Plan& p, uint8_t* dst) {
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    for (int64_t x = 0; x < p.padded_px; x += 64) {
        const __m512i r0 = single_acc(perm_dwords<Split>(src, p, x), p, x, rnd, sh);
        const __m512i r1 = single_acc(perm_dwords<Split>(src, p, x + 16), p, x + 16, rnd, sh);
        const __m512i r2 = single_acc(perm_dwords<Split>(src, p, x + 32), p, x + 32, rnd, sh);
        const __m512i r3 = single_acc(perm_dwords<Split>(src, p, x + 48), p, x + 48, rnd, sh);
        single_store64(dst + x, r0, r1, r2, r3);
    }
}
#endif  // U8K_VBMI

// ---------------------------------------------------------------------------
// Horizontal, NHWC C=2..4, window loads: the 4 taps of output pixel x are 4
// adjacent source pixels = one 16-byte load at xmin*C. Lane L of the vector
// for sub-block k holds the window of pixel 4L+k.
// ---------------------------------------------------------------------------
U8K_TARGET static inline __m512i window_acc(const uint8_t* src, const int32_t* off, const int32_t* w,
                                            __m512i sa, __m512i sb, __m512i rnd, __m128i sh) {
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[0])));
    v = _mm512_mask_broadcast_i32x4(v, 0x00F0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[4])));
    v = _mm512_mask_broadcast_i32x4(v, 0x0F00, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[8])));
    v = _mm512_mask_broadcast_i32x4(v, 0xF000, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off[12])));
    __m512i acc = mac(rnd, _mm512_shuffle_epi8(v, sa), _mm512_load_si512(w));
    acc = mac(acc, _mm512_shuffle_epi8(v, sb), _mm512_load_si512(w + 16));
    return _mm512_sra_epi32(acc, sh);
}

template <int C>
U8K_TARGET static void h_window(const uint8_t* src, const Plan& p, uint8_t* dst) {
    alignas(16) int8_t ta[16], tb[16];
    for (int i = 0; i < 8; ++i) {
        const int c = i / 2, t = i % 2;
        ta[2 * i] = c < C ? static_cast<int8_t>(t * C + c) : static_cast<int8_t>(-1);
        tb[2 * i] = c < C ? static_cast<int8_t>((t + 2) * C + c) : static_cast<int8_t>(-1);
        ta[2 * i + 1] = tb[2 * i + 1] = -1;
    }
    const __m512i sa = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(ta)));
    const __m512i sb = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(tb)));
#if U8K_VBMI
    alignas(64) uint8_t perm[64];   // cross-lane compaction to 16*C contiguous bytes
    for (int j = 0; j < 64; ++j) {
        const int pix = std::min(j / C, 15);
        perm[j] = static_cast<uint8_t>((pix / 4) * 16 + (pix % 4) * 4 + j % C);
    }
    const __m512i vperm = _mm512_load_si512(perm);
#else
    alignas(16) int8_t comp[16];    // in-lane compaction: 4 pixels x 4 bytes -> 4 x C
    for (int j = 0; j < 16; ++j) {
        comp[j] = j < 4 * C ? static_cast<int8_t>((j / C) * 4 + j % C) : static_cast<int8_t>(-1);
    }
    const __m512i sc = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(comp)));
#endif
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    const int32_t* off = p.w_off;
    for (int64_t px = 0; px < p.padded_px; px += 16) {
        const int32_t* w = p.w_w + px * 8;
        const __m512i a0 = window_acc(src, off + px + 0, w + 0, sa, sb, rnd, sh);
        const __m512i a1 = window_acc(src, off + px + 1, w + 32, sa, sb, rnd, sh);
        const __m512i a2 = window_acc(src, off + px + 2, w + 64, sa, sb, rnd, sh);
        const __m512i a3 = window_acc(src, off + px + 3, w + 96, sa, sb, rnd, sh);
        // lane L -> pixels 4L..4L+3, 4 bytes each (clamp to [0,255] like torch)
        const __m512i v = _mm512_packus_epi16(_mm512_packs_epi32(a0, a1), _mm512_packs_epi32(a2, a3));
        uint8_t* d = dst + px * C;
        if (C == 4) {
            _mm512_storeu_si512(d, v);
        } else {
#if U8K_VBMI
            _mm512_storeu_si512(d, _mm512_permutexvar_epi8(vperm, v));  // ring rows have >= 64B slack
#else
            const __m512i c = _mm512_shuffle_epi8(v, sc);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm512_castsi512_si128(c));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 4 * C), _mm512_extracti32x4_epi32(c, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 8 * C), _mm512_extracti32x4_epi32(c, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 12 * C), _mm512_extracti32x4_epi32(c, 3));
#endif
        }
    }
}

// NHWC C=2..4, per-tap pixel gathers (ablation fallback, window=0).
template <int C>
U8K_TARGET static void h_pixel(const uint8_t* src, const Plan& p, uint8_t* dst) {
    alignas(16) int8_t lane[16];
    for (int j = 0; j < 16; ++j) {
        const int k = std::min(j / C, 3), c = j % C;
        lane[j] = (j < 4 * C) ? kFix16[k * 4 + c] : static_cast<int8_t>(-1);
    }
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lane)));
    const __m512i rnd = _mm512_set1_epi32(1 << (p.hprec - 1));
    const __m128i sh = _mm_cvtsi32_si128(static_cast<int>(p.hprec));
    const __m512i m = _mm512_set1_epi16(0x00FF);
    const int64_t P = p.padded_px;
    for (int64_t px = 0; px < P; px += 16) {
        const __m512i g0 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + px), src, 1);
        const __m512i g1 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + P + px), src, 1);
        const __m512i g2 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + 2 * P + px), src, 1);
        const __m512i g3 = _mm512_i32gather_epi32(_mm512_load_si512(p.p_off + 3 * P + px), src, 1);
        const int32_t* wv = p.p_w + px * 4;
        const __m512i wlo01 = _mm512_load_si512(wv), whi01 = _mm512_load_si512(wv + 16);
        const __m512i wlo23 = _mm512_load_si512(wv + 32), whi23 = _mm512_load_si512(wv + 48);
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
        const __m512i v = _mm512_shuffle_epi8(pack_eo(el, eh, ol, oh, sh), shuf);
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

static void horizontal(const uint8_t* src, const Plan& p, uint8_t* dst) {
    switch (p.hpath) {
        case HPath::Single:
#if U8K_VBMI
            if (p.h_mode == HMode::Perm16) { h_single_permute<false>(src, p, dst); return; }
            if (p.h_mode == HMode::Perm8) { h_single_permute<true>(src, p, dst); return; }
#endif
            h_single_gather(src, p, dst);
            return;
        case HPath::Window:
            if (p.ce == 2) h_window<2>(src, p, dst);
            else if (p.ce == 3) h_window<3>(src, p, dst);
            else h_window<4>(src, p, dst);
            return;
        case HPath::Pixel:
            if (p.ce == 2) h_pixel<2>(src, p, dst);
            else if (p.ce == 3) h_pixel<3>(src, p, dst);
            else h_pixel<4>(src, p, dst);
            return;
        default:
            return;
    }
}

// ---------------------------------------------------------------------------
// Vertical: n bytes from 4 uint8 rows, 64 per iteration, masked tail.
// ---------------------------------------------------------------------------
U8K_TARGET static inline __m512i v_block(__m512i a, __m512i b, __m512i c, __m512i d,
                                         __m512i w01, __m512i w23, __m512i rnd, __m128i sh, __m512i fix) {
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

U8K_TARGET static void vertical(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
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

}  // namespace U8K_NS
}  // namespace bicubic_u8

#endif  // BICUBIC_U8_KERNEL_PASS (Part 2)

// ===========================================================================
// Part 3 (first pass only): instantiate Part 2 per ISA, plan builder, driver,
// PyTorch binding.
// ===========================================================================
#ifndef BICUBIC_U8_KERNEL_PASS

#define BICUBIC_U8_KERNEL_PASS

#define U8K_NS k_base
#define U8K_TARGET U8_TARGET_BASE
#define U8K_VBMI 0
#define U8K_VNNI 0
#include BICUBIC_U8_SELF
#undef U8K_NS
#undef U8K_TARGET
#undef U8K_VBMI
#undef U8K_VNNI

#define U8K_NS k_vbmi
#define U8K_TARGET U8_TARGET_VBMI
#define U8K_VBMI 1
#define U8K_VNNI 0
#include BICUBIC_U8_SELF
#undef U8K_NS
#undef U8K_TARGET
#undef U8K_VBMI
#undef U8K_VNNI

#define U8K_NS k_vnni
#define U8K_TARGET U8_TARGET_VNNI
#define U8K_VBMI 0
#define U8K_VNNI 1
#include BICUBIC_U8_SELF
#undef U8K_NS
#undef U8K_TARGET
#undef U8K_VBMI
#undef U8K_VNNI

#define U8K_NS k_vbmi_vnni
#define U8K_TARGET U8_TARGET_VBMI_VNNI
#define U8K_VBMI 1
#define U8K_VNNI 1
#include BICUBIC_U8_SELF
#undef U8K_NS
#undef U8K_TARGET
#undef U8K_VBMI
#undef U8K_VNNI

#undef BICUBIC_U8_KERNEL_PASS

namespace bicubic_u8 {

// Per-call auto-configure master switch (rules in avx512_auto_config.h).
// Any explicit set_option call (e.g. from the tuning harness) disables it so
// pinned values are kept.
static std::atomic<bool> g_auto_config_enabled{true};
void set_auto_config_enabled(bool enabled) {
    g_auto_config_enabled.store(enabled, std::memory_order_relaxed);
}
bool is_auto_config_enabled() {
    return g_auto_config_enabled.load(std::memory_order_relaxed);
}

// Apply the central rules for one geometry to g_opt (must hold no locks;
// called single-threaded at dispatch time).
static void auto_configure_u8_bicubic(
    int64_t batch, int64_t channels, int64_t h_in, int64_t w_in,
    int64_t h_out, int64_t w_out, bool channels_last) {
    const auto cfg = avx512_resize::auto_configure_bicubic_u8(
        batch, h_in, w_in, h_out, w_out, channels_last);
    Options o = opt_snapshot();
    o.vbmi = cfg.vbmi; o.vnni = cfg.vnni; o.window = cfg.window;
    o.permute = cfg.permute; o.permute_split = cfg.permute_split;
    o.two_phase = cfg.two_phase; o.plan_cache = cfg.plan_cache;
    o.compact_two_phase = cfg.compact_two_phase;
    o.min_work_per_thread = cfg.min_work_per_thread;
    opt_store(o);
}

static std::shared_ptr<const Plan> build_plan(
    const std::array<int64_t, 13>& key, const Options& opt, int64_t channels, bool channels_last,
    int64_t height_in, int64_t width_in, int64_t height_out, int64_t width_out,
    bool align_corners) {
    auto plan = std::make_shared<Plan>();
    Plan& p = *plan;
    p.key = key;
    p.ce = channels_last ? channels : 1;
    p.width_in = width_in;
    p.width_out = width_out;
    p.height_in = height_in;
    p.height_out = height_out;
    p.in_row = width_in * p.ce;
    p.out_row = width_out * p.ce;
    p.vbmi = opt.vbmi != 0;   // VBMI is a hard entry requirement
    p.vnni = opt.vnni != 0 && avx512_resize::has_avx512vnni();
    if (p.vbmi && p.vnni) { p.horizontal = k_vbmi_vnni::horizontal; p.vertical = k_vbmi_vnni::vertical; }
    else if (p.vbmi) { p.horizontal = k_vbmi::horizontal; p.vertical = k_vbmi::vertical; }
    else if (p.vnni) { p.horizontal = k_vnni::horizontal; p.vertical = k_vnni::vertical; }
    else { p.horizontal = k_base::horizontal; p.vertical = k_base::vertical; }

    if (width_in != width_out) {
        const AxisTable ax = build_axis(width_in, width_out, align_corners);
        p.hprec = ax.precision;
        p.hpath = p.ce == 1 ? HPath::Single : (opt.window != 0 ? HPath::Window : HPath::Pixel);
        p.padded_px = round_up(width_out, p.hpath == HPath::Single ? 64 : 16);
        const int64_t P = p.padded_px;
        // int32 slots: Single 3P + P (perm bytes) + P/8; Window P + 8P; Pixel 4P + 4P
        const size_t n32 = p.hpath == HPath::Single ? static_cast<size_t>(4 * P + P / 8 + 16)
                         : p.hpath == HPath::Window ? static_cast<size_t>(9 * P)
                                                   : static_cast<size_t>(8 * P);
        p.storage.get(n32 * 4 + 128);   // 64B-aligned arena
        int32_t* base = reinterpret_cast<int32_t*>(p.storage.ptr);
        p.max_read_end = 0;
        if (p.hpath == HPath::Single) {
            p.h_idx = base;
            p.h_w02 = base + P;
            p.h_w13 = base + 2 * P;
            p.h_perm = reinterpret_cast<uint8_t*>(base + 3 * P);   // P*4 bytes, 64B aligned
            p.h_base = base + 4 * P;
            for (int64_t x = 0; x < P; ++x) {
                const int64_t vx = std::min(x, width_out - 1);
                const auto& w = ax.w[vx];
                p.h_idx[x] = static_cast<int32_t>(ax.xmin[vx]);
                p.h_w02[x] = pair16(w[0], w[2]);
                p.h_w13[x] = pair16(w[1], w[3]);
                p.max_read_end = std::max<int64_t>(p.max_read_end, ax.xmin[vx] + 4);
            }
            // Permute modes. xmin is non-decreasing in x, so a group's span is
            // h_idx[last] + 4 - h_idx[first].
            p.h_mode = HMode::Gather;
            if (p.vbmi && opt.permute != 0) {
                auto fits = [&](int64_t group) {
                    for (int64_t b = 0; b < P; b += group) {
                        if (p.h_idx[b + group - 1] + 4 - p.h_idx[b] > 128) return false;
                    }
                    return true;
                };
                if (fits(16)) p.h_mode = HMode::Perm16;
                else if (opt.permute_split != 0 && fits(8)) p.h_mode = HMode::Perm8;
            }
            if (p.h_mode != HMode::Gather) {
                const int64_t group = p.h_mode == HMode::Perm16 ? 16 : 8;
                for (int64_t h = 0; h < P / 8; ++h) {
                    // Perm16: both halves of a 16-block use the first half's base.
                    p.h_base[h] = p.h_idx[(h * 8) / group * group];
                }
                for (int64_t x = 0; x < P; ++x) {
                    const int64_t b0 = p.h_base[x / 8];
                    for (int t = 0; t < 4; ++t) {
                        p.h_perm[x * 4 + t] = static_cast<uint8_t>(p.h_idx[x] + t - b0);
                    }
                }
                for (int64_t h = 0; h < P / 8; ++h) {
                    p.max_read_end = std::max<int64_t>(p.max_read_end, p.h_base[h] + 128);
                }
            }
        } else if (p.hpath == HPath::Window) {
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
            // even/odd + unpack order: lane L holds pixels 4L..4L+3;
            // "lo" dwords = pixels 4L+0,4L+0,4L+1,4L+1; "hi" = 4L+2,4L+2,4L+3,4L+3.
            for (int64_t blk = 0; blk < P; blk += 16) {
                int32_t* v = p.p_w + blk * 4;
                for (int i = 0; i < 16; ++i) {
                    const int L = i / 4, k = (i % 4) / 2;
                    const int64_t plo = std::min<int64_t>(blk + 4 * L + k, width_out - 1);
                    const int64_t phi = std::min<int64_t>(blk + 4 * L + 2 + k, width_out - 1);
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
        p.compact_of.assign(static_cast<size_t>(height_in), -1);
        std::vector<uint8_t> used(height_in, 0);
        for (int64_t y = 0; y < height_out; ++y) {
            for (int j = 0; j < 4; ++j) {
                p.v_rows[y][j] = std::min<int64_t>(ay.xmin[y] + j, height_in - 1);
                used[p.v_rows[y][j]] = 1;
            }
            p.v_w01[y] = pair16(ay.w[y][0], ay.w[y][1]);
            p.v_w23[y] = pair16(ay.w[y][2], ay.w[y][3]);
        }
        for (int64_t r = 0; r < height_in; ++r) {
            if (used[r]) {
                p.compact_of[r] = static_cast<int32_t>(p.rows_needed.size());
                p.rows_needed.push_back(r);
            }
        }
    }
    const int64_t hbytes = p.hpath == HPath::None ? p.out_row : p.padded_px * p.ce;
    p.ring_stride = round_up(hbytes + 64, 64);
    return plan;
}

static std::shared_ptr<const Plan> get_plan(
    int64_t channels, bool channels_last, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    const Options opt = opt_snapshot();   // one consistent snapshot per call
    const std::array<int64_t, 13> key = {
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners,
        opt.vbmi != 0, opt.vnni != 0, opt.window != 0, opt.permute != 0,
        opt.permute_split != 0, 0};
    if (opt.plan_cache == 0) {
        return build_plan(key, opt, channels, channels_last, height_in, width_in,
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
    auto plan = build_plan(key, opt, channels, channels_last, height_in, width_in,
                           height_out, width_out, align_corners);
    std::lock_guard<std::mutex> lock(mu);
    mru.insert(mru.begin(), plan);
    if (mru.size() > 8) mru.pop_back();
    return plan;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
struct ThreadScratch {
    AlignedBuffer ring;
    AlignedBuffer pad;
};

// Source row pointer that is safe for every horizontal kernel read.
static inline const uint8_t* safe_row(const uint8_t* input, int64_t key, const Plan& p,
                                      int64_t total_in, ThreadScratch& ts) {
    const uint8_t* src = input + key * p.in_row;
    if (key * p.in_row + p.max_read_end > total_in) {
        // tensor tail: the copy covers everything a kernel may read (max_read_end)
        const int64_t len = std::max<int64_t>(p.in_row, p.max_read_end);
        uint8_t* padded = ts.pad.get(static_cast<size_t>(len));
        std::memcpy(padded, src, static_cast<size_t>(p.in_row));
        std::memset(padded + p.in_row, 0, static_cast<size_t>(len - p.in_row));
        src = padded;
    }
    return src;
}

// Horizontal rows computed by the per-thread ring scheme for output rows [b, e).
// v_rows is non-decreasing in y, so a row is new iff it exceeds the max so far.
static int64_t ring_rows(const Plan& p, int64_t b, int64_t e) {
    int64_t count = 0, plane = -1, seen = -1;
    for (int64_t row = b; row < e; ++row) {
        const int64_t y = row % p.height_out, pl = row / p.height_out;
        if (pl != plane) { plane = pl; seen = -1; }
        for (int j = 0; j < 4; ++j) {
            if (p.v_rows[y][j] > seen) { ++count; seen = p.v_rows[y][j]; }
        }
    }
    return count;
}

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

    const int64_t planes = batches * (channels_last ? 1 : channels);
    const int64_t rows = planes * height_out;
    const int64_t total_in = batches * channels * height_in * width_in;
    const int64_t rs = p.ring_stride;
    const bool need_h = p.hpath != HPath::None;

    int threads = 1;
#ifdef _OPENMP
    const Options opt = opt_snapshot();   // driver-only knobs, one snapshot per call
    threads = avx512_resize::clamp_threads_by_work(
        rows * p.out_row, rows, opt.min_work_per_thread);
#endif

    // ---- two-phase decision ----
    // Calibrated A/B (16T/64T, P0-1 compact buffer): the redundancy ratio
    // alone does not predict the winner — two-phase only amortises the tmp
    // round-trip + barrier when the global horizontal pass is large relative
    // to the pool (>= ~0.5 MB of horizontal work per thread) and the pool is
    // not so wide that the barrier dominates (<= 32 threads). Example: the
    // 1920x3840 -> 3840x1920 map wins 1.44x at 16T; every >=512 px table
    // tested loses 10-25% on ring-independent shapes.
    bool two_phase = false;
    if (threads > 1 && need_h && p.need_v && opt.two_phase != 0) {
        if (opt.two_phase > 0) {
            two_phase = true;
        } else {
            int64_t ring_total = 0;
            for (int t = 0; t < threads; ++t) {
                ring_total += ring_rows(p, rows * t / threads, rows * (t + 1) / threads);
            }
            const int64_t once = planes * static_cast<int64_t>(p.rows_needed.size());
            const int64_t once_bytes = once * p.in_row;
            two_phase = ring_total * 5 > once * 6 &&   // redundant ring work
                        once_bytes / threads >= 512 * 1024 && threads <= 32;
        }
    }

    if (two_phase) {
        static thread_local AlignedBuffer shared;  // owned by the calling thread
        const bool compact = opt_snapshot().compact_two_phase != 0;
        const int64_t per_plane = static_cast<int64_t>(p.rows_needed.size());
        // Compact layout: one tmp row per rows_needed entry; legacy layout: one
        // row per input row (indexed by plane * height_in + source row).
        const int64_t tmp_rows = compact ? planes * per_plane : planes * height_in;
        uint8_t* tmp = shared.get(static_cast<size_t>(tmp_rows * rs));
        const int64_t items = planes * per_plane;
        #pragma omp parallel num_threads(threads)
        {
            int tc = 1, tid = 0;
#ifdef _OPENMP
            tc = omp_get_num_threads();
            tid = omp_get_thread_num();
#endif
            static thread_local ThreadScratch ts;
            for (int64_t i = items * tid / tc; i < items * (tid + 1) / tc; ++i) {
                const int64_t src_row = p.rows_needed[i % per_plane];
                const int64_t key = (i / per_plane) * height_in + src_row;
                uint8_t* dst = compact ? tmp + i * rs : tmp + key * rs;
                p.horizontal(safe_row(input, key, p, total_in, ts), p, dst);
            }
            #pragma omp barrier
            for (int64_t row = rows * tid / tc; row < rows * (tid + 1) / tc; ++row) {
                const int64_t y = row % height_out;
                const uint8_t* base = compact ? tmp + (row / height_out) * per_plane * rs
                                              : tmp + (row / height_out) * height_in * rs;
                const auto& vr = p.v_rows[y];
                const int64_t o0 = compact ? static_cast<int64_t>(p.compact_of[vr[0]]) * rs : vr[0] * rs;
                const int64_t o1 = compact ? static_cast<int64_t>(p.compact_of[vr[1]]) * rs : vr[1] * rs;
                const int64_t o2 = compact ? static_cast<int64_t>(p.compact_of[vr[2]]) * rs : vr[2] * rs;
                const int64_t o3 = compact ? static_cast<int64_t>(p.compact_of[vr[3]]) * rs : vr[3] * rs;
                p.vertical(base + o0, base + o1, base + o2, base + o3,
                           p.v_w01[y], p.v_w23[y], p.vprec, output + row * p.out_row, p.out_row);
            }
        }
        return;
    }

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
            if (!need_h) return input + key * p.in_row;
            for (int c = 0; c < 4; ++c) {
                if (keys[c] == key) return slots[c];
            }
            int slot = 0;
            for (int c = 0; c < 4; ++c) {
                bool used = false;
                for (int o = 0; o < nkeep; ++o) used |= keys[c] == keep[o];
                if (!used) { slot = c; break; }
            }
            p.horizontal(safe_row(input, key, p, total_in, ts), p, slots[slot]);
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
            p.vertical(r[0], r[1], r[2], r[3], p.v_w01[y], p.v_w23[y], p.vprec, out_row, p.out_row);
        }
    }
}

bool set_option(const std::string& name, int value) {
    if (name == "auto_config") {
        g_auto_config_enabled.store(value != 0, std::memory_order_relaxed);
        return true;
    }
    // Any explicit option pin disables the auto-config (tuning harnesses).
    g_auto_config_enabled.store(false, std::memory_order_relaxed);
    Options o = opt_snapshot();
    if (name == "vbmi") o.vbmi = value;
    else if (name == "vnni") o.vnni = value;
    else if (name == "window") o.window = value;
    else if (name == "permute") o.permute = value;
    else if (name == "permute_split") o.permute_split = value;
    else if (name == "two_phase") o.two_phase = value;
    else if (name == "compact_two_phase") o.compact_two_phase = value;
    else if (name == "plan_cache") o.plan_cache = value;
    else if (name == "min_work_per_thread") o.min_work_per_thread = value;
    else return false;
    opt_store(o);
    return true;
}

// Which code paths a call with this geometry would use (for tests / logs).
std::string describe(int64_t channels, bool channels_last, int64_t height_in, int64_t width_in,
                     int64_t height_out, int64_t width_out, bool align_corners) {
    const auto p = get_plan(channels, channels_last, height_in, width_in, height_out, width_out, align_corners);
    std::string s = "isa=";
    s += p->vbmi && p->vnni ? "vbmi+vnni" : p->vbmi ? "vbmi" : p->vnni ? "vnni" : "base";
    s += " h=";
    switch (p->hpath) {
        case HPath::None: s += "none"; break;
        case HPath::Window: s += "window"; break;
        case HPath::Pixel: s += "pixel-gather"; break;
        case HPath::Single:
            s += p->h_mode == HMode::Perm16 ? "permute16" : p->h_mode == HMode::Perm8 ? "permute8x2" : "gather";
            break;
    }
    s += p->need_v ? " v=yes" : " v=no";
    return s;
}

}  // namespace bicubic_u8

#ifndef AVX512_BICUBIC_NO_TORCH
namespace {

torch::Tensor avx512_bicubic_u8_resize(
    const torch::Tensor& input, torch::IntArrayRef output_size, bool align_corners) {
    if (!avx512_resize::has_avx512bw() || !avx512_resize::has_avx512vbmi()) {
        throw std::runtime_error(
            "AVX-512BW/VBMI is not available on this CPU or OS. "
            "Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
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
    TORCH_CHECK(W_in * C + 128 < (int64_t{1} << 31), "Row too large for int32 offsets");
    const bool is_channels_last = !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);
    TORCH_CHECK(is_channels_last || input.is_contiguous(),
                "Input must be contiguous NCHW or channels-last");
    if (bicubic_u8::is_auto_config_enabled())
        bicubic_u8::auto_configure_u8_bicubic(
            N, C, H_in, W_in, H_out, W_out, is_channels_last);
    torch::Tensor output = is_channels_last
        ? torch::empty({N, C, H_out, W_out}, input.options(), torch::MemoryFormat::ChannelsLast)
        : torch::empty({N, C, H_out, W_out}, input.options());
    bicubic_u8::bicubic_resize_u8(input.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(),
                                  N, C, H_in, W_in, H_out, W_out, is_channels_last, align_corners);
    return output;
}

bool check_avx512bw() { return avx512_resize::has_avx512bw(); }
std::string get_version() { return "1.0.0-u8-torch-exact"; }
std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bicubic, uint8 fixed-point, torch-exact) v0.2.1\n";
    info += std::string("AVX512-VBMI: ") + (avx512_resize::has_avx512vbmi() ? "yes" : "no") + "\n";
    info += std::string("AVX512-VNNI: ") + (avx512_resize::has_avx512vnni() ? "yes" : "no") + "\n";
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
    m.def("set_option", &bicubic_u8::set_option,
          "vbmi | vnni | window | permute | permute_split | two_phase | compact_two_phase | plan_cache | min_work_per_thread | auto_config",
          py::arg("name"), py::arg("value"));
    m.def("set_auto_config", &bicubic_u8::set_auto_config_enabled,
          "Enable/disable the per-call auto-configure (sweeps disable it)",
          py::arg("enabled"));
    m.def("describe", &bicubic_u8::describe, "Code paths chosen for a geometry",
          py::arg("channels"), py::arg("channels_last"), py::arg("height_in"), py::arg("width_in"),
          py::arg("height_out"), py::arg("width_out"), py::arg("align_corners"));
    m.def("check_avx512bw", &check_avx512bw, "Check if AVX512BW is available");
    m.def("get_version", &get_version, "Get version information");
    m.def("get_build_info", &get_build_info, "Get build information");
}
#endif  // AVX512_BICUBIC_NO_TORCH

#endif  // !BICUBIC_U8_KERNEL_PASS (Part 3)
