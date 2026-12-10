/*
 * AVX-512BW Bicubic Resize for PyTorch (FP32 in/out), v0.5.0
 *
 * v0.5.0 (FP32): NHWC fast horizontal paths, option "nhwc_fast" (default on):
 *   C=4 contiguous 64-byte tap loads + 4x4 lane transpose (128-bit loads at
 *   the clamped edges), C=2 256-bit tap loads + 8x4 qword transpose (qword
 *   gathers at the edges), C=3 shared window
 *   load + vpermps/vpermt2ps per tap (gather fallback for windows > 48 floats).
 *
 * Original uint8 history (v0.3.0):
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
#include "avx512_auto_config.h"

#include <algorithm>
#include <array>
#include <cpuid.h>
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

// C=3 split window: max continuous span (floats) for one 8-lane half. 32 = up
// to 2 window loads per half; 16 = exactly 1. Tuned by measurement.
static constexpr int64_t C3_HALF_SPAN = 32;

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
    int nhwc_fast = -1;     // FP32 NHWC C=2/3/4 fast horizontal paths
    // Measured on the dev host (GNR XEON, 2026-12-10): replacing mode-0 gathers
    // with half-window permutex2var loads is latency-neutral end-to-end (0.99x
    // - 1.01x, H-only pass isolated), so the split path ships OFF by default
    // and stays available for ablation via set_option("c3_split", 1).
    int c3_split = 0;       // C=3: split mode-0 chunks into two 8-lane halves, each
                            // with its own window (span <= 32) instead of 4 gathers
    int dmr_apx = 0;
    int dmr_prefetchrst2 = 0;
    int dmr_movrs = 0;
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
#ifndef DMR_ENABLE_MOVRS_ASM
#define DMR_ENABLE_MOVRS_ASM 0
#endif
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 15
#define DMR_APX_COMPILER 1
#define DMR_APX_ATTR __attribute__((target("apxf"),noinline))
#else
#define DMR_APX_COMPILER 0
#define DMR_APX_ATTR
#endif
static bool dmr_cpuid(unsigned reg, unsigned bit) {
    unsigned a=0,b=0,c=0,d=0;
    if (__get_cpuid_max(0,nullptr)<7) return false;
    __cpuid_count(7,1,a,b,c,d);
    const unsigned v=reg==0?a:reg==1?b:reg==2?c:d;
    return ((v>>bit)&1u)!=0;
}
static bool dmr_has_movrs() { return dmr_cpuid(0,31); }
static bool dmr_has_avx10() { return dmr_cpuid(3,19); }
// VMOVRSD requires MOVRS + AVX10 plus usable 512-bit vector state.
static bool dmr_has_vector_movrs() {
    if (!dmr_has_movrs() || !dmr_has_avx10()) return false;
    unsigned a,b,c,d;
    __cpuid(1,a,b,c,d);
    if (!(c & (1u<<27))) return false;
    unsigned lo,hi;
    __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
    return (lo & 0xE6u) == 0xE6u;
}
// Clang 23+ supplies MOVRS intrinsics. GCC 13 and older Clang compile
// the baseline but do not claim to provide an active MOVRS path.
#if defined(__clang__) && __clang_major__ >= 23
#define DMR_VECTOR_MOVRS_COMPILER 1
__attribute__((target("avx10.2,movrs"), noinline))
static __m512 dmr_maskz_loadrs_ps(__mmask16 mask, const float* ptr) {
    return _mm512_castsi512_ps(_mm512_maskz_loadrs_epi32(mask, ptr));
}
#else
#define DMR_VECTOR_MOVRS_COMPILER 0
#endif

static bool dmr_has_apx() {
    if (!dmr_cpuid(3,21)) return false;
    unsigned a,b,c,d;
    __cpuid(1,a,b,c,d);
    if (!(c&(1u<<27))) return false;
    unsigned lo,hi;
    __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0));
    return (lo&(1u<<19))!=0;
}
static inline void dmr_read_shared_prefetch(const void* ptr) {
#if DMR_ENABLE_MOVRS_ASM
    __asm__ volatile("prefetchrst2 (%0)" :: "r"(ptr));
#else
    (void)ptr;
#endif
}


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

// Grow-only scratch buffers and round_up come from avx512_resize_common.h.
using avx512_resize::round_up;
using avx512_resize::AlignedBuffer;
using avx512_resize::AlignedVec;

// ---------------------------------------------------------------------------
// Plan: tables that depend only on geometry + options.
// ---------------------------------------------------------------------------
enum class HPath { SingleChannel, Rgb, RgbVbmi, Rgba, TwoChannelVbmi, PerTap };

struct Plan {
    std::array<int64_t, 12> key{};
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
    avx512_resize::AlignedBuffer storage;   // 64B-aligned plan table arena
    // FP32 NHWC fast paths
    int fast = 0;                        // 0 generic gather, else C
    int64_t pxs = 0;                     // per-tap stride of px_off
    AlignedVec<int32_t> px_off;          // [4][pxs] source pixel index per tap
    std::vector<uint8_t> c4_contig;      // [groups of 4 px] taps x-1..x+2 contiguous for all 4
    std::vector<uint8_t> c2_contig;      // [groups of 8 px] same check for C=2
    AlignedVec<int32_t> c3_idx;          // [chunks][4][16] index relative to window start
    std::vector<int32_t> c3_start;       // [chunks]
    std::vector<uint16_t> c3_mask0, c3_mask1, c3_mask2;
    std::vector<uint8_t> c3_mode;        // 0 gather, 1/2/3 = number of 16-float windows
    // C=3 split window: per chunk, two 8-lane halves, each span <= 32 floats.
    std::vector<uint8_t> c3_split;       // [chunks] 1 = use the split-window branch
    AlignedVec<int32_t> c3_idx8;         // [chunks][2][4][8] tap index relative to half start
    std::vector<int32_t> c3s_start;      // [chunks][2] half window start (floats)
    std::vector<uint16_t> c3s_mask0;     // [chunks][2] masked window load masks
    std::vector<uint16_t> c3s_mask1;
};

static std::shared_ptr<const Plan> build_plan(
    const std::array<int64_t, 12>& key, const Options& opt, int64_t channels, bool channels_last,
    int64_t height_in, int64_t width_in, int64_t height_out, int64_t width_out,
    bool align_corners) {
    auto plan = std::make_shared<Plan>();
    Plan& p = *plan;
    p.key = key;
    p.ce = channels_last ? channels : 1;
    p.width_in = width_in;
    p.width_out = width_out;
    p.row_work = width_out * p.ce;
    const bool vbmi = opt.vbmi != 0 && avx512_resize::has_avx512vbmi();
    const bool pad = opt.pad_lines != 0;

    switch (p.ce) {
        case 1: p.path = HPath::Rgba; break;
        case 2: p.path = HPath::Rgba; break;
        case 3: p.path = HPath::Rgba; break;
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
    p.os = line_stride(padded_work, pad);
    const bool need_shifts = p.path == HPath::SingleChannel;

    const size_t n4 = static_cast<size_t>(4 * p.ws + 4 * p.os + (need_shifts ? 4 * p.ws : 0));
    p.storage.get(n4 * 4 + 64);   // 64B-aligned arena
    float* weights_base = reinterpret_cast<float*>(p.storage.ptr);
    p.weights = weights_base;
    p.offsets = reinterpret_cast<int32_t*>(p.weights + 4 * p.ws);
    p.shifts = need_shifts ? p.offsets + 4 * p.os : nullptr;

    for (int64_t i = 0; i < p.ws; ++i) {
        const int64_t valid = std::min(i, p.row_work - 1);
        for (int tap = 0; tap < 4; ++tap) {
            p.weights[tap * p.ws + i] = x_weights[valid / p.ce][tap];
        }
    }

    // FP32 element offsets for all channels. Padded through the last pixel.
    p.max_read_end = 0;
    for (int64_t i=0;i<p.os;++i) {
        const int64_t valid=std::min(i,p.row_work-1);
        const int64_t x=valid/p.ce, ch=valid%p.ce;
        for (int tap=0;tap<4;++tap) {
            const int64_t off=x_coords[x][tap]*p.ce+ch;
            if(off>INT32_MAX) throw std::overflow_error("FP32 gather offset exceeds int32");
            p.offsets[tap*p.os+i]=static_cast<int32_t>(off);
            p.max_read_end=std::max(p.max_read_end,off+1);
        }
    }
    // FP32 NHWC fast-path tables.
    if (channels_last && opt.nhwc_fast != 0 && p.ce >= 2 && p.ce <= 4) {
        p.fast = static_cast<int>(p.ce);
        p.pxs = padded_px;
        // px_off uses clamped output coords (vx = min(x, width_out - 1)), so
        // every load in bc_c4 / bc_c2 stays inside the row:
        //   - the wide contiguous branches (C=4 one 64B load, C=2 one 32B
        //     load per pixel) are only taken when the 4 taps run x-1..x+2
        //     WITHOUT clamping, so the widest load, taken at tap x-1, ends
        //     exactly at pixel x+2 <= width_in - 1 = the row end;
        //   - as soon as any tap is clamped, the contig table flips that
        //     group to the 128-bit / qword-gather paths, whose accesses are
        //     single-pixel sized and also end at the row end.
        // The last row of the tensor is therefore never overread.
        p.px_off.assign(static_cast<size_t>(4 * p.pxs), 0);
        for (int64_t x = 0; x < p.pxs; ++x) {
            const int64_t vx = std::min(x, width_out - 1);
            for (int tap = 0; tap < 4; ++tap)
                p.px_off[tap * p.pxs + x] = static_cast<int32_t>(x_coords[vx][tap]);
        }
        auto contiguous = [&](int64_t first, int count) {
            bool ok = true;
            for (int j = 0; j < count; ++j)
                for (int tap = 1; tap < 4; ++tap)
                    ok &= p.px_off[tap * p.pxs + first + j] == p.px_off[first + j] + tap;
            return ok;
        };
        if (p.ce == 2) {
            p.c2_contig.assign(static_cast<size_t>(p.pxs / 8), 0);
            for (int64_t g = 0; g < p.pxs / 8; ++g) p.c2_contig[g] = contiguous(g * 8, 8);
        }
    // px_off uses clamped output coords (vx = min(x, width_out - 1)), so every
    // load here stays inside the row:
    //   - contiguous branches (C=4 64B / C=2 32B loads) are only taken when the
    //     4 taps run x-1..x+2 WITHOUT clamping, so the widest load from tap
    //     x-1 ends exactly at pixel x+2 <= width_in - 1 = the row end;
    //   - once any tap is clamped, the tables flip to the 128-bit / gather
    //     paths, whose accesses are single-pixel sized and also end at the row
    //     end (o * C * sizeof(float) + C * sizeof(float) <= row bytes).
    // The last row of the tensor is therefore never overread.
    if (p.ce == 4) {
        p.c4_contig.assign(static_cast<size_t>(p.pxs / 4), 0);
            for (int64_t g = 0; g < p.pxs / 4; ++g) {
                bool ok = true;
                for (int j = 0; j < 4; ++j) {
                    const int64_t x = g * 4 + j;
                    for (int tap = 1; tap < 4; ++tap)
                        ok &= p.px_off[tap * p.pxs + x] == p.px_off[x] + tap;
                }
                p.c4_contig[g] = ok;
            }
        } else if (p.ce == 3) {
            const int64_t chunks = padded_work / 16;
            const int64_t row_floats = width_in * 3;
            p.c3_idx.assign(static_cast<size_t>(chunks * 64), 0);
            p.c3_start.assign(static_cast<size_t>(chunks), 0);
            p.c3_mask0.assign(static_cast<size_t>(chunks), 0);
            p.c3_mask1.assign(static_cast<size_t>(chunks), 0);
            p.c3_mask2.assign(static_cast<size_t>(chunks), 0);
            p.c3_mode.assign(static_cast<size_t>(chunks), 0);
            auto m16 = [](int64_t a) -> uint16_t {
                return a >= 16 ? 0xFFFFu : (a <= 0 ? 0 : static_cast<uint16_t>((1u << a) - 1u)); };
            for (int64_t g = 0; g < chunks; ++g) {
                int64_t lo = INT64_MAX, hi = -1;
                for (int tap = 0; tap < 4; ++tap)
                    for (int lane = 0; lane < 16; ++lane) {
                        const int64_t o = p.offsets[tap * p.os + g * 16 + lane];
                        lo = std::min(lo, o); hi = std::max(hi, o);
                    }
                const int64_t span = hi - lo + 1;
                const uint8_t mode = span <= 16 ? 1 : (span <= 32 ? 2 : (span <= 48 ? 3 : 0));
                p.c3_mode[g] = mode;
                p.c3_start[g] = static_cast<int32_t>(lo);
                p.c3_mask0[g] = m16(row_floats - lo);
                p.c3_mask1[g] = mode >= 2 ? m16(row_floats - lo - 16) : 0;
                p.c3_mask2[g] = mode == 3 ? m16(row_floats - lo - 32) : 0;
                for (int tap = 0; tap < 4; ++tap)
                    for (int lane = 0; lane < 16; ++lane)
                        p.c3_idx[(g * 4 + tap) * 16 + lane] =
                            static_cast<int32_t>(p.offsets[tap * p.os + g * 16 + lane] - lo);
            }
            // Every chunk needs the gather fallback (heavy downscale): use the
            // generic kernel directly, it has no per-chunk mode dispatch.
            if (std::count(p.c3_mode.begin(), p.c3_mode.end(), uint8_t{0}) == chunks) p.fast = 0;
            // Split window (plan item: C=3 Split Window): for chunks still in
            // mode 0, check each 8-lane half separately. If BOTH halves span
            // <= 32 floats (<= 2 continuous 16-float window loads each), window
            // + permutex2var replaces the 4 gathers per tap. Bit-exact: same
            // taps in the same order, only the load method differs.
            if (opt.c3_split != 0) {
                auto m16s = [](int64_t a) -> uint16_t {
                    return a >= 16 ? 0xFFFFu : (a <= 0 ? 0u : static_cast<uint16_t>((1u << a) - 1u)); };
                p.c3_split.assign(static_cast<size_t>(chunks), 0);
                p.c3s_start.assign(static_cast<size_t>(chunks) * 2, 0);
                p.c3s_mask0.assign(static_cast<size_t>(chunks) * 2, 0);
                p.c3s_mask1.assign(static_cast<size_t>(chunks) * 2, 0);
                p.c3_idx8.assign(static_cast<size_t>(chunks) * 64, 0);
                for (int64_t g = 0; g < chunks; ++g) {
                    if (p.c3_mode[g] != 0) continue;
                    int64_t lo[2] = {INT64_MAX, INT64_MAX}, hi[2] = {-1, -1};
                    for (int h = 0; h < 2; ++h)
                        for (int tap = 0; tap < 4; ++tap)
                            for (int lane = 0; lane < 8; ++lane) {
                                const int64_t o = p.offsets[tap * p.os + g * 16 + h * 8 + lane];
                                lo[h] = std::min(lo[h], o); hi[h] = std::max(hi[h], o);
                            }
                    if (hi[1] - lo[1] + 1 > C3_HALF_SPAN) continue;
                    if (hi[0] - lo[0] + 1 > C3_HALF_SPAN) continue;
                    p.c3_split[g] = 1;
                    p.c3s_start[2 * g] = static_cast<int32_t>(lo[0]);
                    p.c3s_start[2 * g + 1] = static_cast<int32_t>(lo[1]);
                    p.c3s_mask0[2 * g] = m16s(row_floats - lo[0]);
                    p.c3s_mask0[2 * g + 1] = m16s(row_floats - lo[1]);
                    p.c3s_mask1[2 * g] = m16s(row_floats - lo[0] - 16);
                    p.c3s_mask1[2 * g + 1] = m16s(row_floats - lo[1] - 16);
                    int32_t* tbl = p.c3_idx8.data() + g * 64;
                    for (int h = 0; h < 2; ++h)
                        for (int tap = 0; tap < 4; ++tap)
                            for (int lane = 0; lane < 8; ++lane)
                                tbl[(h * 4 + tap) * 8 + lane] =
                                    static_cast<int32_t>(p.offsets[tap * p.os + g * 16 + h * 8 + lane] - lo[h]);
                }
                if (std::count(p.c3_split.begin(), p.c3_split.end(), uint8_t{1}) == chunks) {
                    p.fast = 0;   // nothing left on the gather path
                }
            }
        }
    }
    // Column tiles: multiple of 64 pixels (so each tile's output starts on a 64B
    // boundary relative to the row start, and is a multiple of every px_block).
    int64_t tile = width_out;
    if (opt.tile_pixels > 0) {
        tile = std::max<int64_t>(64, opt.tile_pixels / 64 * 64);
        tile = std::min<int64_t>(tile, width_out);
    }
    p.tile_px = tile;
    p.ring_stride = line_stride(round_up(tile, p.px_block) * p.ce, pad);
    return plan;
}

static std::shared_ptr<const Plan> get_plan(
    int64_t channels, bool channels_last, int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out, bool align_corners) {
    const Options opt = opt_snapshot();   // one consistent snapshot per call
    const std::array<int64_t, 12> key = {
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners,
        opt.vbmi, opt.pad_lines, opt.tile_pixels, opt.nhwc_fast, opt.c3_split};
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

template<int C>
AVX512_TARGET static void horizontal_fp32_nhwc(const float* src,const Plan& p,
                                                float* dst,int64_t px0,int64_t px1) {
    constexpr int block=16*C;
    const int64_t first=px0*C, last=px1*C;
    for(int64_t base=first;base<last;base+=block) {
        for(int j=0;j<C;++j) {
            const int64_t i=base+j*16;
            if(i>=last)break;
            __m512 sum=_mm512_setzero_ps();
            for(int tap=0;tap<4;++tap) {
                const __m512i idx=_mm512_loadu_si512(p.offsets+tap*p.os+i);
                const __m512 val=_mm512_i32gather_ps(idx,src,4);
                const __m512 wt=_mm512_loadu_ps(p.weights+tap*p.ws+i);
                sum=_mm512_add_ps(sum,_mm512_mul_ps(val,wt));
            }
            _mm512_storeu_ps(dst+(i-first),sum);
        }
    }
}
// ---------------------------------------------------------------------------
// FP32 NHWC fast horizontal paths (v0.5.0). Same per-tap accumulation order as
// the generic gather path -> bit-identical output.
// ---------------------------------------------------------------------------
AVX512_TARGET static inline __m512 bc_acc(__m512 v0, __m512 v1, __m512 v2, __m512 v3,
                                          const Plan& p, int64_t i) {
    __m512 s = _mm512_setzero_ps();
    s = madd(s, v0, _mm512_loadu_ps(p.weights + i));
    s = madd(s, v1, _mm512_loadu_ps(p.weights + p.ws + i));
    s = madd(s, v2, _mm512_loadu_ps(p.weights + 2 * p.ws + i));
    s = madd(s, v3, _mm512_loadu_ps(p.weights + 3 * p.ws + i));
    return s;
}

AVX512_TARGET static inline __m512 load4x128(const float* src, int32_t a, int32_t b, int32_t c, int32_t d) {
    __m512 v = _mm512_castps128_ps512(_mm_loadu_ps(src + a * 4));
    v = _mm512_insertf32x4(v, _mm_loadu_ps(src + b * 4), 1);
    v = _mm512_insertf32x4(v, _mm_loadu_ps(src + c * 4), 2);
    return _mm512_insertf32x4(v, _mm_loadu_ps(src + d * 4), 3);
}

// C=4: 4 output pixels per iteration. Interior groups: one 64-byte load per
// pixel (taps x-1..x+2 are 4 adjacent RGBA pixels) + 4x4 128-bit transpose.
// Edge groups: 128-bit loads per tap.
AVX512_TARGET static void bc_c4(const float* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const int32_t* o = p.px_off.data();
    const int64_t s = p.pxs;
    for (int64_t px = px0; px < px1; px += 4) {
        __m512 t0, t1, t2, t3;
        if (p.c4_contig[px >> 2]) {
            const __m512 z0 = _mm512_loadu_ps(src + o[px] * 4);
            const __m512 z1 = _mm512_loadu_ps(src + o[px + 1] * 4);
            const __m512 z2 = _mm512_loadu_ps(src + o[px + 2] * 4);
            const __m512 z3 = _mm512_loadu_ps(src + o[px + 3] * 4);
            const __m512 a = _mm512_shuffle_f32x4(z0, z1, _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 b = _mm512_shuffle_f32x4(z2, z3, _MM_SHUFFLE(1, 0, 1, 0));
            const __m512 c = _mm512_shuffle_f32x4(z0, z1, _MM_SHUFFLE(3, 2, 3, 2));
            const __m512 d = _mm512_shuffle_f32x4(z2, z3, _MM_SHUFFLE(3, 2, 3, 2));
            t0 = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(2, 0, 2, 0));
            t1 = _mm512_shuffle_f32x4(a, b, _MM_SHUFFLE(3, 1, 3, 1));
            t2 = _mm512_shuffle_f32x4(c, d, _MM_SHUFFLE(2, 0, 2, 0));
            t3 = _mm512_shuffle_f32x4(c, d, _MM_SHUFFLE(3, 1, 3, 1));
        } else {
            t0 = load4x128(src, o[px], o[px + 1], o[px + 2], o[px + 3]);
            t1 = load4x128(src, o[s + px], o[s + px + 1], o[s + px + 2], o[s + px + 3]);
            t2 = load4x128(src, o[2 * s + px], o[2 * s + px + 1], o[2 * s + px + 2], o[2 * s + px + 3]);
            t3 = load4x128(src, o[3 * s + px], o[3 * s + px + 1], o[3 * s + px + 2], o[3 * s + px + 3]);
        }
        const int64_t i = px * 4;
        _mm512_storeu_ps(dst + (i - px0 * 4), bc_acc(t0, t1, t2, t3, p, i));
    }
}

// C=2: 8 output pixels per iteration.
// Interior groups: taps x-1..x+2 are 4 adjacent pixels = 8 floats, so one
// 256-bit load per output pixel, then an 8x4 qword transpose
// (4 x vpermt2pd + 4 x vshuff64x2). Clamped-edge groups: 8-lane qword gathers.
AVX512_TARGET static inline __m512d load2x256d(const float* a, const float* b) {
    return _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_loadu_pd(reinterpret_cast<const double*>(a))),
                              _mm256_loadu_pd(reinterpret_cast<const double*>(b)), 1);
}

AVX512_TARGET static void bc_c2(const float* src, const Plan& p, float* dst, int64_t px0, int64_t px1) {
    const double* base = reinterpret_cast<const double*>(src);
    const int32_t* o = p.px_off.data();
    const int64_t s = p.pxs;
    const __m512i i_t01 = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
    const __m512i i_t23 = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);
    for (int64_t px = px0; px < px1; px += 8) {
        __m512 v[4];
        if (p.c2_contig[px >> 3]) {
            const __m512d z01 = load2x256d(src + o[px] * 2, src + o[px + 1] * 2);
            const __m512d z23 = load2x256d(src + o[px + 2] * 2, src + o[px + 3] * 2);
            const __m512d z45 = load2x256d(src + o[px + 4] * 2, src + o[px + 5] * 2);
            const __m512d z67 = load2x256d(src + o[px + 6] * 2, src + o[px + 7] * 2);
            const __m512d x01 = _mm512_permutex2var_pd(z01, i_t01, z23); // p0-3: T0 | T1
            const __m512d x23 = _mm512_permutex2var_pd(z01, i_t23, z23); // p0-3: T2 | T3
            const __m512d y01 = _mm512_permutex2var_pd(z45, i_t01, z67); // p4-7: T0 | T1
            const __m512d y23 = _mm512_permutex2var_pd(z45, i_t23, z67); // p4-7: T2 | T3
            v[0] = _mm512_castpd_ps(_mm512_shuffle_f64x2(x01, y01, _MM_SHUFFLE(1, 0, 1, 0)));
            v[1] = _mm512_castpd_ps(_mm512_shuffle_f64x2(x01, y01, _MM_SHUFFLE(3, 2, 3, 2)));
            v[2] = _mm512_castpd_ps(_mm512_shuffle_f64x2(x23, y23, _MM_SHUFFLE(1, 0, 1, 0)));
            v[3] = _mm512_castpd_ps(_mm512_shuffle_f64x2(x23, y23, _MM_SHUFFLE(3, 2, 3, 2)));
        } else {
            for (int tap = 0; tap < 4; ++tap) {
                const __m256i idx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o + tap * s + px));
                v[tap] = _mm512_castpd_ps(_mm512_i32gather_pd(idx, base, 8));
            }
        }
        const int64_t i = px * 2;
        _mm512_storeu_ps(dst + (i - px0 * 2), bc_acc(v[0], v[1], v[2], v[3], p, i));
    }
}

// C=3: per 16-element chunk, 1-3 masked window loads shared by all 4 taps,
// then one vpermps / vpermt2ps per tap; wide windows fall back to gather.
AVX512_TARGET static void bc_c3(const float* src, const Plan& p, float* dst, int64_t px0, int64_t px1, bool dmr_prefetchrst2, bool dmr_movrs) {
    const int64_t first = px0 * 3, last = px1 * 3;
    for (int64_t i = first; i < last; i += 16) {
        const int64_t g = i >> 4;
        if (dmr_prefetchrst2 && g+1 < static_cast<int64_t>(p.c3_mode.size()) && p.c3_mode[g+1] != 0)
            dmr_read_shared_prefetch(src+p.c3_start[g+1]);
        const uint8_t mode = p.c3_mode[g];
        __m512 v[4];
        // Only the compact-window loads are replaced. Gather fallback stays unchanged.
        // VMOVRSD supports mask-zero, so no over-read at image boundaries.
        if (mode != 0) {
            const float* w = src + p.c3_start[g];
            const int32_t* idx = p.c3_idx.data() + g * 64;
            __m512 w0;
#if DMR_VECTOR_MOVRS_COMPILER
            if (dmr_movrs) w0 = dmr_maskz_loadrs_ps(p.c3_mask0[g], w);
            else
#endif
                w0 = _mm512_maskz_loadu_ps(p.c3_mask0[g], w);
            if (mode == 1) {
                for (int tap = 0; tap < 4; ++tap)
                    v[tap] = _mm512_permutexvar_ps(_mm512_load_si512(idx + tap * 16), w0);
            } else if (mode == 2) {
                __m512 w1;
#if DMR_VECTOR_MOVRS_COMPILER
                if (dmr_movrs) w1 = dmr_maskz_loadrs_ps(p.c3_mask1[g], w + 16);
                else
#endif
                    w1 = _mm512_maskz_loadu_ps(p.c3_mask1[g], w + 16);
                for (int tap = 0; tap < 4; ++tap)
                    v[tap] = _mm512_permutex2var_ps(w0, _mm512_load_si512(idx + tap * 16), w1);
            } else {   // three windows: indices 32..47 come from w2
                __m512 w1;
#if DMR_VECTOR_MOVRS_COMPILER
                if (dmr_movrs) w1 = dmr_maskz_loadrs_ps(p.c3_mask1[g], w + 16);
                else
#endif
                    w1 = _mm512_maskz_loadu_ps(p.c3_mask1[g], w + 16);
                __m512 w2;
#if DMR_VECTOR_MOVRS_COMPILER
                if (dmr_movrs) w2 = dmr_maskz_loadrs_ps(p.c3_mask2[g], w + 32);
                else
#endif
                    w2 = _mm512_maskz_loadu_ps(p.c3_mask2[g], w + 32);
                const __m512i k32 = _mm512_set1_epi32(32);
                for (int tap = 0; tap < 4; ++tap) {
                    const __m512i ix = _mm512_load_si512(idx + tap * 16);
                    v[tap] = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(w0, ix, w1),
                                                        _mm512_cmpge_epi32_mask(ix, k32), ix, w2);
                }
            }
        } else if (p.c3_split[g]) {
            // Split window: two 8-lane halves, each covered by <= 2 continuous
            // masked window loads + one permutex2var per tap (was 4 gathers).
            __m512 half[2][4];
            for (int h = 0; h < 2; ++h) {
                const float* w = src + p.c3s_start[2 * g + h];
                const __m512 w0 = _mm512_maskz_loadu_ps(p.c3s_mask0[2 * g + h], w);
                const __m512 w1 = _mm512_maskz_loadu_ps(p.c3s_mask1[2 * g + h], w + 16);
                const int32_t* idx = p.c3_idx8.data() + g * 64 + h * 32;
                for (int tap = 0; tap < 4; ++tap) {
                    const __m512i ix = _mm512_castsi256_si512(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx + tap * 8)));
                    half[h][tap] = _mm512_permutex2var_ps(w0, ix, w1);   // lanes 8..15 unused
                }
            }
            for (int tap = 0; tap < 4; ++tap) {
                const __m512d vlo = _mm512_castps_pd(half[0][tap]);
                const __m256d vhi = _mm256_castps_pd(_mm512_castps512_ps256(half[1][tap]));
                v[tap] = _mm512_castpd_ps(_mm512_insertf64x4(vlo, vhi, 1));
            }
        } else {
            for (int tap = 0; tap < 4; ++tap)
                v[tap] = _mm512_i32gather_ps(_mm512_loadu_si512(p.offsets + tap * p.os + i), src, 4);
        }
        _mm512_storeu_ps(dst + (i - first), bc_acc(v[0], v[1], v[2], v[3], p, i));
    }
}

AVX512_TARGET static void horizontal(const float* src,const Plan& p,float* dst,
                                      int64_t px0,int64_t px1, bool dmr_prefetchrst2, bool dmr_movrs) {
    switch (p.fast) {
        case 4: bc_c4(src, p, dst, px0, px1); return;
        case 3: bc_c3(src, p, dst, px0, px1, dmr_prefetchrst2, dmr_movrs); return;
        case 2: bc_c2(src, p, dst, px0, px1); return;
        default: break;
    }
    switch(p.ce) {
        case 2: horizontal_fp32_nhwc<2>(src,p,dst,px0,px1);break;
        case 3: horizontal_fp32_nhwc<3>(src,p,dst,px0,px1);break;
        case 4: horizontal_fp32_nhwc<4>(src,p,dst,px0,px1);break;
        default: horizontal_fp32_nhwc<1>(src,p,dst,px0,px1);break;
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
                                   const std::array<float, 4>& yw, float* out, int64_t n, bool pack64) {
    const __m512 w0 = _mm512_set1_ps(yw[0]);
    const __m512 w1 = _mm512_set1_ps(yw[1]);
    const __m512 w2 = _mm512_set1_ps(yw[2]);
    const __m512 w3 = _mm512_set1_ps(yw[3]);
    int64_t x = 0;
    if (pack64) {
        for (; x + 64 <= n; x += 64) {
            for (int k=0;k<4;++k) _mm512_storeu_ps(out+x+k*16, vsum(r0,r1,r2,r3,w0,w1,w2,w3,x+k*16));
        }
    }
    for (; x < n; x += 16) {
        const int count = static_cast<int>(std::min<int64_t>(16,n-x));
        _mm512_mask_storeu_ps(out+x, static_cast<__mmask16>((1u<<count)-1u),
            vsum(r0,r1,r2,r3,w0,w1,w2,w3,x));
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
struct ThreadScratch {
    AlignedBuffer ring;
    AlignedBuffer pad;
};

static void bicubic_resize_driver_base(
    const float* input_data, float* output_data,
    int64_t batches, int64_t channels,
    int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out,
    bool channels_last, bool align_corners, bool prefetchrst2, bool movrs) {
    const std::shared_ptr<const Plan> plan_ptr = get_plan(
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners);
    const Plan& p = *plan_ptr;
    const Options opt = opt_snapshot();   // driver-only knobs, one snapshot per call
    const bool pack64 = opt.pack64 != 0;

    const int64_t planes = channels_last ? 1 : channels;
    const int64_t row_count = batches * planes * height_out;
    const int64_t in_row_bytes = width_in * p.ce;
    const int64_t total_input_bytes = batches * channels * height_in * width_in;
    const int64_t rs = p.ring_stride;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (opt.min_work_per_thread > 0) {
        const int64_t work = row_count * p.row_work;
        threads = static_cast<int>(std::max<int64_t>(
            1, std::min<int64_t>(threads, work / opt.min_work_per_thread)));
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
                        const float* src = input_data + off;
                        horizontal(src, p, rows[slot], px0, px1_pad, prefetchrst2, movrs);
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


#if DMR_APX_COMPILER
DMR_APX_ATTR static void bicubic_resize_driver_apx(
    const float* input_data, float* output_data,
    int64_t batches, int64_t channels,
    int64_t height_in, int64_t width_in,
    int64_t height_out, int64_t width_out,
    bool channels_last, bool align_corners, bool prefetchrst2, bool movrs) {
    const std::shared_ptr<const Plan> plan_ptr = get_plan(
        channels, channels_last, height_in, width_in, height_out, width_out, align_corners);
    const Plan& p = *plan_ptr;
    const Options opt = opt_snapshot();   // driver-only knobs, one snapshot per call
    const bool pack64 = opt.pack64 != 0;

    const int64_t planes = channels_last ? 1 : channels;
    const int64_t row_count = batches * planes * height_out;
    const int64_t in_row_bytes = width_in * p.ce;
    const int64_t total_input_bytes = batches * channels * height_in * width_in;
    const int64_t rs = p.ring_stride;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (opt.min_work_per_thread > 0) {
        const int64_t work = row_count * p.row_work;
        threads = static_cast<int>(std::max<int64_t>(
            1, std::min<int64_t>(threads, work / opt.min_work_per_thread)));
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
                        const float* src = input_data + off;
                        horizontal(src, p, rows[slot], px0, px1_pad, prefetchrst2, movrs);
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

#endif
  void bicubic_resize_avx512(
      const float* input_data, float* output_data,
      int64_t batches, int64_t channels,
      int64_t height_in, int64_t width_in,
      int64_t height_out, int64_t width_out,
      bool channels_last, bool align_corners) {
      const Options opt = opt_snapshot();
      const bool prefetchrst2 = opt.dmr_prefetchrst2 != 0 && DMR_ENABLE_MOVRS_ASM && dmr_has_movrs();
      const bool movrs = opt.dmr_movrs != 0 && DMR_VECTOR_MOVRS_COMPILER && dmr_has_vector_movrs();
#if DMR_APX_COMPILER
      if (opt.dmr_apx != 0 && dmr_has_apx()) {
          bicubic_resize_driver_apx(input_data, output_data, batches, channels,
              height_in, width_in, height_out, width_out, channels_last, align_corners, prefetchrst2, movrs);
          return;
      }
#endif
      bicubic_resize_driver_base(input_data, output_data, batches, channels,
          height_in, width_in, height_out, width_out, channels_last, align_corners, prefetchrst2, movrs);
  }
// name -> option, for Python-side ablation. Returns false for unknown names.
bool set_option(const std::string& name, int value) {
    Options o = opt_snapshot();
    if (name == "vbmi") o.vbmi = value;
    else if (name == "pack64") o.pack64 = value;
    else if (name == "pad_lines") o.pad_lines = value;
    else if (name == "plan_cache") o.plan_cache = value;
    else if (name == "tile_pixels") o.tile_pixels = value;
    else if (name == "min_work_per_thread") o.min_work_per_thread = value;
    else if (name == "nhwc_fast") o.nhwc_fast = value;
    else if (name == "c3_split") o.c3_split = value;
    else if (name == "dmr_apx") o.dmr_apx = value;
    else if (name == "dmr_prefetchrst2") o.dmr_prefetchrst2 = value;
    else if (name == "dmr_movrs") o.dmr_movrs = value;

    else if (name == "auto_config") {
        g_auto_config_enabled.store(value != 0, std::memory_order_relaxed);
    }
    else return false;
    opt_store(o);
    return true;
}

}  // namespace bicubic

#ifndef AVX512_BICUBIC_NO_TORCH
namespace {

// Apply the central per-shape rules (avx512_auto_config.h) to g_opt.
static void auto_configure_bicubic_optimization(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {
    const auto cfg = avx512_resize::auto_configure_bicubic_f32(
        batch_size, h_in, w_in, h_out, w_out, is_channels_last);
    bicubic::Options o = bicubic::opt_snapshot();
    o.vbmi = cfg.vbmi; o.pack64 = cfg.pack64; o.pad_lines = cfg.pad_lines;
    o.plan_cache = cfg.plan_cache; o.tile_pixels = cfg.tile_pixels;
    o.min_work_per_thread = cfg.min_work_per_thread; o.nhwc_fast = cfg.nhwc_fast;
    bicubic::opt_store(o);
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
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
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
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out, is_channels_last, align_corners);
    return output;
}

torch::Tensor avx512_bicubic_resize_py(
    const torch::Tensor& input, torch::IntArrayRef output_size, bool align_corners) {
    return avx512_bicubic_resize(input, output_size, align_corners);
}

bool check_avx512bw() { return avx512_resize::has_avx512bw(); }

std::string get_version() { return "0.5.1-fp32-dmr-experimental"; }

std::string get_build_info() {
    std::string info = "PyTorch Resize AVX-512 Extension (Bicubic) v0.5.0-fp32\n";
    info += "AVX-512BW kernels: target-attributed and runtime-dispatched\n";
      info += std::string("DMR APX compiler: ") + (DMR_APX_COMPILER ? "yes" : "no") + "\n";
      info += std::string("DMR MOVRS assembler: ") + (DMR_ENABLE_MOVRS_ASM ? "yes" : "no") + "\n";
      info += std::string("DMR APX runtime: ") + (bicubic::dmr_has_apx() ? "yes" : "no") + "\n";
      info += std::string("DMR MOVRS runtime: ") + (bicubic::dmr_has_movrs() ? "yes" : "no") + "\n";
      info += std::string("DMR vector MOVRS compiler: ") + (DMR_VECTOR_MOVRS_COMPILER ? "yes" : "no") + "\n";
      info += std::string("DMR vector MOVRS runtime: ") + (bicubic::dmr_has_vector_movrs() ? "yes" : "no") + "\n";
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
          "AVX-512BW optimized bicubic resize for float32 tensors",
          py::arg("input"), py::arg("output_size"), py::arg("align_corners"));
    m.def("set_option", &bicubic::set_option,
          "Ablation: vbmi | pack64 | pad_lines | plan_cache | tile_pixels | min_work_per_thread | nhwc_fast | c3_split | dmr_apx | dmr_prefetchrst2 | dmr_movrs | auto_config",
          py::arg("name"), py::arg("value"));
    m.def("set_auto_config", &bicubic::set_auto_config_enabled,
          "Enable/disable the per-call auto-configure (sweeps disable it)",
          py::arg("enabled"));
    m.def("check_avx512bw", &check_avx512bw, "Check if AVX512BW is available");
    m.def("get_version", &get_version, "Get version information");
    m.def("get_build_info", &get_build_info, "Get build information");
}
#endif  // AVX512_BICUBIC_NO_TORCH
