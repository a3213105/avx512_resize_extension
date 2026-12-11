/*
 * AVX-512 uint8 Bilinear Resize, integer (int16 fixed-point) version  (v0.3.0)
 *
 * Goal: reproduce PyTorch's CPU uint8 bilinear path (antialias=False) bit for
 * bit, using AVX-512BW + AVX-512VBMI.
 *
 * Arithmetic model (mirrors ATen's uint8 separable path, see README notes):
 *   per axis   : double weights (1 - lambda, lambda), quantised to int16 with a
 *                per-axis precision p chosen from the largest weight
 *                (largest p with round(w_max * 2^(p+1)) < 2^15, i.e. 14 or 15);
 *   horizontal : h = sat_u8((2^(p_w-1) + w0*x[l] + w1*x[r]) >> p_w)   -> uint8
 *   vertical   : o = sat_u8((2^(p_h-1) + wt*h[t] + wb*h[b]) >> p_h)   -> uint8
 *   An axis whose size is unchanged is skipped (no rounding on that axis).
 *
 * 16-bit form (used by both passes when eligible):
 *   when w0 + w1 == 2^p and m = w1 << (15 - p) fits int16,
 *       sat((2^(p-1) + w0*a + w1*b) >> p) == a + mulhrs(b - a, m)
 *   for every a, b in [0, 255] (exhaustively verified for p = 14, 15).
 *   VPMULHRSW computes (x*m + 2^14) >> 15 per int16 lane.
 *
 * Kernels:
 *   horizontal 16-bit (v0.3.0): 32 output elements per block, one int16 lane
 *                each. One zero-masked byte permute builds words
 *                (x[l] | x[r] << 8) directly from a contiguous window:
 *                  W64    span <= 64 B          1 load  + VPERMB
 *                  W128   span <= 128 B         2 loads + VPERMT2B
 *                  SPLIT  each 16-element half <= 128 B: 2 windows, 2 masked
 *                         VPERMT2B merged with OR
 *                  GATHER otherwise: 1 dword gather per 16 elements (C <= 3),
 *                         2 for C == 4, then one VPERMT2B to form the words
 *                then AND / SRLI / SUB / VPMULHRSW / ADD, and one VPERMT2B
 *                packs two blocks (64 outputs) for a single 64-byte store.
 *   horizontal 32-bit (v0.1.0): 16 elements per block, VPMADDWD; used when an
 *                axis is not eligible for the 16-bit form or the flag is off.
 *   vertical 16-bit (v0.2.0): o = t + mulhrs(b - t, wb << (15 - p)),
 *                32 outputs per vector; 32-bit VPMADDWD kernel as fallback.
 *
 * set_opt_flags(): bit0 = 16-bit vertical, bit1 = 16-bit horizontal
 * (default 3). All settings produce identical output.
 *
 * Supported: uint8, 4-D, C = 1..4 (same channel range as PyTorch's AVX uint8
 * path), contiguous (NCHW) or channels_last (NHWC). The wrapper throws when a
 * case is unsupported so the caller can fall back to torch.
 */
#ifndef AVX512_BILINEAR_U8_STANDALONE_TEST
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

namespace u8bilinear {

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
using avx512_resize::AlignedVec;   // 64B-aligned plan lookup vectors

// Parallelise only when the call has enough output bytes to amortise the
// OpenMP fork/join (tunable from Python).
std::atomic<int64_t> g_min_parallel_bytes{16384};

// Plan item: Work-aware Thread Scheduling. Fork-width cap in output bytes per
// thread (-1 = legacy full-pool fork, 0 = always the whole pool). The fork
// still only happens when the min_parallel_bytes gate above opens.
std::atomic<int64_t> g_min_work_per_thread{-1};

// Optimization switches for A/B measurement (all produce identical output).
enum OptFlags : int {
    OPT_V16 = 1,     // 16-bit vertical kernel
    OPT_H16 = 2,     // 16-bit horizontal kernel
    OPT_ALL = 3,
};
std::atomic<int> g_opt_flags{OPT_ALL};

// Plan item: Adaptive Split Window. Allow the 16-bit horizontal table to pick
// a 8-element quarter granularity: a block in the plain SPLIT wall (both
// 16-element halves span > 128 B, ": GATHER) can still fit four ~8-element
// quarters in <= 64 B windows each. 1 = on, 0 = off (default: measured
// neutral-to-negative on GNR, so OFF like P0-2's c3_split; kept for A/B).
std::atomic<int> g_adaptive_split{0};

// Per-call auto-configure master switch (rules in avx512_auto_config.h).
// Any explicit set_min_parallel_bytes / set_opt_flags call (e.g. from the
// tuning harness) disables it so pinned values are kept.
static std::atomic<bool> g_auto_config_enabled{true};
void set_auto_config_enabled(bool enabled) {
    g_auto_config_enabled.store(enabled, std::memory_order_relaxed);
}
bool is_auto_config_enabled() {
    return g_auto_config_enabled.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// 1-D weights (mirrors ATen: area_pixel_compute_source_index,
// guard_index_and_lambda, triangle filter, int16 quantisation)
// ---------------------------------------------------------------------------
struct AxisWeights {
    std::vector<int64_t> lo;   // first source index
    std::vector<int64_t> hi;   // second source index (== lo at the clamped edge)
    std::vector<int32_t> w0;   // weight of lo (edge: whole weight)
    std::vector<int32_t> w1;   // weight of hi (edge: 0)
    unsigned precision = 0;
};

inline double triangle_filter(double x) {
    x = std::abs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

inline int32_t quantize_weight(double w, unsigned precision) {
    const double v = w * static_cast<double>(1u << precision);
    return v < 0 ? static_cast<int32_t>(-0.5 + v) : static_cast<int32_t>(0.5 + v);
}

AxisWeights compute_axis_weights(int64_t in, int64_t out, bool align_corners, double scale) {
    AxisWeights a;
    a.lo.resize(out);
    a.hi.resize(out);
    a.w0.resize(out);
    a.w1.resize(out);
    std::vector<double> d0(out), d1(out);
    std::vector<uint8_t> edge(out);
    double wt_max = 0.0;
    for (int64_t i = 0; i < out; ++i) {
        double real = align_corners ? scale * static_cast<double>(i)
                                    : scale * (static_cast<double>(i) + 0.5) - 0.5;
        if (!align_corners && real < 0) real = 0;
        // guard_index_and_lambda: floorf on the (double) source index
        const int64_t idx = std::min(
            static_cast<int64_t>(std::floor(static_cast<float>(real))), in - 1);
        const double lambda = std::min(std::max(real - static_cast<double>(idx), 0.0), 1.0);
        const int64_t xmin = std::max<int64_t>(idx, 0);
        const int64_t xsize = std::min<int64_t>(idx + 2, in) - xmin;
        d0[i] = triangle_filter(static_cast<double>(xmin - idx) - lambda);
        d1[i] = triangle_filter(static_cast<double>(1 + xmin - idx) - lambda);
        a.lo[i] = xmin;
        edge[i] = xsize < 2;
        a.hi[i] = edge[i] ? xmin : xmin + 1;
        if (edge[i]) {
            // Out-of-range tap folded into the edge pixel (same as index clamping).
            d0[i] += d1[i];
            d1[i] = 0.0;
        }
        wt_max = std::max({wt_max, d0[i], d1[i]});
    }
    unsigned p = 0;
    for (p = 0; p < 22; ++p) {
        const int next = static_cast<int>(0.5 + wt_max * (1 << (p + 1)));
        if (next >= (1 << 15)) break;
    }
    a.precision = p;
    if (p < 1) throw std::logic_error("u8 bilinear: weight precision must be >= 1");
    for (int64_t i = 0; i < out; ++i) {
        a.w0[i] = quantize_weight(d0[i], p);
        a.w1[i] = quantize_weight(d1[i], p);
        if (a.w0[i] > 32767 || a.w1[i] > 32767 || a.w0[i] < -32768 || a.w1[i] < -32768) {
            throw std::logic_error("u8 bilinear: weight exceeds int16");
        }
    }
    return a;
}

// mulhrs multiplier for one tap pair, or -1 when the 16-bit form is not exact.
inline int32_t mulhrs_multiplier(int32_t w0, int32_t w1, unsigned precision) {
    if (precision > 15 || w0 < 0 || w1 < 0) return -1;
    if (static_cast<int64_t>(w0) + w1 != (int64_t{1} << precision)) return -1;
    const int64_t m = static_cast<int64_t>(w1) << (15 - precision);
    return m <= 32767 ? static_cast<int32_t>(m) : -1;
}

// ---------------------------------------------------------------------------
// Horizontal table, 32-bit form: 16 output elements per block
// ---------------------------------------------------------------------------
enum HMode : uint8_t { H_PERMB = 0, H_PERMT2B = 1, H_GATHER = 2 };

// idx  : byte 4k   = window index of x[l] for element k
//        byte 4k+2 = window index of x[r] for element k   (other bytes unused)
// off  : GATHER byte offsets of x[l] (relative to the row start)
// w    : int16 pairs (w0, w1) per element -> VPMADDWD operand
struct alignas(64) HBlock {
    union {
        uint8_t idx[64];
        int32_t off[16];
    };
    int16_t w[32];
};
static_assert(sizeof(HBlock) == 128, "HBlock must be two cache lines");

struct HMeta {
    int32_t window = 0;  // first source byte of the block window
    uint16_t step = 0;   // GATHER: bit k set when x[r] = x[l + C]
    uint8_t mode = H_GATHER;
    uint8_t pad = 0;
};

struct HTable {
    int64_t elements = 0;        // W_out * C
    int64_t blocks = 0;
    int64_t row_bytes = 0;       // W_in * C
    int64_t max_gather_end = 0;  // bytes touched past the row start by gathers
    int channels = 1;            // element stride of one pixel
    unsigned precision = 0;
    AlignedVec<HBlock> block;
    std::vector<HMeta> meta;
    int64_t count_permb = 0, count_permt2b = 0, count_gather = 0;
};

HTable build_h_table(const AxisWeights& ax, int64_t width_in, int64_t width_out, int C) {
    HTable t;
    t.elements = width_out * C;
    t.blocks = (t.elements + 15) / 16;
    t.row_bytes = width_in * C;
    t.channels = C;
    t.precision = ax.precision;
    t.block.resize(static_cast<size_t>(t.blocks));
    t.meta.assign(static_cast<size_t>(t.blocks), HMeta{});
    std::memset(static_cast<void*>(t.block.data()), 0, t.block.size() * sizeof(HBlock));
    for (int64_t b = 0; b < t.blocks; ++b) {
        int64_t L[16], R[16];
        int32_t W0[16], W1[16];
        int64_t start = std::numeric_limits<int64_t>::max(), end = -1;
        for (int k = 0; k < 16; ++k) {
            const int64_t e = std::min(b * 16 + k, t.elements - 1);  // pad with last element
            const int64_t x = e / C, c = e % C;
            L[k] = ax.lo[x] * C + c;
            R[k] = ax.hi[x] * C + c;
            W0[k] = ax.w0[x];
            W1[k] = ax.w1[x];
            start = std::min(start, L[k]);
            end = std::max(end, R[k]);
        }
        const int64_t span = end - start + 1;
        HBlock& blk = t.block[b];
        HMeta& m = t.meta[b];
        m.mode = span <= 64 ? H_PERMB : (span <= 128 ? H_PERMT2B : H_GATHER);
        if (m.mode == H_PERMB) ++t.count_permb;
        else if (m.mode == H_PERMT2B) ++t.count_permt2b;
        else ++t.count_gather;
        m.window = static_cast<int32_t>(start);
        for (int k = 0; k < 16; ++k) {
            if (m.mode != H_GATHER) {
                blk.idx[4 * k] = static_cast<uint8_t>(L[k] - start);
                blk.idx[4 * k + 2] = static_cast<uint8_t>(R[k] - start);
            } else {
                blk.off[k] = static_cast<int32_t>(L[k]);
                if (R[k] != L[k]) m.step = static_cast<uint16_t>(m.step | (1u << k));
                // C <= 3: one dword at L covers x[L] and x[L + C].
                // C == 4: second dword gather at R.
                const int64_t gather_end = (C <= 3 || R[k] == L[k]) ? L[k] + 4 : R[k] + 4;
                t.max_gather_end = std::max(t.max_gather_end, gather_end);
            }
            blk.w[2 * k] = static_cast<int16_t>(W0[k]);
            blk.w[2 * k + 1] = static_cast<int16_t>(W1[k]);
        }
    }
    return t;
}

// ---------------------------------------------------------------------------
// Horizontal table, 16-bit form: 32 output elements per block
// ---------------------------------------------------------------------------
enum H16Mode : uint8_t { H16_W64 = 0, H16_W128 = 1, H16_SPLIT = 2, H16_GATHER = 3,
                         H16_QUARTER = 4 };

// idx : W64/W128 -> byte 2k = window index of x[l], byte 2k+1 = of x[r]
//       SPLIT    -> idx[0..63] for elements 0..15 (window 0, bytes 0..31 used)
//                   idx[64..127] for elements 16..31 (window 1, bytes 32..63 used)
// off : GATHER byte offsets of x[l] for the 32 elements
// mult: int16 mulhrs multiplier per element (w1 << (15 - p))
struct alignas(64) H16Block {
    union {
        uint8_t idx[128];
        int32_t off[32];
    };
    int16_t mult[32];
};
static_assert(sizeof(H16Block) == 192, "H16Block must be three cache lines");

struct H16Meta {
    int32_t window[4] = {0, 0, 0, 0};  // first source byte: W64/W128 [0]; SPLIT [0..1];
                                       // QUARTER [0..3] per 8-element quarter
    uint32_t step = 0;           // GATHER, C == 4: bit k set when x[r] = x[l + 4]
    uint8_t mode = H16_GATHER;
    uint8_t two[4] = {0, 0, 0, 0};  // window needs a second 64-byte load
    uint8_t pad = 0;
};

struct H16Table {
    bool valid = false;          // every element satisfies the 16-bit identity
    int64_t elements = 0;
    int64_t blocks = 0;          // ceil(elements / 32)
    int64_t row_bytes = 0;
    int64_t max_gather_end = 0;
    int channels = 1;
    // Lookup Table Compression: for a periodic scale (e.g. an integer ratio
    // upscale) blocks repeat their idx/mult with period `period`; the kernel
    // uses block [b % period] as the template for b < full_blocks. The meta
    // (mode/window/step) stays per-block, since only the L/R indices and the
    // mulhrs multipliers repeat. 0 = no period found.
    int period = 0;
    int64_t full_blocks = 0;     // unpadded blocks covered by the period
    AlignedVec<H16Block> block;
    std::vector<H16Meta> meta;
    int64_t count_w64 = 0, count_w128 = 0, count_split = 0, count_gather = 0, count_quarter = 0;
};

H16Table build_h16_table(const AxisWeights& ax, int64_t width_in, int64_t width_out, int C) {
    H16Table t;
    for (int64_t x = 0; x < width_out; ++x) {
        if (mulhrs_multiplier(ax.w0[x], ax.w1[x], ax.precision) < 0) return t;   // valid = false
    }
    t.valid = true;
    t.elements = width_out * C;
    t.blocks = (t.elements + 31) / 32;
    t.row_bytes = width_in * C;
    t.channels = C;
    t.block.resize(static_cast<size_t>(t.blocks));
    t.meta.assign(static_cast<size_t>(t.blocks), H16Meta{});
    std::memset(static_cast<void*>(t.block.data()), 0, t.block.size() * sizeof(H16Block));
    for (int64_t b = 0; b < t.blocks; ++b) {
        int64_t L[32], R[32];
        int32_t M[32];
        for (int k = 0; k < 32; ++k) {
            const int64_t e = std::min(b * 32 + k, t.elements - 1);  // pad with last element
            const int64_t x = e / C, c = e % C;
            L[k] = ax.lo[x] * C + c;
            R[k] = ax.hi[x] * C + c;
            M[k] = mulhrs_multiplier(ax.w0[x], ax.w1[x], ax.precision);
        }
        auto span_of = [&](int first, int count, int64_t& start) {
            start = std::numeric_limits<int64_t>::max();
            int64_t end = -1;
            for (int k = first; k < first + count; ++k) {
                start = std::min(start, L[k]);
                end = std::max(end, R[k]);
            }
            return end - start + 1;
        };
        int64_t start, hs[2];
        const int64_t span = span_of(0, 32, start);
        const int64_t hspan0 = span_of(0, 16, hs[0]);
        const int64_t hspan1 = span_of(16, 16, hs[1]);
        H16Block& blk = t.block[b];
        H16Meta& m = t.meta[b];
        if (span <= 64) m.mode = H16_W64;
        else if (span <= 128) m.mode = H16_W128;
        else if (hspan0 <= 128 && hspan1 <= 128) m.mode = H16_SPLIT;
        else if (g_adaptive_split.load(std::memory_order_relaxed) != 0) {
            // Adaptive split window: four ~8-element quarters, each spanning
            // <= 64 source bytes (one masked load + in-lane vpermb each).
            bool quarter_ok = true;
            int64_t qstart[4];
            for (int q = 0; q < 4 && quarter_ok; ++q) {
                const int64_t s = span_of(8 * q, 8, qstart[q]);
                quarter_ok = s <= 128;   // up to two 64-byte loads per quarter
            }
            if (quarter_ok) {
                m.mode = H16_QUARTER;
                for (int q = 0; q < 4; ++q) {
                    m.window[q] = static_cast<int32_t>(qstart[q]);
                    // R[e] is nondecreasing within the quarter, so the last
                    // element's right index gives the window end.
                    m.two[q] = R[8 * q + 7] - qstart[q] + 1 > 64;
                    for (int k = 0; k < 8; ++k) {
                        const int e = 8 * q + k;
                        // quarter q's index pairs live at byte offset 16*q so
                        // the vpermt2b index lands on the right output bytes
                        blk.idx[16 * q + 2 * k] = static_cast<uint8_t>(L[e] - qstart[q]);
                        blk.idx[16 * q + 2 * k + 1] = static_cast<uint8_t>(R[e] - qstart[q]);
                    }
                }
            } else m.mode = H16_GATHER;
        } else m.mode = H16_GATHER;
        switch (m.mode) {
            case H16_W64: ++t.count_w64; break;
            case H16_W128: ++t.count_w128; break;
            case H16_SPLIT: ++t.count_split; break;
            case H16_QUARTER: ++t.count_quarter; break;
            default: ++t.count_gather; break;
        }
        if (m.mode == H16_SPLIT) {
            m.window[0] = static_cast<int32_t>(hs[0]);
            m.window[1] = static_cast<int32_t>(hs[1]);
            m.two[0] = hspan0 > 64;
            m.two[1] = hspan1 > 64;
        } else if (m.mode != H16_QUARTER) {  // GATHER + W64/W128; QUARTER windows are set above
            m.window[0] = static_cast<int32_t>(start);
            m.two[0] = span > 64;
        }
        for (int k = 0; k < 32; ++k) {
            blk.mult[k] = static_cast<int16_t>(M[k]);
            if (m.mode == H16_W64 || m.mode == H16_W128) {
                blk.idx[2 * k] = static_cast<uint8_t>(L[k] - start);
                blk.idx[2 * k + 1] = static_cast<uint8_t>(R[k] - start);
            } else if (m.mode == H16_SPLIT) {
                const int h = k / 16;
                blk.idx[h * 64 + 2 * k] = static_cast<uint8_t>(L[k] - hs[h]);
                blk.idx[h * 64 + 2 * k + 1] = static_cast<uint8_t>(R[k] - hs[h]);
            } else if (m.mode == H16_GATHER) {
                // GATHER only: off is a union with idx, so QUARTER blocks must
                // not write it (idx holds the four 32-byte index chunks).
                blk.off[k] = static_cast<int32_t>(L[k]);
                if (R[k] != L[k]) m.step |= 1u << k;
                // C <= 3: x[r] is byte C of the dword at L (at the clamped edge
                // the weight of x[r] is 0, so its value does not matter).
                // C == 4: second dword gather at L + 4 (masked by step).
                const int64_t gather_end = (C <= 3 || R[k] == L[k]) ? L[k] + 4 : R[k] + 4;
                t.max_gather_end = std::max(t.max_gather_end, gather_end);
            }
        }
    }
    // Periodic-table detection (Lookup Table Compression): exact-ratio scales
    // produce a periodic interior — idx/mult bitwise-identical every p blocks
    // (window-relative only; e.g. 2x upscale has a constant 0.5 multiplier and
    // an affine index). Window-type modes only: a GATHER block's step bits
    // live in meta and are not compared. Block 0 and the tail carry clamp
    // edges, so only interior blocks [1, full-2) are compared, with block 1
    // as the template base; h16_row substitutes the run [1, full_blocks).
    if (t.blocks >= 3) {
        const int64_t full = t.elements / 32;   // unpadded blocks
        const int max_p = static_cast<int>(std::min<int64_t>(32, full));
        for (int p = 1; p <= max_p && t.period == 0; ++p) {
            // interior template base = block 1; eligible reps: blocks 1..full-2
            const int64_t reps = (full - 2) / p;
            if (reps < 1) break;
            bool same = true;
            for (int64_t b = 2; b < 1 + reps * p && same; ++b) {
                const int64_t tidx = 1 + (b - 1) % p;
                same = t.meta[b].mode == t.meta[tidx].mode &&
                       t.meta[b].mode != H16_GATHER &&
                       std::memcmp(t.block[b].idx, t.block[tidx].idx, 128) == 0 &&
                       std::memcmp(t.block[b].mult, t.block[tidx].mult, 64) == 0;
            }
            if (same) {
                t.period = p;
                t.full_blocks = 1 + reps * p;
            }
        }
    }
    return t;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
// 16 horizontal outputs as int32 (already rounded and shifted, not saturated).
AVX512_VBMI_TARGET static inline __m512i h_block(
    const uint8_t* row, const HTable& t, const HBlock& blk, const HMeta& m,
    bool gather_safe, __m512i round, __m128i shift) {
    constexpr __mmask64 kPairBytes = 0x5555555555555555ULL;  // bytes 4k and 4k+2
    __m512i pairs;
    if (m.mode != H_GATHER) {
        const int64_t avail = t.row_bytes - m.window;  // >= 1
        const __mmask64 m0 = avail >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(avail));
        const __m512i w0 = _mm512_maskz_loadu_epi8(m0, row + m.window);
        const __m512i idx = _mm512_load_si512(blk.idx);
        if (m.mode == H_PERMB) {
            pairs = _mm512_maskz_permutexvar_epi8(kPairBytes, idx, w0);
        } else {
            __m512i w1 = _mm512_setzero_si512();
            if (avail > 64) {
                const int64_t a1 = avail - 64;
                const __mmask64 m1 = a1 >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(a1));
                w1 = _mm512_maskz_loadu_epi8(m1, row + m.window + 64);
            }
            pairs = _mm512_maskz_permutex2var_epi8(kPairBytes, w0, idx, w1);
        }
    } else {
        const __m512i byte_mask = _mm512_set1_epi32(0xFF);
        if (gather_safe) {
            const __m512i off = _mm512_load_si512(blk.off);
            const __m512i gl = _mm512_i32gather_epi32(off, row, 1);
            __m512i gr;
            if (t.channels <= 3) {
                gr = _mm512_srl_epi32(gl, _mm_cvtsi32_si128(8 * t.channels));
            } else {
                gr = _mm512_mask_i32gather_epi32(
                    gl, static_cast<__mmask16>(m.step),
                    _mm512_add_epi32(off, _mm512_set1_epi32(t.channels)), row, 1);
            }
            pairs = _mm512_or_si512(
                _mm512_and_si512(gl, byte_mask),
                _mm512_slli_epi32(_mm512_and_si512(gr, byte_mask), 16));
        } else {
            // Last input row of the tensor only: no reads past the row end.
            alignas(64) int32_t p[16];
            for (int k = 0; k < 16; ++k) {
                const int32_t l = blk.off[k];
                const int32_t r = ((m.step >> k) & 1) ? l + t.channels : l;
                p[k] = static_cast<int32_t>(row[l]) | (static_cast<int32_t>(row[r]) << 16);
            }
            pairs = _mm512_load_si512(p);
        }
    }
    const __m512i acc = _mm512_add_epi32(_mm512_madd_epi16(pairs, _mm512_load_si512(blk.w)), round);
    return _mm512_sra_epi32(acc, shift);
}

// One horizontal output row (t.elements bytes) into dst, 32-bit form.
AVX512_VBMI_TARGET static void h_row(const uint8_t* row, uint8_t* dst, const HTable& t, bool gather_safe) {
    const __m512i round = _mm512_set1_epi32(1 << (t.precision - 1));
    const __m128i shift = _mm_cvtsi32_si128(static_cast<int>(t.precision));
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const HBlock* blk = t.block.data();
    const HMeta* meta = t.meta.data();
    for (int64_t b = 0; b < t.blocks; b += 4) {
        __m512i r[4];
        for (int k = 0; k < 4; ++k) {
            r[k] = b + k < t.blocks
                ? h_block(row, t, blk[b + k], meta[b + k], gather_safe, round, shift)
                : _mm512_setzero_si512();
        }
        const __m512i packed = _mm512_permutexvar_epi32(order, _mm512_packus_epi16(
            _mm512_packs_epi32(r[0], r[1]), _mm512_packs_epi32(r[2], r[3])));
        const int64_t e0 = b * 16;
        const int64_t rem = t.elements - e0;
        if (rem >= 64) {
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + e0), packed);
        } else {
            _mm512_mask_storeu_epi8(dst + e0, _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(rem)), packed);
        }
    }
}

// Masked contiguous load of up to 128 source bytes starting at `start`.
// Bytes beyond the row are zero (masked loads suppress faults).
AVX512_VBMI_TARGET static inline void h16_load_window(
    const uint8_t* row, int64_t row_bytes, int64_t start, bool two, __m512i& w0, __m512i& w1) {
    const int64_t avail = row_bytes - start;   // >= 1
    const __mmask64 m0 = avail >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(avail));
    w0 = _mm512_maskz_loadu_epi8(m0, row + start);
    w1 = _mm512_setzero_si512();
    if (two && avail > 64) {
        const int64_t a1 = avail - 64;
        const __mmask64 m1 = a1 >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(a1));
        w1 = _mm512_maskz_loadu_epi8(m1, row + start + 64);
    }
}

// Word k = x[l_k] | x[r_k] << 8 for the 32 elements of one block.
AVX512_VBMI_TARGET static inline __m512i h16_words(
    const uint8_t* row, const H16Table& t, const H16Block& blk, const H16Meta& m,
    bool gather_safe, __m512i gather_index) {
    if (m.mode == H16_W64 || m.mode == H16_W128) {
        __m512i w0, w1;
        h16_load_window(row, t.row_bytes, m.window[0], m.mode == H16_W128, w0, w1);
        const __m512i idx = _mm512_load_si512(blk.idx);
        return m.mode == H16_W64 ? _mm512_permutexvar_epi8(idx, w0)
                                 : _mm512_permutex2var_epi8(w0, idx, w1);
    }
    if (m.mode == H16_QUARTER) {
        // one index register: quarter q's 16 index pairs at byte 16*q, so each
        // vpermt2b pass (masked to bytes 16*q..16*q+15) writes its results in
        // the correct output position directly
        const __m512i idx = _mm512_load_si512(blk.idx);
        __m512i acc = _mm512_setzero_si512();
        for (int q = 0; q < 4; ++q) {
            const __mmask64 kq = __mmask64{0xFFFF} << (16 * q);
            __m512i w0, w1;
            h16_load_window(row, t.row_bytes, m.window[q], m.two[q] != 0, w0, w1);
            acc = _mm512_or_si512(acc,
                _mm512_maskz_permutex2var_epi8(kq, w0, idx, w1));
        }
        return acc;
    }
    if (m.mode == H16_SPLIT) {
        constexpr __mmask64 kLow = 0x00000000FFFFFFFFULL;    // words 0..15
        constexpr __mmask64 kHigh = 0xFFFFFFFF00000000ULL;   // words 16..31
        __m512i a0, a1, b0, b1;
        h16_load_window(row, t.row_bytes, m.window[0], m.two[0], a0, a1);
        h16_load_window(row, t.row_bytes, m.window[1], m.two[1], b0, b1);
        return _mm512_or_si512(
            _mm512_maskz_permutex2var_epi8(kLow, a0, _mm512_load_si512(blk.idx), a1),
            _mm512_maskz_permutex2var_epi8(kHigh, b0, _mm512_load_si512(blk.idx + 64), b1));
    }
    // GATHER: dword per element at L; x[l] = byte 0, x[r] = byte C (C <= 3)
    // or byte 0 of a second dword gathered at L + 4 (C == 4).
    __m512i ga, gb;
    if (gather_safe) {
        const __m512i off_a = _mm512_load_si512(blk.off);
        const __m512i off_b = _mm512_load_si512(blk.off + 16);
        ga = _mm512_i32gather_epi32(off_a, row, 1);
        gb = _mm512_i32gather_epi32(off_b, row, 1);
        if (t.channels == 4) {
            const __m512i four = _mm512_set1_epi32(4);
            const __m512i ra = _mm512_mask_i32gather_epi32(
                ga, static_cast<__mmask16>(m.step), _mm512_add_epi32(off_a, four), row, 1);
            const __m512i rb = _mm512_mask_i32gather_epi32(
                gb, static_cast<__mmask16>(m.step >> 16), _mm512_add_epi32(off_b, four), row, 1);
            // merge: dword k = x[l] | x[r] << 8 (byte 0 of g, byte 0 of r)
            const __m512i mask_lo = _mm512_set1_epi32(0xFF);
            ga = _mm512_or_si512(_mm512_and_si512(ga, mask_lo), _mm512_slli_epi32(_mm512_and_si512(ra, mask_lo), 8));
            gb = _mm512_or_si512(_mm512_and_si512(gb, mask_lo), _mm512_slli_epi32(_mm512_and_si512(rb, mask_lo), 8));
        }
    } else {
        // Last input row of the tensor only: assemble without reading past it.
        const int r_byte = t.channels == 4 ? 1 : t.channels;
        alignas(64) uint8_t bytes[128] = {};
        for (int k = 0; k < 32; ++k) {
            const int32_t l = blk.off[k];
            const bool step = t.channels == 4 ? ((m.step >> k) & 1) != 0
                                              : l + t.channels < t.row_bytes;
            bytes[4 * k] = row[l];
            bytes[4 * k + r_byte] = step ? row[l + t.channels] : row[l];
        }
        ga = _mm512_load_si512(bytes);
        gb = _mm512_load_si512(bytes + 64);
    }
    return _mm512_permutex2var_epi8(ga, gather_index, gb);
}

// 32 horizontal results (int16 lanes, values in [0, 255]).
AVX512_VBMI_TARGET static inline __m512i h16_block(
    const uint8_t* row, const H16Table& t, const H16Block& blk, const H16Meta& m,
    bool gather_safe, __m512i gather_index) {
    const __m512i words = h16_words(row, t, blk, m, gather_safe, gather_index);
    const __m512i xl = _mm512_and_si512(words, _mm512_set1_epi16(0x00FF));
    const __m512i xr = _mm512_srli_epi16(words, 8);
    return _mm512_add_epi16(
        xl, _mm512_mulhrs_epi16(_mm512_sub_epi16(xr, xl), _mm512_load_si512(blk.mult)));
}

// One horizontal output row (t.elements bytes) into dst, 16-bit form.
AVX512_VBMI_TARGET static void h16_row(const uint8_t* row, uint8_t* dst, const H16Table& t, bool gather_safe) {
    // gather words: word k <- bytes (4k, 4k + C) of ga (k < 16) / gb (k >= 16)
    alignas(64) uint8_t gidx[64];
    const int r_byte = t.channels == 4 ? 1 : t.channels;
    for (int k = 0; k < 32; ++k) {
        const int base = (k < 16 ? 0 : 64) + 4 * (k % 16);
        gidx[2 * k] = static_cast<uint8_t>(base);
        gidx[2 * k + 1] = static_cast<uint8_t>(base + r_byte);
    }
    const __m512i gather_index = _mm512_load_si512(gidx);
    // low byte of every word of (lo, hi) -> 64 bytes in order
    alignas(64) uint8_t eidx[64];
    for (int i = 0; i < 64; ++i) eidx[i] = static_cast<uint8_t>(2 * i);
    const __m512i even_bytes = _mm512_load_si512(eidx);
    const H16Block* blk = t.block.data();
    const H16Meta* meta = t.meta.data();
    for (int64_t b = 0; b < t.blocks; b += 2) {
        // Periodic table: index/multiplier from the interior template run
        // (blocks [1, full_blocks)); block 0 and the tail keep their own data.
        // The per-block meta (mode/window) is unchanged, so output is identical.
        const auto tpl = [&](int64_t x) -> const H16Block& {
            return t.period && x >= 1 && x < t.full_blocks
                ? blk[1 + (x - 1) % t.period] : blk[x];
        };
        const H16Block& b0 = tpl(b);
        const H16Block& b1r = tpl(b + 1);
        const __m512i lo = h16_block(row, t, b0, meta[b], gather_safe, gather_index);
        const __m512i hi = b + 1 < t.blocks
            ? h16_block(row, t, b1r, meta[b + 1], gather_safe, gather_index)
            : _mm512_setzero_si512();
        const __m512i packed = _mm512_permutex2var_epi8(lo, even_bytes, hi);
        const int64_t e0 = b * 32;
        const int64_t rem = t.elements - e0;
        if (rem >= 64) {
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + e0), packed);
        } else {
            _mm512_mask_storeu_epi8(dst + e0, _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(rem)), packed);
        }
    }
}

// (t, b) zero-extended int16 pairs -> rounded, shifted int32
AVX512_TARGET static inline __m512i v_mac(__m512i pairs, __m512i w, __m512i round, __m128i shift) {
    return _mm512_sra_epi32(_mm512_add_epi32(_mm512_madd_epi16(pairs, w), round), shift);
}

// One vertical output row, 32-bit form: o = sat((2^(p-1) + wt*top + wb*bottom) >> p).
AVX512_TARGET static void v_row(
    const uint8_t* top, const uint8_t* bottom, uint8_t* dst, int64_t n,
    int32_t weight_pair, unsigned precision) {
    const __m512i w = _mm512_set1_epi32(weight_pair);   // int16 (wt, wb)
    const __m512i round = _mm512_set1_epi32(1 << (precision - 1));
    const __m128i shift = _mm_cvtsi32_si128(static_cast<int>(precision));
    const __m512i zero = _mm512_setzero_si512();
    for (int64_t i = 0; i < n; i += 64) {
        const int64_t rem = n - i;
        const __mmask64 mask = rem >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(rem));
        const __m512i t = _mm512_maskz_loadu_epi8(mask, top + i);
        const __m512i b = _mm512_maskz_loadu_epi8(mask, bottom + i);
        const __m512i lo = _mm512_unpacklo_epi8(t, b);
        const __m512i hi = _mm512_unpackhi_epi8(t, b);
        const __m512i a0 = v_mac(_mm512_unpacklo_epi8(lo, zero), w, round, shift);
        const __m512i a1 = v_mac(_mm512_unpackhi_epi8(lo, zero), w, round, shift);
        const __m512i a2 = v_mac(_mm512_unpacklo_epi8(hi, zero), w, round, shift);
        const __m512i a3 = v_mac(_mm512_unpackhi_epi8(hi, zero), w, round, shift);
        const __m512i out = _mm512_packus_epi16(_mm512_packs_epi32(a0, a1), _mm512_packs_epi32(a2, a3));
        if (rem >= 64) _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), out);
        else _mm512_mask_storeu_epi8(dst + i, mask, out);
    }
}

// One vertical output row, 16-bit form: o = t + mulhrs(b - t, mult).
AVX512_TARGET static void v_row16(
    const uint8_t* top, const uint8_t* bottom, uint8_t* dst, int64_t n, int16_t mult) {
    const __m512i m16 = _mm512_set1_epi16(mult);
    const __m512i zero = _mm512_setzero_si512();
    for (int64_t i = 0; i < n; i += 64) {
        const int64_t rem = n - i;
        const __mmask64 mask = rem >= 64 ? ~__mmask64{0} : _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(rem));
        const __m512i t = _mm512_maskz_loadu_epi8(mask, top + i);
        const __m512i b = _mm512_maskz_loadu_epi8(mask, bottom + i);
        const __m512i tl = _mm512_unpacklo_epi8(t, zero);
        const __m512i th = _mm512_unpackhi_epi8(t, zero);
        const __m512i bl = _mm512_unpacklo_epi8(b, zero);
        const __m512i bh = _mm512_unpackhi_epi8(b, zero);
        const __m512i rl = _mm512_add_epi16(tl, _mm512_mulhrs_epi16(_mm512_sub_epi16(bl, tl), m16));
        const __m512i rh = _mm512_add_epi16(th, _mm512_mulhrs_epi16(_mm512_sub_epi16(bh, th), m16));
        const __m512i out = _mm512_packus_epi16(rl, rh);
        if (rem >= 64) _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), out);
        else _mm512_mask_storeu_epi8(dst + i, mask, out);
    }
}

// ---------------------------------------------------------------------------
// Plan (cached per shape) and driver
// ---------------------------------------------------------------------------
struct PlanKey {
    int64_t c = 0, h_in = 0, w_in = 0, h_out = 0, w_out = 0;
    uint64_t scale_h_bits = 0, scale_w_bits = 0;
    uint8_t channels_last = 0, align_corners = 0;
    uint8_t adaptive = 0;   // g_adaptive_split snapshot (affects the h16 table)
    bool operator==(const PlanKey& o) const {
        return c == o.c && h_in == o.h_in && w_in == o.w_in && h_out == o.h_out &&
               w_out == o.w_out && scale_h_bits == o.scale_h_bits &&
               scale_w_bits == o.scale_w_bits && channels_last == o.channels_last &&
               align_corners == o.align_corners && adaptive == o.adaptive;
    }
};

constexpr int32_t kNoV16 = -1;

struct Plan {
    PlanKey key;
    int pixel_stride = 1;            // C for NHWC, 1 for NCHW
    int64_t streams_per_batch = 1;   // 1 for NHWC, C for NCHW
    int64_t h_in = 0, h_out = 0;
    int64_t row_in = 0, row_out = 0; // bytes per row
    int64_t plane_in = 0, plane_out = 0;
    int64_t cache_stride = 0;
    bool need_h = false, need_v = false;
    HTable h;                        // 32-bit horizontal table (always built)
    H16Table h16;                    // 16-bit horizontal table (valid when eligible)
    std::vector<int64_t> top, bottom;
    std::vector<int32_t> weight_pair;
    std::vector<int32_t> v_mult16;   // wb << (15 - p), or kNoV16
    int64_t v16_rows = 0;
    unsigned v_precision = 0;
};

Plan build_plan(const PlanKey& key, double scale_h, double scale_w) {
    Plan p;
    p.key = key;
    const bool cl = key.channels_last != 0;
    const bool ac = key.align_corners != 0;
    p.pixel_stride = cl ? static_cast<int>(key.c) : 1;
    p.streams_per_batch = cl ? 1 : key.c;
    p.h_in = key.h_in;
    p.h_out = key.h_out;
    p.row_in = key.w_in * p.pixel_stride;
    p.row_out = key.w_out * p.pixel_stride;
    p.plane_in = key.h_in * p.row_in;
    p.plane_out = key.h_out * p.row_out;
    p.need_h = key.w_in != key.w_out;
    p.need_v = key.h_in != key.h_out;
    if (p.need_h) {
        const AxisWeights ax = compute_axis_weights(key.w_in, key.w_out, ac, scale_w);
        p.h = build_h_table(ax, key.w_in, key.w_out, p.pixel_stride);
        p.h16 = build_h16_table(ax, key.w_in, key.w_out, p.pixel_stride);
    }
    if (p.need_v) {
        const AxisWeights ay = compute_axis_weights(key.h_in, key.h_out, ac, scale_h);
        p.top = ay.lo;
        p.bottom = ay.hi;
        p.v_precision = ay.precision;
        p.weight_pair.resize(static_cast<size_t>(key.h_out));
        p.v_mult16.assign(static_cast<size_t>(key.h_out), kNoV16);
        for (int64_t y = 0; y < key.h_out; ++y) {
            p.weight_pair[y] = static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(ay.w0[y]))) |
                (static_cast<uint32_t>(static_cast<uint16_t>(ay.w1[y])) << 16));
            const int32_t mult = mulhrs_multiplier(ay.w0[y], ay.w1[y], ay.precision);
            if (mult >= 0) {
                p.v_mult16[y] = mult;
                ++p.v16_rows;
            }
        }
    }
    // uint8 row cache: whole 64-byte groups, plus 64 B so that the two slots
    // are never a multiple of 4 KB apart.
    int64_t stride = (p.row_out + 63) / 64 * 64 + 64;
    if (stride % 4096 == 0) stride += 64;
    p.cache_stride = stride;
    return p;
}

std::shared_ptr<const Plan> get_plan(const PlanKey& key, double scale_h, double scale_w) {
    constexpr size_t kLru = 8;
    static thread_local std::array<std::shared_ptr<const Plan>, kLru> lru{};
    size_t hit = kLru;
    for (size_t i = 0; i < kLru; ++i) {
        if (lru[i] && lru[i]->key == key) { hit = i; break; }
    }
    if (hit != 0) {
        std::shared_ptr<const Plan> plan = hit < kLru
            ? lru[hit] : std::make_shared<const Plan>(build_plan(key, scale_h, scale_w));
        for (size_t i = std::min(hit, kLru - 1); i > 0; --i) lru[i] = std::move(lru[i - 1]);
        lru[0] = std::move(plan);
    }
    return lru[0];
}

struct ThreadCache {
    uint8_t* base = nullptr;
    int64_t bytes = 0;
    ~ThreadCache() { std::free(base); }
};

void run_plan(const Plan& p, const uint8_t* input, uint8_t* output, int64_t batches) {
    const int64_t streams = batches * p.streams_per_batch;
    const int64_t rows = streams * p.h_out;
    const int64_t total_in = streams * p.plane_in;
    const bool parallel = rows > 1 &&
        streams * p.plane_out >= g_min_parallel_bytes.load(std::memory_order_relaxed);
    // Work-aware fork width (plan item: Adaptive Thread Selection). The raw
    // output bytes underweight the C=1 deep-downscale case, where almost the
    // whole horizontal pass is dword GATHERs (~4x the cost of a permute
    // window); scale the work by the gather fraction of the horizontal table.
    double cost_per_row = static_cast<double>(p.row_out);
    if (p.need_h) {
        const double gf = p.h16.valid
            ? p.h16.count_gather / static_cast<double>(std::max<int64_t>(p.h16.blocks, 1))
            : 0.5;   // 32-bit path: gather-like by construction
        cost_per_row *= 1.0 + 3.0 * gf;
    }
    const int64_t mwpt = g_min_work_per_thread.load(std::memory_order_relaxed);
    const int thread_count = avx512_resize::clamp_threads_by_work(
        static_cast<int64_t>(rows * cost_per_row), rows, mwpt);
    // NOTE 1.0: opt_flag is fixed to ALL (3). The 16-bit paths keep their
    // per-row/per-width validity fallbacks (h16 table validity, mulhrs
    // multiplier validity) because those are data-dependent; only the flag
    // gating is gone. set_opt_flags() stays as a compatibility no-op.
    const bool use_v16 = true;
    const bool use_h16 = p.h16.valid;
    const int64_t gather_end = use_h16 ? p.h16.max_gather_end : p.h.max_gather_end;

    #pragma omp parallel if (parallel) num_threads(thread_count)
    {
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
        const int64_t begin = rows * tid / nth;
        const int64_t end = rows * (tid + 1) / nth;
        static thread_local ThreadCache cache;
        uint8_t* slot[2] = {nullptr, nullptr};
        if (p.need_h && p.need_v) {
            const int64_t needed = p.cache_stride * 2;
            if (cache.bytes < needed) {
                uint8_t* fresh = static_cast<uint8_t*>(std::aligned_alloc(64, static_cast<size_t>(needed)));
                if (fresh == nullptr) std::abort();   // cannot throw out of an OpenMP region
                std::free(cache.base);
                cache.base = fresh;
                cache.bytes = needed;
            }
            slot[0] = cache.base;
            slot[1] = cache.base + p.cache_stride;
        }
        auto horizontal = [&](int64_t off, uint8_t* dst) {
            const bool safe = off + gather_end <= total_in;
            if (use_h16) h16_row(input + off, dst, p.h16, safe);
            else h_row(input + off, dst, p.h, safe);
        };
        int64_t key[2] = {-1, -1};
        // Horizontal row for the input row at byte offset `off`; keeps `keep` cached.
        auto ensure = [&](int64_t off, int64_t keep) -> const uint8_t* {
            if (key[0] == off) return slot[0];
            if (key[1] == off) return slot[1];
            const int s = key[0] != keep ? 0 : 1;
            horizontal(off, slot[s]);
            key[s] = off;
            return slot[s];
        };
        for (int64_t r = begin; r < end; ++r) {
            const int64_t s = r / p.h_out;
            const int64_t y = r - s * p.h_out;
            const int64_t in_base = s * p.plane_in;
            uint8_t* out_row = output + s * p.plane_out + y * p.row_out;
            if (!p.need_v) {   // h_out == h_in
                const int64_t off = in_base + y * p.row_in;
                if (p.need_h) horizontal(off, out_row);
                else std::memcpy(out_row, input + off, static_cast<size_t>(p.row_out));
                continue;
            }
            const int64_t off_t = in_base + p.top[y] * p.row_in;
            const int64_t off_b = in_base + p.bottom[y] * p.row_in;
            const uint8_t* rt;
            const uint8_t* rb;
            if (p.need_h) {
                rt = ensure(off_t, off_b);
                rb = off_b == off_t ? rt : ensure(off_b, off_t);
            } else {
                rt = input + off_t;
                rb = input + off_b;
            }
            const int32_t mult = p.v_mult16[y];
            if (use_v16 && mult != kNoV16) {
                v_row16(rt, rb, out_row, p.row_out, static_cast<int16_t>(mult));
            } else {
                v_row(rt, rb, out_row, p.row_out, p.weight_pair[y], p.v_precision);
            }
        }
    }
}

}  // namespace u8bilinear

// ---------------------------------------------------------------------------
// PyTorch binding
// ---------------------------------------------------------------------------
#ifndef AVX512_BILINEAR_U8_STANDALONE_TEST
namespace {

torch::Tensor resize_u8(
    const torch::Tensor& input,
    torch::IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
    using namespace u8bilinear;
    if (!avx512_resize::has_avx512vbmi()) {
        throw std::runtime_error(
            "AVX-512BW/VBMI not available. Falling back to PyTorch's default implementation.");
    }
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4D (NCHW or NHWC)");
    TORCH_CHECK(input.dtype() == torch::kByte, "Input tensor must be uint8");
    TORCH_CHECK(output_size.size() == 2, "Output size must be 2D (H, W)");
    const int64_t N = input.size(0), C = input.size(1), H_in = input.size(2), W_in = input.size(3);
    const int64_t H_out = output_size[0], W_out = output_size[1];
    TORCH_CHECK(H_in > 0 && W_in > 0 && H_out > 0 && W_out > 0, "Spatial sizes must be positive");
    if (C < 1 || C > 4) {
        throw std::runtime_error("uint8 path supports 1-4 channels. Falling back to PyTorch.");
    }
    const bool channels_last = C > 1 && !input.is_contiguous() &&
        input.is_contiguous(torch::MemoryFormat::ChannelsLast);
    if (!channels_last && !input.is_contiguous()) {
        throw std::runtime_error("Input must be contiguous or channels_last. Falling back to PyTorch.");
    }
    TORCH_CHECK(W_in * C <= std::numeric_limits<int32_t>::max() - 64, "Input row too wide");
    torch::Tensor output = channels_last
        ? torch::empty({N, C, H_out, W_out}, input.options(), torch::MemoryFormat::ChannelsLast)
        : torch::empty({N, C, H_out, W_out}, input.options());
    if (N == 0) return output;
    const double sh = avx512_resize::compute_scale(H_in, H_out, align_corners, scales_h);
    const double sw = avx512_resize::compute_scale(W_in, W_out, align_corners, scales_w);
    const PlanKey key{C, H_in, W_in, H_out, W_out,
                      avx512_resize::double_to_bits(sh), avx512_resize::double_to_bits(sw),
                      static_cast<uint8_t>(channels_last), static_cast<uint8_t>(align_corners),
                      static_cast<uint8_t>(std::max(0,
                          g_adaptive_split.load(std::memory_order_relaxed)))};
    const auto cfg = avx512_resize::auto_configure_bilinear_u8(
        N, H_in, W_in, H_out, W_out, channels_last);
    if (u8bilinear::is_auto_config_enabled()) {
        u8bilinear::g_opt_flags.store(cfg.opt_flag, std::memory_order_relaxed);
        u8bilinear::g_min_parallel_bytes.store(cfg.min_parallel_bytes,
                                               std::memory_order_relaxed);
        u8bilinear::g_min_work_per_thread.store(cfg.min_work_per_thread,
                                                std::memory_order_relaxed);
    }
    const auto plan = get_plan(key, sh, sw);
    run_plan(*plan, input.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(), N);
    return output;
}

pybind11::dict plan_info(
    int64_t C, int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
    bool channels_last, bool align_corners) {
    using namespace u8bilinear;
    const double sh = avx512_resize::compute_scale(H_in, H_out, align_corners);
    const double sw = avx512_resize::compute_scale(W_in, W_out, align_corners);
    const PlanKey key{C, H_in, W_in, H_out, W_out,
                      avx512_resize::double_to_bits(sh), avx512_resize::double_to_bits(sw),
                      static_cast<uint8_t>(channels_last), static_cast<uint8_t>(align_corners),
                      static_cast<uint8_t>(std::max(0,
                          g_adaptive_split.load(std::memory_order_relaxed)))};
    const Plan p = build_plan(key, sh, sw);
    pybind11::dict d;
    d["need_h"] = p.need_h;
    d["need_v"] = p.need_v;
    d["h_precision"] = p.h.precision;
    d["v_precision"] = p.v_precision;
    d["permb"] = p.h.count_permb;
    d["permt2b"] = p.h.count_permt2b;
    d["gather"] = p.h.count_gather;
    d["h16_valid"] = p.h16.valid;
    d["h16_w64"] = p.h16.count_w64;
    d["h16_w128"] = p.h16.count_w128;
    d["h16_split"] = p.h16.count_split;
    d["h16_quarter"] = p.h16.count_quarter;
    d["h16_period"] = p.h16.period;
    d["h16_gather"] = p.h16.count_gather;
    d["v16_rows"] = p.v16_rows;
    d["v_rows"] = p.need_v ? p.h_out : 0;
    return d;
}

void set_min_parallel_bytes(int64_t bytes) {
    u8bilinear::g_auto_config_enabled.store(false, std::memory_order_relaxed);
    u8bilinear::g_min_parallel_bytes.store(bytes);
}
// Plan item: Work-aware Thread Scheduling (-1 legacy full pool, 0 uncapped,
// >0 cap bytes per thread); an explicit pin disables the auto-configure.
void set_min_work_per_thread(int64_t bytes) {
    u8bilinear::g_auto_config_enabled.store(false, std::memory_order_relaxed);
    u8bilinear::g_min_work_per_thread.store(bytes);
}
int64_t get_min_work_per_thread() {
    return u8bilinear::g_min_work_per_thread.load(std::memory_order_relaxed);
}
void set_opt_flags(int flags) {
    u8bilinear::g_auto_config_enabled.store(false, std::memory_order_relaxed);
    u8bilinear::g_opt_flags.store(flags & u8bilinear::OPT_ALL);
}
int get_opt_flags() { return u8bilinear::g_opt_flags.load(); }

void set_adaptive_split(int mode) {
    u8bilinear::g_auto_config_enabled.store(false, std::memory_order_relaxed);
    u8bilinear::g_adaptive_split.store(mode);
}
int get_adaptive_split() { return u8bilinear::g_adaptive_split.load(); }


}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "AVX-512 uint8 bilinear resize, int16 fixed point (PyTorch uint8 semantics)";
    m.def("resize", &resize_u8, "uint8 bilinear resize (antialias=False)",
          pybind11::arg("input"), pybind11::arg("output_size"),
          pybind11::arg("align_corners") = false,
          pybind11::arg("scales_h") = pybind11::none(), pybind11::arg("scales_w") = pybind11::none());
    m.def("plan_info", &plan_info, "Weight precisions, block modes, 16-bit eligibility",
          pybind11::arg("C"), pybind11::arg("H_in"), pybind11::arg("W_in"),
          pybind11::arg("H_out"), pybind11::arg("W_out"),
          pybind11::arg("channels_last") = true, pybind11::arg("align_corners") = false);
    m.def("set_min_parallel_bytes", &set_min_parallel_bytes,
          "Output bytes per call below which OpenMP is not used (default 16384)",
          pybind11::arg("bytes"));
    m.def("set_min_work_per_thread", &set_min_work_per_thread,
          "Fork-width cap in output bytes per thread (-1 full pool, 0 uncapped)",
          pybind11::arg("bytes"));
    m.def("get_min_work_per_thread", &get_min_work_per_thread,
          "Current per-thread work cap");
    m.def("set_opt_flags", &set_opt_flags,
          "A/B switches (global): bit0 = 16-bit vertical, bit1 = 16-bit horizontal (default 3)",
          pybind11::arg("flags"));
    m.def("get_opt_flags", &get_opt_flags, "Current optimization flags");
    m.def("set_adaptive_split", &set_adaptive_split,
          "1 on, 0 off (default 0): 8-element quarter windows in the 16-bit horizontal table",
          pybind11::arg("mode"));
    m.def("get_adaptive_split", &get_adaptive_split, "Current adaptive split mode");
    m.def("set_auto_config", &u8bilinear::set_auto_config_enabled,
          "Enable/disable the per-call auto-configure (sweeps disable it)",
          pybind11::arg("enabled"));
    m.def("has_avx512vbmi", &avx512_resize::has_avx512vbmi, "AVX-512BW + VBMI available");
    m.def("get_version", []() { return std::string("u8-1.0.0"); });
}
#endif
