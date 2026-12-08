/*
 * AVX-512 uint8 Bilinear Resize, integer (int16 fixed-point) version  (v0.1.0)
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
 *   All arithmetic after the weight table is exact integer math, so the SIMD
 *   kernels match the scalar model exactly; matching PyTorch depends only on
 *   the weight tables (verify with test_bilinear_u8_vs_torch.py).
 *
 * Kernels:
 *   horizontal : per 16 output elements, one masked contiguous load (or two)
 *                + one zero-masked VPERMB/VPERMT2B that places (x[l], x[r]) as
 *                zero-extended int16 pairs, then one VPMADDWD. Blocks whose
 *                source span exceeds 128 B (strong downscale) use dword
 *                gathers instead. 64 outputs are packed and stored at once.
 *                Only the input rows that the vertical pass needs are computed.
 *   vertical   : 64 outputs per iteration: byte interleave of the two rows,
 *                zero-extension, VPMADDWD, shift, PACKSSDW/PACKUSWB (the
 *                lane-local unpack/pack orders cancel, no cross-lane permute).
 *
 * Supported: uint8, 4-D, C = 1..4 (same channel range as PyTorch's AVX uint8
 * path), contiguous (NCHW) or channels_last (NHWC). The wrapper throws when a
 * case is unsupported so the caller can fall back to torch.
 */
#ifndef AVX512_BILINEAR_U8_STANDALONE_TEST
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

namespace u8bilinear {

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
template <typename T, size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() = default;
    template <typename U> struct rebind { using other = AlignedAllocator<U, Alignment>; };
    template <typename U> AlignedAllocator(const AlignedAllocator<U, Alignment>&) {}
    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new[](n * sizeof(T), std::align_val_t{Alignment}));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete[](p, std::align_val_t{Alignment}); }
    template <typename U> bool operator==(const AlignedAllocator<U, Alignment>&) const { return true; }
    template <typename U> bool operator!=(const AlignedAllocator<U, Alignment>&) const { return false; }
};
template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T>>;

// Parallelise only when the call has enough output bytes to amortise the
// OpenMP fork/join (tunable from Python).
std::atomic<int64_t> g_min_parallel_bytes{16384};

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

// ---------------------------------------------------------------------------
// Horizontal table: 16 output elements per block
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

// One horizontal output row (t.elements bytes) into dst.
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

// (t, b) zero-extended int16 pairs -> rounded, shifted int32
AVX512_TARGET static inline __m512i v_mac(__m512i pairs, __m512i w, __m512i round, __m128i shift) {
    return _mm512_sra_epi32(_mm512_add_epi32(_mm512_madd_epi16(pairs, w), round), shift);
}

// One vertical output row: o = sat((2^(p-1) + wt*top + wb*bottom) >> p).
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
        const __m512i lo = _mm512_unpacklo_epi8(t, b);   // per lane: t0 b0 .. t7 b7
        const __m512i hi = _mm512_unpackhi_epi8(t, b);   // per lane: t8 b8 .. t15 b15
        const __m512i a0 = v_mac(_mm512_unpacklo_epi8(lo, zero), w, round, shift);
        const __m512i a1 = v_mac(_mm512_unpackhi_epi8(lo, zero), w, round, shift);
        const __m512i a2 = v_mac(_mm512_unpacklo_epi8(hi, zero), w, round, shift);
        const __m512i a3 = v_mac(_mm512_unpackhi_epi8(hi, zero), w, round, shift);
        // lane-local pack undoes the lane-local unpack: bytes are in source order
        const __m512i out = _mm512_packus_epi16(_mm512_packs_epi32(a0, a1), _mm512_packs_epi32(a2, a3));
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
    bool operator==(const PlanKey& o) const {
        return c == o.c && h_in == o.h_in && w_in == o.w_in && h_out == o.h_out &&
               w_out == o.w_out && scale_h_bits == o.scale_h_bits &&
               scale_w_bits == o.scale_w_bits && channels_last == o.channels_last &&
               align_corners == o.align_corners;
    }
};

struct Plan {
    PlanKey key;
    int pixel_stride = 1;            // C for NHWC, 1 for NCHW
    int64_t streams_per_batch = 1;   // 1 for NHWC, C for NCHW
    int64_t h_in = 0, h_out = 0;
    int64_t row_in = 0, row_out = 0; // bytes per row
    int64_t plane_in = 0, plane_out = 0;
    int64_t cache_stride = 0;
    bool need_h = false, need_v = false;
    HTable h;
    std::vector<int64_t> top, bottom;
    std::vector<int32_t> weight_pair;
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
    }
    if (p.need_v) {
        const AxisWeights ay = compute_axis_weights(key.h_in, key.h_out, ac, scale_h);
        p.top = ay.lo;
        p.bottom = ay.hi;
        p.v_precision = ay.precision;
        p.weight_pair.resize(static_cast<size_t>(key.h_out));
        for (int64_t y = 0; y < key.h_out; ++y) {
            p.weight_pair[y] = static_cast<int32_t>(
                (static_cast<uint32_t>(static_cast<uint16_t>(ay.w0[y]))) |
                (static_cast<uint32_t>(static_cast<uint16_t>(ay.w1[y])) << 16));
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

    #pragma omp parallel if (parallel)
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
        int64_t key[2] = {-1, -1};
        // Horizontal row for the input row at byte offset `off`; keeps `keep` cached.
        auto ensure = [&](int64_t off, int64_t keep) -> const uint8_t* {
            if (key[0] == off) return slot[0];
            if (key[1] == off) return slot[1];
            const int s = key[0] != keep ? 0 : 1;
            h_row(input + off, slot[s], p.h, off + p.h.max_gather_end <= total_in);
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
                if (p.need_h) h_row(input + off, out_row, p.h, off + p.h.max_gather_end <= total_in);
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
            v_row(rt, rb, out_row, p.row_out, p.weight_pair[y], p.v_precision);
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
    TORCH_CHECK(input.device().is_cpu(), "Input tensor must be on CPU");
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
                      std::bit_cast<uint64_t>(sh), std::bit_cast<uint64_t>(sw),
                      static_cast<uint8_t>(channels_last), static_cast<uint8_t>(align_corners)};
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
                      std::bit_cast<uint64_t>(sh), std::bit_cast<uint64_t>(sw),
                      static_cast<uint8_t>(channels_last), static_cast<uint8_t>(align_corners)};
    const Plan p = build_plan(key, sh, sw);
    pybind11::dict d;
    d["need_h"] = p.need_h;
    d["need_v"] = p.need_v;
    d["h_precision"] = p.h.precision;
    d["v_precision"] = p.v_precision;
    d["permb"] = p.h.count_permb;
    d["permt2b"] = p.h.count_permt2b;
    d["gather"] = p.h.count_gather;
    return d;
}

void set_min_parallel_bytes(int64_t bytes) { u8bilinear::g_min_parallel_bytes.store(bytes); }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "AVX-512 uint8 bilinear resize, int16 fixed point (PyTorch uint8 semantics)";
    m.def("resize", &resize_u8, "uint8 bilinear resize (antialias=False)",
          pybind11::arg("input"), pybind11::arg("output_size"),
          pybind11::arg("align_corners") = false,
          pybind11::arg("scales_h") = pybind11::none(), pybind11::arg("scales_w") = pybind11::none());
    m.def("plan_info", &plan_info, "Weight precisions and horizontal block modes",
          pybind11::arg("C"), pybind11::arg("H_in"), pybind11::arg("W_in"),
          pybind11::arg("H_out"), pybind11::arg("W_out"),
          pybind11::arg("channels_last") = true, pybind11::arg("align_corners") = false);
    m.def("set_min_parallel_bytes", &set_min_parallel_bytes,
          "Output bytes per call below which OpenMP is not used (default 16384)",
          pybind11::arg("bytes"));
    m.def("has_avx512vbmi", &avx512_resize::has_avx512vbmi, "AVX-512BW + VBMI available");
    m.def("get_version", []() { return std::string("u8-0.1.0"); });
}
#endif
