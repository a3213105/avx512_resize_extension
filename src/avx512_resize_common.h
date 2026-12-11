#pragma once
#include <cpuid.h>
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <vector>

#if __cplusplus >= 202002L
#include <bit>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,bmi2")))
#define AVX512_VBMI_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,bmi2")))
#else
#define AVX512_TARGET
#define AVX512_VBMI_TARGET
#endif

namespace avx512_resize {

namespace detail {

// OS saves opmask/ZMM state (XCR0 bits 1,2,5,6,7) and CPU has OSXSAVE+AVX.
inline bool os_supports_avx512() {
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid(1, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return false;
    uint32_t xcr0_low, xcr0_high;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    return (xcr0_low & 0xE6u) == 0xE6u;
}

inline bool detect_avx512bw() {
    if (!os_supports_avx512()) return false;
    unsigned int eax, ebx, ecx, edx;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    // AVX512F (16), AVX512BW (30), AVX512VL (31), BMI2 (8)
    constexpr unsigned int required = (1u << 16) | (1u << 30) | (1u << 31) | (1u << 8);
    return (ebx & required) == required;
}

inline bool detect_avx512vbmi() {
    if (!detect_avx512bw()) return false;
    unsigned int eax, ebx, ecx, edx;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ecx & (1u << 1)) != 0;  // AVX512_VBMI
}

inline bool detect_avx512vnni() {
    if (!detect_avx512bw()) return false;
    unsigned int eax, ebx, ecx, edx;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    // NOTE 1.0: AVX512-VNNI is CPUID.(EAX=7,ECX=0):EDX[4] (Intel SDM vol 2).
    // The old code tested EBX[4] = AVX512_4VNNIW (a different, older ISA),
    // which made every VNNI-capable CPU report false.
    (void)ebx;
    return (edx & (1u << 4)) != 0;  // AVX512_VNNI
}

}  // namespace detail

inline bool has_avx512bw() {
    static const bool value = detail::detect_avx512bw();
    return value;
}

inline bool has_avx512vbmi() {
    static const bool value = detail::detect_avx512vbmi();
    return value;
}

inline bool has_avx512vnni() {
    static const bool value = detail::detect_avx512vnni();
    return value;
}

// Bit-exactness helper: replicate torch's area_pixel_compute_scale<float>
// semantics — all arithmetic in float (float division of the sizes), with the
// explicit-scale case computed as in torch (double 1/scale then cast).
inline float torch_scale_f32(
    int64_t input_size, int64_t output_size, bool align_corners,
    std::optional<double> scale_factor = std::nullopt) {
    if (align_corners) {
        return output_size > 1
            ? static_cast<float>(input_size - 1) /
                  static_cast<float>(output_size - 1)
            : 0.0f;
    }
    if (scale_factor.has_value() && *scale_factor > 0.0) {
        return static_cast<float>(1.0 / *scale_factor);
    }
    return static_cast<float>(input_size) / static_cast<float>(output_size);
}

inline double compute_scale(
    int64_t input_size,
    int64_t output_size,
    bool align_corners,
    std::optional<double> scale_factor = std::nullopt) {
    if (align_corners) {
        return output_size > 1
            ? static_cast<double>(input_size - 1) / (output_size - 1)
            : 0.0;
    }
    if (scale_factor.has_value() && *scale_factor > 0.0) {
        return 1.0 / *scale_factor;
    }
    return static_cast<double>(input_size) / output_size;
}

// float -> int32, clamp to [0,255] then round-half-up (x + 0.5, truncate).
AVX512_TARGET inline __m512i round_u8_halfup_epi32(__m512 values) {
    const __m512 clamped = _mm512_min_ps(
        _mm512_max_ps(values, _mm512_setzero_ps()), _mm512_set1_ps(255.0f));
    return _mm512_cvttps_epi32(_mm512_add_ps(clamped, _mm512_set1_ps(0.5f)));
}

// Half-up rounding WITHOUT clamping, for callers that narrow with signed
// saturation (packs_epi32 + packus_epi16). Equivalent to the clamped form for
// NaN and every finite |v| < 2^31; differs only for v >= 2^31 or +inf.
AVX512_TARGET inline __m512i round_halfup_unclamped_epi32(__m512 values) {
    return _mm512_cvttps_epi32(_mm512_add_ps(values, _mm512_set1_ps(0.5f)));
}

// Store the first `count` (1..16) results with half-up rounding.
// max(v,0) -> +0.5 -> truncate -> VPMOVUSDB. Bit-identical to the clamp-first
// form for all 2^32 float inputs.
AVX512_TARGET inline void store_u8x16(__m512 values, uint8_t* output, int count) {
    const __mmask16 mask = static_cast<__mmask16>(
        _bzhi_u32(0xFFFFu, static_cast<unsigned>(count)));
    const __m512i rounded = _mm512_cvttps_epi32(_mm512_add_ps(
        _mm512_max_ps(values, _mm512_setzero_ps()), _mm512_set1_ps(0.5f)));
    _mm512_mask_cvtusepi32_storeu_epi8(output, mask, rounded);
}

// 4 x 16 floats -> 64 uint8 in order; clamp done by the saturating packs.
AVX512_TARGET inline __m512i pack_u8x64(__m512 a, __m512 b, __m512 c, __m512 d) {
    const __m512i ab = _mm512_packs_epi32(
        round_halfup_unclamped_epi32(a), round_halfup_unclamped_epi32(b));
    const __m512i cd = _mm512_packs_epi32(
        round_halfup_unclamped_epi32(c), round_halfup_unclamped_epi32(d));
    const __m512i abcd = _mm512_packus_epi16(ab, cd);
    const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_epi32(order, abcd);
}

AVX512_TARGET inline void store_u8x64(__m512 a, __m512 b, __m512 c, __m512 d, uint8_t* output) {
    _mm512_storeu_si512(reinterpret_cast<void*>(output), pack_u8x64(a, b, c, d));
}

AVX512_TARGET inline void store_u8x64_masked(
    __m512 a, __m512 b, __m512 c, __m512 d, uint8_t* output, int count) {
    const __mmask64 mask = _bzhi_u64(~uint64_t{0}, static_cast<unsigned>(count));
    _mm512_mask_storeu_epi8(output, mask, pack_u8x64(a, b, c, d));
}

AVX512_TARGET inline uint64_t double_to_bits(double value) {
#if defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L
    return std::bit_cast<uint64_t>(value);
#else
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(value),
                  "double must be 64 bits");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}

// ---------------------------------------------------------------------------
// Allocation helpers shared by the four kernels' lookup tables and scratch.
// ---------------------------------------------------------------------------

inline int64_t round_up(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

// Grow-only, 64B-aligned, uninitialised buffer (per-thread scratch rows).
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

// 64B-aligned allocator for plan lookup vectors (unaligned loads of
// _mm512_load_ps/_mm512_load_si512 require the 64-byte alignment).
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


}  // namespace avx512_resize
