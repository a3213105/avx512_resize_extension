#pragma once

#include <cpuid.h>
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>

#if defined(__GNUC__) || defined(__clang__)
#define AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl")))
#else
#define AVX512_TARGET
#endif

namespace avx512_resize {

inline bool has_avx512bw() {
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, nullptr) < 7) {
        return false;
    }

    __cpuid(1, eax, ebx, ecx, edx);
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) {
        return false;
    }

    uint32_t xcr0_low, xcr0_high;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    if ((xcr0_low & 0xE6u) != 0xE6u) {
        return false;
    }

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    constexpr unsigned int required = (1u << 16) | (1u << 30) | (1u << 31);
    return (ebx & required) == required;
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

AVX512_TARGET inline void store_u8x16(__m512 values, uint8_t* output, int count) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 max_value = _mm512_set1_ps(255.0f);
    const __m512 clamped = _mm512_min_ps(_mm512_max_ps(values, zero), max_value);
    const __m512i integers = _mm512_cvttps_epi32(clamped);
    const __m256i words = _mm512_cvtusepi32_epi16(integers);
    const __m128i bytes = _mm256_cvtusepi16_epi8(words);
    alignas(16) uint8_t packed[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(packed), bytes);
    if (count == 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), bytes);
    } else {
        std::memcpy(output, packed, static_cast<size_t>(count));
    }
}

AVX512_TARGET inline void store_u8x16_wrap(__m512 values, uint8_t* output, int count) {
    const __m512i integers = _mm512_cvttps_epi32(values);
    const __m512i low_bytes = _mm512_and_si512(integers, _mm512_set1_epi32(0xFF));
    const __m256i words = _mm512_cvtusepi32_epi16(low_bytes);
    const __m128i bytes = _mm256_cvtusepi16_epi8(words);
    alignas(16) uint8_t packed[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(packed), bytes);
    if (count == 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), bytes);
    } else {
        std::memcpy(output, packed, static_cast<size_t>(count));
    }
}

} // namespace avx512_resize