#pragma once
#include <cstdint>
#include <cmath>

namespace avx512_resize {

// Image size categories
enum class ImageSizeCategory {
    SMALL,   // < 512x512
    MEDIUM,  // 512x512 to 1280x720
    LARGE,   // > 1280x720
};

// Bilinear optimization flags
enum class BilinearOptFlag {
    NONE = 0,
    SPREAD_VPERMB = 1,   // lanes 1/2 widening via zero-masked VPERMB
    VERTICAL_PACK64 = 2, // 64-wide vertical pass with one 64-byte store
    ALL = 3,
};

// RGB path options for NHWC C3 bilinear
enum class RgbPathOption {
    LEGACY = 0,
    CACHED = 1,
    CACHED_NOSPLIT = 2,
};

// Bicubic options
struct BicubicOptions {
    int vbmi = -1;                  // use VBMI paths if CPU supports
    int pack64 = -1;                // 64-wide vertical store
    int pad_lines = -1;             // odd-cache-line strides
    int plan_cache = -1;            // reuse tables across calls
    int tile_pixels = 0;            // column tile width in pixels (multiple of 64); 0 = full row
    int min_work_per_thread = 32768; // output bytes; 0 = always use all threads
};

// Auto-configuration result
struct AutoConfig {
    BilinearOptFlag bilinear_opt_flag = BilinearOptFlag::ALL;
    RgbPathOption rgb_path = RgbPathOption::CACHED;
    BicubicOptions bicubic_options;
    bool is_batch = false;
    ImageSizeCategory size_category = ImageSizeCategory::MEDIUM;
};

// Determine image size category based on input dimensions
inline ImageSizeCategory get_image_size_category(int64_t h_in, int64_t w_in) {
    int64_t max_dim = std::max(h_in, w_in);
    if (max_dim < 512) {
        return ImageSizeCategory::SMALL;
    } else if (max_dim <= 1280) {
        return ImageSizeCategory::MEDIUM;
    } else {
        return ImageSizeCategory::LARGE;
    }
}

// Calculate scale factor
inline double get_scale_factor(int64_t in_size, int64_t out_size) {
    if (out_size == 0) return 1.0;
    return static_cast<double>(out_size) / in_size;
}

// Check if this is batch processing (N > 1)
inline bool is_batch_processing(int64_t batch_size) {
    return batch_size > 1;
}

// Auto-configure bilinear interpolation
inline AutoConfig auto_configure_bilinear(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {

    AutoConfig config;
    config.is_batch = is_batch_processing(batch_size);
    config.size_category = get_image_size_category(h_in, w_in);

    // Determine optimal opt_flag based on image size and layout
    if (is_channels_last) {
        // NHWC layout: ALL flags work best
        config.bilinear_opt_flag = BilinearOptFlag::ALL;
        config.rgb_path = RgbPathOption::CACHED;
    } else {
        // NCHW layout: choose based on image size
        switch (config.size_category) {
            case ImageSizeCategory::SMALL:
                // Small images: SPREAD_VPERMB is optimal
                config.bilinear_opt_flag = BilinearOptFlag::SPREAD_VPERMB;
                break;
            case ImageSizeCategory::MEDIUM:
            case ImageSizeCategory::LARGE:
                // Medium/Large images: VERTICAL_PACK64 is optimal
                config.bilinear_opt_flag = BilinearOptFlag::VERTICAL_PACK64;
                break;
        }
    }

    return config;
}

// Auto-configure bicubic interpolation
inline AutoConfig auto_configure_bicubic(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {

    AutoConfig config;
    config.is_batch = is_batch_processing(batch_size);
    config.size_category = get_image_size_category(h_in, w_in);

    // Set default bicubic options based on image size and layout
    switch (config.size_category) {
        case ImageSizeCategory::SMALL:
            // Small images (256x256 -> 512x512)
            config.bicubic_options.vbmi = 1;
            config.bicubic_options.pack64 = -1;
            config.bicubic_options.pad_lines = 0;
            config.bicubic_options.plan_cache = -1;
            config.bicubic_options.tile_pixels = 0;
            config.bicubic_options.min_work_per_thread = 32768;
            break;

        case ImageSizeCategory::MEDIUM:
            if (is_channels_last) {
                // Medium images NHWC (720p -> 1080p)
                config.bicubic_options.vbmi = 1;
                config.bicubic_options.pack64 = 1;
                config.bicubic_options.pad_lines = -1;
                config.bicubic_options.plan_cache = -1;
                config.bicubic_options.tile_pixels = 64;
                config.bicubic_options.min_work_per_thread = 65536;
            } else {
                // Medium images NCHW (720p -> 1080p)
                config.bicubic_options.vbmi = 0;
                config.bicubic_options.pack64 = 0;
                config.bicubic_options.pad_lines = 1;
                config.bicubic_options.plan_cache = -1;
                config.bicubic_options.tile_pixels = 128;
                config.bicubic_options.min_work_per_thread = 65536;
            }
            break;

        case ImageSizeCategory::LARGE:
            // Large images NCHW (1080p -> 4K)
            config.bicubic_options.vbmi = 1;
            config.bicubic_options.pack64 = -1;
            config.bicubic_options.pad_lines = -1;
            config.bicubic_options.plan_cache = 1;
            config.bicubic_options.tile_pixels = 0;
            config.bicubic_options.min_work_per_thread = 65536;
            break;
    }

    // Adjust for batch processing
    if (config.is_batch) {
        config.bicubic_options.vbmi = 1;
        config.bicubic_options.pack64 = 1;
        config.bicubic_options.pad_lines = 0;
        config.bicubic_options.plan_cache = 1;
        config.bicubic_options.tile_pixels = 128;
        config.bicubic_options.min_work_per_thread = 0;
    }

    return config;
}

// Apply bilinear auto-configuration
inline void apply_bilinear_config(const AutoConfig& config) {
    int flags = static_cast<int>(config.bilinear_opt_flag);
    // This will call the C++ set_opt_flags function
    extern void set_opt_flags(int);
    set_opt_flags(flags);
}

// Apply bicubic auto-configuration
inline void apply_bicubic_config(const AutoConfig& config) {
    // This will call the C++ set_option function
    extern bool set_option(const std::string& name, int value);
    set_option("vbmi", config.bicubic_options.vbmi);
    set_option("pack64", config.bicubic_options.pack64);
    set_option("pad_lines", config.bicubic_options.pad_lines);
    set_option("plan_cache", config.bicubic_options.plan_cache);
    set_option("tile_pixels", config.bicubic_options.tile_pixels);
    set_option("min_work_per_thread", config.bicubic_options.min_work_per_thread);
}

// Get RGB path string
inline const char* get_rgb_path_string(RgbPathOption path) {
    switch (path) {
        case RgbPathOption::LEGACY: return "legacy";
        case RgbPathOption::CACHED: return "cached";
        case RgbPathOption::CACHED_NOSPLIT: return "cached_nosplit";
        default: return "cached";
    }
}

// ---------------------------------------------------------------------------
// uint8 (torch-exact) family auto-configuration
// ---------------------------------------------------------------------------
// The u8 kernels use a different option surface from the fp32 family above.
//
//   bilinear_u8 (_C_bilinear_u8):
//       set_opt_flags(flags): bit0 = 16-bit vertical kernel, bit1 = 16-bit
//                             horizontal kernel. Both are bit-exact; the flags
//                             are pure perf switches. Default 3 (both on).
//       set_min_parallel_bytes(n): minimum output bytes before OpenMP is used.
//       plan_info(...): diagnostics (16-bit eligibility, per-block modes).
//
//   bicubic_u8 (_C_bicubic_u8):
//       set_option(name, value) for each of the 8 named options below.

// bilinear_u8 optimization flags (mirror OptFlags in avx512_bilinear_u8.cpp)
enum class BilinearU8OptFlag {
    NONE = 0,   // 32-bit (vpmaddwd) fallback kernels for both axes
    V16  = 1,   // bit0 = 16-bit vertical kernel
    H16  = 2,   // bit1 = 16-bit horizontal kernel
    ALL  = 3,   // both 16-bit kernels (default: bit-exact and fastest)
};

// bilinear_u8 options
struct BilinearU8Options {
    int opt_flag = 3;                    // BilinearU8OptFlag::ALL
    int min_parallel_bytes = 16384;      // output bytes before OpenMP kicks in
};

// bicubic_u8 options (mirror Options in avx512_bicubic_u8.cpp).
// Convention: -1 = auto/on-if-supported, 0 = off, else absolute value.
struct BicubicU8Options {
    int vbmi = -1;                     // vpermb / vpermt2b paths (needs CPU VBMI)
    int vnni = -1;                     // vpdpwssd (needs CPU VNNI)
    int window = -1;                   // NHWC C>=2: 16-byte window loads
    int permute = -1;                  // 1 byte/elem rows: vpermt2b instead of gather
    int permute_split = -1;            // allow 8+8 split permute for strong downscale
    int two_phase = -1;                // -1 auto / 0 never / 1 always (multi-thread)
    int plan_cache = -1;               // reuse tables across calls
    int min_work_per_thread = 32768;   // output bytes per thread; 0 = all threads
};

// Auto-configuration result for the uint8 family.
struct U8AutoConfig {
    BilinearU8Options bilinear = BilinearU8Options{};
    BicubicU8Options bicubic = BicubicU8Options{};
    bool is_batch = false;
    ImageSizeCategory size_category = ImageSizeCategory::MEDIUM;
};

// Auto-configure the uint8 bilinear kernel.
// The 16-bit kernels are bit-exact and fastest, so opt_flag defaults to ALL.
// min_parallel_bytes (the OpenMP threshold) is the only geometry-coupled knob:
// small outputs stay serial (avoid fork/join overhead), large ones parallelise.
inline U8AutoConfig auto_configure_bilinear_u8(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {

    U8AutoConfig config;
    config.is_batch = is_batch_processing(batch_size);
    config.size_category = get_image_size_category(h_in, w_in);
    const int64_t out_bytes = static_cast<int64_t>(h_out) * w_out * 3;  // C=3 case

    config.bilinear.opt_flag = static_cast<int>(BilinearU8OptFlag::ALL);
    if (config.is_batch || out_bytes >= (256 * 1024)) {
        config.bilinear.min_parallel_bytes = 0;       // parallelise whenever rows > 1
    } else if (out_bytes >= (64 * 1024)) {
        config.bilinear.min_parallel_bytes = 16384;   // default threshold
    } else {
        config.bilinear.min_parallel_bytes = 65536;   // favour serial for small maps
    }
    return config;
}

// Auto-configure the uint8 bicubic kernel.
// ISA / access paths stay "auto" (-1) so the CPUID-based gating picks the
// fastest available variant (vbmi on, vnni off where unsupported, window loads
// for NHWC, permute / 8+8 split for downscale, two_phase when it pays).
// min_work_per_thread is the primary geometry-coupled (threading) knob.
inline U8AutoConfig auto_configure_bicubic_u8(
    int64_t batch_size,
    int64_t h_in,
    int64_t w_in,
    int64_t h_out,
    int64_t w_out,
    bool is_channels_last) {

    U8AutoConfig config;
    config.is_batch = is_batch_processing(batch_size);
    config.size_category = get_image_size_category(h_in, w_in);

    config.bicubic.vbmi = -1;
    config.bicubic.vnni = -1;
    config.bicubic.window = -1;
    config.bicubic.permute = -1;
    config.bicubic.permute_split = -1;
    config.bicubic.plan_cache = -1;

    // two_phase: the runtime "auto" threshold (~20% ring redo) is sub-optimal.
    // Empirically (find_optimal script): strong downscale is fastest with the
    // per-thread ring (0); upscale is fastest with the global two-phase (1).
    const double hscale = get_scale_factor(h_out, h_in);
    const double wscale = get_scale_factor(w_out, w_in);
    if (hscale < 0.6 || wscale < 0.6) {
        config.bicubic.two_phase = 0;   // strong downscale: ring reuses source rows
    } else if (hscale > 1.4 || wscale > 1.4) {
        config.bicubic.two_phase = 1;   // upscale: global two-phase wins
    } else {
        config.bicubic.two_phase = -1;  // near 1:1: let the runtime decide
    }

    switch (config.size_category) {
        case ImageSizeCategory::SMALL:
            config.bicubic.min_work_per_thread = 32768;  // stay mostly serial
            break;
        case ImageSizeCategory::MEDIUM:
            config.bicubic.min_work_per_thread = 65536;  // moderate parallelism
            break;
        case ImageSizeCategory::LARGE:
            config.bicubic.min_work_per_thread = 0;      // use all threads
            break;
    }
    if (config.is_batch) {
        config.bicubic.min_work_per_thread = 0;          // batches always parallel
    }
    return config;
}

// Whether a geometry is a "strong downscale" (drives the 8+8 split / two_phase
// decisions inside the bicubic_u8 kernel).
inline bool is_strong_downscale(int64_t h_in, int64_t w_in,
                                int64_t h_out, int64_t w_out) {
    const double hscale = get_scale_factor(h_out, h_in);
    const double wscale = get_scale_factor(w_out, w_in);
    return hscale < 0.6 || wscale < 0.6;
}

}  // namespace avx512_resize
