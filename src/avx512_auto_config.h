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

}  // namespace avx512_resize
