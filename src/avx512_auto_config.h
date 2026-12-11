// ============================================================================
// Central auto-configuration for all four resize kernels.
//
// This header is the SINGLE SOURCE OF TRUTH for the per-shape option rules of
//   bilinear_u8, bicubic_u8, bilinear_f32, bicubic_f32.
// Each kernel's .cpp includes it and applies the returned config at dispatch
// time (gated by that kernel's per-call auto-config master switch, which the
// tuning harness turns off and replaces with explicit set_opt_flags /
// set_option values).
//
// The rules encode the winners of the full-matrix sweep
// (tools/find_optimal_config.py, results/optimal_config_20261209_134934,
// 34 geometries x 4 kernels x threads 1/2/4/8). Thread counts come from the
// process's fixed OpenMP pool width (OMP_NUM_THREADS), matching the sweep.
//
// Options NOT geometry-coupled stay at their kernel "auto" convention
// (-1 = on-if-supported / runtime-decided) and are left untouched.
// ============================================================================
#pragma once
#include <cstdint>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace avx512_resize {

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

// Width of the OpenMP worker pool. The pool is pinned at process start
// (OMP_NUM_THREADS), so this is stable for the life of the process and can
// drive per-shape option selection without a lock.
inline int runtime_thread_count() {
#ifdef _OPENMP
    const int t = omp_get_max_threads();
    if (t > 0) return t;
#endif
    return 1;
}

// Whether a geometry is a "strong downscale" (drives the 8+8 split /
// two_phase / plan_cache decisions).
inline bool is_strong_downscale(int64_t h_in, int64_t w_in,
                                int64_t h_out, int64_t w_out) {
    const double hs = static_cast<double>(h_out) / static_cast<double>(h_in);
    const double ws = static_cast<double>(w_out) / static_cast<double>(w_in);
    return hs < 0.6 || ws < 0.6;
}

// Whether a geometry is an "obvious upscale" (drives the two_phase choice:
// upscales benefit from the global two-phase table, downscales from the
// per-thread ring). Near 1:1 returns false and the runtime decides.
inline bool is_obvious_upscale(int64_t h_in, int64_t w_in,
                               int64_t h_out, int64_t w_out) {
    const double hs = static_cast<double>(h_out) / static_cast<double>(h_in);
    const double ws = static_cast<double>(w_out) / static_cast<double>(w_in);
    return hs > 1.4 || ws > 1.4;
}

// Work-aware thread selection (plan item: Adaptive Thread Selection).
//   min_work_per_thread  : bytes of per-thread work below which threads are
//                          given up; 0 disables the capping. If -1 the pool
//                          is returned uncapped apart from the row split.
//   row_count            : no point in forking more threads than rows.
// Bicubic kernels used to duplicate this clamp at every driver site; the
// bilinear kernels now use it too.
inline int clamp_threads_by_work(int64_t total_work_bytes, int64_t row_count,
                                 int64_t min_work_per_thread) {
    int threads = runtime_thread_count();
    if (min_work_per_thread > 0 && total_work_bytes > 0)
        threads = static_cast<int>(std::min<int64_t>(
            threads, std::max<int64_t>(1, total_work_bytes / min_work_per_thread)));
    if (row_count > 0)
        threads = static_cast<int>(std::min<int64_t>(threads, row_count));
    return std::max(1, threads);
}

// ---------------------------------------------------------------------------
// bilinear_u8 (_C_bilinear_u8)
//   opt_flag             : bit0 = 16-bit vertical, bit1 = 16-bit horizontal.
//                          Both kernels are bit-exact and fastest -> always ALL.
//   min_parallel_bytes   : OpenMP threshold; scales with the pool width — the
//                          wider the pool the higher the per-call fork/join
//                          overhead, so small maps must stay serial longer
//                          (sweep: mpb=0 wins 4T large/medium but hurts small
//                          2T; 65536 wins 8T medium; batch always parallel).
// ---------------------------------------------------------------------------
struct BilinearU8Config {
    int opt_flag = 3;                  // V16 | H16 (bit-exact, fastest)
    int64_t min_parallel_bytes = 16384;
    // Fork-width cap in output bytes per thread (plan item: Work-aware
    // Thread Scheduling); -1 = the legacy full-pool fork.
    int64_t min_work_per_thread = -1;
};

inline BilinearU8Config auto_configure_bilinear_u8(
    int64_t batch_size, int64_t h_in, int64_t w_in,
    int64_t h_out, int64_t w_out, bool is_channels_last) {
    (void)h_in; (void)w_in; (void)is_channels_last;
    BilinearU8Config cfg;
    cfg.opt_flag = 3;
    // No option of this kernel couples to the scale ratio (the sweep winners
    // for opt_flag / min_parallel_bytes are scale-independent), so h_in/w_in
    // vs h_out/w_out are only used through the output size below.
    const int threads = runtime_thread_count();
    // Byte accounting is calibrated for C=3 (the dominant image case);
    // C=1/4 inputs are bucketed by their C=3-equivalent size.
    const int64_t out_bytes = static_cast<int64_t>(h_out) * w_out * 3;
    if (batch_size > 1 || out_bytes >= 256 * 1024) {
        cfg.min_parallel_bytes = threads <= 2 ? 0 : 65536;   // large: parallelise early
    } else if (out_bytes >= 64 * 1024) {
        cfg.min_parallel_bytes = threads <= 4 ? 16384 : 65536;
    } else {
        cfg.min_parallel_bytes = 65536;                      // favour serial for small maps
    }    // Calibrated 64T sweeps with the gather-weighted work estimate: capping
    // the fork at 64K bytes-equivalent per thread wins up to 1.6x on medium
    // geometries and never regresses >5%; narrow pools keep the full fork.
    // 12-11 sweep update (threads 1-16): at T>=8 the video/small families win
    // mwpt=0 outright (video_720p_to_224 2.8x at 8T vs the 65536 cap), so the
    // cap only remains on the 4-16 middle band.
    cfg.min_work_per_thread = threads <= 4 ? 0 : (threads < 8 ? 65536 : 0);
    return cfg;
}

// ---------------------------------------------------------------------------
// bicubic_u8 (_C_bicubic_u8)
//   ISA / access paths stay "auto" (-1) so the CPUID-based gating picks the
//   fastest variant. Geometry-coupled knobs below:
//     min_work_per_thread : primary threading knob (sweep: mwpt=0 wins 22/34
//                           at 8T, but medium sizes at 2-4T prefer a threshold).
//     two_phase           : strong downscale -> per-thread ring (0). Upscales
//                           are NOT pinned to the global table any more — the
//                           recalibrated A/B showed the per-thread ring wins
//                           there too unless the global table is very large,
//                           which the driver's cost model detects at runtime
//                           (P0 batch 2). So: only strong downscales pin 0,
//                           everything else stays -1 (runtime decides).
//     compact_two_phase   : compact ring buffer for two-phase (P0 batch 1);
//                           driver decides at runtime, stays -1 unless the
//                           geometry pins two_phase = 0.
// ---------------------------------------------------------------------------
struct BicubicU8Config {
    int vbmi = -1;
    int vnni = -1;
    int window = -1;
    int permute = -1;
    int permute_split = -1;
    int two_phase = -1;
    int compact_two_phase = -1;
    int plan_cache = -1;
    int min_work_per_thread = 32768;
};

inline BicubicU8Config auto_configure_bicubic_u8(
    int64_t batch_size, int64_t h_in, int64_t w_in,
    int64_t h_out, int64_t w_out, bool is_channels_last) {
    (void)is_channels_last;
    BicubicU8Config cfg;
    const int threads = runtime_thread_count();
    const int64_t max_dim = std::max(h_in, w_in);

    // two_phase from the scale ratio (shared helpers above). Recalibrated
    // A/B (P0-1 compact buffer): even obvious upscales prefer the per-thread
    // ring except for very large global tables, which the driver's cost model
    // now detects — so only strong downscales pin the ring.
    if (is_strong_downscale(h_in, w_in, h_out, w_out))
        cfg.two_phase = 0;                                      // ring
    else
        cfg.two_phase = -1;                                     // runtime decides

    if (batch_size > 1) {
        cfg.min_work_per_thread = 0;                            // batches always parallel
    } else if (max_dim < 512) {
        // Small: the 12-11 sweep (threads 1-16, results/optimal_config_20261211
        // _035422) showed the wide pools no longer pay the 32K threshold here —
        // small_64_nchw wins mwpt=0 by 2.2x at 8T/16T, and 32K still won at
        // T2-4, so only the narrow pools keep it.
        cfg.min_work_per_thread = threads >= 8 ? 0 : 32768;
    } else if (max_dim <= 1280) {
        cfg.min_work_per_thread = threads >= 8 ? 0 : 65536;     // 8T winner is 0; 2-4T threshold
    } else {
        cfg.min_work_per_thread = 0;                            // large: use all threads
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// bilinear_f32 (_C_bilinear_f32)
//   A single knob: opt_flag (SPREAD_VPERMB | VERTICAL_PACK64, both outputs
//   bit-identical). The rgb_path selection is made per call by the caller.
//   The sweep shows opt_flag=3 wins for every size/threads/layout, and the
//   FP32 NHWC fast lookups (rgb_path != legacy) win for every NHWC geometry —
//   so the config is constant.
//   Later knobs (P0 batches 2-3), not geometry-coupled through this config:
//     fusion             : H/V row fusion (bit-identical); kernel runtime
//                          decides with the v_shared < 0.10 threshold when
//                          left at -1 (auto).
//     min_work_per_thread: caps the fork width; -1 keeps the legacy uncapped
//                          fork, 0 caps by rows only, >0 bytes per thread.
// ---------------------------------------------------------------------------
struct BilinearF32Config {
    int opt_flag = 3;
    int64_t min_work_per_thread = -1;
};

inline BilinearF32Config auto_configure_bilinear_f32(
    int64_t batch_size, int64_t h_in, int64_t w_in,
    int64_t h_out, int64_t w_out, bool is_channels_last) {
    (void)batch_size; (void)is_channels_last;
    BilinearF32Config cfg;
    const int threads = runtime_thread_count();

    // Calibrated 16T/64T sweeps: the fork-width cap only pays off on wide
    // pools; 16T prefers the plain row cap, and the small-up case gains
    // from the 64K/thread limit (1.5x vs the full-pool fork).
    if (threads <= 2) {
        cfg.min_work_per_thread = -1;        // narrow pool: legacy behaviour
    } else if (threads < 32) {
        cfg.min_work_per_thread = 0;         // cap by rows only
    } else {
        cfg.min_work_per_thread = 65536;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// bicubic_f32 (_C_bicubic_f32)
//   Moved here from bicubic::auto_configure_bicubic_optimization in
//   avx512_bicubic_fp32.cpp. Options handled at kernel runtime, not here:
//   dmr_* / isa stay -1 (CPUID gating); c3_split stays 0 (off — the P0 batch
//   1 A/B measured it neutral); nhwc_fast is the VBMI-aware runtime decision.
// ---------------------------------------------------------------------------
struct BicubicF32Config {
    int vbmi = 1;
    int pack64 = -1;
    int pad_lines = -1;
    int plan_cache = -1;
    int tile_pixels = 0;
    int min_work_per_thread = 32768;
    int nhwc_fast = -1;
};

inline BicubicF32Config auto_configure_bicubic_f32(
    int64_t batch_size, int64_t h_in, int64_t w_in,
    int64_t h_out, int64_t w_out, bool is_channels_last) {
    BicubicF32Config cfg;
    const int threads = runtime_thread_count();
    const int64_t max_dim = std::max(h_in, w_in);
    const double scale = std::min(
        static_cast<double>(h_out) / static_cast<double>(h_in),
        static_cast<double>(w_out) / static_cast<double>(w_in));
    const bool downscale = scale < 0.75;
    const bool is_small = max_dim < 512;
    const bool is_medium = max_dim >= 512 && max_dim <= 1280;
    const bool is_batch = batch_size > 1;
    const bool mt = threads > 1;

    // min_work_per_thread: 0 = split as fine as possible (best once the pool
    // is actually parallel); otherwise keep work chunks large to stay mostly
    // serial on a single worker (sweep: 4T winner is 32768 on 22/34, 8T is 0).
    // NOTE 12-11: a direct taskset-pinned A/B on small_64_nchw@T4 did NOT
    // reproduce the sweep's mwpt=0-at-T4 win there (32768=0.0125ms <= mwpt=0
    // =0.0129ms while the sweep combo row claimed 2.5x over default), so the
    // T4 band stays at 32768 — that cell's sweep attribution is suspect
    // (run-order/interference); revisit with a dedicated A/B before changing.
    const int64_t mwt = threads >= 8 ? 0 : 32768;

    if (is_batch) {
        // Batch (N > 1): always parallelise; vbmi+pack64 win at 8T on both
        // the upscale and downscale batch cases.
        cfg.vbmi = 1; cfg.pack64 = 1; cfg.pad_lines = 0;
        cfg.plan_cache = 1; cfg.tile_pixels = 128;
        cfg.min_work_per_thread = 0;
    } else if (is_small) {
        // Small: cheap plan_cache reuse helps; vbmi=1 for the up/1:1 cases.
        cfg.vbmi = 1; cfg.pack64 = -1; cfg.pad_lines = 0;
        cfg.plan_cache = 1; cfg.tile_pixels = 0;
        cfg.min_work_per_thread = mwt;
    } else if (is_medium) {
        // Medium: vbmi=1 on the 1:1/upscale family; plan_cache + pad_lines=1
        // and full parallelism on the downscale family.
        cfg.vbmi = 1; cfg.pack64 = -1;
        cfg.pad_lines = is_channels_last ? -1 : (downscale ? 1 : 0);
        cfg.plan_cache = mt ? 1 : -1;
        cfg.tile_pixels = !downscale && (is_channels_last || mt) ? 128 : 0;
        cfg.min_work_per_thread = mwt;
    } else {
        // Large: heavy downscale (video/photo) is dominated by plan_cache;
        // upscale/1:1 by vbmi + pack64 (+ tile=128 once the pool is wide).
        if (downscale) {
            cfg.vbmi = 1; cfg.pack64 = -1; cfg.pad_lines = -1;
            cfg.plan_cache = 1; cfg.tile_pixels = 0;
        } else {
            cfg.vbmi = 1; cfg.pack64 = 1; cfg.pad_lines = -1;
            cfg.plan_cache = mt ? 1 : -1;   // sweep: 18/34 wins at 8T
            cfg.tile_pixels = mt ? 128 : 0;
        }
        cfg.min_work_per_thread = mwt;
    }
    cfg.nhwc_fast = -1;   // VBMI-aware runtime decision
    return cfg;
}

}  // namespace avx512_resize
