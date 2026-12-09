#!/usr/bin/env python3
"""Shared benchmark case definitions for bench_latency.py and
find_optimal_config.py.

Two structures live here:

PROFILE_CASES  - micro-architectural profiles: hand-picked cases grouped by
                 the expected bottleneck (load / gather / compute). Used by
                 bench_latency.py (--profile) and accepted by
                 find_optimal_config.py (--profiles) for per-class sweeps.

TEST_CASES     - the broad geometry matrix used by find_optimal_config.py
                 for the option sweeps, plus QUICK_CASES (a representative
                 subset for smoke runs).

A case is "N,C,HIN,WIN,HOUT,WOUT[,nchw|nhwc]" (layout defaults to nchw);
entries carry a short label, the case string and a human-readable note.
"""

ALL_MODES = ("bilinear_u8", "bicubic_u8", "bilinear_f32", "bicubic_f32")

PROFILE_DOCS = {
    "load": "Load-bound: contiguous data loading limited "
            "(NHWC RGB(A) streams, little interpolation math)",
    "gather": "Gather-bound: non-contiguous access limited "
              "(large horizontal sample strides force gathers)",
    "compute": "Compute-bound: interpolation math limited "
               "(upscale, weights, rounding/saturation)",
}

PROFILE_CASES = {
    # Load-bound: contiguous data loading limited (NHWC RGB(A) streams)
    "load": [
        ("L1", "1,3,1080,1920,360,640,nhwc",
         "RGB contiguous, little interpolation math"),
        ("L2", "1,4,1080,1920,540,960,nhwc",
         "RGBA contiguous, SIMD loads"),
    ],
    # Gather-bound: non-contiguous access limited (large horizontal strides)
    "gather": [
        ("G1", "1,1,1080,1920,360,640",
         "out px maps to every ~3rd input px"),
        ("G2", "1,3,1080,1920,224,224",
         "wide horizontal span"),
        ("G3", "1,3,1080,1920,224,224,nhwc",
         "RGB address gaps: gather + repack"),
        ("G4", "1,1,4096,4096,256,256",
         "~16 px horizontal stride"),
    ],
    # Compute-bound: interpolation math limited (upscale)
    "compute": [
        ("C3", "1,4,128,128,512,512,nhwc",
         "fixed-point round + saturate"),
        ("C4", "1,1,128,128,512,512",
         "bicubic weights + 16 taps per output px"),
    ],
}

# ---------------------------------------------------------------------------
# Broad geometry matrix for find_optimal_config.py (name, N, C, H_in, W_in,
# H_out, W_out, layout)
# ---------------------------------------------------------------------------
TEST_CASES = [
    # Small images (upsampling)
    ("cifar_32_nchw", 1, 3, 32, 32, 64, 64, "nchw"),
    ("small_64_nchw", 1, 3, 64, 64, 128, 128, "nchw"),
    ("small_nchw", 1, 3, 256, 256, 512, 512, "nchw"),

    # Small images (downsampling)
    ("cifar_64_nchw", 1, 3, 64, 64, 32, 32, "nchw"),
    ("small_128_nchw", 1, 3, 128, 128, 64, 64, "nchw"),
    ("small_512_nchw", 1, 3, 512, 512, 256, 256, "nchw"),

    # ImageNet sizes (classification)
    ("imagenet_224_nchw", 1, 3, 256, 256, 224, 224, "nchw"),
    ("imagenet_299_nchw", 1, 3, 320, 320, 299, 299, "nchw"),
    ("imagenet_224_nhwc", 1, 3, 256, 256, 224, 224, "nhwc"),
    ("imagenet_224_up_nchw", 1, 3, 224, 224, 256, 256, "nchw"),
    ("imagenet_224_up_nhwc", 1, 3, 224, 224, 256, 256, "nhwc"),

    # Medium sizes
    ("medium_384_nchw", 1, 3, 512, 512, 384, 384, "nchw"),
    ("medium_nchw", 1, 3, 720, 1280, 1080, 1920, "nchw"),
    ("medium_nhwc", 1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("medium_1080_nchw", 1, 3, 1080, 1920, 720, 1280, "nchw"),
    ("medium_1080_nhwc", 1, 3, 1080, 1920, 720, 1280, "nhwc"),

    # Large sizes
    ("large_768_nchw", 1, 3, 1024, 1024, 768, 768, "nchw"),
    ("large_nchw", 1, 3, 1080, 1920, 2160, 3840, "nchw"),
    ("large_2160_nchw", 1, 3, 2160, 3840, 1080, 1920, "nchw"),

    # Detection / segmentation
    ("yolo_640_nchw", 1, 3, 1280, 1280, 640, 640, "nchw"),
    ("detection_800_nchw", 1, 3, 1024, 1333, 800, 1333, "nchw"),
    ("yolo_640_up_nchw", 1, 3, 640, 640, 1280, 1280, "nchw"),
    ("detection_800_up_nchw", 1, 3, 800, 1333, 1024, 1333, "nchw"),

    # Batch processing
    ("batch_nchw", 4, 3, 720, 1280, 1080, 1920, "nchw"),
    ("batch_1080_nchw", 4, 3, 1080, 1920, 720, 1280, "nchw"),

    # Video / photo -> model sizes
    ("video_720p_to_224_nchw", 1, 3, 720, 1280, 224, 224, "nchw"),
    ("video_720p_to_640_nchw", 1, 3, 720, 1280, 640, 640, "nchw"),
    ("video_720p_to_800_nchw", 1, 3, 720, 1280, 800, 1333, "nchw"),
    ("video_1080p_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("video_1080p_to_640_nchw", 1, 3, 1080, 1920, 640, 640, "nchw"),
    ("video_4k_to_224_nchw", 1, 3, 2160, 3840, 224, 224, "nchw"),
    ("video_4k_to_640_nchw", 1, 3, 2160, 3840, 640, 640, "nchw"),
    ("photo_1920x1080_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("mobile_2160x3840_to_640_nchw", 1, 3, 3840, 2160, 640, 640, "nchw"),
]

# A representative subset for fast smoke-testing of the harness itself.
QUICK_CASES = [
    ("imagenet_299_nchw", 1, 3, 320, 320, 299, 299, "nchw"),
    ("imagenet_224_nhwc", 1, 3, 256, 256, 224, 224, "nhwc"),
    ("yolo_640_nchw", 1, 3, 1280, 1280, 640, 640, "nchw"),
    ("medium_nhwc", 1, 3, 720, 1280, 1080, 1920, "nhwc"),
    ("video_1080p_to_224_nchw", 1, 3, 1080, 1920, 224, 224, "nchw"),
    ("batch_1080_nchw", 4, 3, 1080, 1920, 720, 1280, "nchw"),
]
