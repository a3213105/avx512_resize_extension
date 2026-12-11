"""
PyTorch Extension: AVX-512BW Optimized Resize for uint8

This package provides AVX-512 Bilinear and Bicubic resize kernels for CPU uint8 tensors.

Installation:
    python -m pip install pytorch-resize-avx512-extension

Usage:
    import torch
    import avx512_resize_extension

    # Enable AVX-512 interception for supported inputs
    avx512_resize_extension.enable()

    # Now resize operations will use AVX-512BW when applicable
    output = torch.nn.functional.interpolate(input, size=(H, W), mode='bilinear')
"""

from pathlib import Path

from setuptools import setup, find_packages

try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch must be installed to build this extension") from exc

from torch.utils.cpp_extension import BuildExtension, CppExtension

# Package metadata
DISTRIBUTION_NAME = "pytorch-resize-avx512-extension"
PYTHON_PACKAGE_NAME = "avx512_resize_extension"
VERSION = "1.0.0"
DESCRIPTION = "AVX-512 Bilinear and Bicubic resize kernels for PyTorch uint8 tensors"
LONG_DESCRIPTION = Path(__file__).parent.joinpath("README.md").read_text(encoding="utf-8")
LONG_DESCRIPTION_CONTENT_TYPE = "text/markdown"
LICENSE = "BSD-3-Clause"

# Python version requirement
PYTHON_REQUIRES = ">=3.8"

# Dependencies
INSTALL_REQUIRES = [
    "torch>=1.10.0",
]
EXTRAS_REQUIRE = {
    "test": ["numpy>=1.20"],
}

# Keep AVX-512 enabled only on target-attributed kernels so the extension can
# be imported and dispatched safely on CPUs without AVX-512 support.
CPP_FLAGS = [
    "-O3",
    "-funroll-loops",
    "-fopenmp",  # Enable OpenMP
]

# Extension definition
ext_modules = []
extensions = [
    ("_C_bilinear_u8", "src/avx512_bilinear_u8.cpp"),
    ("_C_bicubic_u8", "src/avx512_bicubic_u8.cpp"),
    ("_C_bilinear_f32", "src/avx512_bilinear_fp32.cpp"),
    ("_C_bicubic_f32", "src/avx512_bicubic_fp32.cpp"),
]

for ext_name, source_file in extensions:
    ext_modules.append(
        CppExtension(
            name=f"{PYTHON_PACKAGE_NAME}.{ext_name}",
            sources=[source_file],
            extra_compile_args={
                "cxx": CPP_FLAGS + ["-std=c++20"],
            },
            # -latomic: the bicubic kernels' std::atomic<Options> config
            # snapshot is wider than a lock-free word on x86-64 and resolves
            # to __atomic_* libatomic calls.
            extra_link_args=["-fopenmp", "-latomic"],
            define_macros=[
                ("TORCH_EXTENSION_NAME", ext_name),
                ("PYTORCH_VERSION_MAJOR", str(torch.__version__.split(".")[0])),
            ],
        )
    )
# Setup configuration
setup(
    name=DISTRIBUTION_NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type=LONG_DESCRIPTION_CONTENT_TYPE,
    license=LICENSE,
    python_requires=PYTHON_REQUIRES,
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
    packages=find_packages(exclude=["tests", "tests.*", "examples.py"]),
    package_data={
        PYTHON_PACKAGE_NAME: ["*.py"],
    },
    include_package_data=True,
    zip_safe=False,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: C++",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="pytorch resize avx512 bilinear bicubic optimization",
)