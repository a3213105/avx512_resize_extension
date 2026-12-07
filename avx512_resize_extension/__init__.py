"""
AVX-512BW Optimized Resize Extension for PyTorch

This module provides AVX-512 Bilinear and Bicubic resize for CPU uint8 tensors.

Usage:
    import torch
    import avx512_resize_extension

    # Enable AVX-512 Bilinear and Bicubic interception
    avx512_resize_extension.enable()

    # Now resize operations will use AVX-512BW when applicable
    output = torch.nn.functional.interpolate(input, size=(H, W), mode='bilinear')
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import warnings

# Import the C++ extensions implemented by this package.
_C_bilinear = None
_C_bicubic = None

try:
    import avx512_resize_extension._C_bilinear as _C_bilinear
except ImportError:
    try:
        from . import _C_bilinear
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bilinear C++ extension: {e}. "
            "The extension will not be available.",
            ImportWarning
        )

try:
    import avx512_resize_extension._C_bicubic as _C_bicubic
except ImportError:
    try:
        from . import _C_bicubic
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bicubic C++ extension: {e}. "
            "The extension will not be available.",
            ImportWarning
        )


class AVX512ResizeExtension:
    """
    Manager class for AVX-512BW resize optimization.

    This class provides methods to enable/disable the optimization and
    check if it's available on the current system.

    Supported modes:
    - bilinear: AVX-512BW optimized bilinear interpolation
    - bicubic: AVX-512BW optimized bicubic interpolation

    """

    def __init__(self):
        self._enabled = False
        self._original_interpolate = None
        self._original_upsample_bilinear2d = None
        self._original_resize = None

    @property
    def is_available(self) -> bool:
        """Check if AVX512BW is available on the current CPU."""
        # Check if any extension is available
        for ext in [_C_bilinear, _C_bicubic]:
            if ext is not None:
                try:
                    return ext.has_avx512bw()
                except Exception:
                    continue
        return False

    @property
    def is_enabled(self) -> bool:
        """Check if the optimization is currently enabled."""
        return self._enabled

    def enable(self) -> None:
        """
        Enable AVX-512 resize interception for supported Bilinear and Bicubic inputs.

        This replaces torch.nn.functional.interpolate with a version that
        uses AVX-512BW when applicable.

        Raises:
            RuntimeError: If AVX512BW is not available on the current CPU
        """
        if not self.is_available:
            raise RuntimeError(
                "AVX512BW is not available on this CPU. "
                "Cannot enable optimization."
            )

        if self._enabled:
            warnings.warn("AVX512BW optimization is already enabled.")
            return

        # Save original functions
        self._original_interpolate = F.interpolate
        # Only save upsample_bilinear2d if it exists
        if hasattr(F, 'upsample_bilinear2d'):
            self._original_upsample_bilinear2d = F.upsample_bilinear2d

        # Replace with optimized versions
        F.interpolate = self._optimized_interpolate
        # Only replace upsample_bilinear2d if it exists
        if hasattr(F, 'upsample_bilinear2d'):
            F.upsample_bilinear2d = self._optimized_upsample_bilinear2d

        self._enabled = True

    def disable(self) -> None:
        """Disable AVX-512BW optimization and restore original functions."""
        if not self._enabled:
            return

        # Restore original functions
        if self._original_interpolate is not None:
            F.interpolate = self._original_interpolate
        if self._original_upsample_bilinear2d is not None and hasattr(F, 'upsample_bilinear2d'):
            F.upsample_bilinear2d = self._original_upsample_bilinear2d

        self._enabled = False

    def _optimized_interpolate(
        self,
        input: torch.Tensor,
        size: Optional[Union[int, Tuple[int, ...]]] = None,
        scale_factor: Optional[Union[float, Tuple[float, ...]]] = None,
        mode: str = 'nearest',
        align_corners: Optional[bool] = None,
        recompute_scale_factor: Optional[bool] = None,
        antialias: bool = False,
    ) -> torch.Tensor:
        """
        Optimized version of torch.nn.functional.interpolate.

        Uses AVX-512BW for bilinear and bicubic resize of uint8 tensors when applicable.
        """

        # Only optimize bilinear and bicubic modes for uint8 tensors
        supported_modes = ['bilinear', 'bicubic']
        if mode not in supported_modes or input.dtype != torch.uint8:
            return self._original_interpolate(
                input, size, scale_factor, mode, align_corners,
                recompute_scale_factor, antialias
            )

        # Check if we can use AVX-512BW
        if not self._can_use_avx512(input, size):
            return self._original_interpolate(
                input, size, scale_factor, mode, align_corners,
                recompute_scale_factor, antialias
            )

        try:
            # Select appropriate extension based on mode
            if mode == 'bilinear' and _C_bilinear is not None:
                return _C_bilinear.resize(input, size, align_corners if align_corners else False)
            elif mode == 'bicubic' and _C_bicubic is not None:
                return _C_bicubic.resize(input, size, align_corners if align_corners else False)
            else:
                # Fall back to original implementation if extension not available
                return self._original_interpolate(
                    input, size, scale_factor, mode, align_corners,
                    recompute_scale_factor, antialias
                )
        except Exception as e:
            # Fall back to original implementation on error
            warnings.warn(
                f"AVX-512BW resize failed: {e}. Falling back to PyTorch implementation.",
                RuntimeWarning
            )
            return self._original_interpolate(
                input, size, scale_factor, mode, align_corners,
                recompute_scale_factor, antialias
            )

    def _optimized_upsample_bilinear2d(
        self,
        input: torch.Tensor,
        size: Optional[Tuple[int, int]] = None,
        scale_factor: Optional[Union[float, Tuple[float, float]]] = None,
        align_corners: bool = False,
    ) -> torch.Tensor:
        """
        Optimized version of torch.nn.functional.upsample_bilinear2d.

        Uses AVX-512BW for uint8 tensors when applicable.
        """
        # Only optimize uint8 tensors
        if input.dtype != torch.uint8:
            return self._original_upsample_bilinear2d(
                input, size, scale_factor, align_corners
            )

        # Check if we can use AVX-512BW
        if not self._can_use_avx512(input, size):
            return self._original_upsample_bilinear2d(
                input, size, scale_factor, align_corners
            )

        try:
            # Use AVX-512BW implementation
            if _C_bilinear is not None:
                return _C_bilinear.resize(input, size, align_corners)
            else:
                return self._original_upsample_bilinear2d(
                    input, size, scale_factor, align_corners
                )
        except Exception as e:
            # Fall back to original implementation on error
            warnings.warn(
                f"AVX-512BW resize failed: {e}. Falling back to PyTorch implementation.",
                RuntimeWarning
            )
            return self._original_upsample_bilinear2d(
                input, size, scale_factor, align_corners
            )

    def _can_use_avx512(
        self,
        input: torch.Tensor,
        size: Optional[Tuple[int, int]]
    ) -> bool:
        """
        Check if AVX-512BW can be used for this input.

        Returns True if:
        - Input is 4D (NCHW or NHWC)
        - Input dtype is uint8
        - Both spatial axes are being resized
        - Channel count is 1-4
        - Layout is contiguous or channels-last
        """
        # Check dimensions
        if input.dim() != 4:
            return False

        # Check dtype
        if input.dtype != torch.uint8:
            return False

        # Check if both axes are being resized
        if size is None:
            return False

        H_in, W_in = input.size(2), input.size(3)
        H_out, W_out = size[0], size[1]

        if H_in == H_out or W_in == W_out:
            return False

        # Check channel count
        C = input.size(1)
        if C < 1 or C > 4:
            return False

        # Check layout
        is_channels_last = input.is_contiguous(memory_format=torch.channels_last)

        if is_channels_last:
            # Channels-last requires 3 or 4 channels
            if C != 3 and C != 4:
                return False
            # Check width constraint
            if C * W_in < 8:
                return False
        else:
            # Contiguous layout requires width >= 4
            if W_in < 4:
                return False

        return True

    def resize(
        self,
        input: torch.Tensor,
        size: Tuple[int, int],
        mode: str = 'bilinear',
        align_corners: bool = False,
        rgb_path: str = 'cached',
    ) -> torch.Tensor:
        """
        Direct AVX-512BW resize function.

        Args:
            input: Input tensor (NCHW or NHWC format, uint8 dtype)
            size: Output size (H, W)
            mode: Interpolation mode ('bilinear', 'bicubic')
            align_corners: Whether to align corners (default: False)
            rgb_path: NHWC C3 Bilinear path: 'cached', 'cached_nosplit', or 'legacy'.

        Returns:
            Resized tensor

        Raises:
            RuntimeError: If AVX512BW is not available or input is not supported

        Note: Only 'bilinear' and 'bicubic' modes are implemented.
        """
        if not self.is_available:
            raise RuntimeError(
                "AVX512BW is not available on this CPU. "
                "Cannot use AVX-512BW resize."
            )

        # Select appropriate extension based on mode
        if mode == 'bilinear' and _C_bilinear is not None:
            return _C_bilinear.resize(input, size, align_corners, rgb_path=rgb_path)
        elif mode == 'bicubic' and _C_bicubic is not None:
            return _C_bicubic.resize(input, size, align_corners)
        else:
            raise RuntimeError(
                f"Mode '{mode}' is not supported or extension not available. "
                "Supported modes: 'bilinear', 'bicubic'."
            )

    def get_version(self) -> str:
        """Get the extension version."""
        versions = []
        for name, ext in [('bilinear', _C_bilinear), ('bicubic', _C_bicubic)]:
            if ext is not None:
                try:
                    versions.append(f"{name}: {ext.get_version()}")
                except Exception:
                    pass
        return " | ".join(versions) if versions else "unknown"

    def get_build_info(self) -> str:
        """Get build information."""
        infos = []
        for name, ext in [('bilinear', _C_bilinear), ('bicubic', _C_bicubic)]:
            if ext is not None:
                try:
                    infos.append(f"\n=== {name.upper()} ===\n{ext.get_build_info()}")
                except Exception:
                    pass
        return "\n".join(infos) if infos else "Extension not loaded"

    def __enter__(self):
        """Context manager entry."""
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disable()


# Global extension instance
_extension = AVX512ResizeExtension()


# Public API
def enable() -> None:
    """
    Enable AVX-512BW optimization for resize operations.

    This replaces torch.nn.functional.interpolate with a version that
    uses AVX-512 when applicable for Bilinear and Bicubic modes.

    Raises:
        RuntimeError: If AVX512BW is not available on the current CPU
    """
    _extension.enable()


def disable() -> None:
    """Disable AVX-512BW optimization and restore original functions."""
    _extension.disable()


def is_available() -> bool:
    """Check if AVX512BW is available on the current CPU."""
    return _extension.is_available


def is_enabled() -> bool:
    """Check if the optimization is currently enabled."""
    return _extension.is_enabled


def resize(
    input: torch.Tensor,
    size: Tuple[int, int],
    mode: str = 'bilinear',
    align_corners: bool = False,
    rgb_path: str = 'cached',
) -> torch.Tensor:
    """
    Direct AVX-512BW resize function.

    Args:
        input: Input tensor (NCHW or NHWC format, uint8 dtype)
        size: Output size (H, W)
        mode: Interpolation mode ('bilinear' or 'bicubic')
        align_corners: Whether to align corners (default: False)
        rgb_path: NHWC C3 Bilinear path ('cached', 'cached_nosplit', 'legacy')

    Returns:
        Resized tensor

    Raises:
        RuntimeError: If AVX512BW is not available or input is not supported
    """
    return _extension.resize(input, size, mode, align_corners, rgb_path)


def get_version() -> str:
    """Get the extension version."""
    return _extension.get_version()


def get_build_info() -> str:
    """Get build information."""
    return _extension.get_build_info()


# Module metadata
__version__ = "0.3.0"
__license__ = "BSD-3-Clause"
