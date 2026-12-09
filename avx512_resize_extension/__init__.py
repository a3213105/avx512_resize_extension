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
_C_bilinear_u8 = None
_C_bicubic_u8 = None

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

try:
    import avx512_resize_extension._C_bilinear_u8 as _C_bilinear_u8
except ImportError:
    try:
        from . import _C_bilinear_u8
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bilinear u8 C++ extension: {e}. "
            "The u8 bilinear path will not be available.",
            ImportWarning
        )

try:
    import avx512_resize_extension._C_bicubic_u8 as _C_bicubic_u8
except ImportError:
    try:
        from . import _C_bicubic_u8
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bicubic u8 C++ extension: {e}. "
            "The u8 bicubic path will not be available.",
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
        # uint8 family auto-configuration: apply per-shape optimised u8 options
        # (see avx512_auto_config.h) before dispatching. Disabled during sweep
        # tuning, so explicit set_opt_flags/set_option calls are not overwritten.
        self._u8_auto_config = True
        self._u8_last_key = None
        # f32 (float) family auto-configuration. For `bilinear` we pick the
        # SPREAD/PACK64 flag and the NHWC rgb_path per shape; for `bicubic` the
        # C++ side runs its own per-call auto-configure (master switch below).
        self._f32_auto_config = True
        self._f32_last_key = None
        self._f32_last_rgb = 'cached'

    @property
    def is_available(self) -> bool:
        """Check if AVX512BW is available on the current CPU."""
        # Check if any extension is available
        for ext, check in [(_C_bilinear, 'has_avx512bw'),
                           (_C_bicubic, 'check_avx512bw'),
                           (_C_bilinear_u8, 'has_avx512vbmi'),
                           (_C_bicubic_u8, 'check_avx512bw')]:
            if ext is not None:
                try:
                    if getattr(ext, check)():
                        return True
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

        if (scale_factor is not None or antialias or recompute_scale_factor or
                align_corners not in (None, False, True) or
                not self._can_use_avx512(input, size)):
            return self._original_interpolate(
                input, size, scale_factor, mode, align_corners,
                recompute_scale_factor, antialias
            )

        try:
            ext = _C_bilinear_u8 if mode == 'bilinear' else _C_bicubic_u8
            available = (ext is not None and
                         (ext.has_avx512vbmi() if mode == 'bilinear'
                          else ext.check_avx512bw()))
            if available:
                output_size = (size, size) if isinstance(size, int) else size
                return ext.resize(input, output_size, bool(align_corners))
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

        if scale_factor is not None or not self._can_use_avx512(input, size):
            return self._original_upsample_bilinear2d(
                input, size, scale_factor, align_corners
            )

        try:
            if _C_bilinear_u8 is not None and _C_bilinear_u8.has_avx512vbmi():
                output_size = (size, size) if isinstance(size, int) else size
                return _C_bilinear_u8.resize(input, output_size, align_corners)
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
        - Channel count is 1-4
        - Layout is contiguous or channels-last
        """
        if input.device.type != 'cpu' or input.dim() != 4:
            return False

        # Check dtype
        if input.dtype != torch.uint8:
            return False

        if isinstance(size, int) and not isinstance(size, bool):
            size = (size, size)
        if (not isinstance(size, (tuple, list)) or len(size) != 2 or
                any(type(value) is not int or value <= 0 for value in size)):
            return False
        if input.size(2) <= 0 or input.size(3) <= 0:
            return False

        # Check channel count
        C = input.size(1)
        if C < 1 or C > 4:
            return False

        # Check layout
        return input.is_contiguous() or input.is_contiguous(memory_format=torch.channels_last)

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
            mode: 'bilinear', 'bicubic', 'bilinear_u8', or 'bicubic_u8'
            align_corners: Whether to align corners (default: False)
            rgb_path: NHWC C3 Bilinear path: 'cached', 'cached_nosplit', or 'legacy'.

        Returns:
            Resized tensor

        Raises:
            RuntimeError: If AVX512BW is not available or input is not supported

        The u8 modes use fixed-point arithmetic and match PyTorch's uint8 path.
        """
        if not self.is_available:
            raise RuntimeError(
                "AVX512BW is not available on this CPU. "
                "Cannot use AVX-512BW resize."
            )

        if mode in ('bilinear_u8', 'bicubic_u8'):
            self._maybe_auto_configure_u8(input, mode, size)
        if mode == 'bilinear_u8' and _C_bilinear_u8 is not None:
            return _C_bilinear_u8.resize(input, size, align_corners)
        elif mode == 'bicubic_u8' and _C_bicubic_u8 is not None:
            return _C_bicubic_u8.resize(input, size, align_corners)
        elif mode == 'bilinear' and _C_bilinear is not None:
            if self._f32_auto_config:
                rgb_path = self._auto_configure_bilinear_f32(input, size)
            return _C_bilinear.resize(input, size, align_corners, rgb_path=rgb_path)
        elif mode == 'bicubic' and _C_bicubic is not None:
            return _C_bicubic.resize(input, size, align_corners)
        else:
            raise RuntimeError(
                f"Mode '{mode}' is not supported or extension not available. "
                "Supported modes: 'bilinear', 'bicubic', 'bilinear_u8', 'bicubic_u8'."
            )

    # ------------------------------------------------------------------
    # uint8 family: auto-configuration + option accessors
    # ------------------------------------------------------------------
    def _auto_configure_bilinear_u8(self, batch, h_in, w_in, h_out, w_out, cl):
        if _C_bilinear_u8 is None:
            return
        out_bytes = h_out * w_out * 3              # dominant C=3 case
        opt_flag = 3                               # V16 | H16 (bit-exact, fastest)
        if batch > 1 or out_bytes >= 256 * 1024:
            mpb = 0                               # parallelise whenever rows > 1
        elif out_bytes >= 64 * 1024:
            mpb = 16384                           # default threshold
        else:
            mpb = 65536                           # favour serial for small maps
        _C_bilinear_u8.set_opt_flags(opt_flag)
        _C_bilinear_u8.set_min_parallel_bytes(mpb)

    def _auto_configure_bicubic_u8(self, batch, h_in, w_in, h_out, w_out, cl):
        if _C_bicubic_u8 is None:
            return
        max_dim = max(h_in, w_in)
        if max_dim < 512:
            mwt = 32768                            # stay mostly serial
        elif max_dim <= 1280:
            mwt = 65536                            # moderate parallelism
        else:
            mwt = 0                                # use all threads
        if batch > 1:
            mwt = 0                                # batches always parallel
        # two_phase: the runtime "auto" (~20% redo threshold) is sub-optimal.
        # Empirically: strong downscale is fastest with the per-thread ring (0),
        # upscale is fastest with the global two-phase (1).
        hscale = h_out / max(1, h_in)
        wscale = w_out / max(1, w_in)
        if hscale < 0.6 or wscale < 0.6:
            two_phase = 0
        elif hscale > 1.4 or wscale > 1.4:
            two_phase = 1
        else:
            two_phase = -1
        opt = _C_bicubic_u8.set_option
        opt('vbmi', -1)
        opt('vnni', -1)
        opt('window', -1)
        opt('permute', -1)
        opt('permute_split', -1)
        opt('two_phase', two_phase)
        opt('plan_cache', -1)
        opt('min_work_per_thread', mwt)

    def _maybe_auto_configure_u8(self, input, mode, size):
        """Apply a per-shape u8 auto-config (only on shape change, so repeated
        measured calls of the same shape incur no extra option-setting cost).
        No-op when u8 auto-config is disabled (e.g. during option swee tuning).
        """
        if not self._u8_auto_config or mode not in ('bilinear_u8', 'bicubic_u8'):
            return
        n, c, h_in, w_in = input.size(0), input.size(1), input.size(2), input.size(3)
        h_out, w_out = (size, size) if isinstance(size, int) else size
        cl = input.is_contiguous(memory_format=torch.channels_last)
        key = (mode, n, c, h_in, w_in, h_out, w_out, cl)
        if key == self._u8_last_key:
            return
        self._u8_last_key = key
        if mode == 'bilinear_u8':
            self._auto_configure_bilinear_u8(n, h_in, w_in, h_out, w_out, cl)
        else:
            self._auto_configure_bicubic_u8(n, h_in, w_in, h_out, w_out, cl)

    # Explicit u8 option setters (used by find_optimal / A-B sweeps, and by
    # apps that want to override the auto-configured values).
    def set_u8_bilinear_flags(self, flags: int) -> None:
        if _C_bilinear_u8 is not None:
            _C_bilinear_u8.set_opt_flags(flags)

    def get_u8_bilinear_flags(self) -> int:
        return _C_bilinear_u8.get_opt_flags() if _C_bilinear_u8 is not None else -1

    def set_u8_bilinear_min_parallel_bytes(self, bytes: int) -> None:
        if _C_bilinear_u8 is not None:
            _C_bilinear_u8.set_min_parallel_bytes(bytes)

    def set_u8_bicubic_option(self, name: str, value: int) -> bool:
        if _C_bicubic_u8 is None:
            return False
        return bool(_C_bicubic_u8.set_option(name, value))

    def reset_u8_bicubic_options(self) -> None:
        """Restore bicubic_u8 options to their C++ defaults (needed before
        single-option A-B sweeps, since g_opt is a persistent global)."""
        opts = self._u8_bicubic_defaults()
        for name, value in opts.items():
            self.set_u8_bicubic_option(name, value)

    @staticmethod
    def _u8_bicubic_defaults() -> dict:
        return {'vbmi': -1, 'vnni': -1, 'window': -1, 'permute': -1,
                'permute_split': -1, 'two_phase': -1, 'plan_cache': -1,
                'min_work_per_thread': 32768}

    def describe_u8_bicubic(self, channels, channels_last, h_in, w_in,
                            h_out, w_out) -> str:
        if _C_bicubic_u8 is None:
            return 'unavailable'
        return _C_bicubic_u8.describe(channels, channels_last, h_in, w_in,
                                      h_out, w_out, False)

    def plan_info_u8(self, c, h_in, w_in, h_out, w_out, channels_last) -> dict:
        if _C_bilinear_u8 is None:
            return {}
        return _C_bilinear_u8.plan_info(c, h_in, w_in, h_out, w_out,
                                        channels_last, False)

    # ------------------------------------------------------------------
    # f32 family: option accessors (bilinear flags / bicubic options)
    # ------------------------------------------------------------------
    # f32 bicubic C++ defaults (g_opt state); -1 = auto/on-if-supported.
    F32_BICUBIC_DEFAULTS = {'vbmi': -1, 'pack64': -1, 'pad_lines': -1,
                            'plan_cache': -1, 'tile_pixels': 0,
                            'min_work_per_thread': 32768}

    def set_bilinear_opt_flags(self, flags: int) -> None:
        """f32 bilinear flags: bit0 = SPREAD_VPERMB (C=3 path),
        bit1 = VERTICAL_PACK64. Default 3 (both on)."""
        if _C_bilinear is not None:
            _C_bilinear.set_opt_flags(flags)

    def get_bilinear_opt_flags(self) -> int:
        return _C_bilinear.get_opt_flags() if _C_bilinear is not None else -1

    def set_bicubic_option(self, name: str, value: int) -> bool:
        """f32 bicubic option: vbmi | pack64 | pad_lines | plan_cache |
        tile_pixels | min_work_per_thread | auto_config."""
        if _C_bicubic is None:
            return False
        return bool(_C_bicubic.set_option(name, value))

    def set_bicubic_auto_config(self, enabled: bool) -> None:
        """Enable/disable f32 bicubic's per-call auto-configure (C++ side).
        Disable before option sweeps so explicit settings are not
        overwritten on the next resize call."""
        if _C_bicubic is not None:
            _C_bicubic.set_auto_config(bool(enabled))

    def reset_bicubic_options(self) -> None:
        """Restore f32 bicubic to the C++ default state (up-safe before
        single-option A-B sweeps, since g_opt is a persistent global)."""
        self.set_bicubic_auto_config(False)
        for name, value in self.F32_BICUBIC_DEFAULTS.items():
            self.set_bicubic_option(name, value)

    # ------------------------------------------------------------------
    # f32 (float) family: per-shape auto-configure for `bilinear`.
    # ------------------------------------------------------------------
    def set_f32_auto_config(self, enabled: bool) -> None:
        """Enable/disable the per-shape auto-configure of f32 `bilinear`
        (SPREAD/PACK64 flags + NHWC rgb_path).  Disable it while running an
        option sweep so explicit set_bilinear_opt_flags / rgb_path values are
        not overwritten.  `bicubic` runs its own C++ per-call auto-configure;
        toggle that separately with set_bicubic_auto_config()."""
        self._f32_auto_config = bool(enabled)
        self._f32_last_key = None

    def get_f32_auto_config(self) -> bool:
        return self._f32_auto_config

    def _auto_configure_bilinear_f32(self, input, size) -> str:
        """Pick the SPREAD/PACK64 flag (stored globally) and the NHWC rgb path
        for the current shape; re-do the work only when the shape changes and
        return the rgb path that should be used.

        Rule source: results/optimal_config/OPTIMAL_CONFIG_ANALYSIS.md.
        Multi-threaded or small/medium images are fastest with the PACK64-only
        flag (2); the 1080p/1T case keeps the default (3); NHWC uses the
        cached_nosplit pass (equal at T=1, -17...-70% at T>1)."""
        n, c = input.size(0), input.size(1)
        h_in, w_in = input.size(2), input.size(3)
        h_out, w_out = (size, size) if isinstance(size, int) else size
        cl = input.is_contiguous(memory_format=torch.channels_last)
        key = (n, c, h_in, w_in, h_out, w_out, cl)
        if key == self._f32_last_key:
            return self._f32_last_rgb
        self._f32_last_key = key
        max_dim = max(h_in, w_in)
        threads = torch.get_num_threads() if hasattr(torch, 'get_num_threads') else 1
        if threads > 1 or max_dim < 1280:
            flag = 2                                  # VERTICAL_PACK64 only
        else:
            flag = 3                                  # default (both bits)
        if _C_bilinear is not None:
            _C_bilinear.set_opt_flags(flag)
        self._f32_last_rgb = 'cached_nosplit' if cl else 'cached'
        return self._f32_last_rgb

    def set_u8_auto_config(self, enabled: bool) -> None:
        """Enable/disable automatic u8 option configuration.
        Disable before running option sweeps so explicit settings are kept."""
        self._u8_auto_config = bool(enabled)
        self._u8_last_key = None

    def get_version(self) -> str:
        """Get the extension version."""
        versions = []
        for name, ext in [('bilinear', _C_bilinear), ('bicubic', _C_bicubic),
                  ('bilinear_u8', _C_bilinear_u8), ('bicubic_u8', _C_bicubic_u8)]:
            if ext is not None:
                try:
                    versions.append(f"{name}: {ext.get_version()}")
                except Exception:
                    pass
        return " | ".join(versions) if versions else "unknown"

    def get_build_info(self) -> str:
        """Get build information."""
        infos = []
        for name, ext in [('bilinear', _C_bilinear), ('bicubic', _C_bicubic),
                  ('bilinear_u8', _C_bilinear_u8), ('bicubic_u8', _C_bicubic_u8)]:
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
        mode: 'bilinear', 'bicubic', 'bilinear_u8', or 'bicubic_u8'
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


# Auto-configuration functions
def set_auto_config(enabled: bool = True) -> None:
    """
    Enable or disable automatic optimization configuration.

    When enabled (default), the extension automatically selects optimal
    optimization flags based on input dimensions and layout:
    - Bilinear: opt_flags and rgb_path are auto-selected
    - Bicubic: all options (vbmi, pack64, pad_lines, etc.) are auto-selected

    Args:
        enabled: True to enable auto-config, False to disable
    """
    # Auto-config is now always enabled in C++ code
    # This function is kept for backward compatibility
    if not enabled:
        warnings.warn(
            "Auto-configuration is always enabled in the current version. "
            "Manual configuration via set_opt_flags/set_option is still supported.",
            UserWarning
        )


def get_auto_config_info() -> dict:
    """
    Get information about current auto-configuration settings.

    Returns:
        Dictionary with current configuration info
    """
    info = {
        'auto_config_enabled': True,
        'bilinear': {},
        'bicubic': {}
    }

    if _C_bilinear is not None:
        try:
            info['bilinear']['opt_flags'] = _C_bilinear.get_opt_flags()
        except Exception:
            pass

    if _C_bicubic is not None:
        # Bicubic options are internal, not exposed via API
        info['bicubic']['auto_configured'] = True

    return info


def print_auto_config_info() -> None:
    """Print current auto-configuration information."""
    info = get_auto_config_info()
    print("=== AVX-512 Resize Auto-Configuration ===")
    print(f"Auto-config enabled: {info['auto_config_enabled']}")
    if info['bilinear']:
        print(f"Bilinear opt_flags: {info['bilinear'].get('opt_flags', 'N/A')}")
    if info['bicubic']:
        print(f"Bicubic: Auto-configured based on input dimensions")
    print("=" * 40)


# ======================================================================
# uint8 family public API (bilinear_u8 / bicubic_u8 option controls)
# ======================================================================
def set_u8_auto_config(enabled: bool = True) -> None:
    """Enable/disable a per-shape auto-configuration of the u8 option sets.

    When enabled (default), the extension applies the optimised u8 optimisation
    flags for a given shape before dispatching resize. Disable this while running
    option sweeps (e.g. find_optimal_config.py) so explicit set_opt_flags / 
    set_option calls are not overwritten by the auto-config.
    """
    _extension.set_u8_auto_config(enabled)


def set_u8_bilinear_flags(flags: int) -> None:
    """Set the bilinear_u8 optimization flag bitmask: bit0 = 16-bit vertical, 
    bit1 = 16-bit horizontal (default 3). All values produce identical output."""
    _extension.set_u8_bilinear_flags(flags)


def get_u8_bilinear_flags() -> int:
    """Get the current bilinear_u8 optimization flag bitmask."""
    return _extension.get_u8_bilinear_flags()


def set_u8_bilinear_min_parallel_bytes(bytes: int) -> None:
    """Set the minimum output bytes before bilinear_u8 uses OpenMP (default 16384)."""
    _extension.set_u8_bilinear_min_parallel_bytes(bytes)


def set_u8_bicubic_option(name: str, value: int) -> bool:
    """Set one bicubic_u8 named option: vbmi | vnni | window | permute |
    permute_split | two_phase | plan_cache | min_work_per_thread."""
    return _extension.set_u8_bicubic_option(name, value)


def reset_u8_bicubic_options() -> None:
    """Restore bicubic_u8 options to their defaults (needed before single-option sweeps)."""
    _extension.reset_u8_bicubic_options()


def describe_u8_bicubic(channels: int, channels_last: bool, h_in: int, w_in: int,
                        h_out: int, w_out: int) -> str:
    """Report which bicubic_u8 code path a geometry would use (for logs/tests)."""
    return _extension.describe_u8_bicubic(channels, channels_last, h_in, w_in,
                                          h_out, w_out)


def plan_info_u8(c: int, h_in: int, w_in: int, h_out: int, w_out: int,
                 channels_last: bool) -> dict:
    """bilinear_u8 plan diagnostics: weight precisions and per-block 16-bit modes."""
    return _extension.plan_info_u8(c, h_in, w_in, h_out, w_out, channels_last)


# ---------------------------------------------------------------------------
# f32 family: module-level helpers (mirror the class methods above)
# ---------------------------------------------------------------------------
def set_bilinear_opt_flags(flags: int) -> None:
    """f32 bilinear flags: bit0 = SPREAD_VPERMB (C=3 path), bit1 =
    VERTICAL_PACK64. Default 3 (both on)."""
    _extension.set_bilinear_opt_flags(flags)


def get_bilinear_opt_flags() -> int:
    """Get the current f32 bilinear optimization flags."""
    return _extension.get_bilinear_opt_flags()


def set_f32_auto_config(enabled: bool = True) -> None:
    """Enable/disable the per-shape auto-configure of f32 `bilinear` (the
    SPREAD/PACK64 flag + NHWC rgb_path selection).  Disable it while running an
    option sweep so explicit set_bilinear_opt_flags / rgb_path values are not
    overwritten.  `bicubic` C++ per-call auto-configure is separate; toggle it
    with set_bicubic_auto_config()."""
    _extension.set_f32_auto_config(enabled)


def get_f32_auto_config() -> bool:
    """Whether the f32 `bilinear` per-shape auto-configure is enabled."""
    return _extension.get_f32_auto_config()


def set_bicubic_option(name: str, value: int) -> bool:
    """f32 bicubic option: vbmi | pack64 | pad_lines | plan_cache |
    tile_pixels | min_work_per_thread | auto_config."""
    return _extension.set_bicubic_option(name, value)


def set_bicubic_auto_config(enabled: bool = True) -> None:
    """Enable/disable f32 bicubic's per-call auto-configure (C++ side)."""
    _extension.set_bicubic_auto_config(enabled)


def reset_bicubic_options() -> None:
    """Restore f32 bicubic options to the C++ default state."""
    _extension.reset_bicubic_options()
