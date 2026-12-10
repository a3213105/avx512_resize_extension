"""
AVX-512BW Optimized Resize Extension for PyTorch

This module provides AVX-512 Bilinear and Bicubic resize for CPU tensors:

- uint8 fixed-point kernels (bilinear_u8 / bicubic_u8): bit-exact to
  PyTorch's native uint8 path.
- float32 kernels (bilinear_f32 / bicubic_f32): float32 input/output,
  matching PyTorch's float path to within ~2 ULP (not bit-exact).

Usage:
    import torch
    import avx512_resize_extension

    # Enable AVX-512 interception (uint8 always; float32 opt-in via
    # avx512_resize_extension.set_f32_interception(True))
    avx512_resize_extension.enable()

    # Now resize operations will use AVX-512BW when applicable
    output = torch.nn.functional.interpolate(input, size=(H, W), mode='bilinear')
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import warnings

# Import the C++ extensions implemented by this package.
_C_bilinear_u8 = None
_C_bicubic_u8 = None
_C_bilinear_f32 = None
_C_bicubic_f32 = None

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

try:
    import avx512_resize_extension._C_bilinear_f32 as _C_bilinear_f32
except ImportError:
    try:
        from . import _C_bilinear_f32
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bilinear f32 C++ extension: {e}. "
            "The f32 bilinear path will not be available.",
            ImportWarning
        )

try:
    import avx512_resize_extension._C_bicubic_f32 as _C_bicubic_f32
except ImportError:
    try:
        from . import _C_bicubic_f32
    except ImportError as e:
        warnings.warn(
            f"Failed to import AVX512BW bicubic f32 C++ extension: {e}. "
            "The f32 bicubic path will not be available.",
            ImportWarning
        )


class AVX512ResizeExtension:
    """
    Manager class for AVX-512BW resize optimization.

    This class provides methods to enable/disable the optimization and
    check if it's available on the current system.

    Supported modes:
    - bilinear_u8 / bicubic_u8: fixed-point kernels for uint8 tensors
    - bilinear_f32 / bicubic_f32: float kernels for float32 tensors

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
        # float32 interception of F.interpolate is opt-in: the f32 kernels
        # match torch's float path to ~1-3 ULP, not bit-exactly, so automatic
        # interception is off by default to avoid changing numerics silently.
        self._f32_intercept = False

    @property
    def is_available(self) -> bool:
        """Check if AVX512BW is available on the current CPU."""
        for ext, check in [(_C_bilinear_u8, 'has_avx512vbmi'),
                           (_C_bicubic_u8, 'check_avx512bw'),
                           (_C_bilinear_f32, 'has_avx512bw'),
                           (_C_bicubic_f32, 'check_avx512bw')]:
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

        uint8 inputs always dispatch to the AVX-512 fixed-point kernels when
        applicable. float32 inputs dispatch to the f32 kernels only when the
        user opted in via set_f32_interception(True); every unsupported case
        falls back to PyTorch.
        """
        supported_modes = ['bilinear', 'bicubic']
        if mode not in supported_modes:
            return self._original_interpolate(
                input, size, scale_factor, mode, align_corners,
                recompute_scale_factor, antialias
            )

        if input.dtype == torch.uint8:
            f32 = False
        elif input.dtype == torch.float32 and self._f32_intercept:
            f32 = True
        else:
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
            if f32:
                ext = _C_bilinear_f32 if mode == 'bilinear' else _C_bicubic_f32
                available = ext is not None and (
                    getattr(ext, 'check_avx512bw', None) or
                    getattr(ext, 'has_avx512bw'))()
            else:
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
        - Input is 4D (NCHW or NHWC), uint8 or float32
        - Channel count is 1-4
        - Layout is contiguous or channels-last
        """
        if input.device.type != 'cpu' or input.dim() != 4:
            return False

        # Check dtype
        if input.dtype not in (torch.uint8, torch.float32):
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
        mode: str = 'bilinear_u8',
        align_corners: bool = False,
        rgb_path: str = 'cached',
    ) -> torch.Tensor:
        """
        Direct AVX-512BW resize function.

        Args:
            input: Input tensor (NCHW or NHWC format; uint8/u8 modes or
                float32/f32 modes)
            size: Output size (H, W)
            mode: 'bilinear_u8', 'bicubic_u8', 'bilinear_f32', or 'bicubic_f32'
            align_corners: Whether to align corners (default: False)
            rgb_path: bilinear_f32 NHWC C3 path: 'cached', 'cached_nosplit',
                or 'legacy'

        Returns:
            Resized tensor

        Raises:
            RuntimeError: If AVX512BW is not available or input is not supported

        The u8 modes use fixed-point arithmetic and match PyTorch's uint8
        path bit for bit. The f32 modes run in float and match PyTorch's
        float path to within ~2 ULP.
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
        elif mode == 'bilinear_f32' and _C_bilinear_f32 is not None:
            return _C_bilinear_f32.resize(input, size, align_corners,
                                          rgb_path=rgb_path)
        elif mode == 'bicubic_f32' and _C_bicubic_f32 is not None:
            return _C_bicubic_f32.resize(input, size, align_corners)
        else:
            raise RuntimeError(
                f"Mode '{mode}' is not supported or extension not available. "
                "Supported modes: 'bilinear_u8', 'bicubic_u8', "
                "'bilinear_f32', 'bicubic_f32'."
            )

    def set_f32_interception(self, enabled: bool) -> None:
        """Opt in/out of dispatching float32 F.interpolate calls to the f32
        kernels when enable() is active. Off by default: the f32 kernels match
        torch's float path to ~1-3 ULP, not bit-exactly."""
        self._f32_intercept = bool(enabled)

    def get_f32_interception(self) -> bool:
        return self._f32_intercept

    # ------------------------------------------------------------------
    # uint8 family: auto-configuration + option accessors
    # ------------------------------------------------------------------
    def _auto_configure_bilinear_u8(self, batch, h_in, w_in, h_out, w_out, cl):
        if _C_bilinear_u8 is None:
            return
        out_bytes = h_out * w_out * 3              # dominant C=3 case
        opt_flag = 3                               # V16 | H16 (bit-exact, fastest)
        # min_parallel_bytes threshold scales with the OpenMP pool width: the
        # wider the pool the higher the per-call fork/join overhead, so small
        # maps must stay serial longer (sweep: mpb=0 wins 4T large/medium but
        # hurts small 2T; 65536 wins 8T medium; 262144 wins batch 8T).
        import os
        threads = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1))
        if batch > 1 or out_bytes >= 256 * 1024:
            mpb = 0 if threads <= 2 else 65536     # large: parallelise early
        elif out_bytes >= 64 * 1024:
            mpb = 16384 if threads <= 4 else 65536
        else:
            mpb = 65536                            # favour serial for small maps
        _C_bilinear_u8.set_opt_flags(opt_flag)
        _C_bilinear_u8.set_min_parallel_bytes(mpb)

    def _auto_configure_bicubic_u8(self, batch, h_in, w_in, h_out, w_out, cl):
        if _C_bicubic_u8 is None:
            return
        max_dim = max(h_in, w_in)
        import os
        threads = int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1))
        if max_dim < 512:
            mwt = 32768                            # stay mostly serial
        elif max_dim <= 1280:
            # 8T winner is mwpt=0 more often than not; 2-4T still prefer a
            # threshold that keeps small outputs on one worker.
            mwt = 0 if threads >= 8 else 65536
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

    def set_u8_auto_config(self, enabled: bool) -> None:
        """Enable/disable automatic u8 option configuration.
        Disable before running option sweeps so explicit settings are kept."""
        self._u8_auto_config = bool(enabled)
        self._u8_last_key = None

    def get_version(self) -> str:
        """Get the extension version."""
        versions = []
        for name, ext in [('bilinear_u8', _C_bilinear_u8), ('bicubic_u8', _C_bicubic_u8),
                          ('bilinear_f32', _C_bilinear_f32), ('bicubic_f32', _C_bicubic_f32)]:
            if ext is not None:
                try:
                    versions.append(f"{name}: {ext.get_version()}")
                except Exception:
                    pass
        return " | ".join(versions) if versions else "unknown"

    def get_build_info(self) -> str:
        """Get build information."""
        infos = []
        for name, ext in [('bilinear_u8', _C_bilinear_u8), ('bicubic_u8', _C_bicubic_u8),
                          ('bilinear_f32', _C_bilinear_f32), ('bicubic_f32', _C_bicubic_f32)]:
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
    mode: str = 'bilinear_u8',
    align_corners: bool = False,
    rgb_path: str = 'cached',
) -> torch.Tensor:
    """
    Direct AVX-512BW resize function.

    Args:
        input: Input tensor (NCHW or NHWC format; uint8/u8 modes or
            float32/f32 modes)
        size: Output size (H, W)
        mode: 'bilinear_u8', 'bicubic_u8', 'bilinear_f32', or 'bicubic_f32'
        align_corners: Whether to align corners (default: False)
        rgb_path: bilinear_f32 NHWC C3 path ('cached', 'cached_nosplit',
            'legacy')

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
    optimization flags based on input dimensions and layout before dispatching
    the u8 fixed-point kernels.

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
        'bilinear_u8': {},
        'bicubic_u8': {}
    }

    if _C_bilinear_u8 is not None:
        try:
            info['bilinear_u8']['opt_flags'] = _C_bilinear_u8.get_opt_flags()
        except Exception:
            pass

    if _C_bicubic_u8 is not None:
        # Bicubic u8 options are internal, not exposed via API
        info['bicubic_u8']['auto_configured'] = True

    return info


def print_auto_config_info() -> None:
    """Print current auto-configuration information."""
    info = get_auto_config_info()
    print("=== AVX-512 Resize Auto-Configuration ===")
    print(f"Auto-config enabled: {info['auto_config_enabled']}")
    if info['bilinear_u8']:
        print(f"bilinear_u8 opt_flags: {info['bilinear_u8'].get('opt_flags', 'N/A')}")
    if info['bicubic_u8']:
        print(f"bicubic_u8: Auto-configured based on input dimensions")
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
# f32 family public API (bilinear_f32 / bicubic_f32 option controls)
# ---------------------------------------------------------------------------
def set_f32_interception(enabled: bool = False) -> None:
    """Opt in/out of dispatching float32 F.interpolate calls to the f32
    kernels when enable() is active. Off by default: the f32 kernels match
    torch's float path to ~1-3 ULP, not bit-exactly."""
    _extension.set_f32_interception(enabled)


def get_f32_interception() -> bool:
    """Whether float32 F.interpolate interception is active."""
    return _extension.get_f32_interception()


def set_bilinear_f32_opt_flags(flags: int) -> None:
    """bilinear_f32 flags: bit0 = SPREAD_VPERMB (C=3 path), bit1 =
    VERTICAL_PACK64. Default 3 (both on)."""
    if _C_bilinear_f32 is not None:
        _C_bilinear_f32.set_opt_flags(flags)


def get_bilinear_f32_opt_flags() -> int:
    """Get the current bilinear_f32 optimization flags."""
    return _C_bilinear_f32.get_opt_flags() if _C_bilinear_f32 is not None else -1


def set_bicubic_f32_option(name: str, value: int) -> bool:
    """bicubic_f32 option: vbmi | pack64 | pad_lines | plan_cache |
    tile_pixels | min_work_per_thread | auto_config."""
    if _C_bicubic_f32 is None:
        return False
    return bool(_C_bicubic_f32.set_option(name, value))


def set_bicubic_f32_auto_config(enabled: bool = True) -> None:
    """Enable/disable bicubic_f32's per-call auto-configure (C++ side)."""
    if _C_bicubic_f32 is not None:
        _C_bicubic_f32.set_auto_config(bool(enabled))
