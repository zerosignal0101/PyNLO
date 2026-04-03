# -*- coding: utf-8 -*-
"""
NumPy + MKL FFT backend implementation.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Any

import numpy as np
from scipy.fft import next_fast_len, fftshift as _fftshift, ifftshift as _ifftshift
import mkl_fft

from pynlo.backends.base import ArrayBackend, FFTBackend

if TYPE_CHECKING:
    from typing import Union, Optional


class NumPyArrayBackend(ArrayBackend):
    """NumPy array backend."""

    xp = np

    def asarray(self, x: Any, dtype: Any = None) -> np.ndarray:
        return self.xp.asarray(x, dtype=dtype)

    def zeros(self, shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
        return self.xp.zeros(shape, dtype=dtype)

    def zeros_like(self, x: np.ndarray) -> np.ndarray:
        return self.xp.zeros_like(x)

    def empty(self, shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
        return self.xp.empty(shape, dtype=dtype)

    def exp(self, x: np.ndarray) -> np.ndarray:
        return self.xp.exp(x)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        return self.xp.sqrt(x)

    def sum(self, x: np.ndarray, axis: int | None = None) -> np.ndarray:
        return self.xp.sum(x, axis=axis)

    def abs2(self, x: np.ndarray) -> np.ndarray:
        """Compute |x|^2 = x.real^2 + x.imag^2."""
        return x.real**2 + x.imag**2

    def max(self, x: np.ndarray) -> np.ndarray:
        return self.xp.max(x)

    def stack(self, arrays: list, axis: int = 0) -> np.ndarray:
        return self.xp.stack(arrays, axis=axis)

    def to_host(self, x: np.ndarray) -> np.ndarray:
        """No-op for NumPy."""
        return x

    def scalar_to_python(self, x: np.ndarray | float) -> float:
        """Extract a single scalar value to Python float."""
        if isinstance(x, float):
            return x
        return float(x.item())

    def l2_error(self, a4: np.ndarray, a3: np.ndarray) -> float:
        """Compute L2 relative error: sqrt(sum(|a4-a3|^2) / sum(|a4|^2))."""
        norm_sq = self.sum(self.abs2(a4))
        diff_sq = self.sum(self.abs2(a4 - a3))
        result = self.xp.sqrt(diff_sq / norm_sq)
        return float(result)


class MKLFFTBackend(FFTBackend):
    """MKL FFT backend, preserving existing fsc semantics."""

    def fft(
        self,
        x: np.ndarray,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return mkl_fft.fft(x, axis=axis, overwrite_x=(out is not None), fwd_scale=norm_scale)

    def ifft(
        self,
        x: np.ndarray,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return mkl_fft.ifft(x, axis=axis, overwrite_x=(out is not None), fwd_scale=norm_scale)

    def rfft(
        self,
        x: np.ndarray,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return mkl_fft.rfft(x, axis=axis, fwd_scale=norm_scale)

    def irfft(
        self,
        x: np.ndarray,
        n: int | None = None,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        return mkl_fft.irfft(x, n=n, axis=axis, fwd_scale=norm_scale)

    def fftshift(self, x: np.ndarray, axes: int = -1) -> np.ndarray:
        return _fftshift(x, axes=axes)

    def ifftshift(self, x: np.ndarray, axes: int = -1) -> np.ndarray:
        return _ifftshift(x, axes=axes)

    def next_fast_len(self, n: int) -> int:
        return next_fast_len(n)