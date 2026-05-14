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

    def add(self, a: np.ndarray, b: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        return self.xp.add(a, b, out=out)

    def multiply(self, a, b, out: np.ndarray | None = None) -> np.ndarray:
        return self.xp.multiply(a, b, out=out)

    def scaled_add(self, a, b, alpha, out: np.ndarray | None = None) -> np.ndarray:
        if out is None:
            return a + alpha * b
        self.xp.multiply(b, alpha, out=out)
        self.xp.add(a, out, out=out)
        return out

    def subtract(self, a: np.ndarray, b: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        return self.xp.subtract(a, b, out=out)

    def abs2_into(self, x: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Compute |x|^2 and write into real buffer out."""
        self.xp.multiply(x.real, x.real, out=out)
        self.xp.add(out, self.xp.multiply(x.imag, x.imag), out=out)
        return out

    def copyto(self, dst: np.ndarray, src: np.ndarray) -> None:
        self.xp.copyto(dst, src)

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

    def l2_error(self, a4: np.ndarray, a3: np.ndarray, scratch: np.ndarray | None = None) -> float:
        """Compute L2 relative error: sqrt(sum(|a4-a3|^2) / sum(|a4|^2))."""
        xp = self.xp
        if scratch is not None:
            xp.subtract(a4, a3, out=scratch)
            diff_sq = self.sum(self.abs2(scratch))
        else:
            # Allocate temporary: abs2(a4 - a3) creates 2 intermediate arrays
            diff = xp.subtract(a4, a3)  # temp 1
            diff_sq = self.sum(self.abs2(diff))  # temp 2 (abs2 returns new array)
        norm_sq = self.sum(self.abs2(a4))
        result = xp.sqrt(diff_sq / norm_sq)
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
        if out is not None:
            mkl_fft.fft(x, out=out, axis=axis)
            if norm_scale != 1.0:
                out *= norm_scale
            return out
        result = mkl_fft.fft(x, axis=axis)
        if norm_scale != 1.0:
            result *= norm_scale
        return result

    def ifft(
        self,
        x: np.ndarray,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if out is not None:
            mkl_fft.ifft(x, out=out, axis=axis)
            if norm_scale != 1.0:
                out /= norm_scale
            return out
        result = mkl_fft.ifft(x, axis=axis)
        if norm_scale != 1.0:
            result /= norm_scale
        return result

    def rfft(
        self,
        x: np.ndarray,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if out is not None:
            mkl_fft.rfft(x, out=out, axis=axis)
            if norm_scale != 1.0:
                out *= norm_scale
            return out
        result = mkl_fft.rfft(x, axis=axis)
        if norm_scale != 1.0:
            result *= norm_scale
        return result

    def irfft(
        self,
        x: np.ndarray,
        n: int | None = None,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if out is not None:
            mkl_fft.irfft(x, n=n, out=out, axis=axis)
            if norm_scale != 1.0:
                out /= norm_scale
            return out
        result = mkl_fft.irfft(x, n=n, axis=axis)
        if norm_scale != 1.0:
            result /= norm_scale
        return result

    def fftshift(self, x: np.ndarray, axes: int = -1) -> np.ndarray:
        return _fftshift(x, axes=axes)

    def ifftshift(self, x: np.ndarray, axes: int = -1) -> np.ndarray:
        return _ifftshift(x, axes=axes)

    def next_fast_len(self, n: int) -> int:
        return next_fast_len(n)