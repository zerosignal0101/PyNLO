# -*- coding: utf-8 -*-
"""
CuPy backend implementation.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple, Any

import numpy as np

try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False
    cp = None

from pynlo.backends.base import ArrayBackend, FFTBackend

if TYPE_CHECKING:
    from typing import Union, Optional


class CuPyArrayBackend(ArrayBackend):
    """CuPy array backend for GPU computation."""

    def __init__(self):
        if not _CUPY_AVAILABLE:
            raise ImportError("CuPy is not installed. Install with: pip install cupy-cuda12x")

    @property
    def xp(self):
        return cp

    def asarray(self, x: Any, dtype: Any = None) -> 'cp.ndarray':
        return cp.asarray(x, dtype=dtype)

    def zeros(self, shape: Tuple[int, ...], dtype: Any) -> 'cp.ndarray':
        return cp.zeros(shape, dtype=dtype)

    def zeros_like(self, x: 'cp.ndarray') -> 'cp.ndarray':
        return cp.zeros_like(x)

    def empty(self, shape: Tuple[int, ...], dtype: Any) -> 'cp.ndarray':
        return cp.empty(shape, dtype=dtype)

    def exp(self, x: 'cp.ndarray') -> 'cp.ndarray':
        return cp.exp(x)

    def sqrt(self, x: 'cp.ndarray') -> 'cp.ndarray':
        return cp.sqrt(x)

    def sum(self, x: 'cp.ndarray', axis: int | None = None) -> 'cp.ndarray':
        return cp.sum(x, axis=axis)

    def abs2(self, x: 'cp.ndarray') -> 'cp.ndarray':
        """Compute |x|^2 = x.real^2 + x.imag^2."""
        return x.real**2 + x.imag**2

    def add(self, a, b, out: 'cp.ndarray' | None = None) -> 'cp.ndarray':
        return self.xp.add(a, b, out=out)

    def multiply(self, a, b, out: 'cp.ndarray' | None = None) -> 'cp.ndarray':
        return self.xp.multiply(a, b, out=out)

    def scaled_add(self, a, b, alpha, out: 'cp.ndarray' | None = None) -> 'cp.ndarray':
        if out is None:
            return a + alpha * b
        self.xp.multiply(b, alpha, out=out)
        self.xp.add(a, out, out=out)
        return out

    def subtract(self, a: 'cp.ndarray', b: 'cp.ndarray', out: 'cp.ndarray' | None = None) -> 'cp.ndarray':
        return self.xp.subtract(a, b, out=out)

    def abs2_into(self, x: 'cp.ndarray', out: 'cp.ndarray') -> 'cp.ndarray':
        """Compute |x|^2 and write into real buffer out."""
        self.xp.multiply(x.real, x.real, out=out)
        self.xp.add(out, self.xp.multiply(x.imag, x.imag), out=out)
        return out

    def copyto(self, dst: 'cp.ndarray', src: 'cp.ndarray') -> None:
        self.xp.copyto(dst, src)

    def max(self, x: 'cp.ndarray') -> 'cp.ndarray':
        return cp.max(x)

    def stack(self, arrays: list, axis: int = 0) -> 'cp.ndarray':
        return cp.stack(arrays, axis=axis)

    def to_host(self, x: 'cp.ndarray') -> np.ndarray:
        """Transfer array from GPU to CPU."""
        return cp.asnumpy(x)

    def scalar_to_python(self, x: 'cp.ndarray | float') -> float:
        """Extract a single scalar value to Python float."""
        if isinstance(x, float):
            return x
        return float(x.item())

    def l2_error(self, a4: 'cp.ndarray', a3: 'cp.ndarray', scratch: 'cp.ndarray' | None = None) -> float:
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


class CuPyFFTBackend(FFTBackend):
    """CuPy FFT backend."""

    def __init__(self):
        if not _CUPY_AVAILABLE:
            raise ImportError("CuPy is not installed. Install with: pip install cupy-cuda12x")

    def fft(
        self,
        x: 'cp.ndarray',
        axis: int = -1,
        norm_scale: float = 1.0,
        out: 'cp.ndarray' | None = None,
    ) -> 'cp.ndarray':
        result = cp.fft.fft(x, axis=axis)
        if norm_scale != 1.0:
            result *= norm_scale
        if out is not None:
            cp.copyto(out, result)
            return out
        return result

    def ifft(
        self,
        x: 'cp.ndarray',
        axis: int = -1,
        norm_scale: float = 1.0,
        out: 'cp.ndarray' | None = None,
    ) -> 'cp.ndarray':
        result = cp.fft.ifft(x, axis=axis)
        if norm_scale != 1.0:
            result /= norm_scale
        if out is not None:
            cp.copyto(out, result)
            return out
        return result

    def rfft(
        self,
        x: 'cp.ndarray',
        axis: int = -1,
        norm_scale: float = 1.0,
        out: 'cp.ndarray' | None = None,
    ) -> 'cp.ndarray':
        result = cp.fft.rfft(x, axis=axis)
        if norm_scale != 1.0:
            result *= norm_scale
        if out is not None:
            cp.copyto(out, result)
            return out
        return result

    def irfft(
        self,
        x: 'cp.ndarray',
        n: int | None = None,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: 'cp.ndarray' | None = None,
    ) -> 'cp.ndarray':
        result = cp.fft.irfft(x, n=n, axis=axis)
        if norm_scale != 1.0:
            result /= norm_scale
        if out is not None:
            cp.copyto(out, result)
            return out
        return result

    def fftshift(self, x: 'cp.ndarray', axes: int = -1) -> 'cp.ndarray':
        return cp.fft.fftshift(x, axes=axes)

    def ifftshift(self, x: 'cp.ndarray', axes: int = -1) -> 'cp.ndarray':
        return cp.fft.ifftshift(x, axes=axes)

    def next_fast_len(self, n: int) -> int:
        # CuPy's cp.fft does not expose next_fast_len; use scipy.fft
        from scipy.fft import next_fast_len
        return next_fast_len(n)