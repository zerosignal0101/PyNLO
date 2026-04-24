# -*- coding: utf-8 -*-
"""
Backend base protocols and interfaces.

"""

from __future__ import annotations

__all__ = [
    "ArrayBackend",
    "FFTBackend",
]

from typing import TYPE_CHECKING, Protocol, Any, Tuple, Union, Optional


class ArrayBackend(Protocol):
    """
    Protocol for array operations across different backends.

    All methods should work identically for NumPy and CuPy arrays.
    """

    xp: Any  # The array module (numpy or cupy)

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        """Convert input to an array."""
        ...

    def zeros(self, shape: Tuple[int, ...], dtype: Any) -> Any:
        """Create an array filled with zeros."""
        ...

    def zeros_like(self, x: Any) -> Any:
        """Create an array of zeros with the same shape and dtype as x."""
        ...

    def empty(self, shape: Tuple[int, ...], dtype: Any) -> Any:
        """Create an uninitialized array."""
        ...

    def exp(self, x: Any) -> Any:
        """Compute exponential of each element."""
        ...

    def sqrt(self, x: Any) -> Any:
        """Compute square root of each element."""
        ...

    def sum(self, x: Any, axis: int | None = None) -> Any:
        """Sum array elements along specified axis."""
        ...

    def abs2(self, x: Any) -> Any:
        """Compute squared absolute value (|x|^2 = x.real^2 + x.imag^2)."""
        ...

    def add(self, a: Any, b: Any, out: Any = None) -> Any:
        """Compute a + b, optionally writing into out."""
        ...

    def multiply(self, a: Any, b: Any, out: Any = None) -> Any:
        """Compute a * b, optionally writing into out."""
        ...

    def scaled_add(self, a: Any, b: Any, alpha: Any, out: Any = None) -> Any:
        """Compute a + alpha * b, optionally writing into out."""
        ...

    def subtract(self, a: Any, b: Any, out: Any = None) -> Any:
        """Compute a - b, optionally writing into out."""
        ...

    def abs2_into(self, x: Any, out: Any) -> Any:
        """Compute |x|^2 = x.real^2 + x.imag^2 and write into out (real buffer)."""
        ...

    def copyto(self, dst: Any, src: Any) -> None:
        """Copy src into dst (like xp.copyto)."""
        ...

    def max(self, x: Any) -> Any:
        """Find maximum value in array."""
        ...

    def stack(self, arrays: list, axis: int = 0) -> Any:
        """Stack arrays along a new axis."""
        ...

    def to_host(self, x: Any) -> Any:
        """Transfer array to host memory (no-op for NumPy, cupy.get for CuPy)."""
        ...

    def scalar_to_python(self, x: Any) -> float:
        """Extract a single scalar value to Python float."""
        ...

    def l2_error(self, a4: Any, a3: Any, scratch: Any = None) -> float:
        """
        Compute L2 relative error between two arrays.

        Returns sqrt(sum(|a4-a3|^2) / sum(|a4|^2)).

        If scratch is provided (complex array), it is used as temporary
        storage to avoid allocating a diff array.

        """
        ...


class FFTBackend(Protocol):
    """
    Protocol for FFT operations across different backends.

    All transforms use the convention that the forward scale factor (fsc/norm_scale)
    is applied such that Parseval's theorem is preserved:

        sum(|x|^2 * dt) == sum(|X|^2 * dv)

    where dt = 1/(n*dv).

    """

    def fft(
        self,
        x: Any,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: Any = None,
    ) -> Any:
        """
        Compute the forward FFT.

        Parameters
        ----------
        x : array
            Input array (complex or real).
        axis : int
            Axis along which to compute the FFT.
        norm_scale : float
            Forward scale factor (typically dt for physical units).
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array
            FFT of input.

        """
        ...

    def ifft(
        self,
        x: Any,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: Any = None,
    ) -> Any:
        """
        Compute the inverse FFT.

        Parameters
        ----------
        x : array
            Input array (complex).
        axis : int
            Axis along which to compute the IFFT.
        norm_scale : float
            Forward scale factor (typically dt for physical units).
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array
            IFFT of input.

        """
        ...

    def rfft(
        self,
        x: Any,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: Any = None,
    ) -> Any:
        """
        Compute the real-to-complex FFT.

        Parameters
        ----------
        x : array
            Input array (real).
        axis : int
            Axis along which to compute the RFFT.
        norm_scale : float
            Forward scale factor (typically dt for physical units).
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array
            RFFT of input, containing only positive frequencies.

        """
        ...

    def irfft(
        self,
        x: Any,
        n: int | None = None,
        axis: int = -1,
        norm_scale: float = 1.0,
        out: Any = None,
    ) -> Any:
        """
        Compute the complex-to-real inverse FFT.

        Parameters
        ----------
        x : array
            Input array (complex, containing only positive frequencies).
        n : int, optional
            Length of the output array.
        axis : int
            Axis along which to compute the IRFFT.
        norm_scale : float
            Forward scale factor (typically dt for physical units).
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array
            IRFFT of input (real-valued).

        """
        ...

    def fftshift(self, x: Any, axes: int = -1) -> Any:
        """
        Shift zero-frequency component to center of spectrum.

        """
        ...

    def ifftshift(self, x: Any, axes: int = -1) -> Any:
        """
        Inverse of fftshift.

        """
        ...

    def next_fast_len(self, n: int) -> int:
        """
        Return the next fast FFT length >= n.

        """
        ...