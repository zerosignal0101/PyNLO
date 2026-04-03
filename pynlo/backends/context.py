# -*- coding: utf-8 -*-
"""
Compute context and workspace management.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from typing import Tuple

from pynlo.backends.base import ArrayBackend, FFTBackend


@dataclass
class WorkspaceManager:
    """
    Manager for pre-allocated workspace buffers.

    This reduces memory allocation overhead in tight loops like
    ERK4(3)-IP propagation by reusing buffers.

    """

    array_backend: ArrayBackend
    dtype: type
    shape: tuple[int, ...] | None = None
    _buffers: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str, shape: tuple[int, ...] | None = None) -> 'Any':
        """
        Get or create a workspace buffer.

        Parameters
        ----------
        name : str
            Buffer name for identification.
        shape : tuple of int, optional
            Required shape if not set at initialization.

        Returns
        -------
        array
            A zero-filled buffer of the specified shape and dtype.

        """
        key = (name, shape) if shape else name

        if key not in self._buffers:
            if shape is None and self.shape is None:
                raise ValueError("Shape must be specified either at init or in get()")
            buffer_shape = shape if shape else self.shape
            self._buffers[key] = self.array_backend.zeros(buffer_shape, self.dtype)

        return self._buffers[key]

    def clear(self) -> None:
        """Clear all buffers."""
        self._buffers.clear()


@dataclass
class ComputeContext:
    """
    Unified compute context for array and FFT operations.

    This context bundles together the array backend, FFT backend, device
    information, and workspace management into a single object that can
    be passed throughout the propagation code.

    Parameters
    ----------
    array : ArrayBackend
        The array backend (NumPy or CuPy).
    fft : FFTBackend
        The FFT backend (MKL FFT or CuPy FFT).
    device : str, optional
        Device identifier ("cpu" or "cuda"). Default is "cpu".
    complex_dtype : type, optional
        Complex data type for arrays. Default is np.complex128.
    real_dtype : type, optional
        Real data type for arrays. Default is np.float64.
    workspace : WorkspaceManager, optional
        Pre-configured workspace manager. Default creates a new one.

    """

    array: ArrayBackend
    fft: FFTBackend
    device: str = "cpu"
    complex_dtype: type = np.complex128
    real_dtype: type = float
    workspace: WorkspaceManager | None = None

    def __post_init__(self):
        if self.workspace is None:
            self.workspace = WorkspaceManager(self.array, self.complex_dtype)

    @classmethod
    def create_numpy(
        cls,
        complex_dtype: type = np.complex128,
        real_dtype: type = float,
    ) -> 'ComputeContext':
        """Create a NumPy (CPU) compute context."""
        from pynlo.backends.numpy_backend import NumPyArrayBackend, MKLFFTBackend

        array = NumPyArrayBackend()
        fft = MKLFFTBackend()

        return cls(
            array=array,
            fft=fft,
            device="cpu",
            complex_dtype=complex_dtype,
            real_dtype=real_dtype,
        )

    @classmethod
    def create_cupy(
        cls,
        complex_dtype: type = np.complex128,
        real_dtype: type = float,
    ) -> 'ComputeContext':
        """Create a CuPy (GPU) compute context."""
        from pynlo.backends.cupy_backend import CuPyArrayBackend, CuPyFFTBackend

        array = CuPyArrayBackend()
        fft = CuPyFFTBackend()

        return cls(
            array=array,
            fft=fft,
            device="cuda",
            complex_dtype=complex_dtype,
            real_dtype=real_dtype,
        )


def get_numpy_context(**kwargs) -> ComputeContext:
    """Convenience function to create a NumPy compute context."""
    return ComputeContext.create_numpy(**kwargs)


def get_cupy_context(**kwargs) -> ComputeContext:
    """Convenience function to create a CuPy compute context."""
    return ComputeContext.create_cupy(**kwargs)