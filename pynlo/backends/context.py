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
from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.workspace")


@dataclass
class WorkspaceManager:
    """
    Manager for pre-allocated workspace buffers.

    This reduces memory allocation overhead in tight loops like
    ERK4(3)-IP propagation by reusing buffers.

    """

    array_backend: ArrayBackend
    default_dtype: type
    _buffers: dict[tuple, Any] = field(default_factory=dict)

    def get(self, name: str, shape: tuple[int, ...] | None = None, dtype: type | None = None) -> 'Any':
        """
        Get or create a workspace buffer.

        Parameters
        ----------
        name : str
            Buffer name for identification.
        shape : tuple of int, optional
            Required shape for the buffer.
        dtype : type, optional
            Data type. Defaults to default_dtype.

        Returns
        -------
        array
            A zero-filled buffer of the specified shape and dtype.

        """
        if shape is None:
            raise ValueError("Shape must be specified in get()")
        dt = dtype if dtype is not None else self.default_dtype
        key = (name, shape, dt)

        if key not in self._buffers:
            arr = self.array_backend.zeros(shape, dt)
            self._buffers[key] = arr
            size_mb = arr.nbytes / 1e6
            _log.debug(f"WS ALLOC: {name} shape={shape} dtype={dt} -> {size_mb:.2f} MB")
        else:
            _log.debug(f"WS REUSE: {name} shape={shape} dtype={dt}")

        return self._buffers[key]

    def clear(self) -> None:
        """Clear all buffers."""
        n = len(self._buffers)
        self._buffers.clear()
        _log.debug(f"WS CLEAR: cleared {n} buffers")

    def __len__(self) -> int:
        return len(self._buffers)

    def total_bytes(self) -> int:
        """Get total bytes used by all buffers."""
        return sum(arr.nbytes for arr in self._buffers.values())

    def summary(self) -> str:
        """Get a summary string of all buffers."""
        if not self._buffers:
            return "empty"

        total_mb = self.total_bytes() / 1e6
        by_name: dict[str, float] = {}
        for key, arr in self._buffers.items():
            name, _, _ = key
            by_name[name] = by_name.get(name, 0.0) + arr.nbytes / 1e6

        parts = [f"{name}={size:.1f}MB" for name, size in sorted(by_name.items())]
        return f"total={total_mb:.1f}MB ({', '.join(parts)})"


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