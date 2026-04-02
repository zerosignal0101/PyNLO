# -*- coding: utf-8 -*-
"""
Backend implementations for PyNLO.

This module provides pluggable backends for different array and FFT
implementations, enabling CPU (NumPy/MKL) and GPU (CuPy) computation.

"""

__all__ = [
    # Base protocols
    "ArrayBackend",
    "FFTBackend",
    # Context
    "ComputeContext",
    "WorkspaceManager",
    "get_numpy_context",
    "get_cupy_context",
    # NumPy backend
    "NumPyArrayBackend",
    "MKLFFTBackend",
    # CuPy backend
    "CuPyArrayBackend",
    "CuPyFFTBackend",
]

from pynlo.backends.base import ArrayBackend, FFTBackend
from pynlo.backends.context import (
    ComputeContext,
    WorkspaceManager,
    get_numpy_context,
    get_cupy_context,
)
from pynlo.backends.numpy_backend import NumPyArrayBackend, MKLFFTBackend
from pynlo.backends.cupy_backend import CuPyArrayBackend, CuPyFFTBackend