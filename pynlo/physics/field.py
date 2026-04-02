# -*- coding: utf-8 -*-
"""
Field state representation for propagation.

"""
from __future__ import annotations

__all__ = ["FieldState", "from_pulse", "to_pulse"]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Any, Tuple

import numpy as np

from pynlo.physics.grid import Grid

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.light import Pulse


@dataclass
class FieldState:
    """
    Optical field state for propagation.

    The field representation is kept separate from the grid. All spectral
    amplitudes are stored internally in FFT order; conversion to/from
    monotonic order happens only at boundaries.

    Parameters
    ----------
    grid : Grid
        The frequency/time grid.
    a_v : ndarray of complex
        The root-power spectrum. Can be in either monotonic or FFT order.
        Internally stored in FFT order.
    n_comp : int, optional
        Number of components (1 for scalar, 2 for dual-polarization).
        Default is 1.
    labels : tuple of str, optional
        Labels for each component (e.g., ("x", "y") for polarizations).
    metadata : dict, optional
        Additional metadata about the state.

    """
    grid: Grid
    a_v: np.ndarray
    n_comp: int = 1
    labels: tuple[str, ...] | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Ensure a_v is in FFT order and has correct shape."""
        # Check if already a numpy/cupy array or convert
        if hasattr(self.a_v, '__array__') and hasattr(self.a_v, 'dtype'):
            # Already an array (numpy or cupy)
            if self.a_v.dtype != np.complex128:
                self.a_v = self.a_v.astype(np.complex128)
        else:
            # Convert to complex array
            self.a_v = np.asarray(self.a_v, dtype=np.complex128)

        # Determine if input is monotonic or FFT order
        # (Assume monotonic if user passes 1D for scalar)
        if self.a_v.ndim == 1 and self.n_comp == 1:
            # Convert to 2D and ensure FFT order
            self.a_v = self.a_v.reshape(1, -1)
            # Assume monotonic input, convert to FFT order
            self.a_v = self._to_fft_order(self.a_v)
        elif self.a_v.ndim == 2 and self.a_v.shape[0] == self.n_comp:
            # Assume monotonic input, convert to FFT order
            self.a_v = self._to_fft_order(self.a_v)
        elif self.a_v.ndim == 2 and self.a_v.shape[1] == self.n_comp:
            # Already in component-last format, transpose
            self.a_v = self.a_v.T
            self.a_v = self._to_fft_order(self.a_v)
        else:
            raise ValueError(f"Invalid shape for a_v: {self.a_v.shape}")

        # Validate shape
        expected_shape = (self.n_comp, self.grid.n)
        if self.a_v.shape != expected_shape:
            raise ValueError(f"Expected shape {expected_shape}, got {self.a_v.shape}")

    def _to_fft_order(self, a_v) -> np.ndarray:
        """Convert from monotonic to FFT order."""
        # Check if this is a CuPy array
        try:
            import cupy as cp
            if isinstance(a_v, cp.ndarray):
                return cp.fft.ifftshift(a_v, axes=-1)
        except ImportError:
            pass

        # Default to NumPy/mkl_fft
        from pynlo.utility import fft
        return fft.ifftshift(a_v, axis=-1)

    def _to_monotonic_order(self, a_v) -> np.ndarray:
        """Convert from FFT to monotonic order."""
        # Check if this is a CuPy array
        try:
            import cupy as cp
            if isinstance(a_v, cp.ndarray):
                return cp.fft.fftshift(a_v, axes=-1)
        except ImportError:
            pass

        # Default to NumPy/mkl_fft
        from pynlo.utility import fft
        return fft.fftshift(a_v, axis=-1)

    @property
    def a_v_monotonic(self) -> np.ndarray:
        """Return spectral amplitude in monotonic order (for external I/O)."""
        return self._to_monotonic_order(self.a_v)

    def to_time(self, ctx: ComputeContext) -> np.ndarray:
        """
        Convert spectral amplitude to time domain.

        Parameters
        ----------
        ctx : ComputeContext
            The compute context providing FFT backend.

        Returns
        -------
        ndarray of complex
            Time-domain envelope in monotonic order, shape (n_comp, n).

        """
        # a_v is in FFT order, convert to time domain
        a_t = ctx.fft.ifft(self.a_v, axis=-1, norm_scale=self.grid.dt)

        # Convert to monotonic order
        from pynlo.utility import fft
        return fft.fftshift(a_t, axis=-1)

    def copy(self) -> 'FieldState':
        """Create a copy of the field state without re-converting order."""
        # Create a new FieldState without going through __post_init__
        # to avoid double-conversion of FFT order
        new_state = object.__new__(FieldState)
        new_state.grid = self.grid
        new_state.a_v = self.a_v.copy()  # Already in FFT order
        new_state.n_comp = self.n_comp
        new_state.labels = self.labels
        new_state.metadata = self.metadata.copy()
        return new_state

    def normalize_energy(self, target_energy: float) -> None:
        """
        Normalize the pulse energy.

        Parameters
        ----------
        target_energy : float
            Target energy [J].

        """
        current_energy = np.sum(np.abs(self.a_v)**2) * self.grid.dv
        scale = (target_energy / current_energy)**0.5
        self.a_v *= scale

    @property
    def energy(self) -> float:
        """Calculate pulse energy [J]."""
        return np.sum(np.abs(self.a_v)**2) * self.grid.dv


def from_pulse(pulse) -> FieldState:
    """
    Create a FieldState from a Pulse object.

    Parameters
    ----------
    pulse : Pulse
        The pulse object.

    Returns
    -------
    FieldState
        A FieldState with the same spectral data.

    """
    grid = Grid.from_tfg(pulse)

    return FieldState(
        grid=grid,
        a_v=pulse.a_v,
        n_comp=1,
        metadata={"pulse": pulse},
    )


def to_pulse(state: FieldState) -> 'Pulse':
    """
    Create a Pulse object from a FieldState.

    Parameters
    ----------
    state : FieldState
        The field state.

    Returns
    -------
    Pulse
        A Pulse object with the same spectral data.

    """
    from pynlo.light import Pulse

    # Create new pulse with same grid parameters
    pulse = Pulse(
        n=state.grid.n,
        v_ref=state.grid.v_ref,
        dv=state.grid.dv,
        v0=state.grid.v0,
    )

    # Set spectral amplitude (Pulse handles layout internally)
    pulse.a_v = state.a_v_monotonic.squeeze()

    return pulse