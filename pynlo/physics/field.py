# -*- coding: utf-8 -*-
"""
Field state representation for propagation.

"""
from __future__ import annotations

__all__ = [
    "FieldState",
    # Pulse factories
    "create_gaussian",
    "create_sech",
    "create_parabolic",
    "create_lorentzian",
    "create_cw",
]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Any, Tuple

import numpy as np
from scipy.constants import pi

from pynlo.physics.grid import Grid

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext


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
    ctx : ComputeContext, optional
        Compute context for backend array conversion. If provided, a_v
        will be converted to the backend array type.

    """
    grid: Grid
    a_v: np.ndarray
    n_comp: int = 1
    labels: tuple[str, ...] | None = None
    metadata: dict = field(default_factory=dict)
    ctx: "ComputeContext | None" = None

    def __post_init__(self):
        """Ensure a_v is in FFT order and has correct shape."""
        # Convert to backend array type if ctx is provided
        if self.ctx is not None:
            self.a_v = self.ctx.array.asarray(self.a_v)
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
        return np.fft.ifftshift(a_v, axes=-1)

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
        return np.fft.fftshift(a_v, axes=-1)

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
        return np.fft.fftshift(a_t, axes=-1)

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
        new_state.ctx = self.ctx  # Preserve compute context
        return new_state

    def normalize_energy(self, target_energy: float) -> None:
        """
        Normalize the pulse energy.

        Parameters
        ----------
        target_energy : float
            Target energy [J].

        """
        current_energy = np.sum(np.abs(self.a_v) ** 2) * self.grid.dv
        scale = (target_energy / current_energy) ** 0.5
        self.a_v *= scale

    @property
    def energy(self) -> float:
        """Calculate pulse energy [J]."""
        return np.sum(np.abs(self.a_v) ** 2) * self.grid.dv


# %% Pulse Factory Functions

def create_gaussian(
        n: int,
        v_center: float,
        bandwidth: float,
        v0: float,
        e_p: float,
        t_fwhm: float,
        ctx: ComputeContext,
        m: float = 1.0,
) -> FieldState:
    """
    Create a Gaussian or super-Gaussian pulse.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_center : float
        Center/reference frequency [Hz].
    bandwidth : float
        Total frequency bandwidth [Hz].
    v0 : float
        Comoving frame center frequency [Hz].
    e_p : float
        Pulse energy [J].
    t_fwhm : float
        Full width at half maximum of power envelope [s].
    ctx : ComputeContext
        Compute context for backend operations.
    m : float, optional
        Super-Gaussian order. Default is 1 (standard Gaussian).

    Returns
    -------
    FieldState
        A field state with the Gaussian pulse.

    """
    assert t_fwhm > 0, "Pulse width must be greater than 0."

    grid = Grid.create(n, v_center=v_center, bandwidth=bandwidth, v_comoving=v0)

    # Create pulse in time domain using super-Gaussian profile
    # Gaussian: P(t) = exp(-4*ln(2)*(t/t_fwhm)^2), so FWHM = t_fwhm
    p_t = np.exp(-4 * np.log(2) * ((grid.t_grid / t_fwhm) ** 2) ** m)
    phi_t = 2 * pi * (v0 - grid.v_ref) * grid.t_grid
    a_t = np.sqrt(p_t) * np.exp(1j * phi_t)

    # Normalize to target energy
    energy = np.sum(p_t) * grid.dt
    scale = np.sqrt(e_p / energy)
    a_t *= scale

    # Convert to frequency domain
    a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt

    return FieldState(grid=grid, a_v=a_v, n_comp=1, ctx=ctx)


def create_sech(
        n: int,
        v_center: float,
        bandwidth: float,
        v0: float,
        e_p: float,
        t_fwhm: float,
        ctx: ComputeContext,
) -> FieldState:
    """
    Create a hyperbolic secant pulse.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_center : float
        Center/reference frequency [Hz].
    bandwidth : float
        Total frequency bandwidth [Hz].
    v0 : float
        Comoving frame center frequency [Hz].
    e_p : float
        Pulse energy [J].
    t_fwhm : float
        Full width at half maximum of power envelope [s].
    ctx : ComputeContext
        Compute context for backend operations.

    Returns
    -------
    FieldState
        A field state with the sech pulse.

    """
    assert t_fwhm > 0, "Pulse width must be greater than 0."

    grid = Grid.create(n, v_center=v_center, bandwidth=bandwidth, v_comoving=v0)

    # Hyperbolic secant parameter: sech^2(t/t0) has FWHM = 2*acosh(sqrt(2))*t0
    t0 = t_fwhm / (2 * np.arccosh(2 ** 0.5))
    p_t = (1 / np.cosh(grid.t_grid / t0)) ** 2
    phi_t = 2 * pi * (v0 - grid.v_ref) * grid.t_grid
    a_t = np.sqrt(p_t) * np.exp(1j * phi_t)

    # Normalize to target energy
    energy = np.sum(p_t) * grid.dt
    scale = np.sqrt(e_p / energy)
    a_t *= scale

    # Convert to frequency domain
    a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt

    return FieldState(grid=grid, a_v=a_v, n_comp=1, ctx=ctx)


def create_parabolic(
        n: int,
        v_center: float,
        bandwidth: float,
        v0: float,
        e_p: float,
        t_fwhm: float,
        ctx: ComputeContext,
) -> FieldState:
    """
    Create a parabolic pulse.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_center : float
        Center/reference frequency [Hz].
    bandwidth : float
        Total frequency bandwidth [Hz].
    v0 : float
        Comoving frame center frequency [Hz].
    e_p : float
        Pulse energy [J].
    t_fwhm : float
        Full width at half maximum of power envelope [s].
    ctx : ComputeContext
        Compute context for backend operations.

    Returns
    -------
    FieldState
        A field state with the parabolic pulse.

    """
    assert t_fwhm > 0, "Pulse width must be greater than 0."

    grid = Grid.create(n, v_center=v_center, bandwidth=bandwidth, v_comoving=v0)

    # Parabolic profile: 1 - (2t/t_fwhm)^2 for |t| < t_fwhm/2
    p_t = 1 - 2 * (grid.t_grid / t_fwhm) ** 2
    p_t[p_t < 0] = 0
    phi_t = 2 * pi * (v0 - grid.v_ref) * grid.t_grid
    a_t = np.sqrt(p_t) * np.exp(1j * phi_t)

    # Normalize to target energy
    energy = np.sum(p_t) * grid.dt
    scale = np.sqrt(e_p / energy)
    a_t *= scale

    # Convert to frequency domain
    a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt

    return FieldState(grid=grid, a_v=a_v, n_comp=1, ctx=ctx)


def create_lorentzian(
        n: int,
        v_center: float,
        bandwidth: float,
        v0: float,
        e_p: float,
        t_fwhm: float,
        ctx: ComputeContext
) -> FieldState:
    """
    Create a squared Lorentzian pulse.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_center : float
        Center/reference frequency [Hz].
    bandwidth : float
        Total frequency bandwidth [Hz].
    v0 : float
        Comoving frame center frequency [Hz].
    e_p : float
        Pulse energy [J].
    t_fwhm : float
        Full width at half maximum of power envelope [s].
    ctx : ComputeContext
        Compute context for backend operations.

    Returns
    -------
    FieldState
        A field state with the Lorentzian pulse.

    """
    assert t_fwhm > 0, "Pulse width must be greater than 0."

    grid = Grid.create(n, v_center=v_center, bandwidth=bandwidth, v_comoving=v0)

    # Squared Lorentzian: (1/(1 + 4(2^0.5-1)(t/t_fwhm)^2))^-2
    p_t = 1 / (1 + 4 * (2 ** 0.5 - 1) * (grid.t_grid / t_fwhm) ** 2) ** 2
    phi_t = 2 * pi * (v0 - grid.v_ref) * grid.t_grid
    a_t = np.sqrt(p_t) * np.exp(1j * phi_t)

    # Normalize to target energy
    energy = np.sum(p_t) * grid.dt
    scale = np.sqrt(e_p / energy)
    a_t *= scale

    # Convert to frequency domain
    a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt

    return FieldState(grid=grid, a_v=a_v, n_comp=1, ctx=ctx)


def create_cw(
        n: int,
        v_center: float,
        bandwidth: float,
        v0: float,
        p_avg: float,
        ctx: ComputeContext
) -> FieldState:
    """
    Create a continuous wave (CW) field.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_center : float
        Center/reference frequency [Hz].
    bandwidth : float
        Total frequency bandwidth [Hz].
    v0 : float
        Target CW frequency [Hz].
    p_avg : float
        Average power [W].
    ctx : ComputeContext
        Compute context for backend operations.

    Returns
    -------
    FieldState
        A field state with the CW field.

    """
    grid = Grid.create(n, v_center=v_center, bandwidth=bandwidth, v_comoving=v0)

    # CW is a constant amplitude in time domain
    p_t = np.ones_like(grid.t_grid)
    phi_t = 2 * pi * (v0 - grid.v_ref) * grid.t_grid
    a_t = np.sqrt(p_t) * np.exp(1j * phi_t)

    # Energy = p_avg * t_window
    t_window = grid.n * grid.dt
    e_p = p_avg * t_window
    scale = np.sqrt(e_p / np.sum(p_t * grid.dt))
    a_t *= scale

    # Convert to frequency domain
    a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt

    return FieldState(grid=grid, a_v=a_v, n_comp=1, ctx=ctx)
