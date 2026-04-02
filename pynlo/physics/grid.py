# -*- coding: utf-8 -*-
"""
Grid definitions for frequency and time domains.

"""

__all__ = ["Grid"]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any, Tuple


@dataclass(frozen=True)
class Grid:
    """
    Immutable grid definition for time and frequency domains.

    All arrays are in monotonic order for user-facing APIs.
    Internal solvers will use FFT order, with conversion at boundaries.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_grid : ndarray of float
        Frequency grid in monotonic order [Hz].
    t_grid : ndarray of float
        Time grid in monotonic order [s].
    dv : float
        Frequency grid step size [Hz].
    dt : float
        Time grid step size [s].
    v_ref : float
        Reference frequency (central frequency) [Hz].
    v0 : float
        Comoving-frame reference frequency [Hz].
    v0_idx : int
        Array index of the comoving frame reference frequency.

    """
    n: int
    v_grid: np.ndarray
    t_grid: np.ndarray
    dv: float
    dt: float
    v_ref: float
    v0: float
    v0_idx: int

    @classmethod
    def from_tfg(cls, tfg) -> 'Grid':
        """Create Grid from existing TFGrid object."""
        return cls(
            n=tfg.n,
            v_grid=tfg.v_grid.copy(),
            t_grid=tfg.t_grid.copy(),
            dv=tfg.dv,
            dt=tfg.dt,
            v_ref=tfg.v_ref,
            v0=tfg.v0,
            v0_idx=tfg.v0_idx,
        )

    @classmethod
    def create(
        cls,
        n: int,
        v_min: float,
        v_max: float,
        v0: float | None = None,
        alias: int = 1,
    ) -> 'Grid':
        """
        Create a grid from frequency range specification.

        Parameters
        ----------
        n : int
            Number of grid points.
        v_min : float
            Minimum frequency [Hz].
        v_max : float
            Maximum frequency [Hz].
        v0 : float, optional
            Comoving-frame reference frequency. Default is center frequency.
        alias : int, optional
            Number of harmonics supported for real-valued time domain.
            Default is 1.

        Returns
        -------
        Grid
            A new Grid instance.

        """
        from pynlo.utility import TFGrid

        tfg = TFGrid.FromFreqRange(n, v_min, v_max, alias=alias)

        if v0 is None:
            v0 = tfg.v_grid[tfg.n // 2]

        # Find v0 index
        v0_idx = np.argmin(np.abs(tfg.v_grid - v0))

        return cls(
            n=tfg.n,
            v_grid=tfg.v_grid.copy(),
            t_grid=tfg.t_grid.copy(),
            dv=tfg.dv,
            dt=tfg.dt,
            v_ref=tfg.v_ref,
            v0=v0,
            v0_idx=v0_idx,
        )