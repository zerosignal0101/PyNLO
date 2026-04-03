# -*- coding: utf-8 -*-
"""
Medium snapshot data class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MediumSnapshot:
    """
    Snapshot of medium properties at a specific z-position.

    This contains all medium parameters needed for evaluating the
    propagation equation at a given point.

    Parameters
    ----------
    z : float
        The z-position of this snapshot (in meters).
    beta_comoving : array
        Propagation constants in comoving frame (in 1/m) at each frequency.
    alpha_comoving : array or None
        Loss coefficients in comoving frame (in 1/m) at each frequency. None if no loss.
    gamma : float
        Nonlinear parameter (in 1/(W*m)).
    r3 : array or None
        Raman response in frequency domain (for Kerr+Raman effects).
        None if Raman is not included.
    g2 : array or None
        2nd-order nonlinear parameter (chi2) for SHG/SFG/DFG processes.
        None if chi2 is not included.
    g2_pol : float or None
        Polarity sign for chi2. +1 or -1 for quasi-phase matching.
        None means no poling (constant sign).

    """

    z: float
    beta_comoving: Any
    alpha_comoving: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None
    g2: Any | None = None
    g2_pol: float | None = None
    # Cached FFT-order versions for performance
    gamma_fft: Any = None
    r3_fft: Any = None