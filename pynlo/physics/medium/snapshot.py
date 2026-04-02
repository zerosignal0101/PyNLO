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
    beta_cm : array
        Propagation constants (in 1/cm) at each frequency.
    alpha_cm : array or None
        Loss coefficients (in 1/cm) at each frequency. None if no loss.
    gamma : float
        Nonlinear parameter (in 1/(W*m)).
    r3 : array or None
        Raman response in frequency domain (for Kerr+Raman effects).
        None if Raman is not included.

    """

    z: float
    beta_cm: Any
    alpha_cm: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None