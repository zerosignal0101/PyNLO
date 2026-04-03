# -*- coding: utf-8 -*-
"""
Constant (z-independent) medium profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pynlo.physics.medium.profile import MediumProfile
from pynlo.physics.medium.snapshot import MediumSnapshot


@dataclass
class ConstantMediumProfile(MediumProfile):
    """
    Medium with z-independent properties.

    Parameters
    ----------
    beta_cm : array
        Propagation constants (in 1/cm).
    alpha_cm : array or None
        Loss coefficients (in 1/cm).
    gamma : float
        Nonlinear parameter (in 1/(W*m)).
    r3 : array or None
        Raman response in frequency domain.
    g2 : array or None
        2nd-order nonlinear parameter (chi2).
    g2_pol : float or None
        Polarity sign for chi2 (+1 or -1 for QPM).

    """

    beta_cm: Any
    alpha_cm: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None
    g2: Any | None = None
    g2_pol: float | None = None

    def evaluate(self, z: float) -> MediumSnapshot:
        """
        Return medium snapshot (constant, independent of z).

        Parameters
        ----------
        z : float
            The z-position (ignored for constant medium).

        Returns
        -------
        MediumSnapshot
            Snapshot of medium properties.

        """
        return MediumSnapshot(
            z=z,
            beta_cm=self.beta_cm,
            alpha_cm=self.alpha_cm,
            gamma=self.gamma,
            r3=self.r3,
            g2=self.g2,
            g2_pol=self.g2_pol,
        )