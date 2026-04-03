# -*- coding: utf-8 -*-
"""
Z-dependent medium profiles for poling and other z-varying properties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pynlo.physics.medium.profile import MediumProfile
from pynlo.physics.medium.snapshot import MediumSnapshot


@dataclass
class PoledMediumProfile(MediumProfile):
    """
    Medium with quasi-phase-matching (QPM) poling.

    The poling alternates the sign of g2 at each domain boundary,
    creating effective phase matching for nonlinear processes.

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
    z_invs : array
        Positions of domain inversion boundaries.
    default_pol : float
        Default polarity sign (+1 or -1) before first inversion.

    """

    beta_cm: Any
    alpha_cm: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None
    g2: Any | None = None
    z_invs: Any | None = None
    default_pol: float = 1.0

    def evaluate(self, z: float) -> MediumSnapshot:
        """
        Return medium snapshot with poling at given z-position.

        Parameters
        ----------
        z : float
            The z-position (in meters).

        Returns
        -------
        MediumSnapshot
            Snapshot of medium properties.

        """
        # Determine polarity based on number of inversions passed
        if self.z_invs is not None:
            n_inversions = np.sum(z > self.z_invs)
            g2_pol = self.default_pol if n_inversions % 2 == 0 else -self.default_pol
        else:
            g2_pol = self.default_pol

        return MediumSnapshot(
            z=z,
            beta_cm=self.beta_cm,
            alpha_cm=self.alpha_cm,
            gamma=self.gamma,
            r3=self.r3,
            g2=self.g2,
            g2_pol=g2_pol,
        )