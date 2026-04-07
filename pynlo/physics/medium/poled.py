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
    beta_comoving : array
        Propagation constants in comoving frame (in 1/m).
    alpha_comoving : array or None
        Loss coefficients in comoving frame (in 1/m).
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
    ctx : ComputeContext or None
        Compute context for array conversion. If provided, arrays
        are converted to backend format on initialization.

    """

    beta_comoving: Any
    alpha_comoving: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None
    g2: Any | None = None
    z_invs: Any | None = None
    default_pol: float = 1.0
    ctx: Any = None

    def __post_init__(self):
        if self.ctx is not None:
            self.beta_comoving = self.ctx.array.asarray(self.beta_comoving)
            if self.alpha_comoving is not None:
                self.alpha_comoving = self.ctx.array.asarray(self.alpha_comoving)
            if self.gamma is not None and hasattr(self.gamma, '__iter__'):
                self.gamma = self.ctx.array.asarray(self.gamma)
            if self.r3 is not None:
                self.r3 = self.ctx.array.asarray(self.r3)
            if self.g2 is not None:
                self.g2 = self.ctx.array.asarray(self.g2)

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
        # NOTE: The poling convention here is:
        #   - Even number of inversions (n_inversions % 2 == 0) → g2_pol = -1 (negative)
        #   - Odd number of inversions (n_inversions % 2 == 1) → g2_pol = +1 (positive)
        # This matches CDFredrick's bisect_right convention where bisect_right returns 0
        # (meaning "inversion not passed yet") for z less than the first inversion boundary.
        if self.z_invs is not None:
            n_inversions = np.sum(z > self.z_invs)
            g2_pol = -self.default_pol if n_inversions % 2 == 0 else self.default_pol
        else:
            g2_pol = self.default_pol

        return MediumSnapshot(
            z=z,
            beta_comoving=self.beta_comoving,
            alpha_comoving=self.alpha_comoving,
            gamma=self.gamma,
            r3=self.r3,
            g2=self.g2,
            g2_pol=g2_pol,
        )