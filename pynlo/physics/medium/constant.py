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
    g2_pol : float or None
        Polarity sign for chi2 (+1 or -1 for QPM).
    ctx : ComputeContext or None
        Compute context for array conversion. If provided, arrays
        are converted to backend format on initialization.

    """

    beta_comoving: Any
    alpha_comoving: Any | None = None
    gamma: float = 0.0
    r3: Any | None = None
    g2: Any | None = None
    g2_pol: float | None = None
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
            beta_comoving=self.beta_comoving,
            alpha_comoving=self.alpha_comoving,
            gamma=self.gamma,
            r3=self.r3,
            g2=self.g2,
            g2_pol=self.g2_pol,
        )