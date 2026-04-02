# -*- coding: utf-8 -*-
"""
Linear operator implementation for dispersion and loss.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext


class LinearOperatorImpl:
    """
    Implementation of linear operator for dispersion and loss.

    The linear operator represents the combined effect of:
    - Propagation constants (beta_cm)
    - Loss (alpha_cm)
    Expressed as kappa_cm = beta_cm + i*alpha_cm/2

    Parameters
    ----------
    kappa_cm : array
        Combined propagation constant (beta + i*alpha/2) in 1/cm.
        Should be in FFT order.
    ctx : ComputeContext
        Compute context.

    """

    def __init__(self, kappa_cm: Any, ctx: ComputeContext):
        self.kappa_cm = kappa_cm
        self.ctx = ctx

    def half_step(self, dz: float) -> Any:
        """
        Compute the linear half-step operator exp(-1j*kappa_cm*dz/2).

        Parameters
        ----------
        dz : float
            Step size in meters.

        Returns
        -------
        array
            The linear half-step operator (multiplicative factor).

        """
        # Convert dz from m to cm for kappa_cm units
        dz_cm = dz * 100.0
        return self.ctx.array.exp(-1j * self.kappa_cm * dz_cm / 2)

    def full_step(self, dz: float) -> Any:
        """
        Compute the linear full-step operator exp(-1j*kappa_cm*dz).

        Parameters
        ----------
        dz : float
            Step size in meters.

        Returns
        -------
        array
            The linear full-step operator.

        """
        # Convert dz from m to cm for kappa_cm units
        dz_cm = dz * 100.0
        return self.ctx.array.exp(-1j * self.kappa_cm * dz_cm)