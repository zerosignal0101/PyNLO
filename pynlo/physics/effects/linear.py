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
    - Propagation constants in comoving frame (beta_comoving)
    - Loss (alpha_comoving)
    Expressed as kappa_comoving = beta_comoving + i*alpha_comoving/2

    Parameters
    ----------
    kappa_comoving_fft : array
        Combined propagation constant (beta + i*alpha/2) in comoving frame (in 1/m).
        Should be in FFT order.
    ctx : ComputeContext
        Compute context.

    """

    def __init__(self, kappa_comoving_fft: Any, ctx: ComputeContext):
        self.kappa_comoving_fft = ctx.array.asarray(kappa_comoving_fft)
        self.ctx = ctx

    def half_step(self, dz: float) -> Any:
        """
        Compute the linear half-step operator exp(-1j*kappa_comoving*dz/2).

        Parameters
        ----------
        dz : float
            Step size in meters.

        Returns
        -------
        array
            The linear half-step operator (multiplicative factor).

        """
        # kappa_comoving is in 1/m, dz is in m, so no conversion needed
        return self.ctx.array.exp(-1j * self.kappa_comoving_fft * dz / 2)

    def full_step(self, dz: float) -> Any:
        """
        Compute the linear full-step operator exp(-1j*kappa_comoving*dz).

        Parameters
        ----------
        dz : float
            Step size in meters.

        Returns
        -------
        array
            The linear full-step operator.

        """
        # kappa_comoving is in 1/m, dz is in m, so no conversion needed
        return self.ctx.array.exp(-1j * self.kappa_comoving_fft * dz)