# -*- coding: utf-8 -*-
"""
Scalar nonlinear Schrödinger equation (NLSE).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium import MediumProfile
    from pynlo.physics.effects.base import LinearOperator, NonlinearEffect


class ScalarNLSEquation:
    """
    Scalar nonlinear Schrödinger equation with optional Raman.

    Parameters
    ----------
    grid : Grid
        The frequency/time grid.
    medium : MediumProfile
        Medium properties (z-dependent).
    linear : LinearOperator
        Linear operator for dispersion and loss.
    nonlinear : NonlinearEffect
        Nonlinear effect (Kerr or Kerr+Raman).

    """

    def __init__(
        self,
        grid: Grid,
        medium: "MediumProfile",
        linear: "LinearOperator",
        nonlinear: "NonlinearEffect",
    ):
        self.grid = grid
        self.medium = medium
        self.linear = linear
        self.nonlinear = nonlinear

    @classmethod
    def from_fiber(
        cls,
        grid: Grid,
        beta_cm: Any,
        gamma: float = 0.0,
        alpha_cm: Any | None = None,
        r3: Any | None = None,
        ctx: ComputeContext | None = None,
    ) -> "ScalarNLSEquation":
        """
        Create ScalarNLSEquation from fiber parameters.

        Parameters
        ----------
        grid : Grid
            The frequency/time grid.
        beta_cm : array
            Propagation constants (in 1/cm) at each frequency.
            Should be in monotonic order (will be converted to FFT order).
        gamma : float, optional
            Nonlinear parameter (in 1/(W*m)). Default is 0.
        alpha_cm : array, optional
            Loss coefficients (in 1/cm). Default is None (no loss).
        r3 : array, optional
            Raman response in frequency domain. Default is None.
        ctx : ComputeContext, optional
            Compute context. Will create NumPy context if None.

        Returns
        -------
        ScalarNLSEquation
            The configured equation.

        """
        # Create context if not provided
        if ctx is None:
            from pynlo.backends import get_numpy_context
            ctx = get_numpy_context()

        # Convert arrays to backend format
        beta_cm = ctx.array.asarray(beta_cm)
        if alpha_cm is not None:
            alpha_cm = ctx.array.asarray(alpha_cm)
        if r3 is not None:
            r3 = ctx.array.asarray(r3)

        # Create combined kappa_cm = beta_cm + i*alpha_cm/2
        if alpha_cm is not None:
            kappa_cm = beta_cm + 1j * alpha_cm / 2
        else:
            kappa_cm = beta_cm

        # Convert to FFT order for internal use
        kappa_cm_fft = ctx.fft.ifftshift(kappa_cm)

        # Create linear operator
        from pynlo.physics.effects import LinearOperatorImpl
        linear = LinearOperatorImpl(kappa_cm_fft, ctx)

        # Create nonlinear effect
        if r3 is not None:
            r3_fft = ctx.fft.ifftshift(r3)
            from pynlo.physics.effects import ScalarKerrRamanEffect
            nonlinear = ScalarKerrRamanEffect(gamma, r3_fft)
        else:
            from pynlo.physics.effects import ScalarKerrEffect
            nonlinear = ScalarKerrEffect(gamma)

        # Create constant medium profile
        from pynlo.physics.medium import ConstantMediumProfile
        medium = ConstantMediumProfile(beta_cm, alpha_cm, gamma, r3)

        return cls(grid, medium, linear, nonlinear)