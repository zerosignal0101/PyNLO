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
        beta_comoving: Any,
        gamma: float = 0.0,
        alpha_comoving: Any | None = None,
        r3: Any | None = None,
        ctx: ComputeContext | None = None,
    ) -> "ScalarNLSEquation":
        """
        Create ScalarNLSEquation from fiber parameters.

        Parameters
        ----------
        grid : Grid
            The frequency/time grid.
        beta_comoving : array
            Propagation constants in comoving frame (in 1/m) at each frequency.
            Should be in monotonic order (will be converted to FFT order).
            This should already include the comoving frame transformation:
            beta_comoving = beta - beta1 * w_grid where beta1 is the group velocity
            at the reference frequency.
        gamma : float or array, optional
            Nonlinear parameter (in 1/(W*m)). Default is 0.
            If an array, should be the same length as grid.v_grid.
        alpha_comoving : array, optional
            Loss coefficients in comoving frame (in 1/m). Default is None (no loss).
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
        beta_comoving = ctx.array.asarray(beta_comoving)
        if alpha_comoving is not None:
            alpha_comoving = ctx.array.asarray(alpha_comoving)
        if r3 is not None:
            r3 = ctx.array.asarray(r3)

        # Create combined kappa_comoving = beta_comoving - i*alpha_comoving/2
        # The wave equation is dA/dz = (-alpha/2 + i*beta) * A = i*(beta - i*alpha/2)*A
        # So kappa should be beta - i*alpha/2 for correct loss behavior
        if alpha_comoving is not None:
            kappa_comoving = beta_comoving - 1j * alpha_comoving / 2
        else:
            kappa_comoving = beta_comoving

        # Convert to FFT order for internal use
        kappa_comoving_fft = ctx.fft.ifftshift(kappa_comoving)

        # Convert gamma to FFT order if it's an array
        # (for pointwise application in frequency domain)
        gamma_array = ctx.array.asarray(gamma)
        if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
            # gamma is an array - convert to FFT order
            gamma_fft = ctx.fft.ifftshift(gamma_array)
        else:
            # gamma is a scalar - no conversion needed
            gamma_fft = gamma_array

        # Create linear operator
        from pynlo.physics.effects import LinearOperatorImpl
        linear = LinearOperatorImpl(kappa_comoving_fft, ctx)

        # Create nonlinear effect
        if r3 is not None:
            # Check if r3 is already in rfft domain (n//2+1 points)
            # This is the case when using chi3.raman directly
            r3_array = ctx.array.asarray(r3)
            if r3_array.shape[-1] == grid.n // 2 + 1:
                # r3 is already in rfft domain, no shift needed
                r3_fft = r3_array
            else:
                # r3 is in full grid size, convert to FFT order
                r3_fft = ctx.fft.ifftshift(r3_array)
            from pynlo.physics.effects import ScalarKerrRamanEffect
            nonlinear = ScalarKerrRamanEffect(gamma_fft, r3_fft)
        else:
            from pynlo.physics.effects import ScalarKerrEffect
            nonlinear = ScalarKerrEffect(gamma_fft)

        # Create constant medium profile
        # Note: use original gamma (monotonic) for the profile
        from pynlo.physics.medium import ConstantMediumProfile
        medium = ConstantMediumProfile(beta_comoving, alpha_comoving, gamma, r3, ctx=ctx)

        return cls(grid, medium, linear, nonlinear)