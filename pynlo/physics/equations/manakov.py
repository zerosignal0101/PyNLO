# -*- coding: utf-8 -*-
"""
Manakov equation for dual-polarization pulse propagation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium import MediumProfile
    from pynlo.physics.effects.base import LinearOperator, NonlinearEffect


class ManakovEquation:
    """
    Manakov equation for weakly birefringent fibers.

    The Manakov equation describes the statistical average of pulse propagation
    in fibers with random birefringence. It includes cross-phase modulation (XPM)
    between orthogonal polarizations and the Manakov factor of 8/9.

    Parameters
    ----------
    grid : Grid
        The frequency/time grid.
    medium : MediumProfile
        Medium properties (z-dependent).
    linear : LinearOperator
        Linear operator for dispersion and loss.
    nonlinear : NonlinearEffect
        Nonlinear effect (Manakov Kerr or Manakov Kerr+Raman).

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
        manakov_factor: float = 8/9,
        ctx: ComputeContext | None = None,
    ) -> "ManakovEquation":
        """
        Create ManakovEquation from fiber parameters.

        Parameters
        ----------
        grid : Grid
            The frequency/time grid.
        beta_cm : array
            Propagation constants in comoving frame (in 1/m) at each frequency.
            Should be in monotonic order (will be converted to FFT order).
        gamma : float or array, optional
            Nonlinear parameter (in 1/(W*m)). Default is 0.
            If an array, should be the same length as grid.v_grid.
        alpha_cm : array, optional
            Loss coefficients (in 1/m). Default is None (no loss).
        r3 : array, optional
            Raman response in frequency domain. Default is None.
        manakov_factor : float, optional
            The Manakov factor for random birefringence. Default is 8/9.
        ctx : ComputeContext, optional
            Compute context. Will create NumPy context if None.

        Returns
        -------
        ManakovEquation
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

        # Apply Manakov factor to gamma
        manakov_gamma = gamma * manakov_factor

        # Convert gamma to FFT order if it's an array
        gamma_array = ctx.array.asarray(manakov_gamma)
        if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
            # gamma is an array - convert to FFT order
            gamma_fft = ctx.fft.ifftshift(gamma_array)
        else:
            # gamma is a scalar - no conversion needed
            gamma_fft = gamma_array

        # Create linear operator (reshape for broadcasting with 2 polarizations)
        from pynlo.physics.effects import LinearOperatorImpl
        linear = LinearOperatorImpl(kappa_cm_fft, ctx)

        # Create nonlinear effect
        if r3 is not None:
            # Check if r3 is already in rfft domain (n//2+1 points)
            r3_array = ctx.array.asarray(r3)
            if r3_array.shape[-1] == grid.n // 2 + 1:
                # r3 is already in rfft domain, no shift needed
                r3_fft = r3_array
            else:
                # r3 is in full grid size, convert to FFT order
                r3_fft = ctx.fft.ifftshift(r3_array)
            from pynlo.physics.effects import ManakovKerrRamanEffect
            nonlinear = ManakovKerrRamanEffect(gamma_fft, r3_fft)
        else:
            from pynlo.physics.effects import ManakovKerrEffect
            nonlinear = ManakovKerrEffect(gamma_fft)

        # Create constant medium profile
        # Note: use original gamma (monotonic) for the profile
        from pynlo.physics.medium import ConstantMediumProfile
        medium = ConstantMediumProfile(beta_cm, alpha_cm, manakov_gamma, r3)

        return cls(grid, medium, linear, nonlinear)