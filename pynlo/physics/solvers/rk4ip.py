# -*- coding: utf-8 -*-
"""
ERK4(3)-IP Runge-Kutta stepper for interaction picture method.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynlo.physics.solvers.stepper_base import StepCache, StepResult

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid

# Forward reference to PropagationEquation
from typing import TYPE_CHECKING as _TYPE_CHECKING
if _TYPE_CHECKING:
    from pynlo.physics.equations.base import PropagationEquation


class RK4IPStepper:
    """
    ERK4(3)-IP Runge-Kutta stepper for interaction picture propagation.

    This stepper implements the 4th-order interaction picture Runge-Kutta
    scheme with embedded 3rd-order method for error estimation, as described
    in Balac and Mahé [1]_.

    Parameters
    ----------
    equation : PropagationEquation
        The propagation equation to solve.

    References
    ----------
    .. [1] S. Balac and F. Mahé, "Embedded Runge–Kutta scheme for
        step-size control in the interaction picture method," Computer
        Physics Communications, Volume 184, Issue 4, 2013, Pages 1211-1219
        https://doi.org/10.1016/j.cpc.2012.12.020

    """

    def __init__(self, equation: "PropagationEquation"):
        self.equation = equation
        self._linear_half_step_cache = None
        self._cached_dz = None

    def _linear_half_step(self, dz: float, ctx: ComputeContext) -> Any:
        """
        Get or compute the linear half-step operator exp(-1j*kappa*dz/2).

        Parameters
        ----------
        dz : float
            Step size.
        ctx : ComputeContext
            Compute context.

        Returns
        -------
        array
            Linear half-step operator (multiplicative in frequency domain).

        """
        # Cache for efficiency when step size doesn't change
        if self._linear_half_step_cache is not None and self._cached_dz == dz:
            return self._linear_half_step_cache

        # Compute linear half-step operator
        u_half = self.equation.linear.half_step(dz)

        self._linear_half_step_cache = u_half
        self._cached_dz = dz
        return u_half

    def step(
        self,
        a_v: Any,
        z: float,
        dz: float,
        ctx: ComputeContext,
        cache: StepCache | None = None,
    ) -> StepResult:
        """
        Perform one ERK4(3)-IP step.

        Parameters
        ----------
        a_v : array
            Input field in FFT order.
        z : float
            Starting z-position.
        dz : float
            Step size.
        ctx : ComputeContext
            Compute context.
        cache : StepCache, optional
            Cache from previous step for continuity.

        Returns
        -------
        StepResult
            The step result with 4th and 3rd order estimates, error, and new cache.

        """
        #---- k1: Linear half-step
        u_half = self._linear_half_step(dz, ctx)
        ai = u_half * a_v  # Into interaction picture

        # Get medium snapshot at starting position
        snapshot_start = self.equation.medium.evaluate(z)

        # Use cached k5 if available (continuous step)
        # BUT: check if g2_pol changed due to domain crossing
        if cache is not None and cache.k5 is not None:
            # Check if g2_pol changed between previous z_end and current z
            if cache.snapshot_end is not None and hasattr(cache.snapshot_end, 'g2_pol'):
                if cache.snapshot_end.g2_pol != snapshot_start.g2_pol:
                    # Domain inversion crossed between steps - invalidate cache
                    cache = None
            else:
                cache = None

        if cache is not None and cache.k5 is not None:
            k5 = cache.k5  # N(a_v) from previous step, in lab frame
        else:
            k5 = self.equation.nonlinear.evaluate(
                a_v, snapshot_start, self.equation.grid, ctx
            )  # N(a_v) in lab frame
        # Transform to interaction picture: ki1 = ip_v * N(a_v)
        ki1 = u_half * k5

        #---- k2: First half step
        z_half = z + dz / 2
        snapshot_half = self.equation.medium.evaluate(z_half)

        ai2 = self._rk1(ai, ki1, dz / 2, ctx)
        ki2 = self.equation.nonlinear.evaluate(ai2, snapshot_half, self.equation.grid, ctx)

        #---- k3: Second half step
        ai3 = self._rk1(ai, ki2, dz / 2, ctx)
        ki3 = self.equation.nonlinear.evaluate(ai3, snapshot_half, self.equation.grid, ctx)

        #---- k4: Full step
        z_end = z + dz
        snapshot_end = self.equation.medium.evaluate(z_end)

        # Update linear operator at new position if z-dependent
        u_half_end = self._linear_half_step(dz, ctx)

        ai4 = self._rk1(ai, ki3, dz, ctx)
        a4 = u_half_end * ai4  # Out of interaction picture

        k4 = self.equation.nonlinear.evaluate(a4, snapshot_end, self.equation.grid, ctx)

        #---- RK4: 4th order result
        b_i = self._rk4_bi(ai, ki1, ki2, ki3, dz, ctx)
        b = u_half_end * b_i  # Out of interaction picture
        a_RK4 = self._rk4_final(b, k4, dz, ctx)

        #---- k5: Nonlinear action on 4th order result
        k5 = self.equation.nonlinear.evaluate(a_RK4, snapshot_end, self.equation.grid, ctx)

        #---- RK3: 3rd order result
        a_RK3 = self._rk3(b, k4, k5, dz, ctx)

        #---- Estimate error
        error = ctx.array.l2_error(a_RK4, a_RK3)
        error_scalar = ctx.array.scalar_to_python(error)

        #---- Create new cache
        new_cache = StepCache(k5=k5, z_end=z_end, snapshot_end=snapshot_end)

        return StepResult(a4=a_RK4, a3=a_RK3, error=error_scalar, cache=new_cache)

    @staticmethod
    def _rk1(ai: Any, ki: Any, dz: float, ctx: ComputeContext) -> Any:
        """1st-order Runge-Kutta step: ai -> ai + dz*ki."""
        return ai + dz * ki

    @staticmethod
    def _rk4_bi(ai: Any, ki1: Any, ki2: Any, ki3: Any, dz: float, ctx: ComputeContext) -> Any:
        """Compute b_i for RK4: bi = ai + dz/6 * (k1 + 2*(k2 + k3))."""
        return ai + (dz / 6.0) * (ki1 + 2.0 * (ki2 + ki3))

    @staticmethod
    def _rk4_final(b: Any, k4: Any, dz: float, ctx: ComputeContext) -> Any:
        """Final RK4 result: a4 = b + dz/6 * k4."""
        return b + (dz / 6.0) * k4

    @staticmethod
    def _rk3(b: Any, k4: Any, k5: Any, dz: float, ctx: ComputeContext) -> Any:
        """3rd-order result: a3 = b + dz/30 * (2*k4 + 3*k5)."""
        return b + (dz / 30.0) * (2.0 * k4 + 3.0 * k5)