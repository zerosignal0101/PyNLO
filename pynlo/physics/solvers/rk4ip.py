# -*- coding: utf-8 -*-
"""
ERK4(3)-IP Runge-Kutta stepper for interaction picture method.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynlo.physics.solvers.stepper_base import StepCache, StepResult
from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.stepper")

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid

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
        self._workspace_initialized = False
        self._n_comp = None

    def init_workspace(self, ctx: ComputeContext) -> None:
        """
        Pre-allocate all workspace buffers for the stepper and its nonlinear effect.

        Must be called before the first step() call. Allocates buffers once
        so that step() performs zero temporary array allocations.
        """
        grid = self.equation.grid
        from pynlo.physics.effects.manakov import ManakovKerrEffect, ManakovKerrRamanEffect
        n_comp = 2 if isinstance(self.equation.nonlinear, (ManakovKerrEffect, ManakovKerrRamanEffect)) else 1
        self._n_comp = n_comp  # Store for use in _step_workspace
        shape = (n_comp, grid.n)

        ws = ctx.workspace
        _log.info(f"INIT WORKSPACE: n_comp={n_comp}, grid.n={grid.n}, shape={shape}")

        # Stepper-level complex buffers
        for name in ["step.ai", "step.ai_next", "step.ki",
                      "step.k4", "step.k5", "step.b",
                      "step.a_RK4", "step.a_RK3", "step.scratch"]:
            ws.get(name, shape=shape, dtype=ctx.complex_dtype)
        # Real buffer for error computation scratch (must be complex for l2_error out=)
        ws.get("step.error_scratch", shape=shape, dtype=ctx.complex_dtype)

        # Let the nonlinear effect initialize its own workspace
        if hasattr(self.equation.nonlinear, 'init_workspace'):
            _log.info(f"  Init nonlinear workspace for {type(self.equation.nonlinear).__name__}")
            self.equation.nonlinear.init_workspace(grid, ctx)

        ws_total_mb = ws.total_bytes() / 1e6
        _log.info(f"  Total workspace after init: {ws_total_mb:.1f} MB, buffers={len(ws)}")
        _log.debug(f"  Workspace summary: {ws.summary()}")

        self._workspace_initialized = True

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
        """
        xp = ctx.array.xp
        u_half = self._linear_half_step(dz, ctx)
        snapshot_start = self.equation.medium.evaluate(z)

        if self._workspace_initialized:
            return self._step_workspace(a_v, z, dz, ctx, cache, u_half, snapshot_start, xp)
        else:
            raise RuntimeError("Workspace has not been initialized.")

    def _step_workspace(
        self,
        a_v: Any,
        z: float,
        dz: float,
        ctx: ComputeContext,
        cache: StepCache | None,
        u_half: Any,
        snapshot_start: Any,
        xp: Any,
    ) -> StepResult:
        """ERK4(3)-IP step using pre-allocated workspace buffers (v2: incremental bi)."""
        ws = ctx.workspace
        grid = self.equation.grid
        equation = self.equation

        # Get workspace buffers
        ai_shape = (self._n_comp, grid.n)
        ai = ws.get("step.ai", shape=ai_shape)           # interaction picture field
        ai_next = ws.get("step.ai_next", shape=ai_shape) # RK sub-step results (ai2, ai3, ai4)
        ki = ws.get("step.ki", shape=ai_shape)           # current nonlinear action (reused for ki1..ki3)
        k4_buf = ws.get("step.k4", shape=ai_shape)       # k4 nonlinear action
        k5_buf = ws.get("step.k5", shape=ai_shape)       # k5 nonlinear action
        b_buf = ws.get("step.b", shape=ai_shape)         # bi accumulator, then b
        a_RK4 = ws.get("step.a_RK4", shape=ai_shape)     # 4th order result
        a_RK3 = ws.get("step.a_RK3", shape=ai_shape)     # 3rd order result
        scratch = ws.get("step.scratch", shape=ai_shape) # general scratch
        error_scratch = ws.get("step.error_scratch", shape=ai_shape)

        _log.debug(f"STEP z={z:.4f} dz={dz:.4e} WS={ws.summary()}")

        #---- Transform to interaction picture: ai = u_half * a_v
        xp.multiply(u_half, a_v, out=ai)

        #---- k5 (cached or computed)
        if cache is not None and cache.k5 is not None:
            ctx.array.copyto(k5_buf, cache.k5)
        else:
            equation.nonlinear.evaluate(a_v, snapshot_start, grid, ctx, out=k5_buf)

        #---- ki1 = u_half * k5 → ki buffer
        xp.multiply(u_half, k5_buf, out=ki)

        # Start bi accumulation: b_buf = ki1
        ctx.array.copyto(b_buf, ki)

        #---- k2: First half step
        z_half = z + dz / 2
        snapshot_half = equation.medium.evaluate(z_half)

        # ai2 = ai + (dz/2) * ki1
        self._rk1_inplace(ai, ki, dz / 2, xp, out=ai_next)
        # ki2 = N(ai2)
        equation.nonlinear.evaluate(ai_next, snapshot_half, grid, ctx, out=ki)

        # Accumulate bi: b_buf += 2 * ki2
        xp.multiply(ki, 2.0, out=scratch)
        xp.add(b_buf, scratch, out=b_buf)

        #---- k3: Second half step
        # ai3 = ai + (dz/2) * ki2
        self._rk1_inplace(ai, ki, dz / 2, xp, out=ai_next)
        # ki3 = N(ai3)
        equation.nonlinear.evaluate(ai_next, snapshot_half, grid, ctx, out=ki)

        # Accumulate bi: b_buf += 2 * ki3
        xp.multiply(ki, 2.0, out=scratch)
        xp.add(b_buf, scratch, out=b_buf)

        # Finalize bi: b_buf = ai + (dz/6) * b_buf
        xp.multiply(b_buf, dz / 6.0, out=b_buf)
        xp.add(ai, b_buf, out=b_buf)  # b_buf is now bi

        #---- k4: Full step
        z_end = z + dz
        snapshot_end = equation.medium.evaluate(z_end)
        u_half_end = self._linear_half_step(dz, ctx)

        # ai4 = ai + dz * ki3
        self._rk1_inplace(ai, ki, dz, xp, out=ai_next)
        # a4 = u_half_end * ai4  (out of interaction picture)
        xp.multiply(u_half_end, ai_next, out=scratch)
        # k4 = N(a4)
        equation.nonlinear.evaluate(scratch, snapshot_end, grid, ctx, out=k4_buf)

        #---- b = u_half_end * bi  (out of interaction picture)
        xp.multiply(u_half_end, b_buf, out=b_buf)  # b_buf is now b

        #---- a_RK4 = b + (dz/6) * k4
        xp.multiply(k4_buf, dz / 6.0, out=scratch)
        xp.add(b_buf, scratch, out=a_RK4)

        #---- k5 = N(a_RK4)
        equation.nonlinear.evaluate(a_RK4, snapshot_end, grid, ctx, out=k5_buf)

        #---- a_RK3 = b + (dz/30) * (2*k4 + 3*k5)
        xp.multiply(k4_buf, 2.0, out=scratch)
        xp.multiply(k5_buf, 3.0, out=ai_next)                   # reuse ai_next as temp
        xp.add(scratch, ai_next, out=scratch)                    # scratch = 2*k4 + 3*k5
        xp.multiply(scratch, dz / 30.0, out=scratch)
        xp.add(b_buf, scratch, out=a_RK3)

        #---- Estimate error
        error = ctx.array.l2_error(a_RK4, a_RK3, scratch=error_scratch)
        error_scalar = ctx.array.scalar_to_python(error)

        _log.debug(f"  STEP RESULT z={z:.4f} dz={dz:.4e} error={error_scalar:.2e}")

        #---- Create new cache (k5_buf is already in workspace, copy for the cache)
        k5_copy_size_mb = k5_buf.nbytes / 1e6
        _log.debug(f"  CACHE COPY: k5_buf={k5_copy_size_mb:.1f}MB, WS before copy: {ws.summary()}")
        new_cache = StepCache(k5=k5_buf.copy(), z_end=z_end, snapshot_end=snapshot_end)
        _log.debug(f"  CACHE COPY done, WS after copy: {ws.summary()}")

        a4_copy_size_mb = a_RK4.nbytes / 1e6
        a3_copy_size_mb = a_RK3.nbytes / 1e6
        _log.debug(f"  RESULT COPY: a_RK4={a4_copy_size_mb:.1f}MB, a_RK3={a3_copy_size_mb:.1f}MB, WS after copy: {ws.summary()}")

        return StepResult(a4=a_RK4.copy(), a3=a_RK3.copy(), error=error_scalar, cache=new_cache)

    @staticmethod
    def _rk1_inplace(ai: Any, ki: Any, dz: float, xp, out: Any) -> Any:
        """1st-order Runge-Kutta step into pre-allocated buffer: out = ai + dz*ki."""
        xp.multiply(ki, dz, out=out)
        xp.add(ai, out, out=out)
        return out
