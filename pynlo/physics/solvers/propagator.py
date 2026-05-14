# -*- coding: utf-8 -*-
"""
Main propagator for running propagation simulations.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Sequence
import numpy as np
import time

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid, FieldState
    from pynlo.physics.solvers.stepper_base import StepCache, StepResult
    from pynlo.physics.solvers.adaptive import AdaptiveController
    from pynlo.physics.solvers.rk4ip import RK4IPStepper
    from pynlo.physics.solvers.recorder import Recorder
    from pynlo.results import SimulationResult

from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.propagator")

# Forward reference to PropagationEquation
from typing import TYPE_CHECKING as _TYPE_CHECKING
if _TYPE_CHECKING:
    from pynlo.physics.equations.base import PropagationEquation


class Propagator:
    """
    Main propagator for running propagation simulations.
    """

    def __init__(self, enable_progress: bool = True):
        self.enable_progress = enable_progress

    def _estimate_step_size(
        self,
        state: FieldState,
        z: float,
        dz_guess: float,
        stepper: RK4IPStepper,
        controller: AdaptiveController,
        ctx: ComputeContext,
        n_iters: int = 10,
    ) -> float:
        """
        Iteratively estimate the optimal starting step size.
        """
        dz = dz_guess
        for _ in range(n_iters):
            result = stepper.step(state.a_v, z, dz, ctx, cache=None)
            error_ratio = (result.error / controller.tol) ** 0.25
            dz = dz / min(2.0, max(error_ratio, 0.5))
        return dz

    def run(
        self,
        initial_state: FieldState,
        z_grid: np.ndarray | Sequence[float],
        equation: "PropagationEquation",
        stepper: RK4IPStepper,
        controller: AdaptiveController,
        recorder: Recorder | None = None,
        callbacks: list[Callable] | None = None,
        ctx: ComputeContext | None = None,
        min_dz: float = 1e-15,
        max_dz: float = 1e9,
    ) -> SimulationResult:

        if ctx is None:
            from pynlo.backends import get_numpy_context
            ctx = get_numpy_context()

        # Start timing
        _run_start_time = time.monotonic()
        _log.info(f"=== PROPAGATION START ===")
        _log.info(f"  z_range: [{z_grid[0]:.4f}, {z_grid[-1]:.4f}] m, length={z_grid[-1] - z_grid[0]:.4f} m")
        _log.info(f"  n_records: {len(z_grid)}, tol: {controller.tol:.1e}")

        z_grid = np.asarray(z_grid)
        if len(z_grid) < 2:
            raise ValueError("z_grid must have at least 2 points")
        if not np.all(np.diff(z_grid) > 0):
            raise ValueError("z_grid must be monotonically increasing")

        # Check if medium has domain inversion boundaries (for poling/QPM)
        # and insert them into z_grid to ensure proper propagation
        if hasattr(equation.medium, 'z_invs') and equation.medium.z_invs is not None:
            z_invs = np.asarray(equation.medium.z_invs)
            # Only include inversions within the propagation range
            z_invs_in_range = z_invs[(z_invs > z_grid[0]) & (z_invs < z_grid[-1])]
            if z_invs_in_range.size > 0:
                z_grid = np.unique(np.concatenate([z_grid, z_invs_in_range]))
                z_grid = np.sort(z_grid)  # Ensure sorted after concat

        z_start = z_grid[0]
        z_end = z_grid[-1]
        n_records = len(z_grid)

        if recorder is not None:
            recorder.initialize(n_records, initial_state)
            recorder.record(z_start, initial_state, ctx)

        # Initialize workspace buffers for zero-allocation stepping
        stepper.init_workspace(ctx)

        _log.info(f"Workspace initialized, total={ctx.workspace.total_bytes() / 1e6:.1f} MB")
        _log.debug(f"Workspace: {ctx.workspace.summary()}")

        # Iteratively estimate initial step size
        initial_guess = min(10e-6, (z_end - z_start) / (n_records - 1))
        dz = self._estimate_step_size(initial_state, z_start, initial_guess, stepper, controller, ctx)
        dz = np.clip(dz, min_dz, max_dz)
        
        if self.enable_progress:
            print(f"Initial Step Size:\t{dz:.3g}m")

        # State variables
        z = z_start
        state = initial_state.copy()
        cache = None

        # Progress tracking
        last_progress = 0
        iteration_count = 0
        max_iterations = 1000000

        # Outer loop over consecutive recording stops
        for z_stop in z_grid[1:]:
            _log.info(f"--- Starting segment to z_stop={z_stop:.4f} m ---")

            # Inner loop connecting z to the target z_stop
            while z < z_stop * (1 - 1e-12):
                iteration_count += 1
                if iteration_count > max_iterations:
                    raise RuntimeError(f"Max iterations exceeded at z={z:.6f} m.")

                z_next = z + dz
                if z_next >= z_stop:
                    final_step = True
                    z_next = z_stop
                    dz_adaptive = dz      # Save adaptive step size value
                    dz_step = z_next - z  # Small boundary step to hit target
                else:
                    final_step = False
                    dz_step = dz
                    dz_adaptive = None

                # Perform IP Step
                result = stepper.step(state.a_v, z, dz_step, ctx, cache)

                # Check acceptability of the step
                accept, next_dz = controller.update(
                    dz_step, result.error, final_step=final_step, dz_adaptive=dz_adaptive
                )

                if not accept:
                    # Reject step: reduce step size and retry
                    dz = next_dz
                    cache = None
                    _log.debug(f"  REJECT z={z:.6f} dz={dz_step:.4e} error={result.error:.2e} new_dz={dz:.4e}")
                else:
                    # Accept step: advance states
                    z = z_next
                    state.a_v = result.a4
                    cache = result.cache
                    dz = next_dz
                    _log.debug(f"  ACCEPT z={z:.6f} dz={dz_step:.4e} error={result.error:.2e} next_dz={dz:.4e}")

                # Clip step
                dz = np.clip(dz, min_dz, max_dz)

            # Record at target stops
            if recorder is not None:
                recorder.record(z, state, ctx)
            if callbacks is not None:
                for cb in callbacks:
                    cb(z, state)

            # Progress updates
            if self.enable_progress:
                progress = 100 * (z - z_start) / (z_end - z_start)
                if progress - last_progress >= 5 or z >= z_end * (1 - 1e-12):
                    ws_info = ctx.workspace.summary() if ctx.workspace else "N/A"
                    _log.info(f"Progress: {progress:.1f}% (z={z:.4f}m, dz={dz:.4e}m) WS: {ws_info}")
                    last_progress = progress

        # Final summary
        _run_elapsed = time.monotonic() - _run_start_time
        _log.info(f"=== PROPAGATION COMPLETE ===")
        _log.info(f"  Final z: {z:.4f} m")
        _log.info(f"  Total steps: {iteration_count}")
        _log.info(f"  Total time: {_run_elapsed:.2f} s ({_run_elapsed/60:.1f} min)")
        _log.info(f"  Avg time/step: {_run_elapsed/iteration_count*1000:.2f} ms")

        if recorder is not None:
            return recorder.finalize()
        else:
            from pynlo.results import SimulationResult

            # Get initial and final states in monotonic order
            a_v_initial = ctx.array.to_host(initial_state.a_v_monotonic)
            a_v_final = ctx.array.to_host(state.a_v_monotonic)
            a_t_initial = ctx.array.to_host(initial_state.to_time(ctx))
            a_t_final = ctx.array.to_host(state.to_time(ctx))

            # Stack along first axis: (2, n_comp, n)
            a_v = np.stack([a_v_initial, a_v_final], axis=0)
            a_t = np.stack([a_t_initial, a_t_final], axis=0)

            return SimulationResult(
                z=np.array([z_start, z]),
                a_v=a_v,
                a_t=a_t,
                metadata={"equation": str(equation)},
            )