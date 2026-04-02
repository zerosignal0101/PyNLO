# -*- coding: utf-8 -*-
"""
Main propagator for running propagation simulations.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid, FieldState
    from pynlo.physics.solvers.stepper_base import StepCache, StepResult
    from pynlo.physics.solvers.adaptive import AdaptiveController
    from pynlo.physics.solvers.rk4ip import RK4IPStepper
    from pynlo.physics.solvers.recorder import Recorder
    from pynlo.results import SimulationResult

# Forward reference to PropagationEquation
from typing import TYPE_CHECKING as _TYPE_CHECKING
if _TYPE_CHECKING:
    from pynlo.physics.equations.base import PropagationEquation


class Propagator:
    """
    Main propagator for running propagation simulations.

    This orchestrates the adaptive stepping, recording, and callback
    invocation for a propagation simulation.

    Parameters
    ----------
    enable_progress : bool, optional
        Whether to print progress updates. Default is True.

    """

    def __init__(self, enable_progress: bool = True):
        self.enable_progress = enable_progress

    def run(
        self,
        initial_state: FieldState,
        z_grid: Any,
        equation: "PropagationEquation",
        stepper: RK4IPStepper,
        controller: AdaptiveController,
        recorder: Recorder | None = None,
        callbacks: list[Callable] | None = None,
        ctx: ComputeContext | None = None,
        min_dz: float = 1e-15,
        max_dz: float = 1e9,
    ) -> SimulationResult:
        """
        Run the propagation simulation.

        Parameters
        ----------
        initial_state : FieldState
            Initial field state.
        z_grid : array_like
            Target z-positions for recording and final position.
        equation : PropagationEquation
            The propagation equation to solve.
        stepper : RK4IPStepper
            The RK4IP stepper.
        controller : AdaptiveController
            The adaptive step-size controller.
        recorder : Recorder, optional
            Recorder for storing simulation results.
        callbacks : list of callable, optional
            Callback functions invoked at each record point.
        ctx : ComputeContext, optional
            Compute context (will be created if None).
        min_dz : float, optional
            Minimum allowed step size. Default is 1e-15.
        max_dz : float, optional
            Maximum allowed step size. Default is 1e9.

        Returns
        -------
        SimulationResult
            The simulation results.

        """
        import numpy as np

        # Create context if not provided
        if ctx is None:
            from pynlo.backends import get_numpy_context
            ctx = get_numpy_context()

        # Initialize
        z_grid = np.asarray(z_grid)
        if len(z_grid) < 2:
            raise ValueError("z_grid must have at least 2 points")

        z_start = z_grid[0]
        z_end = z_grid[-1]
        n_records = len(z_grid)

        # Initialize recorder
        if recorder is not None:
            recorder.initialize(n_records, equation.grid)
            # Record initial state
            recorder.record(z_start, initial_state, ctx)

        # Set initial step size
        dz = (z_end - z_start) / (n_records - 1)
        dz = np.clip(dz, min_dz, max_dz)

        # State variables
        z = z_start
        state = initial_state.copy()
        cache = None

        # Record indices
        record_idx = 1  # Skip first point (already recorded)

        # Progress tracking
        last_progress = 0
        iteration_count = 0
        max_iterations = 100000  # Safety limit to prevent infinite loops

        # Main propagation loop
        while z < z_end * (1 - 1e-12):
            iteration_count += 1
            if iteration_count > max_iterations:
                raise RuntimeError(
                    f"Maximum iterations exceeded at z={z:.6f} m. "
                    f"Step size stuck at dz={dz:.3e}. Check error tolerance."
                )
            # Check if we're approaching a record point
            next_record_z = z_grid[record_idx] if record_idx < n_records else z_end
            remaining_distance = next_record_z - z

            # Final step to record point or end
            if remaining_distance <= dz or z + dz >= next_record_z:
                # Take final step to exactly reach record point
                dz_step = min(remaining_distance, z_end - z)
                final_step = True

                # Perform step
                result = stepper.step(state.a_v, z, dz_step, ctx, cache)
                z += dz_step
                state.a_v = result.a4

                # Record if at record point
                if record_idx < n_records and abs(z - z_grid[record_idx]) < 1e-12:
                    if recorder is not None:
                        recorder.record(z, state, ctx)

                    # Invoke callbacks
                    if callbacks is not None:
                        for cb in callbacks:
                            cb(z, state)

                    record_idx += 1

                # Update step size
                _, dz = controller.update(dz, result.error, final_step=True)
                cache = None  # Reset cache after record point

            else:
                # Regular adaptive step
                final_step = False

                # Perform step
                result = stepper.step(state.a_v, z, dz, ctx, cache)
                error = result.error

                # Diagnostic: print if error is large or step is being rejected
                if error > 1e-3:
                    print(f"  [DIAG] Large error at z={z:.6f} m: error={error:.3e}, dz={dz:.3e}")

                # Check if step was accepted
                accept, dz_next = controller.update(dz, error, final_step=False)

                if not accept:
                    print(f"  [DIAG] Step rejected at z={z:.6f} m: error={error:.3e} > tol, retrying with dz={dz_next:.3e}")
                    cache = None  # Reset cache on rejection
                    dz = dz_next  # IMPORTANT: update step size after rejection!
                else:
                    # Step accepted
                    z += dz
                    state.a_v = result.a4
                    cache = result.cache
                    dz = dz_next

                # Ensure step size is within bounds
                dz = np.clip(dz, min_dz, max_dz)

            # Check for minimum step size
            if dz < min_dz:
                raise RuntimeError(
                    f"Minimum step size reached at z={z:.3e} m. "
                    f"Specified error tolerance may be too strict."
                )

            # Progress updates
            if self.enable_progress:
                progress = 100 * (z - z_start) / (z_end - z_start)
                if progress - last_progress >= 5 or z >= z_end * (1 - 1e-12):
                    print(f"Progress: {progress:.1f}% (z = {z:.4f} m, dz = {dz:.4e} m)")
                    last_progress = progress

        # Finalize recording
        if recorder is not None:
            return recorder.finalize()
        else:
            from pynlo.results import SimulationResult
            return SimulationResult(
                z=np.array([z_start, z]),
                a_v=None,
                a_t=None,
                metadata={"equation": str(equation)},
            )