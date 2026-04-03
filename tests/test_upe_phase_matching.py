# -*- coding: utf-8 -*-
"""
Phase-matching comparison test between old and new UPE frameworks.

This test verifies that the new UPE implementation correctly reproduces
the phase-matching behavior of the old UPE model for SHG (second-harmonic
generation) processes.
"""

import numpy as np
from scipy.constants import pi, c
import pynlo

# Old framework imports
from pynlo import utility as ut

# New framework imports
from pynlo.physics import Grid, FieldState
from pynlo.physics.equations import UPEEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.physics.medium import PoledMediumProfile
from pynlo.physics.effects import LinearOperatorImpl
from pynlo.physics.effects.upe import UPENonlinearEffect
from pynlo.backends import get_numpy_context


def run_phase_matching_comparison():
    """Run both frameworks with phase-matching parameters."""

    # ====================================================================
    # PARAMETERS (from phase-matching.py example)
    # ====================================================================
    n_points = 4
    v_min = 100e12  # 100 THz
    v_max = 400e12  # 400 THz

    v0 = 200e12     # 200 THz
    p_avg = 100e-3  # 100 mW

    print("=" * 70)
    print("PHASE-MATCHING COMPARISON TEST")
    print("=" * 70)
    print(f"\nCW parameters:")
    print(f"  n_points = {n_points}")
    print(f"  v_min = {v_min:.3e} Hz")
    print(f"  v_max = {v_max:.3e} Hz")
    print(f"  v0 = {v0:.3e} Hz")
    print(f"  p_avg = {p_avg:.3e} W")

    # Create old-style CW pulse
    pulse = pynlo.light.Pulse.CW(n_points, v_min, v_max, v0, p_avg, alias=2)

    # Index of the fundamental
    idx_fn = pulse.v0_idx
    # Index of the second harmonic
    idx_sh = np.abs(pulse.v_grid - 2*pulse.v0).argmin()

    # ====================================================================
    # MODE PARAMETERS
    # ====================================================================
    a_eff = 1e-6 * 1e-6  # 1 um**2

    # Phase Coefficient
    n_n = [0]*4
    n_n[0] = 2.14
    n_n[1] = .275 * 1e-15  # fs
    n_n[2] = -2.33 * 1e-15**2  # fs**2
    n_n[3] = 25.6 * 1e-15**3  # fs**3
    n = ut.taylor_series(pulse.v0, n_n)(pulse.v_grid)
    beta = n * 2*pi*pulse.v_grid/c

    # 2nd-order nonlinearity
    d_eff = 27e-12  # 27 pm / V
    chi2_eff = 2 * d_eff
    g2 = ut.chi2.g2_shg(pulse.v0, pulse.v_grid, n, a_eff, chi2_eff)

    # Length Scale
    delta_beta = beta[idx_sh] - 2*beta[idx_fn]
    L_C = pi/delta_beta  # coherence length
    print(f"\nCoherence Length = {L_C:.3e} m")

    # ====================================================================
    # OLD FRAMEWORK - QUASI-PHASE MATCHED
    # ====================================================================
    print("\n" + "=" * 70)
    print("OLD FRAMEWORK - QUASI-PHASE MATCHED")
    print("=" * 70)

    length = L_C*3  # ~25 um
    z_invs, domains, poled = ut.chi2.domain_inversions(length, delta_beta)

    mode_qpm = pynlo.medium.Mode(pulse.v_grid, beta, g2=g2, g2_inv=z_invs)
    model_qpm = pynlo.model.UPE(pulse, mode_qpm)

    # Estimate step size
    local_error = 1e-5
    dz = model_qpm.estimate_step_size(local_error=local_error)
    print(f"\nDebug - Step analysis:")
    print(f"  local_error = {local_error}")
    print(f"  length = {length:.6e} m")
    print(f"  Old dz = {dz:.6e} m")
    print(f"  Old estimated steps = {length/dz:.1f}")
    print(f"  pulse.n = {pulse.v_grid.size}, pulse.dt = {pulse.dt:.6e} s")
    print(f"  pulse.t_window = {pulse.t_window:.6e} s")

    res_qpm_old = model_qpm.simulate(
        length, dz=dz, local_error=local_error, n_records=100)

    # ====================================================================
    # OLD FRAMEWORK - PHASE MISMATCHED
    # ====================================================================
    print("\n" + "=" * 70)
    print("OLD FRAMEWORK - PHASE MISMATCHED")
    print("=" * 70)

    mode_pmm = pynlo.medium.Mode(pulse.v_grid, beta, g2=g2)
    model_pmm = pynlo.model.UPE(pulse, mode_pmm)

    res_pmm_old = model_pmm.simulate(
        length, dz=dz, local_error=local_error, n_records=100)

    # ====================================================================
    # NEW FRAMEWORK - QUASI-PHASE MATCHED
    # ====================================================================
    print("\n" + "=" * 70)
    print("NEW FRAMEWORK - QUASI-PHASE MATCHED")
    print("=" * 70)

    ctx = get_numpy_context()

    # Create grid that matches pulse
    # Note: the old pulse uses alias=2, so its v_grid is different
    # We need to use the same v_grid
    grid = Grid(
        n=pulse.v_grid.size,
        v_grid=pulse.v_grid,
        t_grid=pulse.t_grid,
        dv=pulse.dv,
        dt=pulse.dt,
        v_ref=pulse.v_ref,
        v0=v0,
        v0_idx=pulse.v0_idx,
    )

    print(f"Grid v_grid size: {grid.n}")
    print(f"Grid v_min: {grid.v_grid[0]:.3e}, v_max: {grid.v_grid[-1]:.3e}")
    print(f"Fundamental idx: {idx_fn}, SH idx: {idx_sh}")

    # Compute beta1 at v0 for comoving frame transformation
    dw = 2*pi * pulse.dv
    def fdd(f, dx, idx):
        if idx == f.size - 1:
            return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
        if idx == 0:
            return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
        return (f[idx+1] - f[idx-1]) / (2*dx)

    beta1_v0 = fdd(beta, dw, pulse.v0_idx)

    # Comoving frame transformation
    w_grid_new = 2*pi*grid.v_grid
    beta_cm = beta - beta1_v0 * w_grid_new

    # Create poled medium profile
    medium_qpm = PoledMediumProfile(
        beta_cm=beta_cm,
        alpha_cm=None,
        gamma=0.0,  # No chi3 for pure chi2 test
        r3=None,
        g2=g2,
        z_invs=z_invs,
        default_pol=1.0,
    )

    # Create linear operator
    kappa_cm_fft = ctx.fft.ifftshift(beta_cm)
    linear_qpm = LinearOperatorImpl(kappa_cm_fft, ctx)

    # Create nonlinear effect (chi2 only, no chi3)
    nonlinear_qpm = UPENonlinearEffect(
        gamma=0.0,  # No SPM/XPM
        g2=g2,
        g2_pol=1.0,  # Will be overridden by medium evaluate
        r3=None,
    )

    # Create UPE equation
    equation_qpm = UPEEquation(grid, medium_qpm, linear_qpm, nonlinear_qpm)

    # Create initial state from old pulse
    # Note: old pulse stores a_v in MONOTONIC order (not FFT order)
    # FieldState.__post_init__ will convert it to FFT order internally
    a_v_init = pulse.a_v.copy()
    print(f"DEBUG: a_v_init = {a_v_init}")
    print(f"DEBUG: np.abs(a_v_init)**2 = {np.abs(a_v_init)**2}")
    print(f"DEBUG: pulse.dv = {pulse.dv}, pulse.t_window = {pulse.t_window}")
    print(f"DEBUG: Power = {np.abs(a_v_init)**2 * pulse.dv / pulse.t_window}")

    initial_state_qpm = FieldState(grid=grid, a_v=a_v_init, n_comp=1)

    # Set up propagator
    z_grid = np.linspace(0, length, 100)
    stepper = RK4IPStepper(equation_qpm)
    controller = AdaptiveController(tol=local_error)
    recorder = SpectralRecorder()
    propagator = Propagator(enable_progress=True)

    # Debug: print what the old model estimates for step size
    print(f"\nDebug - Old model estimated dz: {dz:.6e} m")
    print(f"Debug: L_C = {L_C:.6e} m, length = {length:.6e} m")
    print(f"Debug: length/L_C = {length/L_C:.1f} coherence lengths")

    # NOTE: SpectralRecorder stores results in MONOTONIC order (via state.a_v_monotonic),
    # NOT FFT order. So we use the same indices as the old framework.
    # For v_grid = [100, 200, 300, 400] THz:
    #   idx_fn = 1 (200 THz fundamental)
    #   idx_sh = 3 (400 THz second harmonic)

    # Debug: Test a single step with the old model's dz to see error
    print(f"\nDebug - Testing single step with dz = {dz:.6e} m")

    # Debug the nonlinear evaluate directly
    snapshot = equation_qpm.medium.evaluate(0)
    print(f"Debug snapshot - g2: {snapshot.g2}, g2_pol: {snapshot.g2_pol}")
    nonlinear_debug = nonlinear_qpm.evaluate(initial_state_qpm.a_v, snapshot, grid, ctx)

    # Debug: Check the OLD framework results directly
    print(f"\nDebug - Old framework QPM results:")
    print(f"  z range: {res_qpm_old.z[0]:.6e} to {res_qpm_old.z[-1]:.6e}")
    print(f"  Number of z points: {len(res_qpm_old.z)}")
    print(f"  SH power at z=0 (idx_sh={idx_sh}): {np.abs(res_qpm_old.a_v[0, idx_sh])**2 * pulse.dv/pulse.t_window/p_avg:.6e}")
    print(f"  SH power at z=end: {np.abs(res_qpm_old.a_v[-1, idx_sh])**2 * pulse.dv/pulse.t_window/p_avg:.6e}")
    print(f"  Fund power at z=end: {np.abs(res_qpm_old.a_v[-1, idx_fn])**2 * pulse.dv/pulse.t_window/p_avg:.6e}")

    # Check if there's any SHG in the old framework
    if np.abs(res_qpm_old.a_v[-1, idx_sh])**2 * pulse.dv/pulse.t_window/p_avg > 1e-10:
        print(f"  ✓ Old framework shows SHG")
    else:
        print(f"  ✗ Old framework shows NO significant SHG!")

    test_result = stepper.step(initial_state_qpm.a_v, 0, dz, ctx, cache=None)
    print(f"Debug - Step error with dz={dz:.6e}: {test_result.error:.6e}")
    print(f"Debug - a_RK4[idx_fn={idx_fn}] = {np.abs(test_result.a4[0, idx_fn]):.6e}")
    print(f"Debug - a_RK3[idx_fn={idx_fn}] = {np.abs(test_result.a3[0, idx_fn]):.6e}")
    print(f"Debug - a_RK4[idx_sh={idx_sh}] = {np.abs(test_result.a4[0, idx_sh]):.6e}")
    print(f"Debug - a_RK3[idx_sh={idx_sh}] = {np.abs(test_result.a3[0, idx_sh]):.6e}")

    # Also check the nonlinear term directly
    print(f"\nDebug - g2 values (at fundamental idx={idx_fn}): {g2[idx_fn]:.6e}")
    print(f"Debug - g2 values (at SH idx={idx_sh}): {g2[idx_sh]:.6e}")

    result_qpm = propagator.run(
        initial_state=initial_state_qpm,
        z_grid=z_grid,
        equation=equation_qpm,
        stepper=stepper,
        controller=controller,
        recorder=recorder,
        ctx=ctx,
    )

    # Debug: check initial and final field
    # NOTE: result.a_v is in MONOTONIC order (from SpectralRecorder via state.a_v_monotonic)
    # For v_grid = [100, 200, 300, 400] THz:
    #   idx_fn = 1 (200 THz fundamental)
    #   idx_sh = 3 (400 THz second harmonic)
    # Note: initial_state_qpm.a_v is in FFT order, so use a_v_monotonic for consistent indexing

    print(f"\nDebug - Initial state (at z=0):")
    print(f"  Initial field at idx {idx_fn} (fund): {np.abs(initial_state_qpm.a_v_monotonic[0, idx_fn]):.6e}")
    print(f"  Initial field at idx {idx_sh} (SH): {np.abs(initial_state_qpm.a_v_monotonic[0, idx_sh]):.6e}")
    print(f"  Initial field shape: {initial_state_qpm.a_v.shape}")

    print(f"\nDebug - Final state (at z={result_qpm.z[-1]:.6e} m):")
    print(f"  Final field at idx {idx_fn} (fund): {np.abs(result_qpm.a_v[-1, idx_fn]):.6e}")
    print(f"  Final field at idx {idx_sh} (SH): {np.abs(result_qpm.a_v[-1, idx_sh]):.6e}")

    print(f"\nNew QPM simulation complete!")
    print(f"  z points: {len(result_qpm.z)}")
    t_window = grid.n * grid.dt
    print(f"  Final SH power: {np.abs(result_qpm.a_v[-1, idx_sh])**2 * grid.dv/t_window/p_avg:.6e}")

    # ====================================================================
    # COMPARISON
    # ====================================================================
    print("\n" + "=" * 70)
    print("COMPARISON - QUASI-PHASE MATCHED")
    print("=" * 70)

    t_window = grid.n * grid.dt

    # Compare absolute SH power at fundamental and SH indices
    # NOTE: Both OLD and NEW frameworks return results in MONOTONIC order
    old_fund_power = np.abs(res_qpm_old.a_v[-1, idx_fn])**2 * pulse.dv/pulse.t_window
    new_fund_power = np.abs(result_qpm.a_v[-1, idx_fn])**2 * grid.dv/t_window
    print(f"\nFundamental (absolute power):")
    print(f"  Old (monotonic idx {idx_fn}): {old_fund_power:.6e} W")
    print(f"  New (monotonic idx {idx_fn}): {new_fund_power:.6e} W")
    print(f"  Ratio: {new_fund_power/old_fund_power:.6f}")

    old_sh_power = np.abs(res_qpm_old.a_v[-1, idx_sh])**2 * pulse.dv/pulse.t_window
    new_sh_power = np.abs(result_qpm.a_v[-1, idx_sh])**2 * grid.dv/t_window
    print(f"\nSecond Harmonic (absolute power):")
    print(f"  Old (monotonic idx {idx_sh}): {old_sh_power:.6e} W")
    print(f"  New (monotonic idx {idx_sh}): {new_sh_power:.6e} W")
    print(f"  Ratio: {new_sh_power/old_sh_power:.6f}")

    # Use same L2 comparison method as supercontinuum test:
    # Compare entire spectral amplitude at each z, not just single frequency component
    from scipy.interpolate import interp1d

    # Interpolate old results to match new z grid
    old_a_v_interp = np.zeros_like(result_qpm.a_v)
    for i in range(grid.n):
        old_a_v_interp[:, i] = interp1d(res_qpm_old.z, np.abs(res_qpm_old.a_v[:, i])**2,
                                          kind='linear', fill_value='extrapolate')(result_qpm.z)

    # Initial state comparison
    print(f"\nInitial state:")
    initial_diff = np.abs(res_qpm_old.a_v[0] - result_qpm.a_v[0])
    print(f"  Max difference: {np.max(initial_diff):.3e}")
    print(f"  Relative L2: {np.sqrt(np.sum(initial_diff**2)) / np.sqrt(np.sum(np.abs(res_qpm_old.a_v[0])**2)):.3e}")

    # Propagation L2 relative (excluding initial)
    l2_diff_prop = np.sqrt(np.sum(np.abs(res_qpm_old.a_v[1:] - result_qpm.a_v[1:])**2))
    l2_norm_prop = np.sqrt(np.sum(np.abs(res_qpm_old.a_v[1:])**2))
    l2_rel_prop = l2_diff_prop / l2_norm_prop if l2_norm_prop > 0 else 0

    print(f"\nPropagation L2 relative (entire spectrum): {l2_rel_prop:.6e}")

    # Debug: Check z-grid alignment
    print(f"\nDebug - z-grid comparison:")
    print(f"  Old z[0:5]: {res_qpm_old.z[0:5]}")
    print(f"  New z[0:5]: {result_qpm.z[0:5]}")
    print(f"  Old z[-5:]: {res_qpm_old.z[-5:]}")
    print(f"  New z[-5:]: {result_qpm.z[-5:]}")
    print(f"  Old step count: {len(res_qpm_old.z)}, New step count: {len(result_qpm.z)}")
    print(f"  Old total steps: ~{length/dz:.0f}, Old dz: {dz:.6e}")

    if l2_rel_prop < local_error * 10:
        print("  ✓ PASS - Phase-matching results match within tolerance!")
        return True
    else:
        print(f"  ⚠ WARNING - Propagation L2 relative difference: {l2_rel_prop:.6e}")
        return False


if __name__ == "__main__":
    success = run_phase_matching_comparison()
    print("\n" + "=" * 70)
    if success:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 70 + "\n")