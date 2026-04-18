# -*- coding: utf-8 -*-
"""
Comprehensive comparison test with supercontinuum parameters.
This tests the new framework against the old framework with realistic parameters.
"""

import numpy as np
from scipy.constants import pi, c
import pynlocdfredrick

# New framework imports
from pynlo.physics import Grid, FieldState
from pynlo.physics.equations import ScalarNLSEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.backends import get_numpy_context
from pynlocdfredrick import utility as ut


def run_supercontinuum_comparison():
    """Run both frameworks with supercontinuum parameters."""

    # SILICA PCF PARAMETERS (from the silica-pcf_supercontinuum.py example)
    n_points = 2**12
    v_min = c/1500e-9
    v_max = c/500e-9
    v0 = c/835e-9
    e_p = 285e-12
    t_fwhm = 50e-15

    print("=" * 70)
    print("SUPERCONTINUUM COMPARISON TEST")
    print("=" * 70)
    print(f"\nPulse parameters:")
    print(f"  n_points = {n_points}")
    print(f"  v_min = {v_min:.3e} Hz ({c/v_min*1e9:.1f} nm)")
    print(f"  v_max = {v_max:.3e} Hz ({c/v_max*1e9:.1f} nm)")
    print(f"  v0 = {v0:.3e} Hz ({c/v0*1e9:.1f} nm)")
    print(f"  energy = {e_p:.3e} J")
    print(f"  t_fwhm = {t_fwhm:.3e} s")

    # Create pulse
    pulse = pynlocdfredrick.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)

    # ====================================================================
    # OLD FRAMEWORK
    # ====================================================================
    print("\n" + "=" * 70)
    print("OLD FRAMEWORK")
    print("=" * 70)

    # Fiber parameters (from silica-pcf_supercontinuum.py)
    length = 15e-2  # 15 cm

    # Dispersion - using Taylor series
    from pynlocdfredrick import utility as ut
    beta_n = 11*[0]
    beta_n[2] = -11.830 * 1e-12**2/1e3       # -11.830 ps**2 / km
    beta_n[3] = 8.1038e-2 * 1e-12**3/1e3     # 8.1038e-2 ps**3 / km
    beta_n[4] = -9.5205e-5 * 1e-12**4/1e3    # -9.5205e-5 ps**4 / km
    beta_n[5] = 2.0737e-7 * 1e-12**5/1e3     # 2.0737e-7 ps**5 / km
    beta_n[6] = -5.3943e-10 * 1e-12**6/1e3   # -5.3943e-10 ps**6 / km
    beta_n[7] = 1.3486e-12 * 1e-12**7/1e3    # 1.3486e-12 ps**7 / km
    beta_n[8] = -2.5495e-15 * 1e-12**8/1e3   # -2.5495e-15 ps**8 / km
    beta_n[9] = 3.0524e-18 * 1e-12**9/1e3    # 3.0524e-18 ps**9 / km
    beta_n[10] = -1.7140e-21 * 1e-12**10/1e3 # -1.7140e-21 ps**10 / km

    beta_w = ut.taylor_series(2*pi*pulse.v0, beta_n)(2*pi*pulse.v_grid)

    # Raman effect
    r_weights = [0.245*(1-0.21), 12.2e-15, 32e-15] # resonant contribution
    b_weights = [0.245*0.21, 96e-15] # boson contribution
    rv_grid, raman = ut.chi3.raman(pulse.n, pulse.dt, r_weights, b_weights)

    # Kerr nonlinearity
    gamma_val = 0.11  # 0.11 / W * m
    t_shock = 0.56e-15  # 0.56 fs
    g3 = ut.chi3.gamma_to_g3(pulse.v_grid, gamma_val, t_shock)

    # Create model and simulate
    mode = pynlocdfredrick.medium.Mode(pulse.v_grid, beta_w, g3=g3, rv_grid=rv_grid, r3=raman)
    model = pynlocdfredrick.model.NLSE(pulse, mode)
    pulse_out, z, a_t, a_v = model.simulate(
        length, dz=None, local_error=1e-7, n_records=100, plot=None)

    print(f"Simulation complete!")
    print(f"  z points: {len(z)}")
    print(f"  length: {length*1e2:.1f} cm")
    print(f"  Initial energy: {np.sum(np.abs(a_v[0])**2) * pulse.dv:.6e} J")
    print(f"  Final energy: {np.sum(np.abs(a_v[-1])**2) * pulse.dv:.6e} J")
    print(f"  Initial peak wavelength: {c/pulse.v_grid[np.argmax(np.abs(a_v[0]))]*1e9:.1f} nm")
    print(f"  Final peak wavelength: {c/pulse.v_grid[np.argmax(np.abs(a_v[-1]))]*1e9:.1f} nm")

    # ====================================================================
    # NEW FRAMEWORK
    # ====================================================================
    print("\n" + "=" * 70)
    print("NEW FRAMEWORK")
    print("=" * 70)

    ctx = get_numpy_context()

    # Create grid independently
    # Note: v_center = (v_min + v_max) / 2 to match cdfredrick TFGrid behavior
    v_center = (v_min + v_max) / 2
    grid = Grid.create(n=n_points, v_center=v_center, bandwidth=v_max - v_min, v_comoving=v0)

    # Compute beta1 at v0 for comoving frame (independent calculation)
    def fdd(f, dx, idx):
        if idx == f.size - 1:
            return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
        if idx == 0:
            return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
        return (f[idx+1] - f[idx-1]) / (2*dx)

    beta_w_new = ut.taylor_series(2*pi*grid.v_comoving_grid, beta_n)(2*pi*grid.v_grid)
    dw_new = 2*pi * grid.dv
    beta1_v0_new = fdd(beta_w_new, dw_new, grid.v_comoving_idx)
    w_grid_new = 2*pi*grid.v_grid
    beta_cm = beta_w_new - beta1_v0_new * w_grid_new

    # Create equation with Raman (independent computation)
    import pynlo.utility as utility
    _, r3 = utility.chi3.raman(grid.n, grid.dt, r_weights, b_weights)

    # The old framework uses frequency-dependent gamma due to self-steepening:
    # gamma[v] = gamma_val * v / v0_eff, where v0_eff = 1/(2*pi*t_shock)
    v0_eff = 1/(2*pi*t_shock)
    gamma_array = gamma_val * grid.v_grid / v0_eff

    equation = ScalarNLSEquation.from_fiber(
        grid=grid,
        beta_comoving=beta_cm,
        gamma=gamma_array,
        alpha_comoving=None,
        r3=r3,
        ctx=ctx,
    )

    z_grid = np.linspace(0, length, 100)

    stepper = RK4IPStepper(equation)
    controller = AdaptiveController(tol=1e-7)
    recorder = SpectralRecorder()
    propagator = Propagator(enable_progress=False)

    # Create initial state from pulse
    initial_state = FieldState(grid=grid, a_v=pulse.a_v, n_comp=1)

    result = propagator.run(
        initial_state=initial_state,
        z_grid=z_grid,
        equation=equation,
        stepper=stepper,
        controller=controller,
        recorder=recorder,
        ctx=ctx,
    )

    print(f"Simulation complete!")
    print(f"  z points: {len(result.z)}")
    print(f"  Initial energy: {np.sum(np.abs(result.a_v[0, 0])**2) * grid.dv:.6e} J")
    print(f"  Final energy: {np.sum(np.abs(result.a_v[-1, 0])**2) * grid.dv:.6e} J")
    print(f"  Initial peak wavelength: {c/grid.v_grid[np.argmax(np.abs(result.a_v[0, 0]))]*1e9:.1f} nm")
    print(f"  Final peak wavelength: {c/grid.v_grid[np.argmax(np.abs(result.a_v[-1, 0]))]*1e9:.1f} nm")

    # ====================================================================
    # COMPARISON
    # ====================================================================
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    old_a_v = a_v
    new_a_v = result.a_v
    new_a_v = new_a_v[:, 0, :]  # squeeze: (n_records, 1, n) -> (n_records, n)

    # Initial state
    print(f"\nInitial state:")
    initial_diff = np.abs(old_a_v[0] - new_a_v[0])
    print(f"  Max difference: {np.max(initial_diff):.3e}")
    print(f"  Relative L2: {np.sqrt(np.sum(initial_diff**2)) / np.sqrt(np.sum(np.abs(old_a_v[0])**2)):.3e}")

    # Check each z position (sample 10 points)
    print(f"\nSample comparison (every 10th point):")
    for i in range(0, len(z), 10):
        old_energy = np.sum(np.abs(old_a_v[i])**2) * pulse.dv
        new_energy = np.sum(np.abs(new_a_v[i])**2) * grid.dv

        abs_diff = np.abs(old_a_v[i] - new_a_v[i])
        max_abs_diff = np.max(abs_diff)
        l2_diff = np.sqrt(np.sum(abs_diff**2))
        l2_norm = np.sqrt(np.sum(np.abs(old_a_v[i])**2))

        print(f"  z = {z[i]*1e2:.3f} cm:")
        print(f"    Energy: old = {old_energy:.6e} J, new = {new_energy:.6e} J")
        print(f"    Max abs diff = {max_abs_diff:.3e}, L2 rel = {l2_diff/l2_norm:.3e}")

    # Final state
    print(f"\nFinal state:")
    final_diff = np.abs(old_a_v[-1] - new_a_v[-1])
    print(f"  Max difference: {np.max(final_diff):.3e}")
    print(f"  L2 relative: {np.sqrt(np.sum(final_diff**2)) / np.sqrt(np.sum(np.abs(old_a_v[-1])**2)):.3e}")

    # Overall L2 (excluding initial position to focus on propagation)
    l2_diff_prop = np.sqrt(np.sum(np.abs(old_a_v[1:] - new_a_v[1:])**2))
    l2_norm_prop = np.sqrt(np.sum(np.abs(old_a_v[1:])**2))
    l2_rel_prop = l2_diff_prop / l2_norm_prop if l2_norm_prop > 0 else 0

    print(f"\nPropagation L2 relative (excluding initial): {l2_rel_prop:.6e}")

    if l2_rel_prop < 1e-6:
        print("  ✓ PASS - Propagation results match within tolerance!")
        return True
    else:
        print(f"  ⚠ WARNING - Propagation L2 relative difference: {l2_rel_prop:.6e}")
        return False


if __name__ == "__main__":
    success = run_supercontinuum_comparison()
    print("\n" + "=" * 70)
    if success:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 70 + "\n")
