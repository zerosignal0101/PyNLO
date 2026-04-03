# -*- coding: utf-8 -*-
"""
Test that Manakov equation reduces to scalar NLSE when one polarization is zero.

When only one polarization is present (e.g., Ay = 0), the Manakov equation
should be equivalent to the scalar NLSE, since there's no XPM term active.
"""
import numpy as np
from scipy.constants import pi, c
import pynlo
from pynlo.physics import Grid, FieldState
from pynlo.physics.equations import ScalarNLSEquation, ManakovEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.backends import get_numpy_context
from pynlo import utility as ut


def run_manakov_nlse_degeneracy_test():
    """Test that Manakov reduces to NLSE when one polarization is zero."""

    print("=" * 70)
    print("MANAKOV -> NLSE DEGENERACY TEST")
    print("=" * 70)

    # SILICA PCF PARAMETERS (same as supercontinuum test)
    n_points = 2**12
    v_min = c/1500e-9
    v_max = c/500e-9
    v0 = c/835e-9
    e_p = 285e-12
    t_fwhm = 50e-15

    print(f"\nPulse parameters:")
    print(f"  n_points = {n_points}")
    print(f"  v_min = {v_min:.3e} Hz ({c/v_min*1e9:.1f} nm)")
    print(f"  v_max = {v_max:.3e} Hz ({c/v_max*1e9:.1f} nm)")
    print(f"  v0 = {v0:.3e} Hz ({c/v0*1e9:.1f} nm)")
    print(f"  energy = {e_p:.3e} J")
    print(f"  t_fwhm = {t_fwhm:.3e} s")

    # Create pulse
    pulse = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)

    # ====================================================================
    # SCALAR NLSE (OLD FRAMEWORK)
    # ====================================================================
    print("\n" + "=" * 70)
    print("SCALAR NLSE (OLD FRAMEWORK)")
    print("=" * 70)

    length = 15e-2  # 15 cm

    # Dispersion
    beta_n = 11*[0]
    beta_n[2] = -11.830 * 1e-12**2/1e3
    beta_n[3] = 8.1038e-2 * 1e-12**3/1e3
    beta_n[4] = -9.5205e-5 * 1e-12**4/1e3
    beta_n[5] = 2.0737e-7 * 1e-12**5/1e3
    beta_n[6] = -5.3943e-10 * 1e-12**6/1e3
    beta_n[7] = 1.3486e-12 * 1e-12**7/1e3
    beta_n[8] = -2.5495e-15 * 1e-12**8/1e3
    beta_n[9] = 3.0524e-18 * 1e-12**9/1e3
    beta_n[10] = -1.7140e-21 * 1e-12**10/1e3

    beta_w = ut.taylor_series(2*pi*pulse.v0, beta_n)(2*pi*pulse.v_grid)

    # Raman
    r_weights = [0.245*(1-0.21), 12.2e-15, 32e-15]
    b_weights = [0.245*0.21, 96e-15]
    rv_grid, raman = ut.chi3.raman(pulse.n, pulse.dt, r_weights, b_weights)

    # Kerr
    gamma_val = 0.11
    t_shock = 0.56e-15
    g3 = ut.chi3.gamma_to_g3(pulse.v_grid, gamma_val, t_shock)

    # Create model and simulate
    mode = pynlo.medium.Mode(pulse.v_grid, beta_w, g3=g3, rv_grid=rv_grid, r3=raman)
    model = pynlo.model.NLSE(pulse, mode)
    pulse_out, z, a_t, a_v = model.simulate(
        length, dz=None, local_error=1e-7, n_records=100, plot=None)

    print(f"Simulation complete!")
    print(f"  z points: {len(z)}")
    print(f"  Initial energy: {np.sum(np.abs(a_v[0])**2) * pulse.dv:.6e} J")
    print(f"  Final energy: {np.sum(np.abs(a_v[-1])**2) * pulse.dv:.6e} J")

    old_nlse_final = a_v[-1].copy()

    # ====================================================================
    # SCALAR NLSE (NEW FRAMEWORK)
    # ====================================================================
    print("\n" + "=" * 70)
    print("SCALAR NLSE (NEW FRAMEWORK)")
    print("=" * 70)

    ctx = get_numpy_context()

    grid = Grid(
        n=n_points,
        v_grid=pulse.v_grid,
        t_grid=pulse.t_grid,
        dv=pulse.dv,
        dt=pulse.dt,
        v_ref=pulse.v_ref,
        v0=v0,
        v0_idx=pulse.v0_idx,
    )

    # Comoving frame
    def fdd(f, dx, idx):
        if idx == f.size - 1:
            return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
        if idx == 0:
            return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
        return (f[idx+1] - f[idx-1]) / (2*dx)

    dw = 2*pi * pulse.dv
    beta1_v0 = fdd(beta_w, dw, pulse.v0_idx)

    w_grid_new = 2*pi*grid.v_grid
    beta_cm = beta_w - beta1_v0 * w_grid_new

    r3 = raman
    v0_eff = 1/(2*pi*t_shock)
    gamma_array = gamma_val * grid.v_grid / v0_eff

    equation = ScalarNLSEquation.from_fiber(
        grid=grid,
        beta_cm=beta_cm,
        gamma=gamma_array,
        alpha_cm=None,
        r3=r3,
        ctx=ctx,
    )

    z_grid = np.linspace(0, length, 100)

    stepper = RK4IPStepper(equation)
    controller = AdaptiveController(tol=1e-7)
    recorder = SpectralRecorder()
    propagator = Propagator(enable_progress=False)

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
    print(f"  Initial energy: {np.sum(np.abs(result.a_v[0])**2) * grid.dv:.6e} J")
    print(f"  Final energy: {np.sum(np.abs(result.a_v[-1])**2) * grid.dv:.6e} J")

    new_nlse_final = result.a_v[-1].copy()

    # ====================================================================
    # MANAKOV (NEW FRAMEWORK) - One polarization zero
    # ====================================================================
    print("\n" + "=" * 70)
    print("MANAKOV (NEW FRAMEWORK) - y-pol = 0")
    print("=" * 70)

    # Create 2D field state with x-pol = pulse, y-pol = 0
    a_v_2d = np.zeros((2, n_points), dtype=complex)
    a_v_2d[0, :] = pulse.a_v  # x-polarization = the pulse
    a_v_2d[1, :] = 0  # y-polarization = zero

    manakov_equation = ManakovEquation.from_fiber(
        grid=grid,
        beta_cm=beta_cm,
        gamma=gamma_array,
        alpha_cm=None,
        r3=r3,
        manakov_factor=1.0,  # Use 1.0 to compare directly (no 8/9 factor)
        ctx=ctx,
    )

    manakov_stepper = RK4IPStepper(manakov_equation)
    manakov_recorder = SpectralRecorder()
    manakov_propagator = Propagator(enable_progress=False)

    # Create initial state with 2 components
    manakov_initial_state = FieldState(grid=grid, a_v=a_v_2d, n_comp=2)

    manakov_result = manakov_propagator.run(
        initial_state=manakov_initial_state,
        z_grid=z_grid,
        equation=manakov_equation,
        stepper=manakov_stepper,
        controller=controller,  # Same controller settings
        recorder=manakov_recorder,
        ctx=ctx,
    )

    print(f"Simulation complete!")
    print(f"  z points: {len(manakov_result.z)}")
    print(f"  Initial energy: {np.sum(np.abs(manakov_result.a_v[0])**2) * grid.dv:.6e} J")
    print(f"  Final energy: {np.sum(np.abs(manakov_result.a_v[-1])**2) * grid.dv:.6e} J")

    manakov_x_final = manakov_result.a_v[-1, 0, :]  # x-polarization only

    # ====================================================================
    # COMPARISON
    # ====================================================================
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    # Compare x-polarization final state between Manakov and NLSE
    # Note: we need to account for the adaptive step sequence differences
    # The Manakov with y-pol=0 should give the same physics as NLSE

    print("\nFinal state comparison (x-pol):")
    print(f"  Old NLSE max |a_v|: {np.max(np.abs(old_nlse_final)):.6e}")
    print(f"  New NLSE max |a_v|: {np.max(np.abs(new_nlse_final)):.6e}")
    print(f"  Manakov x-pol max |a_v|: {np.max(np.abs(manakov_x_final)):.6e}")

    # Compare new NLSE and Manakov x-pol
    nlse_vs_manakov_diff = np.abs(new_nlse_final - manakov_x_final)
    print(f"\n  New NLSE vs Manakov x-pol:")
    print(f"    Max difference: {np.max(nlse_vs_manakov_diff):.3e}")
    l2_nlse_manakov = np.sqrt(np.sum(nlse_vs_manakov_diff**2))
    l2_norm_nlse = np.sqrt(np.sum(np.abs(new_nlse_final)**2))
    print(f"    L2 relative: {l2_nlse_manakov / l2_norm_nlse:.3e}")

    # Check that y-polarization stayed zero
    manakov_y_final = manakov_result.a_v[-1, 1, :]
    print(f"\n  Manakov y-pol stayed zero:")
    print(f"    Max |a_v| in y-pol: {np.max(np.abs(manakov_y_final)):.3e}")

    # Overall pass/fail
    y_stayed_zero = np.max(np.abs(manakov_y_final)) < 1e-20
    x_match_nlse = (l2_nlse_manakov / l2_norm_nlse) < 1e-5

    print("\n" + "=" * 70)
    if y_stayed_zero and x_match_nlse:
        print("✓ PASS - Manakov correctly reduces to NLSE when y-pol = 0")
        return True
    else:
        if not y_stayed_zero:
            print("✗ FAIL - y-polarization did not stay zero")
        if not x_match_nlse:
            print("✗ FAIL - x-polarization does not match NLSE")
        return False


if __name__ == "__main__":
    success = run_manakov_nlse_degeneracy_test()
    print("\n" + "=" * 70)
    if success:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 70 + "\n")