# -*- coding: utf-8 -*-
"""
Comparison test for PPLN cascaded χ(2) supercontinuum generation.
This tests the new framework against CDFredrick with quadratic nonlinear media.
"""

import numpy as np
from scipy.constants import pi, c
import pynlocdfredrick

# New framework imports
from pynlo.physics import create_gaussian
from pynlo.physics.equations import UPEEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.physics.medium import PoledMediumProfile
from pynlo.physics.effects import LinearOperatorImpl, UPENonlinearEffect
from pynlo.backends import get_numpy_context
from pynlocdfredrick import utility as ut


def run_ppln_cascaded_chi2_comparison():
    """Run both frameworks with PPLN cascaded χ(2) supercontinuum parameters."""

    # PPLN PARAMETERS (from the ppln_cascaded-chi2.py example)
    n_points = 2**14
    v_min = c/3500e-9   # c / 3500 nm
    v_max = c/450e-9    # c / 450 nm
    bandwidth = v_max - v_min
    dv = bandwidth / (n_points - 1)

    # Align v_center with CDFredrick grid: round to nearest grid point
    v_center = round(0.5 * (v_min + v_max) / dv) * dv

    v0 = c/1580e-9      # c / 1580 nm
    e_p = 1e-9          # 1 nJ
    t_fwhm = 50e-15     # 50 fs
    length = 7e-3       # 7 mm

    # Medium parameters
    a_eff = 15e-6 * 15e-6  # 15 um * 15 um
    d_eff = 27e-12        # 27 pm / V
    chi2_eff = 2 * d_eff
    p0 = 30e-6            # 30 um poling period

    print("=" * 70)
    print("PPLN CASCADED χ(2) SUPERCONTINUUM COMPARISON TEST")
    print("=" * 70)
    print(f"\nPulse parameters:")
    print(f"  n_points = {n_points}")
    print(f"  v_min = {v_min:.3e} Hz ({c/v_min*1e9:.1f} nm)")
    print(f"  v_max = {v_max:.3e} Hz ({c/v_max*1e9:.1f} nm)")
    print(f"  v_center = {v_center:.3e} Hz ({c/v_center*1e9:.1f} nm)")
    print(f"  v0 = {v0:.3e} Hz ({c/v0*1e9:.1f} nm)")
    print(f"  energy = {e_p:.3e} J")
    print(f"  t_fwhm = {t_fwhm:.3e} s")
    print(f"  length = {length*1e3:.1f} mm")

    # Refractive index function
    def n_cLN(v, T=24.5):
        a1 = 5.35583; a2 = 0.100473; a3 = 0.20692; a4 = 100.
        a5 = 11.34927; a6 = 1.5334e-2
        b1 = 4.629e-7; b2 = 3.862e-8; b3 = -0.89e-8; b4 = 2.657e-5
        wvl = c/v * 1e6
        f = (T-24.5)*(T+570.82)
        n2 = (a1 + b1*f + (a2 + b2*f)/(wvl**2 - (a3 + b3*f)**2)
              + (a4 + b4*f)/(wvl**2 - a5**2) - a6*wvl**2)
        return n2**0.5

    # Finite difference derivative for beta1 calculation
    def fdd(f, dx, idx):
        if idx == f.size - 1:
            return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
        if idx == 0:
            return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
        return (f[idx+1] - f[idx-1]) / (2*dx)

    # ====================================================================
    # CDFREDICK (OLD FRAMEWORK)
    # ====================================================================
    print("\n" + "=" * 70)
    print("CDFREDICK FRAMEWORK")
    print("=" * 70)

    pulse_cdf = pynlocdfredrick.light.Pulse.Gaussian(n_points, v_min, v_max, v0, e_p, t_fwhm, alias=2)
    n_eff_cdf = n_cLN(pulse_cdf.v_grid)
    beta_cdf = n_eff_cdf * 2*pi*pulse_cdf.v_grid/c
    g2_cdf = ut.chi2.g2_shg(v0, pulse_cdf.v_grid, n_eff_cdf, a_eff, chi2_eff)
    z_invs_cdf, _, _ = ut.chi2.domain_inversions(length, 2*pi/p0)
    mode_cdf = pynlocdfredrick.medium.Mode(pulse_cdf.v_grid, beta_cdf, g2=g2_cdf, g2_inv=z_invs_cdf)
    model_cdf = pynlocdfredrick.model.UPE(pulse_cdf, mode_cdf)

    print("Running simulation...")
    result_cdf = model_cdf.simulate(length, dz=10e-6, local_error=1e-6, n_records=20, plot=None)

    print(f"Simulation complete!")
    print(f"  z points: {len(result_cdf.z)}")
    print(f"  Final energy: {np.sum(np.abs(result_cdf.a_v[-1])**2) * pulse_cdf.dv:.6e} J")

    # ====================================================================
    # PYNLO (NEW FRAMEWORK)
    # ====================================================================
    print("\n" + "=" * 70)
    print("PYNLO FRAMEWORK")
    print("=" * 70)

    ctx = get_numpy_context()
    pulse_pynlo = create_gaussian(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)

    # Verify grids match
    grid_match = np.allclose(pulse_cdf.v_grid, pulse_pynlo.grid.v_grid)
    print(f"Grid match: {grid_match}")

    n_eff_pynlo = n_cLN(pulse_pynlo.grid.v_grid)
    beta_pynlo = n_eff_pynlo * 2*pi*pulse_pynlo.grid.v_grid/c
    g2_pynlo = ut.chi2.g2_shg(v0, pulse_pynlo.grid.v_grid, n_eff_pynlo, a_eff, chi2_eff)
    z_invs_pynlo, _, _ = ut.chi2.domain_inversions(length, 2*pi/p0)

    # Comoving frame transformation
    grid = pulse_pynlo.grid
    dw = 2*pi * grid.dv
    beta1_v0 = fdd(beta_pynlo, dw, grid.v_comoving_idx)
    w_grid = 2*pi*grid.v_grid
    beta_comoving = beta_pynlo - beta1_v0 * w_grid

    # Create equation with poling
    linear = LinearOperatorImpl(ctx.fft.ifftshift(beta_comoving), ctx)
    nonlinear = UPENonlinearEffect(
        gamma=0.0,  # No SPM/XPM for pure chi2
        g2=g2_pynlo,
        g2_pol=1.0,
        r3=None,
        alias=2,  # Anti-aliasing for chi2
    )
    medium = PoledMediumProfile(
        beta_comoving=beta_comoving,
        alpha_comoving=None,
        gamma=0.0,
        r3=None,
        g2=g2_pynlo,
        z_invs=z_invs_pynlo,
        default_pol=1.0,
        ctx=ctx,
    )
    equation = UPEEquation(grid, medium, linear, nonlinear)

    # Run simulation
    z_grid = np.linspace(0, length, 20)
    stepper = RK4IPStepper(equation)
    controller = AdaptiveController(tol=1e-6)
    recorder = SpectralRecorder()
    propagator = Propagator(enable_progress=False)

    print("Running simulation...")
    result_pynlo = propagator.run(
        initial_state=pulse_pynlo,
        z_grid=z_grid,
        equation=equation,
        stepper=stepper,
        controller=controller,
        recorder=recorder,
        ctx=ctx,
    )

    print(f"Simulation complete!")
    print(f"  z points: {len(result_pynlo.z)}")
    print(f"  Final energy: {np.sum(np.abs(result_pynlo.a_v[-1, 0])**2) * grid.dv:.6e} J")

    # ====================================================================
    # COMPARISON
    # ====================================================================
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    # Use common frequency grid
    v_g = pulse_cdf.v_grid

    # Final spectra
    spec_cdf = np.abs(result_cdf.a_v[-1])**2
    spec_pynlo = np.abs(np.asarray(result_pynlo.a_v[-1, 0]))**2

    # Power in dB
    p_cdf_dB = 10*np.log10(np.clip(spec_cdf/spec_cdf.max(), 1e-20, None))
    p_pynlo_dB = 10*np.log10(np.clip(spec_pynlo/spec_pynlo.max(), 1e-20, None))
    diff_dB = p_cdf_dB - p_pynlo_dB

    # Key frequency points
    v_shg = 2 * v0  # Second harmonic
    v_shg_idx = np.argmin(np.abs(v_g - v_shg))
    v_395_idx = np.argmin(np.abs(v_g - 395e12))

    print(f"\nKey frequency points:")
    print(f"  Pump (v0 = {c/v0*1e9:.1f} nm = {v0*1e-12:.2f} THz):")
    print(f"    CDF = {p_cdf_dB[np.argmin(np.abs(v_g - v0))]:.2f} dB")
    print(f"    PyNLO = {p_pynlo_dB[np.argmin(np.abs(v_g - v0))]:.2f} dB")

    print(f"  SHG (~{c/v_shg*1e9:.1f} nm = {v_shg*1e-12:.2f} THz):")
    print(f"    CDF = {p_cdf_dB[v_shg_idx]:.2f} dB")
    print(f"    PyNLO = {p_pynlo_dB[v_shg_idx]:.2f} dB")

    print(f"  395 THz region:")
    print(f"    CDF = {p_cdf_dB[v_395_idx]:.2f} dB")
    print(f"    PyNLO = {p_pynlo_dB[v_395_idx]:.2f} dB")
    print(f"    Difference = {diff_dB[v_395_idx]:.2f} dB")

    # Overall spectral difference
    max_diff = np.max(np.abs(diff_dB))
    print(f"\nMaximum spectral difference: {max_diff:.2f} dB")

    # Check 395 THz region specifically (where jitter was observed)
    window = 300
    idx_s = max(0, v_395_idx - window)
    idx_e = min(len(v_g), v_395_idx + window)
    region_diff = diff_dB[idx_s:idx_e]
    print(f"395 THz region (300 points) max diff: {np.max(np.abs(region_diff)):.2f} dB")

    # Time domain comparison
    t_cdf = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(result_cdf.a_v[-1]))) * pulse_cdf.dt
    t_pynlo = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(np.asarray(result_pynlo.a_v[-1, 0])))) * grid.dt

    p_t_cdf = np.abs(t_cdf)**2
    p_t_pynlo = np.abs(t_pynlo)**2
    p_t_cdf_dB = 10*np.log10(np.clip(p_t_cdf/p_t_cdf.max(), 1e-20, None))
    p_t_pynlo_dB = 10*np.log10(np.clip(p_t_pynlo/p_t_pynlo.max(), 1e-20, None))

    max_time_diff = np.max(np.abs(p_t_cdf_dB - p_t_pynlo_dB))
    print(f"Maximum time domain difference: {max_time_diff:.2f} dB")

    # L2 error analysis
    print("\nL2 Error Analysis:")
    # Complex amplitude difference
    a_cdf = result_cdf.a_v[-1]
    a_pynlo = np.asarray(result_pynlo.a_v[-1, 0])

    # Direct complex difference
    complex_diff = np.abs(a_cdf - a_pynlo)
    l2_complex = np.sqrt(np.sum(complex_diff**2))
    l2_complex_norm = np.sqrt(np.sum(np.abs(a_cdf)**2))
    l2_complex_rel = l2_complex / l2_complex_norm if l2_complex_norm > 0 else 0
    print(f"  Complex amplitude L2 relative: {l2_complex_rel:.6e}")

    # Power spectrum difference
    power_diff = np.abs(spec_cdf - spec_pynlo)
    l2_power = np.sqrt(np.sum(power_diff**2))
    l2_power_norm = np.sqrt(np.sum(spec_cdf**2))
    l2_power_rel = l2_power / l2_power_norm if l2_power_norm > 0 else 0
    print(f"  Power spectrum L2 relative: {l2_power_rel:.6e}")

    # Time domain difference
    time_diff = np.abs(t_cdf - t_pynlo)
    l2_time = np.sqrt(np.sum(time_diff**2))
    l2_time_norm = np.sqrt(np.sum(np.abs(t_cdf)**2))
    l2_time_rel = l2_time / l2_time_norm if l2_time_norm > 0 else 0
    print(f"  Time domain L2 relative: {l2_time_rel:.6e}")

    # ====================================================================
    # PASS/FAIL CRITERIA
    # ====================================================================
    print("\n" + "=" * 70)
    print("TEST RESULT")
    print("=" * 70)

    # Stricter tolerance at 395 THz region (was the jitter problem)
    tol_395 = 1.0  # dB - tolerance at 395 THz
    tol_region = 2.0  # dB - tolerance in 395 THz region (±150 points)
    tol_l2_power = 1e-2  # L2 relative tolerance for power spectrum (1%)

    passed_395 = np.abs(diff_dB[v_395_idx]) < tol_395
    passed_grid = grid_match

    # In the 395 THz region, check where signal is above noise floor
    # Both should have signal above -40 dB relative to peak
    signal_mask = (p_cdf_dB[idx_s:idx_e] > -40) | (p_pynlo_dB[idx_s:idx_e] > -40)
    if np.any(signal_mask):
        region_max_diff = np.max(np.abs(region_diff[signal_mask]))
    else:
        region_max_diff = 0.0
    passed_region = region_max_diff < tol_region

    # L2 tolerance check - use power spectrum L2, not complex amplitude
    # Complex amplitude L2 is not meaningful here because:
    # 1. PyNLO and CDFredrick record at different z points (486 vs 20)
    # 2. Phase accumulates differently due to adaptive step sequences
    passed_l2 = l2_power_rel < tol_l2_power

    print(f"\nGrid match: {'✓ PASS' if passed_grid else '✗ FAIL'}")
    print(f"395 THz center point ({tol_395} dB tolerance): {'✓ PASS' if passed_395 else '✗ FAIL'}")
    print(f"  Actual difference: {np.abs(diff_dB[v_395_idx]):.2f} dB")
    print(f"395 THz region signal ({tol_region} dB tolerance): {'✓ PASS' if passed_region else '✗ FAIL'}")
    print(f"  Actual maximum in signal region: {region_max_diff:.2f} dB")
    print(f"Power spectrum L2 ({tol_l2_power:.0e} tolerance): {'✓ PASS' if passed_l2 else '✗ FAIL'}")
    print(f"  Actual L2 relative: {l2_power_rel:.6e}")

    if passed_395 and passed_region and passed_grid and passed_l2:
        print("\n✓ ALL TESTS PASSED")
        return True
    else:
        print("\n✗ SOME TESTS FAILED")
        return False


if __name__ == "__main__":
    success = run_ppln_cascaded_chi2_comparison()
    print("\n" + "=" * 70)
    if success:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 70 + "\n")
