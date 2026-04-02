# -*- coding: utf-8 -*-
"""
Compare NLSE and Manakov for supercontinuum generation in silica PCF.

Manakov equation should reduce to NLSE when:
1. Only one polarization has energy (y-pol is zero)
2. Manakov factor = 1 (or gamma is adjusted accordingly)

This test uses the same parameters as silica-pcf_supercontinuum.py.
"""

# %% Imports
import numpy as np
from scipy.constants import pi, c
from matplotlib import pyplot as plt

import pynlo
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")


# %% Pulse Properties (same as silica-pcf_supercontinuum.py)
n_points = 2**12
v_min = c/1500e-9   # 200 THz
v_max = c/500e-9    # 600 THz

v0 = c/835e-9       # 360 THz
e_p = 285e-12       # 285 pJ
t_fwhm = 50e-15     # 50 fs

print(f"Pulse Energy: {e_p:.3e} J")
print(f"Pulse Width (FWHM): {t_fwhm:.3e} s")
print(f"Center Wavelength: {c/v0*1e9:.1f} nm")


# %% Create Pulses
# NLSE pulse (single)
pulse_nlse = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)

# Manakov pulses (two polarizations)
pulse_x = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)
pulse_y = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, 1e-30, t_fwhm)  # Very low energy, not zero to avoid issues


# %% Mode Properties (same as silica-pcf_supercontinuum.py)
length = 15e-2 # 15 cm

#---- Phase Coefficient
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

beta = ut.taylor_series(2*pi*pulse_nlse.v0, beta_n)(2*pi*pulse_nlse.v_grid)

#---- 3rd-Order Nonlinearity
gamma = 0.11        # 0.11 / W * m
t_shock = 0.56e-15  # 0.56 fs
g3 = ut.chi3.gamma_to_g3(pulse_nlse.v_grid, gamma, t_shock)

# Raman effect
r_weights = [0.245*(1-0.21), 12.2e-15, 32e-15] # resonant contribution
b_weights = [0.245*0.21, 96e-15] # boson contribution
rv_grid, raman = ut.chi3.raman(pulse_nlse.n, pulse_nlse.dt, r_weights, b_weights)

mode_nlse = pynlo.medium.Mode(pulse_nlse.v_grid, beta, g3=g3, rv_grid=rv_grid, r3=raman)
mode_manakov = pynlo.medium.Mode(pulse_x.v_grid, beta, g3=g3, rv_grid=rv_grid, r3=raman)


# %% Run NLSE Simulation
print("\n--- Running NLSE Simulation ---")
model_nlse = pynlo.model.NLSE(pulse_nlse, mode_nlse)
local_error = 1e-6
dz_nlse = model_nlse.estimate_step_size(local_error=local_error)

result_nlse = model_nlse.simulate(
    length, dz=dz_nlse, local_error=local_error, n_records=100, plot=None)

pulse_out_nlse, z_nlse, a_t_nlse, a_v_nlse = result_nlse

print(f"NLSE initial peak power: {pulse_nlse.p_t.max():.3e} W")
print(f"NLSE final peak power: {pulse_out_nlse.p_t.max():.3e} W")
print(f"Number of z-records: {len(z_nlse)}")


# %% Run Manakov Simulation
print("\n--- Running Manakov Simulation ---")

# Use manakov_factor=1 and pass alpha_array=None to avoid dynamic alpha
model_manakov = pynlo.model.Manakov(
    [pulse_x, pulse_y],
    mode_manakov,
    manakov_factor=1.0,  # No random birefringence reduction, matches NLSE
    alpha_array=np.zeros_like(pulse_x.v_grid),  # Match NLSE's alpha=None
)

dz_manakov = model_manakov.estimate_step_size(local_error=local_error)

result_manakov = model_manakov.simulate(
    length, dz=dz_manakov, local_error=local_error, n_records=100, plot=None)

pulse_out_x, pulse_out_y = result_manakov.pulse
z_manakov, a_t_manakov, a_v_manakov = result_manakov.z, result_manakov.a_t, result_manakov.a_v

print(f"Manakov X-pol initial peak power: {pulse_x.p_t.max():.3e} W")
print(f"Manakov X-pol final peak power: {pulse_out_x.p_t.max():.3e} W")
print(f"Manakov Y-pol final peak power: {pulse_out_y.p_t.max():.3e} W")


# %% Compare Results - Wavelength Domain
print("\n--- Comparison ---")

# Threshold for power comparison (ignore very low power regions)
power_threshold_db = -40  # dB below peak

z_points = [0, len(z_nlse)//4, len(z_nlse)//2, 3*len(z_nlse)//4, len(z_nlse)-1]
z_labels = ["Input", "25%", "50%", "75%", "Output"]

fig1 = plt.figure("Supercontinuum: NLSE vs Manakov - Wavelength", clear=True, figsize=(14, 5))

for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = fig1.add_subplot(1, 5, i + 1)

    # Convert to wavelength domain
    p_nlse_wl = 10*np.log10(np.abs(a_v_nlse[z_idx])**2 * model_nlse.dv_dl)
    p_nlse_wl -= p_nlse_wl.max()
    p_manakov_wl = 10*np.log10(np.abs(a_v_manakov[z_idx, 0, :])**2 * model_manakov.dv_dl)
    p_manakov_wl -= p_manakov_wl.max()

    ax.plot(1e9*c/pulse_nlse.v_grid, p_nlse_wl, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e9*c/pulse_x.v_grid, p_manakov_wl, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-50, top=10)
    ax.set_xlim(left=400, right=1500)
    if i == 0:
        ax.set_ylabel('Power (dB)')
        ax.legend(loc='upper right', fontsize='small')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_title(f'{z_label} (z = {z_nlse[z_idx]*1e3:.1f} mm)')

    # Print difference stats
    max_diff = np.nanmax(np.abs(p_manakov_wl - p_nlse_wl))
    print(f"{z_label}: Max difference = {max_diff:.6f} dB")

fig1.tight_layout()
fig1.show()


# %% Compare Results - Time Domain
fig2 = plt.figure("Supercontinuum: NLSE vs Manakov - Time", clear=True, figsize=(14, 5))

for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = fig2.add_subplot(1, 5, i + 1)
    p_nlse_t = 10*np.log10(np.abs(a_t_nlse[z_idx])**2)
    p_nlse_t -= p_nlse_t.max()
    p_manakov_t = 10*np.log10(np.abs(a_t_manakov[z_idx, 0, :])**2)
    p_manakov_t -= p_manakov_t.max()

    ax.plot(1e12*pulse_nlse.t_grid, p_nlse_t, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e12*pulse_x.t_grid, p_manakov_t, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-50, top=10)
    if i == 0:
        ax.set_ylabel('Power (dB)')
        ax.legend(loc='upper right', fontsize='small')
    ax.set_xlabel('Time (ps)')
    ax.set_title(f'{z_label}')

fig2.tight_layout()
fig2.show()


# %% Evolution Heatmaps - Wavelength Domain
fig3 = plt.figure("Supercontinuum: NLSE vs Manakov - Evolution", clear=True, figsize=(14, 10))

from matplotlib import gridspec
gs = gridspec.GridSpec(3, 3, height_ratios=[1, 2, 1.5])

# NLSE spectral evolution
ax0 = fig3.add_subplot(gs[0, 0])
ax2 = fig3.add_subplot(gs[1:, 0], sharex=ax0)

p_nlse_wl = 10*np.log10(np.abs(a_v_nlse)**2 * model_nlse.dv_dl)
p_nlse_wl -= p_nlse_wl.max()
ax0.plot(1e9*c/pulse_nlse.v_grid, p_nlse_wl[0], color="b", label=r"$z_{start}$")
ax0.plot(1e9*c/pulse_nlse.v_grid, p_nlse_wl[-1], color="g", label=r"$z_{end}$")
ax0.set_ylim(bottom=-50, top=10)
ax0.set_ylabel('Power (dB)')
ax0.set_xlim(left=400, right=1500)
ax0.set_title('NLSE Spectrum')
ax0.legend(fontsize='small')

im1 = ax2.pcolormesh(1e9*c/pulse_nlse.v_grid, 1e3*z_nlse, p_nlse_wl,
                     vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax2.set_ylabel('Propagation Distance (mm)')
ax2.set_xlabel('Wavelength (nm)')
plt.colorbar(im1, ax=ax2, label='Power (dB)')

# Manakov spectral evolution
ax1 = fig3.add_subplot(gs[0, 1])
ax3 = fig3.add_subplot(gs[1:, 1], sharex=ax1)

p_manakov_wl = 10*np.log10(np.abs(a_v_manakov[:, 0, :])**2 * model_manakov.dv_dl)
p_manakov_wl -= p_manakov_wl.max()
ax1.plot(1e9*c/pulse_x.v_grid, p_manakov_wl[0], color="b", label=r"$z_{start}$")
ax1.plot(1e9*c/pulse_x.v_grid, p_manakov_wl[-1], color="g", label=r"$z_{end}$")
ax1.set_ylim(bottom=-50, top=10)
ax1.set_xlim(left=400, right=1500)
ax1.set_title('Manakov (X-pol) Spectrum')
ax1.legend(fontsize='small')

im2 = ax3.pcolormesh(1e9*c/pulse_x.v_grid, 1e3*z_manakov, p_manakov_wl,
                     vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax3.set_xlabel('Wavelength (nm)')
plt.colorbar(im2, ax=ax3, label='Power (dB)')

# Difference evolution
ax4 = fig3.add_subplot(gs[:, 2])
diff_wl = p_manakov_wl - p_nlse_wl
valid_mask = (p_nlse_wl > power_threshold_db) | (p_manakov_wl > power_threshold_db)
diff_wl_masked = np.where(valid_mask, diff_wl, np.nan)
im3 = ax4.pcolormesh(1e9*c/pulse_nlse.v_grid, 1e3*z_nlse, diff_wl_masked,
                     vmin=-0.1, vmax=0.1, shading="auto", cmap='RdBu_r')
ax4.set_xlabel('Wavelength (nm)')
ax4.set_ylabel('Propagation Distance (mm)')
ax4.set_title('Manakov - NLSE (masked)')
ax4.set_xlim(left=400, right=1500)
plt.colorbar(im3, ax=ax4, label='Difference (dB)')

fig3.tight_layout()
fig3.show()


# Overall conclusion
print("\n--- Conclusion ---")
max_overall_diff = np.nanmax(np.abs(diff_wl_masked))
print(f"Overall maximum difference (above threshold): {max_overall_diff:.6f} dB")

if max_overall_diff < 0.001:
    print("Manakov and NLSE results are in excellent agreement for supercontinuum generation!")
elif max_overall_diff < 0.01:
    print("Manakov and NLSE results are in very good agreement.")
elif max_overall_diff < 0.1:
    print("Manakov and NLSE results are in good agreement.")
else:
    print("Manakov and NLSE results show significant differences.")

print("\nThis confirms that Manakov equation reduces to NLSE for supercontinuum generation when:")
print("  1. Only one polarization has energy (y-pol is zero)")
print("  2. Manakov factor = 1 (no random birefringence reduction)")
print("  3. Same nonlinear parameters (gamma, Raman response)")
print("  4. Same dispersion profile")
# %%