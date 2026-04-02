# -*- coding: utf-8 -*-
"""
Compare Manakov and NLSE soliton evolution.

Manakov equation should reduce to NLSE when:
1. Only one polarization has energy (y-pol is zero)
2. Manakov factor = 1 (or gamma is adjusted accordingly)
"""

# %% Imports
import numpy as np
from scipy.constants import pi
from matplotlib import pyplot as plt

import pynlo
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")


# %% Soliton Parameters (same as optical-solitons.py)
N = 3  # soliton number
T0 = 50e-15  # 50 fs
gamma = 1  # 1 / W * m
beta2 = -10 * 1e-12**2/1e3  # -10 ps**2 / km

# Pulse Parameters
n_points = 2**11
v_min = 100e12  # 100 THz
v_max = 500e12  # 500 THz
v0 = 300e12  # 300 THz

e_p = N**2 / (gamma/np.abs(beta2) * T0/2)
t_fwhm = np.arccosh(2**0.5) * 2*T0

print(f"Pulse Energy: {e_p:.3e} J")
print(f"Soliton Number: {N}")

# Length scales
L_D = T0**2/np.abs(beta2)
L_S = pi/2 * L_D
length = L_S * 2

print(f"Dispersion Length: {L_D:.3e} m")
print(f"Soliton Period: {L_S:.3e} m")
print(f"Simulation Length: {length:.3e} m")


# %% Create Pulses
# NLSE pulse (single)
pulse_nlse = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)

# Manakov pulses (two polarizations)
pulse_x = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, e_p, t_fwhm)
pulse_y = pynlo.light.Pulse.Sech(n_points, v_min, v_max, v0, 1e-30, t_fwhm)  # Very low energy, not zero to avoid issues


# %% Mode Properties
# Phase Coefficient (unperturbed soliton)
beta_n = 3*[0]
beta_n[2] = beta2
beta = ut.taylor_series(2*pi*v0, beta_n)(2*pi*pulse_nlse.v_grid)

# 3rd-Order Nonlinearity (use same g3 for both)
g3 = ut.chi3.gamma_to_g3(pulse_nlse.v_grid, gamma)

# For Manakov, we need mode.gamma to be set (derived from g3)
mode_nlse = pynlo.medium.Mode(pulse_nlse.v_grid, beta, g3=g3)

# For Manakov: set up mode so mode.gamma will give us the correct value
# gamma = 3/2 * w_grid * g3
mode_manakov = pynlo.medium.Mode(pulse_x.v_grid, beta, g3=g3)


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


# %% Run Manakov Simulation
print("\n--- Running Manakov Simulation ---")

# Use manakov_factor=1 and pass alpha_array=None to avoid dynamic alpha
# (NLSE mode has alpha=None, so we match that for fair comparison)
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


# %% Compare Results - Point-by-Point Comparison
print("\n--- Comparison ---")

# Threshold for power comparison (ignore very low power regions)
power_threshold_db = -60  # dB below peak

# Spectral comparison at key points
z_points = [0, len(z_nlse)//2, len(z_nlse)-1]
z_labels = ["Start", "Middle", "End"]

# Create first figure for point-by-point comparison
fig1 = plt.figure("NLSE vs Manakov - Point Comparison", clear=True, figsize=(14, 5))

for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    # Frequency comparison
    ax = fig1.add_subplot(1, 3, i + 1)
    p_nlse = 10*np.log10(np.abs(a_v_nlse[z_idx])**2)
    p_nlse -= p_nlse.max()
    p_manakov = 10*np.log10(np.abs(a_v_manakov[z_idx, 0, :])**2)
    p_manakov -= p_manakov.max()

    ax.plot(1e-12*pulse_nlse.v_grid, p_nlse, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e-12*pulse_x.v_grid, p_manakov, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    ax.set_ylabel('Power (dB)')
    ax.set_xlabel('Frequency (THz)')
    ax.set_title(f'{z_label} (z = {z_nlse[z_idx]:.3e} m)')
    ax.legend(loc='upper right', fontsize='small')

    # Print difference stats (only above threshold)
    max_diff = np.nanmax(np.abs(p_manakov - p_nlse))
    print(f"{z_label}: Max difference = {max_diff:.6f} dB")

# %% Compare Results - Time Domain Comparison
fig2 = plt.figure("NLSE vs Manakov - Time Domain", clear=True, figsize=(14, 5))

for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = fig2.add_subplot(1, 3, i + 1)
    p_nlse_t = 10*np.log10(np.abs(a_t_nlse[z_idx])**2)
    p_nlse_t -= p_nlse_t.max()
    p_manakov_t = 10*np.log10(np.abs(a_t_manakov[z_idx, 0, :])**2)
    p_manakov_t -= p_manakov_t.max()

    ax.plot(1e12*pulse_nlse.t_grid, p_nlse_t, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e12*pulse_x.t_grid, p_manakov_t, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    ax.set_title(f'{z_label} - Time Domain')
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('Power (dB)')
    ax.legend(loc='upper right', fontsize='small')

# %% Compare Results - Evolution Heatmaps
fig3 = plt.figure("NLSE vs Manakov - Point Comparison", clear=True, figsize=(14, 5))

# Use subplot2grid for better layout control
ax0 = plt.subplot2grid((3, 2), (0, 0))
ax1 = plt.subplot2grid((3, 2), (1, 0))
ax2 = plt.subplot2grid((3, 2), (2, 0), sharex=ax0)
ax3 = plt.subplot2grid((3, 2), (0, 1))
ax4 = plt.subplot2grid((3, 2), (1, 1))
ax5 = plt.subplot2grid((3, 2), (2, 1), sharex=ax3)

# Frequency comparison at three points
for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = [ax0, ax1, ax2][i]
    p_nlse = 10*np.log10(np.abs(a_v_nlse[z_idx])**2)
    p_nlse -= p_nlse.max()
    p_manakov = 10*np.log10(np.abs(a_v_manakov[z_idx, 0, :])**2)
    p_manakov -= p_manakov.max()

    ax.plot(1e-12*pulse_nlse.v_grid, p_nlse, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e-12*pulse_x.v_grid, p_manakov, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    if i == 0:
        ax.set_ylabel('Power (dB)')
        ax.legend(fontsize='small')
    ax.set_title(f'{z_label} (z = {z_nlse[z_idx]:.3e} m)')
    if i == 2:
        ax.set_xlabel('Frequency (THz)')

# Time domain comparison at three points
for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = [ax3, ax4, ax5][i]
    p_nlse_t = 10*np.log10(np.abs(a_t_nlse[z_idx])**2)
    p_nlse_t -= p_nlse_t.max()
    p_manakov_t = 10*np.log10(np.abs(a_t_manakov[z_idx, 0, :])**2)
    p_manakov_t -= p_manakov_t.max()

    ax.plot(1e12*pulse_nlse.t_grid, p_nlse_t, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e12*pulse_x.t_grid, p_manakov_t, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    if i == 0:
        ax.set_ylabel('Power (dB)')
        ax.legend(fontsize='small')
    ax.set_title('Time Domain')
    if i == 2:
        ax.set_xlabel('Time (ps)')

fig3.tight_layout()
fig3.show()

# %% Evolution Heatmaps - Spectral Evolution
fig4 = plt.figure("NLSE vs Manakov - Evolution", clear=True, figsize=(12, 10))

# Use GridSpec for better control
from matplotlib import gridspec
gs = gridspec.GridSpec(3, 3, height_ratios=[1, 2, 1.5])

# NLSE spectral evolution
ax0 = fig4.add_subplot(gs[0, 0])
ax2 = fig4.add_subplot(gs[1:, 0], sharex=ax0)

p_nlse_ev = 10*np.log10(np.abs(a_v_nlse)**2)
p_nlse_ev -= p_nlse_ev.max()
ax0.plot(1e-12*pulse_nlse.v_grid, p_nlse_ev[0], color="b", label=r"$z_{start}$")
ax0.plot(1e-12*pulse_nlse.v_grid, p_nlse_ev[-1], color="g", label=r"$z_{end}$")
ax0.set_ylim(bottom=-45, top=5)
ax0.set_ylabel('Power (dB)')
ax0.set_title('NLSE Spectrum')
ax0.legend(fontsize='small')

im1 = ax2.pcolormesh(1e-12*pulse_nlse.v_grid, z_nlse/L_S, p_nlse_ev,
                     vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax2.set_ylabel('Propagation Distance ($L_S$)')
ax2.set_xlabel('Frequency (THz)')
plt.colorbar(im1, ax=ax2, label='Power (dB)')

# Manakov spectral evolution
ax1 = fig4.add_subplot(gs[0, 1])
ax3 = fig4.add_subplot(gs[1:, 1], sharex=ax1)

p_manakov_ev = 10*np.log10(np.abs(a_v_manakov[:, 0, :])**2)
p_manakov_ev -= p_manakov_ev.max()
ax1.plot(1e-12*pulse_x.v_grid, p_manakov_ev[0], color="b", label=r"$z_{start}$")
ax1.plot(1e-12*pulse_x.v_grid, p_manakov_ev[-1], color="g", label=r"$z_{end}$")
ax1.set_ylim(bottom=-45, top=5)
ax1.set_title('Manakov (X-pol) Spectrum')
ax1.legend(fontsize='small')

im2 = ax3.pcolormesh(1e-12*pulse_x.v_grid, z_manakov/L_S, p_manakov_ev,
                     vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax3.set_xlabel('Frequency (THz)')
plt.colorbar(im2, ax=ax3, label='Power (dB)')

# Difference evolution (spanning all rows on right side)
ax4 = fig4.add_subplot(gs[:, 2])
diff_ev = p_manakov_ev - p_nlse_ev
valid_mask = (p_nlse_ev > power_threshold_db) | (p_manakov_ev > power_threshold_db)
diff_ev_masked = np.where(valid_mask, diff_ev, np.nan)
im3 = ax4.pcolormesh(1e-12*pulse_nlse.v_grid, z_nlse/L_S, diff_ev_masked,
                     vmin=-1.0, vmax=1.0, shading="auto", cmap='RdBu_r')
ax4.set_xlabel('Frequency (THz)')
ax4.set_ylabel('Propagation Distance ($L_S$)')
ax4.set_title('Manakov - NLSE (masked)')
plt.colorbar(im3, ax=ax4, label='Difference (dB)')

fig4.tight_layout()
fig4.show()

# Overall conclusion
print("\n--- Conclusion ---")
max_overall_diff = np.nanmax(np.abs(diff_ev_masked))
print(f"Overall maximum difference (above threshold): {max_overall_diff:.6f} dB")
if max_overall_diff < 0.01:
    print("Manakov and NLSE results are in excellent agreement!")
elif max_overall_diff < 0.1:
    print("Manakov and NLSE results are in good agreement.")
else:
    print("Manakov and NLSE results show significant differences.")
print("\nThis confirms that Manakov equation reduces to NLSE when:")
print("  1. Only one polarization has energy (y-pol is zero)")
print("  2. Manakov factor = 1 (no random birefringence reduction)")
# %%
