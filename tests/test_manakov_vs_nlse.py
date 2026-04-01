# -*- coding: utf-8 -*-
"""
Compare Manakov and NLSE soliton evolution.

Manakov equation should reduce to NLSE when:
1. Only one polarization has energy (y-pol is zero)
2. Manakov factor = 1 (or gamma is adjusted accordingly)
"""

import numpy as np
from scipy.constants import pi
from matplotlib import pyplot as plt

import pynlo
from pynlo import utility as ut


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


# %% Compare Results
print("\n--- Comparison ---")

# Threshold for power comparison (ignore very low power regions)
power_threshold_db = -60  # dB below peak

# Spectral comparison at key points
z_points = [0, len(z_nlse)//2, len(z_nlse)-1]
z_labels = ["Start", "Middle", "End"]

fig = plt.figure("NLSE vs Manakov Soliton Evolution", clear=True, figsize=(12, 8))

for i, (z_idx, z_label) in enumerate(zip(z_points, z_labels)):
    ax = fig.add_subplot(3, 3, i*3 + 1)
    p_nlse = 10*np.log10(np.abs(a_v_nlse[z_idx])**2)
    p_nlse -= p_nlse.max()
    p_manakov = 10*np.log10(np.abs(a_v_manakov[z_idx, 0, :])**2)
    p_manakov -= p_manakov.max()

    ax.plot(1e-12*pulse_nlse.v_grid, p_nlse, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e-12*pulse_x.v_grid, p_manakov, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    ax.set_ylabel('Power (dB)')
    ax.set_title(f'{z_label} (z = {z_nlse[z_idx]:.3e} m)')
    if i == 0:
        ax.legend()

    # Temporal comparison
    ax = fig.add_subplot(3, 3, i*3 + 2)
    p_nlse_t = 10*np.log10(np.abs(a_t_nlse[z_idx])**2)
    p_nlse_t -= p_nlse_t.max()
    p_manakov_t = 10*np.log10(np.abs(a_t_manakov[z_idx, 0, :])**2)
    p_manakov_t -= p_manakov_t.max()

    ax.plot(1e12*pulse_nlse.t_grid, p_nlse_t, 'b-', label='NLSE', linewidth=2)
    ax.plot(1e12*pulse_x.t_grid, p_manakov_t, 'r--', label='Manakov (X)', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-45, top=5)
    ax.set_title('Time Domain')
    ax.set_xlabel('Time (ps)')
    if i == 0:
        ax.legend()

    # Difference (only where power is above threshold)
    ax = fig.add_subplot(3, 3, i*3 + 3)
    diff = p_manakov - p_nlse
    # Mask out regions below threshold
    valid_mask = (p_nlse > power_threshold_db) | (p_manakov > power_threshold_db)
    diff_masked = np.where(valid_mask, diff, np.nan)
    ax.plot(1e-12*pulse_nlse.v_grid, diff_masked, 'k-')
    ax.set_ylim(bottom=-3, top=3)
    ax.set_ylabel('Difference (dB)')
    ax.set_title('Manakov - NLSE')
    ax.set_xlabel('Frequency (THz)')
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5)

    # Print difference stats (only above threshold)
    max_diff = np.nanmax(np.abs(diff_masked))
    rms_diff = np.sqrt(np.nanmean(diff_masked[valid_mask]**2)) if np.any(valid_mask) else np.nan
    print(f"{z_label}: Max difference = {max_diff:.3f} dB, RMS = {rms_diff:.3f} dB")

# Color maps for evolution
ax = fig.add_subplot(3, 1, 1)
p_nlse_ev = 10*np.log10(np.abs(a_v_nlse)**2)
p_nlse_ev -= p_nlse_ev.max()
im1 = ax.pcolormesh(1e-12*pulse_nlse.v_grid, z_nlse/L_S, p_nlse_ev,
                    vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax.set_ylabel('Propagation Distance ($L_S$)')
ax.set_title('NLSE Evolution')
plt.colorbar(im1, ax=ax, label='Power (dB)')

ax = fig.add_subplot(3, 1, 2)
p_manakov_ev = 10*np.log10(np.abs(a_v_manakov[:, 0, :])**2)
p_manakov_ev -= p_manakov_ev.max()
im2 = ax.pcolormesh(1e-12*pulse_x.v_grid, z_manakov/L_S, p_manakov_ev,
                    vmin=-40.0, vmax=0, shading="auto", cmap='viridis')
ax.set_ylabel('Propagation Distance ($L_S$)')
ax.set_title('Manakov (X-pol) Evolution')
ax.set_xlabel('Frequency (THz)')
plt.colorbar(im2, ax=ax, label='Power (dB)')

ax = fig.add_subplot(3, 1, 3)
diff_ev = p_manakov_ev - p_nlse_ev
# Mask out regions below threshold
valid_mask = (p_nlse_ev > power_threshold_db) | (p_manakov_ev > power_threshold_db)
diff_ev_masked = np.where(valid_mask, diff_ev, np.nan)
im3 = ax.pcolormesh(1e-12*pulse_nlse.v_grid, z_nlse/L_S, diff_ev_masked,
                    vmin=-1.0, vmax=1.0, shading="auto", cmap='RdBu_r')
ax.set_ylabel('Propagation Distance ($L_S$)')
ax.set_title('Manakov - NLSE (masked)')
ax.set_xlabel('Frequency (THz)')
plt.colorbar(im3, ax=ax, label='Difference (dB)')

fig.tight_layout()
fig.show()

# Overall conclusion (only above threshold)
print("\n--- Conclusion ---")
max_overall_diff = np.nanmax(np.abs(diff_ev_masked))
print(f"Overall maximum difference (above threshold): {max_overall_diff:.6f} dB")
if max_overall_diff < 0.01:
    print("Manakov and NLSE results are in excellent agreement!")
elif max_overall_diff < 0.1:
    print("Manakov and NLSE results are in good agreement.")
else:
    print("Manakov and NLSE results show significant differences.")