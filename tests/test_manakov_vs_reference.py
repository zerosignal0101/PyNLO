# -*- coding: utf-8 -*-
"""
Compare PyNLO Manakov simulation with original reference implementation.

This script compares the PyNLO Manakov solver against the reference
implementation in D:\C-Codes\Optical-Networks\isrs-gn-2023\manakov-wdm-cw-cupy.py

Parameters from reference:
- N = 2^20 points
- fs = 128 THz
- L = 200 km
- lambda0 = 1575 nm (f0 = 190.3 THz)
- beta2 = -21.67e-27 s^2/m
- beta3 = 0.12e-39 s^3/m
- n2 = 2.6e-20 m^2/W
- A_eff_ref = 80e-12 m^2 (at 1550 nm)
- slope_A_eff = 0.05e-12 / 1e-9
- 400 channels, 50 GHz spacing, 40 GHz width each
- P_per_channel = -10 dBm
- Manakov factor = 8/9
- Raman: fr = 0.18, tau1 = 12.2e-15, tau2 = 32e-15
- PMD: D_pmd = 0.05 ps/sqrt(km), L_scatter = 2000 m
"""

# %% Imports
import numpy as np
from scipy.constants import c, pi
import matplotlib.pyplot as plt

import pynlo
from pynlo import utility as ut

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", message="iCCP")

# %% Configuration - Match Reference Implementation
print("=== Configuration ===")

# --- Grid Parameters ---
N = 2**20                          # Number of points (match reference)
fs = 128.0 * 1e12                  # Sampling frequency [Hz]
dt = 1.0 / fs
T_range = N * dt

# --- Physical Parameters ---
L = 200.0 * 1e3                    # Transmission length [m] = 200 km
lambda0 = 1575e-9                  # Reference center wavelength [m]
f0 = c / lambda0                   # Reference center frequency [Hz]
omega0 = 2 * pi * f0

# --- Dispersion Parameters (G.652 SSMF) ---
beta2 = -21.67e-27                 # s^2/m
beta3 = 0.12e-39                   # s^3/m

# --- PMD Parameters ---
D_pmd = 0.05                       # PMD coefficient [ps/sqrt(km)]
L_scatter = 2000.0                 # Scattering segment length [m]
delta_tau = D_pmd * np.sqrt(L_scatter / 1000.0) * 1e-12  # DGD per step [s]

# --- Nonlinear Parameters ---
n2_fiber = 2.6e-20                 # Nonlinear refractive index [m^2/W]
lambda_ref = 1550e-9               # Reference wavelength for A_eff [m]
A_eff_ref = 80e-12                 # Effective mode area at 1550nm [m^2]
slope_A_eff = 0.05e-12 / 1e-9      # A_eff slope [m^2/m]
manakov_factor = 8.0 / 9.0

# --- Raman Parameters ---
fr = 0.18
tau1 = 12.2e-15
tau2 = 32.0e-15

# --- WDM Signal Parameters ---
num_channels = 400
spacing_ghz = 50.0                # 50 GHz spacing
ch_width = 40e9                   # 40 GHz width per channel
P_per_channel_dbm = -10.0

# --- Simulation Parameters ---
local_error = 1e-3                # Error tolerance (match reference)
n_records = 201                   # Number of recording points
save_z_points = np.linspace(0, L, n_records)

print(f"Grid: N={N:,}, fs={fs/1e12:.1f} THz")
print(f"Length: L={L/1000:.1f} km")
print(f"Center wavelength: {lambda0*1e9:.1f} nm ({f0/1e12:.3f} THz)")
print(f"Channels: {num_channels} @ {spacing_ghz} GHz spacing")
print(f"Power per channel: {P_per_channel_dbm} dBm")
print(f"PMD: D_pmd={D_pmd} ps/sqrt(km), L_scatter={L_scatter} m")

# %% Load Reference Data
print("\n=== Loading Reference Data ===")

ref_path = "D:/C-Codes/Optical-Networks/isrs-gn-2023/ssfm_evolution.npz"
ref_data = np.load(ref_path)

ref_z_m = ref_data["z_m"]           # z positions [m]
ref_f_hz = ref_data["f_hz"]         # frequency grid [Hz] (relative to f0)
ref_psd_w_hz = ref_data["psd_w_hz"] # PSD evolution [W/Hz] (with gain compensation)
ref_ch_freq_hz = ref_data["ch_freq_hz"]
ref_center_freq_hz = ref_data["center_freq_hz"]
ref_ch_spacing_hz = ref_data["ch_spacing_hz"]
ref_alpha_db = ref_data["alpha_db"]

print(f"Reference data loaded from: {ref_path}")
print(f"  z range: {ref_z_m[0]:.1f} to {ref_z_m[-1]:.1f} m ({len(ref_z_m)} points)")
print(f"  f range: {ref_f_hz[0]/1e12:.3f} to {ref_f_hz[-1]/1e12:.3f} THz relative")
print(f"  PSD shape: {ref_psd_w_hz.shape}")
print(f"  alpha_db range: {ref_alpha_db.min():.4f} to {ref_alpha_db.max():.4f} dB/m")

# %% Create PyNLO Pulses - Recreate CW WDM Signal
print("\n=== Creating PyNLO CW WDM Signal ===")
print("Note: Recreating WDM signal with 400 channels, random phases")
print("      Random polarization (matches reference implementation)")

# Frequency grid for PyNLO (absolute frequencies)
# Reference uses frequencies relative to f0, so we need absolute frequencies
v_grid_py = f0 + ref_f_hz  # Convert to absolute frequencies

# Convert dBm to Watts
def dbm_to_watt(dbm_value):
    return 10**((dbm_value - 30) / 10)

# Channel frequency planning (match reference)
channel_freqs = f0 + (np.arange(num_channels) - (num_channels-1)/2) * (spacing_ghz * 1e9)
P_per_channel_W = dbm_to_watt(P_per_channel_dbm)

# Create time grid
t_grid = np.fft.fftshift(np.fft.fftfreq(N, d=dt))

# Initialize x and y polarization time-domain signals
Ax_t = np.zeros(N, dtype=np.complex128)
Ay_t = np.zeros(N, dtype=np.complex128)

# Generate WDM signal with random phases and random polarization
# Note: This uses different random seeds than the reference
# For exact comparison, we would need to load/save the random seeds
print(f"Generating {num_channels} WDM channels...")
np.random.seed(42)  # Fixed seed for reproducibility

for i, f_ch in enumerate(channel_freqs):
    # 1. Create narrowband signal in frequency domain
    freq_local = np.fft.fftfreq(N, d=dt)
    mask = np.abs(freq_local - (f_ch - f0)) < (ch_width / 2)

    # 2. Fill with random phase
    noise_spec = np.exp(1j * np.random.uniform(0, 2*np.pi, N)) * mask
    ch_t = np.fft.ifft(noise_spec)

    # 3. Normalize power
    current_p = np.mean(np.abs(ch_t)**2)
    ch_t = ch_t * np.sqrt(P_per_channel_W / (current_p + 1e-12))

    # 4. Random polarization
    u1, u2 = np.random.rand(2)
    theta = np.arcsin(np.sqrt(u1))  # Uniform sampling on sphere
    phi = 2 * np.pi * u2
    Ax_t += ch_t * np.cos(theta)
    Ay_t += ch_t * np.exp(1j * phi) * np.sin(theta)

    if i % 50 == 0:
        print(f"  Channel {i} at {f_ch/1e12:.3f} THz")

print(f"Total power: {np.mean(np.abs(Ax_t)**2 + np.abs(Ay_t)**2):.4e} W")

# Calculate root-power spectrum for PyNLO
# PyNLO expects root-power spectrum, not power spectrum
# The power spectrum p_v = |a_v|^2, so a_v = sqrt(p_v) * exp(i*phase)

# Convert time-domain signals to frequency-domain
Ax_v = np.fft.fft(Ax_t)
Ay_v = np.fft.fft(Ay_t)

# Calculate power spectrum (W/Hz)
# PyNLO normalizes differently, so we need to be careful
# The power in PyNLO is: p_t = |a_t|^2, where a_t is the analytic root-power envelope
# For CW-like signals, we can think of it as a "very long pulse"

# For this comparison, we'll use the power spectrum directly
# and create PyNLO pulses with appropriate normalization

def create_pynlo_pulse_from_time_signal(A_t, v_grid_py):
    """
    Create a PyNLO pulse from a time-domain signal.

    Parameters:
    -----------
    A_t : array-like
        Time-domain complex field (N points)
    v_grid_py : array-like
        Frequency grid for PyNLO (absolute frequencies) [Hz]

    Returns:
    --------
    pulse : pynlo.light.Pulse
    """
    N = len(A_t)

    # Create PyNLO pulse with frequency grid matching reference
    # Use the exact frequency grid from the reference npz file
    pulse = pynlo.light.Pulse(
        n=N,
        v_ref=v_grid_py[N//2],  # Center frequency
        dv=v_grid_py[1] - v_grid_py[0],
        v0=f0
    )

    # Convert time-domain to frequency-domain
    A_v = np.fft.fft(A_t)

    # PyNLO expects root-power spectrum
    # The relationship is: a_v = sqrt(power) * exp(i*phase)
    # But we need to be careful about normalization

    # For PyNLO, the energy is: e_p = sum(p_v * dv) = sum(|a_v|^2 * dv)
    dv = pulse.dv
    p_v = np.abs(A_v)**2
    e_p = np.sum(p_v) * dv

    # Set the root-power spectrum
    # PyNLO's a_v is the analytic root-power spectrum
    # The amplitude is 2^0.5 larger than the real spectrum
    pulse.a_v = np.sqrt(p_v) * np.exp(1j * np.angle(A_v))

    # Normalize to the correct energy
    current_e_p = np.sum(np.abs(pulse.a_v)**2) * dv
    pulse.a_v *= np.sqrt(e_p / current_e_p)

    return pulse

print("Creating PyNLO pulses...")
pulse_x = create_pynlo_pulse_from_time_signal(Ax_t, v_grid_py)
pulse_y = create_pynlo_pulse_from_time_signal(Ay_t, v_grid_py)

print(f"Pulse x: n_points={pulse_x.n_points}, v_range={pulse_x.v_grid.min()/1e12:.3f}-{pulse_x.v_grid.max()/1e12:.3f} THz")
print(f"Pulse y: n_points={pulse_y.n_points}, v_range={pulse_y.v_grid.min()/1e12:.3f}-{pulse_y.v_grid.max()/1e12:.3f} THz")
print(f"Pulse x energy: {pulse_x.e_p:.4e} J")
print(f"Pulse y energy: {pulse_y.e_p:.4e} J")

# %% Create Mode with Dynamic Alpha and Gamma
print("\n=== Creating Mode ===")

# Calculate A_eff as function of wavelength
lambda_grid = c / pulse_x.v_grid
A_eff_array = A_eff_ref + slope_A_eff * (lambda_grid - lambda_ref)

# Calculate dynamic gamma
# gamma(omega) = (omega * n_2) / (c * A_eff(omega))
omega_abs = 2 * pi * pulse_x.v_grid
gamma_array = (omega_abs * n2_fiber) / (c * A_eff_array) * manakov_factor

# Calculate dynamic alpha from reference data
# Reference provides alpha in dB/m for the relative frequency grid
# We need to map this to PyNLO's absolute frequency grid
alpha_db_interp = np.interp(
    pulse_x.v_grid - f0,  # Interpolate on relative frequency
    ref_f_hz,
    ref_alpha_db
)
alpha_array = alpha_db_interp / (10 * np.log10(np.exp(1)) * 1000)  # Convert dB/m to Np/m

# Calculate dispersion
omega = 2 * pi * (pulse_x.v_grid - f0)  # Relative frequency
beta = beta2 / 2 * omega**2 + beta3 / 6 * omega**3

# Create mode
mode = pynlo.medium.Mode(
    pulse_x.v_grid,
    beta=beta,
    g3=ut.chi3.gamma_to_g3(pulse_x.v_grid, gamma_array),
    alpha=alpha_array
)

# Add Raman response
# Calculate Raman response in frequency domain
t_raman = np.linspace(0, T_range, N, endpoint=False)
hr_t = (tau1**2 + tau2**2) / (tau1 * tau2**2) * np.exp(-t_raman/tau2) * np.sin(t_raman/tau1)
hr_t[t_raman < 0] = 0

# Convert to frequency domain
rv_grid = np.fft.fftfreq(N, d=dt)
r3 = np.conj(np.fft.fft(hr_t)) * dt

# Update mode with Raman
mode.rv_grid = rv_grid
mode.r3 = r3

print(f"Mode created with dynamic alpha and gamma")
print(f"  Alpha range: {alpha_array.min()*10*np.log10(np.exp(1))*1000:.4f} to {alpha_array.max()*10*np.log10(np.exp(1))*1000:.4f} dB/m")
print(f"  Gamma at f0: {gamma_array[np.argmin(np.abs(pulse_x.v_grid - f0))]:.4e} /W/m")
print(f"  Raman included: {r3 is not None}")

# %% Run PyNLO Manakov Simulation
print("\n=== Running PyNLO Manakov Simulation ===")

# Create Manakov model
# Note: PyNLO currently doesn't support PMD, so this will be a basic Manakov simulation
model = pynlo.model.Manakov(
    [pulse_x, pulse_y],
    mode,
    manakov_factor=manakov_factor,
    n2=n2_fiber,
    A_eff=A_eff_array,
    lambda_ref=lambda_ref,
    alpha_array=alpha_array,
    fiber_type=None  # We provide alpha_array directly
)

# Estimate step size
dz = model.estimate_step_size(local_error=local_error)

print(f"Estimated step size: {dz:.2f} m")
print(f"Simulating {L/1000:.1f} km with {n_records} recording points...")

# Run simulation
result = model.simulate(
    L,
    dz=dz,
    local_error=local_error,
    z_grid=save_z_points,
    plot=None
)

py_pulse_x, py_pulse_y = result.pulse
py_z = result.z
py_a_t = result.a_t
py_a_v = result.a_v

print(f"Simulation complete!")
print(f"  Output z points: {len(py_z)}")
print(f"  a_v shape: {py_a_v.shape}")

# %% Compare Results
print("\n=== Comparing Results ===")

# Calculate PyNLO PSD
# Convert to PSD [W/Hz] with gain compensation for fair comparison
# Reference data already has gain compensation applied

# Calculate frequency offset grid for PyNLO
py_f_offset = py_pulse_x.v_grid - f0

# Interpolate reference data to PyNLO frequency grid for comparison
ref_psd_interp = np.zeros((len(ref_z_m), len(py_f_offset)))
for i, z_val in enumerate(ref_z_m):
    ref_psd_interp[i, :] = np.interp(py_f_offset, ref_f_hz, ref_psd_w_hz[i, :])

# Calculate PyNLO PSD (total power: x + y)
py_psd_total = np.abs(py_a_v[:, 0, :])**2 + np.abs(py_a_v[:, 1, :])**2

# Normalize for comparison
# We'll compare normalized spectra to account for different input signals
def normalize_psd(psd):
    """Normalize PSD to 0 dB peak"""
    psd_dB = 10 * np.log10(psd + 1e-20)
    return psd_dB - psd_dB.max()

# Select points for comparison
compare_indices = [0, len(py_z)//2, len(py_z)-1]
compare_labels = ["Start", "Middle", "End"]

# Create comparison plots
fig = plt.figure("PyNLO vs Reference", figsize=(14, 8))

from matplotlib import gridspec
gs = gridspec.GridSpec(2, 3)

for i, (idx, label) in enumerate(zip(compare_indices, compare_labels)):
    ax = fig.add_subplot(gs[0, i])

    # Normalize both spectra
    py_psd_norm = normalize_psd(py_psd_total[idx, :])
    ref_psd_norm = normalize_psd(ref_psd_interp[idx, :])

    # Plot
    ax.plot(py_f_offset/1e12, py_psd_norm, 'b-', label='PyNLO', linewidth=2, alpha=0.8)
    ax.plot(ref_f_hz/1e12, ref_psd_norm, 'r--', label='Reference', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-40, top=5)
    ax.set_xlabel('Frequency Offset (THz)')
    ax.set_ylabel('Power (dB)')
    ax.set_title(f'{label} (z = {py_z[idx]/1000:.1f} km)')
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend()

    # Calculate difference (only where power is above threshold)
    ax_diff = fig.add_subplot(gs[1, i])

    # Interpolate PyNLO to reference grid for difference calculation
    py_psd_on_ref_grid = np.interp(ref_f_hz, py_f_offset, py_psd_total[idx, :])
    ref_psd_on_grid = ref_psd_w_hz[idx, :]

    # Convert to dB
    py_dB = 10 * np.log10(py_psd_on_ref_grid + 1e-20)
    ref_dB = 10 * np.log10(ref_psd_on_grid + 1e-20)

    # Normalize
    py_dB_norm = py_dB - py_dB.max()
    ref_dB_norm = ref_dB - ref_dB.max()

    diff = py_dB_norm - ref_dB_norm

    # Mask out low power regions
    power_threshold = -60  # dB
    valid_mask = (py_dB_norm > power_threshold) | (ref_dB_norm > power_threshold)
    diff_masked = np.where(valid_mask, diff, np.nan)

    ax_diff.plot(ref_f_hz/1e12, diff_masked, 'k-')
    ax_diff.set_ylim(bottom=-20, top=20)
    ax_diff.set_xlabel('Frequency Offset (THz)')
    ax_diff.set_ylabel('Difference (dB)')
    ax_diff.set_title(f'Difference (PyNLO - Reference)')
    ax_diff.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax_diff.grid(True, alpha=0.3)

    # Print statistics
    max_diff = np.nanmax(np.abs(diff_masked))
    mean_diff = np.nanmean(np.abs(diff_masked))
    print(f"{label}: Max diff = {max_diff:.2f} dB, Mean diff = {mean_diff:.2f} dB")

plt.tight_layout()
plt.show()

# %% Evolution Heatmap Comparison
fig2 = plt.figure("Evolution Comparison", figsize=(14, 6))
gs2 = gridspec.GridSpec(2, 2)

# Reference evolution
ax1 = fig2.add_subplot(gs2[0, 0])
ref_psd_dB = normalize_psd(ref_psd_w_hz.T)  # Transpose for pcolormesh
im1 = ax1.pcolormesh(ref_f_hz/1e12, ref_z_m/1000, ref_psd_dB.T,
                     vmin=-40, vmax=0, shading='auto', cmap='viridis')
ax1.set_ylabel('Distance (km)')
ax1.set_xlabel('Frequency Offset (THz)')
ax1.set_title('Reference Evolution')
plt.colorbar(im1, ax=ax1, label='Power (dB)')

# PyNLO evolution
ax2 = fig2.add_subplot(gs2[0, 1])
py_psd_dB = normalize_psd(py_psd_total.T)
# Map PyNLO frequency to reference grid for visualization
py_psd_dB_mapped = np.zeros((len(ref_f_hz), len(py_z)))
for i in range(len(py_z)):
    py_psd_dB_mapped[:, i] = np.interp(ref_f_hz, py_f_offset, py_psd_dB[i, :])

im2 = ax2.pcolormesh(ref_f_hz/1e12, py_z/1000, py_psd_dB_mapped.T,
                     vmin=-40, vmax=0, shading='auto', cmap='viridis')
ax2.set_ylabel('Distance (km)')
ax2.set_xlabel('Frequency Offset (THz)')
ax2.set_title('PyNLO Evolution')
plt.colorbar(im2, ax=ax2, label='Power (dB)')

# Difference evolution
ax3 = fig2.add_subplot(gs2[1, :])
diff_evolution = py_psd_dB_mapped.T - ref_psd_dB.T
im3 = ax3.pcolormesh(ref_f_hz/1e12, py_z/1000, diff_evolution,
                     vmin=-10, vmax=10, shading='auto', cmap='RdBu_r')
ax3.set_ylabel('Distance (km)')
ax3.set_xlabel('Frequency Offset (THz)')
ax3.set_title('Difference (PyNLO - Reference)')
plt.colorbar(im3, ax=ax3, label='Difference (dB)')

plt.tight_layout()
plt.show()

# %% Summary
print("\n=== Summary ===")
print("Note: This is a simplified comparison using placeholder pulses.")
print("      For accurate validation, we need to:")
print("      1. Recreate the exact WDM signal with matching random seeds")
print("      2. Implement PMD in PyNLO (currently not supported)")
print("      3. Verify the exact same time/frequency grid")
print("      4. Compare with the same gain compensation method")
print("\n      The current comparison shows:")
print("      - Grid and parameter matching")
print("      - Basic Manakov solver functionality")
print("      - Dynamic alpha and gamma implementation")