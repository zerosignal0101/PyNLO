# -*- coding: utf-8 -*-
"""
Run PyNLO Manakov simulation and save results for comparison.

This script runs the PyNLO Manakov solver and saves the evolution data
to a .npz file for later comparison with the reference implementation.

Parameters from reference (D:\C-Codes\Optical-Networks\isrs-gn-2023\manakov-wdm-cw-cupy.py):
- N = 2^20 points
- fs = 128 THz
- L = 200 km (TEST: use short distance)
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
"""

# %% Imports
import numpy as np
from scipy.constants import c, pi

import pynlo
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")

# %% Configuration - Match Reference Implementation
print("=== PyNLO Manakov Simulation ===")

# --- Grid Parameters ---
N = 2**20                          # Number of points (match reference)
fs = 128.0 * 1e12                  # Sampling frequency [Hz]
dt = 1.0 / fs
T_range = N * dt

# --- Physical Parameters ---
L = 5.0 * 1e3                     # TEST: Short distance = 5 km (for quick debugging)
lambda0 = 1575e-9                  # Reference center wavelength [m]
f0 = c / lambda0                   # Reference center frequency [Hz]
omega0 = 2 * pi * f0

# --- Dispersion Parameters (G.652 SSMF) ---
beta2 = -21.67e-27                 # s^2/m
beta3 = 0.12e-39                   # s^3/m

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
local_error = 1e-2                # Error tolerance (relaxed for faster testing)
n_records = 101                   # Number of recording points
save_z_points = np.linspace(0, L, n_records)

print(f"Grid: N={N:,}, fs={fs/1e12:.1f} THz")
print(f"Length: L={L/1000:.1f} km (TEST MODE)")
print(f"Center wavelength: {lambda0*1e9:.1f} nm ({f0/1e12:.3f} THz)")
print(f"Channels: {num_channels} @ {spacing_ghz} GHz spacing")
print(f"Power per channel: {P_per_channel_dbm} dBm")

# %% Load Reference Alpha Data
print("\n=== Loading Reference Alpha Data ===")

ref_path = "D:/C-Codes/Optical-Networks/isrs-gn-2023/ssfm_evolution.npz"
ref_data = np.load(ref_path)

ref_f_hz = ref_data["f_hz"]         # frequency grid [Hz] (relative to f0)
ref_alpha_db = ref_data["alpha_db"]

print(f"Reference data loaded from: {ref_path}")
print(f"  f range: {ref_f_hz[0]/1e12:.3f} to {ref_f_hz[-1]/1e12:.3f} THz relative")
print(f"  alpha_db range: {ref_alpha_db.min():.4f} to {ref_alpha_db.max():.4f} dB/m")

# %% Create CW WDM Signal
print("\n=== Creating CW WDM Signal ===")

# Convert dBm to Watts
def dbm_to_watt(dbm_value):
    return 10**((dbm_value - 30) / 10)

# Channel frequency planning (match reference)
channel_freqs = f0 + (np.arange(num_channels) - (num_channels-1)/2) * (spacing_ghz * 1e9)
P_per_channel_W = dbm_to_watt(P_per_channel_dbm)

# Initialize x and y polarization time-domain signals
Ax_t = np.zeros(N, dtype=np.complex128)
Ay_t = np.zeros(N, dtype=np.complex128)

# Generate WDM signal with random phases and random polarization
print(f"Generating {num_channels} WDM channels...")
np.random.seed(42)  # Fixed seed for reproducibility

for i, f_ch in enumerate(channel_freqs):
    # Create narrowband signal in frequency domain
    freq_local = np.fft.fftfreq(N, d=dt)
    mask = np.abs(freq_local - (f_ch - f0)) < (ch_width / 2)

    # Fill with random phase
    noise_spec = np.exp(1j * np.random.uniform(0, 2*np.pi, N)) * mask
    ch_t = np.fft.ifft(noise_spec)

    # Normalize power
    current_p = np.mean(np.abs(ch_t)**2)
    ch_t = ch_t * np.sqrt(P_per_channel_W / (current_p + 1e-12))

    # Random polarization
    u1, u2 = np.random.rand(2)
    theta = np.arcsin(np.sqrt(u1))
    phi = 2 * np.pi * u2
    Ax_t += ch_t * np.cos(theta)
    Ay_t += ch_t * np.exp(1j * phi) * np.sin(theta)

    if i % 50 == 0:
        print(f"  Channel {i} at {f_ch/1e12:.3f} THz")

total_power = np.mean(np.abs(Ax_t)**2 + np.abs(Ay_t)**2)
print(f"Total power: {total_power:.4e} W")

# Create PyNLO pulses from time-domain signals
def create_pynlo_pulse_from_time_signal(A_t, f0, N, dv):
    """Create a PyNLO pulse from a time-domain signal (CW WDM signal)."""
    # Create PyNLO pulse with full N=2^20 frequency grid
    pulse = pynlo.light.Pulse(
        n=N,
        v_ref=f0,  # Center frequency
        dv=dv,
        v0=f0
    )

    # Convert to frequency domain
    A_v = np.fft.fft(A_t)

    # For PyNLO, we need to create the appropriate root-power spectrum
    # The power spectrum p_v = |A_v|^2 * dt / N for proper normalization
    # PyNLO expects a_v such that e_p = sum(|a_v|^2 * dv)

    # Calculate time window
    dt = 1 / dv / N
    dv = pulse.dv

    # Calculate power spectrum properly normalized
    p_v = np.abs(A_v)**2 * dt / N

    # Set root-power spectrum
    pulse.a_v = np.sqrt(p_v) * np.exp(1j * np.angle(A_v))

    return pulse

print("Creating PyNLO pulses...")
dv_pulse = fs / N  # Frequency step
pulse_x = create_pynlo_pulse_from_time_signal(Ax_t, f0, N, dv_pulse)
pulse_y = create_pynlo_pulse_from_time_signal(Ay_t, f0, N, dv_pulse)

print(f"Pulse x: n={pulse_x.n}, energy={pulse_x.e_p:.4e} J")
print(f"Pulse y: n={pulse_y.n}, energy={pulse_y.e_p:.4e} J")

# %% Create Mode with Dynamic Alpha and Gamma
print("\n=== Creating Mode ===")

# Calculate A_eff as function of wavelength
lambda_grid = c / pulse_x.v_grid
A_eff_array = A_eff_ref + slope_A_eff * (lambda_grid - lambda_ref)

# Calculate dynamic gamma
omega_abs = 2 * pi * pulse_x.v_grid
gamma_array = (omega_abs * n2_fiber) / (c * A_eff_array) * manakov_factor

# Calculate dynamic alpha from reference data
alpha_db_interp = np.interp(
    pulse_x.v_grid - f0,
    ref_f_hz,
    ref_alpha_db
)
alpha_array = alpha_db_interp / (10 * np.log10(np.exp(1)) * 1000)  # dB/m to Np/m

# Calculate dispersion
omega = 2 * pi * (pulse_x.v_grid - f0)
beta = beta2 / 2 * omega**2 + beta3 / 6 * omega**3

# Calculate Raman response (frequency domain)
# PyNLO uses rfft for Raman convolution, which requires N//2+1 points
t_raman = np.linspace(0, T_range, N, endpoint=False)
hr_t = (tau1**2 + tau2**2) / (tau1 * tau2**2) * np.exp(-t_raman/tau2) * np.sin(t_raman/tau1)
hr_t[t_raman < 0] = 0

# Use rfft to match PyNLO's implementation
rv_grid = np.fft.rfftfreq(N, d=dt)
r3 = np.conj(np.fft.rfft(hr_t)) * dt

# Create mode with Raman response
mode = pynlo.medium.Mode(
    pulse_x.v_grid,
    beta=beta,
    g3=ut.chi3.gamma_to_g3(pulse_x.v_grid, gamma_array),
    alpha=alpha_array,
    rv_grid=rv_grid,
    r3=r3
)

print(f"Mode created with dynamic alpha and gamma")
print(f"  Alpha range: {alpha_array.min()*10*np.log10(np.exp(1))*1000:.4f} to {alpha_array.max()*10*np.log10(np.exp(1))*1000:.4f} dB/m")
print(f"  Gamma at f0: {gamma_array[np.argmin(np.abs(pulse_x.v_grid - f0))]:.4e} /W/m")

# %% Run PyNLO Manakov Simulation
print(f"\n=== Running PyNLO Manakov Simulation ({L/1000:.1f} km) ===")

# Create Manakov model
model = pynlo.model.Manakov(
    [pulse_x, pulse_y],
    mode,
    manakov_factor=manakov_factor,
    n2=n2_fiber,
    A_eff=A_eff_array,
    lambda_ref=lambda_ref,
    alpha_array=alpha_array,
    fiber_type=None
)

# Estimate step size
dz = model.estimate_step_size(local_error=local_error)
print(f"Estimated step size: {dz:.2f} m")

# Run simulation
print(f"Simulating with {n_records} recording points...")
import time
start_time = time.time()

result = model.simulate(
    save_z_points,
    dz=dz,
    local_error=local_error,
    plot=None
)

elapsed = time.time() - start_time
print(f"Simulation complete in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")

py_pulse_x, py_pulse_y = result.pulse
py_z = result.z
py_a_t = result.a_t
py_a_v = result.a_v

print(f"  Output z points: {len(py_z)}")
print(f"  a_v shape: {py_a_v.shape}")

# %% Save Evolution Data
print("\n=== Saving Evolution Data ===")

# Calculate frequency offset grid
py_f_offset = py_pulse_x.v_grid - f0

# Calculate total PSD (x + y) with gain compensation
# Match reference format: psd_w_hz = (|Ax|^2 + |Ay|^2) * (dt/N)
dt = pulse_x.dt
psd_total = (np.abs(py_a_v[:, 0, :])**2 + np.abs(py_a_v[:, 1, :])**2) * (dt / N)

# Apply gain compensation (same as reference)
signal_margin = 200e9
freq_min = channel_freqs[0] - f0 - signal_margin
freq_max = channel_freqs[-1] - f0 + signal_margin

signal_mask = (py_f_offset >= freq_min) & (py_f_offset <= freq_max)

# Calculate compensation factors
comp_factors = np.zeros((len(py_z), len(py_f_offset)), dtype=np.float64)
comp_factors[:, signal_mask] = np.exp(alpha_array[signal_mask] * py_z[:, np.newaxis])

psd_total_comp = psd_total * comp_factors

# Extract signal region
signal_indices = np.where(signal_mask)[0]
f_hz_signal = py_f_offset[signal_indices]
psd_signal = psd_total_comp[:, signal_indices]
alpha_signal = alpha_array[signal_mask] * 10 / np.log(10) * 1000  # Convert to dB/m

# Save to .npz file
output_file = "pynlo_manakov_evolution.npz"
np.savez_compressed(
    output_file,
    z_m=py_z,
    f_hz=f_hz_signal,
    psd_w_hz=psd_signal.astype(np.float32),
    ch_freq_hz=channel_freqs,
    ch_width_hz=ch_width,
    center_freq_hz=f0,
    ch_spacing_hz=spacing_ghz * 1e9,
    alpha_db=alpha_signal
)

file_size_mb = np.sum([v.nbytes for v in [py_z, f_hz_signal, psd_signal]]) / 1024**2
print(f"✓ Evolution data saved to: {output_file} ({file_size_mb:.1f} MB)")

print("\n=== Summary ===")
print(f"PyNLO Manakov simulation completed for {L/1000:.1f} km")
print(f"Output saved to: {output_file}")
print(f"Run comparison script to compare with reference:")
print(f"  python tests/compare_manakov_results.py")