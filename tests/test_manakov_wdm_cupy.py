# -*- coding: utf-8 -*-
"""
Manakov WDM Simulation using PyNLO with CuPy backend.

Replicates the functionality of manakov-wdm-cw-cupy.py using PyNLO's
ManakovEquation model with RK4IP stepper, exporting evolution data
to .npz file for comparison.

Parameters replicated from reference:
- Grid: N=2^20, fs=128 THz
- Fiber: L=200 km, beta2=-21.67e-27 s²/m, beta3=0.12e-39 s³/m
- Nonlinear: n2=2.6e-20 m²/W, A_eff=80 um² (dynamic)
- PMD: D_pmd=0.05 ps/sqrt(km), L_scatter=2000 m
- Raman: fr=0.18, tau1=12.2 fs, tau2=32 fs
- Signal: 400 WDM channels, 50 GHz spacing, -10 dBm/ch
- Adaptive: tol=1e-3, dz_init=10 m, dz_min=10 m, dz_max=1000 m
"""

import numpy as np
from scipy import constants
import time

# Check CuPy availability
try:
    import cupy as cp
    from cupy.cuda import Device
    gpu_available = True
    device = Device()
    print(f"GPU: {device.mem_info[0]/1024**3:.2f} GB available / {device.mem_info[1]/1024**3:.2f} GB total")
except ImportError:
    print("Error: CuPy is not installed. This script requires GPU acceleration.")
    print("Install with: pip install cupy-cuda12x (adjust for your CUDA version)")
    import sys
    sys.exit(1)

from pynlo.physics import Grid, FieldState
from pynlo.physics.equations import ManakovEquation
from pynlo.physics.solvers import RK4IPStepper, AdaptiveController, FullRecorder
from pynlo.backends import get_cupy_context
from pynlo import utility as ut

# %%
# ==========================================
# 1. CuPy Context Setup
# ==========================================
print("\n=== Setting up CuPy context ===")
ctx = get_cupy_context()
xp = cp  # CuPy backend

# %%
# ==========================================
# 2. Grid Configuration
# ==========================================
print("\n=== Configuring Grid ===")

N = 2**20                  # 1,048,576 points
fs = 128.0 * 1e12          # 128 THz sampling frequency
dt = 1.0 / fs

# Reference center wavelength/frequency
c = constants.speed_of_light
lambda0 = 1575e-9          # 1575 nm
f0 = c / lambda0           # Reference center frequency

# Frequency grid for signal generation
num_channels = 400
spacing_ghz = 50.0         # 50 GHz channel spacing
channel_freqs = f0 + (np.arange(num_channels) - (num_channels - 1) / 2) * (spacing_ghz * 1e9)

# Grid creation: frequency centered at f0, bandwidth from fs
bandwidth = fs  # Full sampling bandwidth
grid = Grid.create(N, v_center=f0, bandwidth=bandwidth, v_comoving=f0)

print(f"Grid size N: {N:,}")
print(f"Sampling Frequency: {fs/1e12:.2f} THz")
print(f"Time window: {grid.n * grid.dt * 1e12:.2f} ps")
print(f"Frequency step dv: {grid.dv/1e9:.4f} GHz")
print(f"Number of channels: {num_channels}")

# %%
# ==========================================
# 3. Physical Parameters
# ==========================================
print("\n=== Physical Parameters ===")

L = 200.0 * 1e3            # 200 km in meters

# PMD parameters
D_pmd = 0.05               # PMD coefficient [ps/sqrt(km)]
L_scatter = 2000.0         # Scattering length [m]

# Dispersion: beta2 and beta3
beta2 = -21.67e-27         # s^2/m
beta3 = 0.12e-39           # s^3/m

# Nonlinear parameters
n_2_fiber = 2.6e-20        # Nonlinear refractive index [m^2/W]
A_eff_ref = 80e-12         # Effective area at 1550 nm [m^2]
slope_A_eff = 0.05e-12 / 1e-9  # 0.05 um^2 per nm
lambda_ref = 1550e-9       # Reference wavelength

# Raman parameters
fr = 0.18                  # Raman fraction
tau1 = 12.2e-15            # Raman tau1 [s]
tau2 = 32.0e-15           # Raman tau2 [s]

# Manakov factor
manakov_factor = 8.0 / 9.0

print(f"Fiber length: {L/1e3:.1f} km")
print(f"PMD coefficient: {D_pmd} ps/sqrt(km)")
print(f"Scattering length: {L_scatter} m")
print(f"Beta2: {beta2:.4e} s^2/m")
print(f"Beta3: {beta3:.4e} s^3/m")
print(f"Manakov factor: {manakov_factor:.4f}")

# %%
# ==========================================
# 4. Compute Beta and Gamma (matching reference frequency conventions)
# ==========================================
print("\n=== Computing Beta and Gamma ===")

# IMPORTANT: Use comoving frequency offset (grid.v_grid - f0) for beta
# This is because the Grid uses centered frequencies, and the field is in FFT order
# where index i corresponds to grid.v_grid[i]
omega_comoving = 2 * np.pi * (grid.v_grid - f0)  # Comoving frame frequency offset

# Beta in comoving frame: beta(omega) = beta2/2 * omega^2 + beta3/6 * omega^3
beta_lab = (beta2 / 2.0) * (omega_comoving ** 2) + (beta3 / 6.0) * (omega_comoving ** 3)

# Use grid.v_grid for proper frequency mapping
# grid.v_grid is the absolute frequency at each grid point in monotonic order
# This ensures alpha and gamma are indexed consistently with the field
# Note: f_abs = f0 + fftfreq had DC at wrong position, but grid.v_grid has DC at f0
lambdas_grid = c / grid.v_grid
A_eff_array = A_eff_ref + slope_A_eff * (lambdas_grid - lambda_ref)
gamma_array = (2 * np.pi * grid.v_grid * n_2_fiber) / (c * A_eff_array)

# Apply Manakov factor
gamma_array_manakov = manakov_factor * gamma_array

print(f"omega_comoving[0] = {omega_comoving[0]/1e12:.4f} THz")
print(f"omega_comoving[N//2] = {omega_comoving[N//2]/1e12:.4f} THz (should be ~0)")
print(f"omega_comoving[N//2] should be 0 for comoving frame")

# %%
# ==========================================
# 5. Fiber Attenuation
# ==========================================
print("\n=== Computing Fiber Attenuation ===")

def dbkm_to_power_nepm(alpha_dbkm):
    """Convert dB/km to Np/m."""
    return alpha_dbkm / (10 * np.log10(np.exp(1)) * 1000)

def calc_fiber_attenuation(lambdas):
    """Compute frequency-dependent fiber attenuation."""
    lambda_nm = lambdas * 1e9
    lambda_0 = 1550.0
    alpha_2 = 3.7685e-6
    alpha_1 = -7.3764e-5
    alpha_0 = 0.162
    alpha_dbkm = alpha_2 * (lambda_nm - lambda_0)**2 + alpha_1 * (lambda_nm - lambda_0) + alpha_0
    return dbkm_to_power_nepm(alpha_dbkm)

alpha_array = calc_fiber_attenuation(lambdas_grid)
print(f"Attenuation at lambda0: {alpha_array[grid.n//2] * 1000:.4f} dB/km")

# %%
# ==========================================
# 6. Raman Response
# ==========================================
print("\n=== Computing Raman Response ===")

T_range = grid.n * grid.dt
t_raman = np.linspace(0, T_range, N, endpoint=False)
hr_t = (tau1**2 + tau2**2) / (tau1 * tau2**2) * np.exp(-t_raman / tau2) * np.sin(t_raman / tau1)
hr_t[t_raman < 0] = 0

# Raman response in frequency domain (FFT order for rfft)
# We need r3 for the Manakov equation
# The raman function returns r3 in rfft format (n//2+1 points)
rv_grid, raman = ut.chi3.raman_from_dat(
    grid.n, grid.dt,
    filepath="pynlo/utility/RamanGain.dat",
    raman_frac=0.18,
    analytic=True,
)

print(f"Raman response length: {len(raman)} points")
print(f"fr used: {fr}")

# %%
# ==========================================
# 7. WDM Signal Initialization
# ==========================================
print("\n=== Initializing WDM Signal ===")

def dbm_to_watt(dbm_value):
    """Convert dBm to watts."""
    return 10**((dbm_value - 30) / 10)

P_per_channel_W = dbm_to_watt(-10)  # -10 dBm per channel
ch_width = 40e9                      # 40 GHz channel width

# Initialize polarization components
Ax_t = np.zeros(N, dtype=np.complex128)
Ay_t = np.zeros(N, dtype=np.complex128)

for i, f_ch in enumerate(channel_freqs):
    # Generate narrowband signal at channel frequency
    freq_local = np.fft.fftfreq(N, d=dt)
    mask = np.abs(freq_local - (f_ch - f0)) < (ch_width / 2)

    # Random phase noise
    noise_spec = np.exp(1j * np.random.uniform(0, 2*np.pi, N)) * mask
    ch_t = np.fft.ifft(noise_spec)

    # Normalize power
    current_p = np.mean(np.abs(ch_t)**2)
    ch_t = ch_t * np.sqrt(P_per_channel_W / (current_p + 1e-12))

    # Random polarization (uniform on Poincaré sphere)
    u1, u2 = np.random.rand(2)
    theta = np.arcsin(np.sqrt(u1))
    phi = 2 * np.pi * u2
    Ax_t += ch_t * np.cos(theta)
    Ay_t += ch_t * np.exp(1j * phi) * np.sin(theta)

    if i % 50 == 0:
        print(f"Channel {i}/{num_channels} assigned at {f_ch/1e12:.2f} THz")

# Stack to shape (2, N) - note: FieldState expects FFT order internally
A_t_vec = np.vstack([Ax_t, Ay_t])

# Convert to frequency domain (FFT order for FieldState)
A_omega_vec = np.fft.ifftshift(np.fft.fft(A_t_vec, axis=1), axes=1) * grid.dt

print(f"\nSignal initialization complete")
print(f"Total average power: {np.mean(np.abs(Ax_t)**2 + np.abs(Ay_t)**2)*1e3:.2f} mW")

# %%
# ==========================================
# 8. Create Field State
# ==========================================
print("\n=== Creating Field State ===")

# Transfer to GPU
A_omega_gpu = cp.asarray(A_omega_vec)

# Create FieldState (will handle FFT order conversion)
initial_state = FieldState(grid=grid, a_v=A_omega_gpu, n_comp=2, ctx=ctx)

print(f"Field state created with shape: {initial_state.a_v.shape}")
print(f"Field energy: {initial_state.energy:.4e} J")

# %%
# ==========================================
# 9. Create Manakov Equation
# ==========================================
print("\n=== Creating Manakov Equation ===")

# beta_comoving and gamma need to be in arrays for the equation
# The from_fiber method will handle FFT shifting
equation = ManakovEquation.from_fiber(
    grid=grid,
    beta_comoving=beta_lab,
    gamma=gamma_array_manakov,
    alpha_comoving=alpha_array,
    r3=raman,
    manakov_factor=1.0,  # Already applied to gamma_array_manakov
    ctx=ctx,
)

print("Manakov equation created with Raman effects")

# %%
# ==========================================
# 10. PMD Functions
# ==========================================
print("\n=== Setting up PMD Functions ===")

# Compute DGD per scattering step
delta_tau = D_pmd * np.sqrt(L_scatter / 1000.0) * 1e-12  # in seconds

# Precompute DGD operators in FFT order
# IMPORTANT: Use fftfreq for consistency with the FFT grid, NOT grid.v_grid
# fftfreq gives correct FFT ordering to match the field after ifftshift
omega_fft_order = 2 * np.pi * np.fft.fftfreq(N, d=dt)
omega_gpu = xp.asarray(omega_fft_order)  # Angular frequency in FFT order
pmd_dgd_op_x = xp.exp(-1j * omega_gpu * (delta_tau / 2))
pmd_dgd_op_y = xp.exp(1j * omega_gpu * (delta_tau / 2))

print(f"DGD per scatter step: {delta_tau*1e15:.2f} fs")

def generate_random_unitary():
    """Generate random 2x2 unitary matrix for PMD."""
    theta = np.arcsin(np.sqrt(np.random.rand()))
    phi = 2 * np.pi * np.random.rand()
    psi = 2 * np.pi * np.random.rand()

    r00 = np.cos(theta) * np.exp(1j * phi)
    r01 = np.sin(theta) * np.exp(1j * psi)
    r10 = -np.sin(theta) * np.exp(-1j * psi)
    r11 = np.cos(theta) * np.exp(-1j * phi)

    return cp.array([[r00, r01], [r10, r11]], dtype=cp.complex128)

def apply_pmd_scat(A_omega_vec):
    """Apply one PMD scattering event."""
    # Random unitary rotation
    R = generate_random_unitary()

    # Apply rotation: A' = R @ A
    A_rot = cp.zeros_like(A_omega_vec)
    A_rot[0] = R[0, 0] * A_omega_vec[0] + R[0, 1] * A_omega_vec[1]
    A_rot[1] = R[1, 0] * A_omega_vec[0] + R[1, 1] * A_omega_vec[1]

    # Apply DGD
    Ax_out = A_rot[0] * pmd_dgd_op_x
    Ay_out = A_rot[1] * pmd_dgd_op_y

    return cp.vstack([Ax_out, Ay_out])

# %%
# ==========================================
# 11. Propagation with Adaptive Stepping
# ==========================================
print("\n=== Starting Propagation ===")
print(f"Total length: {L/1e3:.1f} km")
print(f"PMD scattering length: {L_scatter} m")
print(f"Expected scattering events: ~{int(L/L_scatter)}")

# Adaptive parameters
tol = 1e-8  # Small tolerance for best accuracy, about 3k steps
dz_init = 10.0
dz_min = 10.0
dz_max = 1000.0

# Scatter points
scatter_points = np.arange(L_scatter, L + L_scatter/100, L_scatter)
scatter_points = scatter_points[scatter_points <= L]
if scatter_points[-1] < L:
    scatter_points = np.append(scatter_points, L)

# Record points
save_z_points = np.linspace(0, L, 201)
n_records = len(save_z_points)

# Initialize stepper and controller
stepper = RK4IPStepper(equation)
stepper.init_workspace(ctx)
controller = AdaptiveController(tol=tol)

# Initialize recorder
recorder = FullRecorder(device="cpu", copy_to_host=True)
recorder.initialize(n_records, initial_state)

# Initial step size estimation
z = 0.0
dz = dz_init
state = initial_state.copy()

# Record initial state
recorder.record(z, state, ctx)

start_time = time.time()
steps_count = 0
pmd_count = 0
next_save_idx = 1

print(f"\nProgress: 0.0% (z = {z:.4f} m)")

# Main propagation loop
while z < L:
    # Determine target for this segment
    if pmd_count < len(scatter_points):
        target_z = scatter_points[pmd_count]
    else:
        target_z = L

    # Inner loop: adaptive stepping to target
    while z < target_z - 1e-9:
        # Clip step to target
        current_dz = min(dz, target_z - z)

        # Single RK4IP step
        result = stepper.step(state.a_v, z, current_dz, ctx, cache=None)

        # Error-based step size control
        accept, next_dz = controller.update(current_dz, result.error, final_step=False)

        if accept:
            z += current_dz
            state.a_v = result.a4
            steps_count += 1

            # Check if we need to record
            if next_save_idx < len(save_z_points) and z >= save_z_points[next_save_idx] - 1e-9:
                recorder.record(z, state, ctx)
                next_save_idx += 1

            # Adapt step size (only on acceptance)
            if result.error < tol / 2.0:
                dz = min(next_dz * 1.25, dz_max)
            else:
                dz = next_dz
            dz = max(dz, dz_min)  # Enforce minimum only on acceptance
        else:
            # Reject step, reduce size - use controller's next_dz directly
            dz = next_dz

        # Progress output
        if steps_count % 500 == 0:
            elapsed = time.time() - start_time
            progress = 100 * z / L
            print(f"Progress: {progress:.1f}% (z = {z/1e3:.2f} km, "
                  f"steps = {steps_count}, dz = {dz:.2f} m, "
                  f"error = {result.error:.2e}, time = {elapsed:.1f}s)")

    # Apply PMD scattering at boundary
    if z < L - 1e-9:
        state.a_v = apply_pmd_scat(state.a_v)
        pmd_count += 1

# Record final state
if next_save_idx < len(save_z_points):
    recorder.record(z, state, ctx)

elapsed_total = time.time() - start_time
print(f"\n=== Propagation Complete ===")
print(f"Total time: {elapsed_total:.1f} seconds ({elapsed_total/60:.1f} minutes)")
print(f"Total steps: {steps_count}")
print(f"PMD scattering events: {pmd_count}")
print(f"Average time per step: {elapsed_total/steps_count*1000:.2f} ms")

# %%
# ==========================================
# 12. Export Evolution Data
# ==========================================
print("\n=== Exporting Evolution Data ===")

result = recorder.finalize()

# Get GPU memory cleanup
mem_pool = cp.get_default_memory_pool()
mem_pool.free_all_blocks()

# Prepare data for export
z_axis = result.z
a_v = result.a_v  # shape: (n_records, 2, N)
a_t = result.a_t  # shape: (n_records, 2, N)

# Frequency axis (monotonic order)
freq_axis = grid.v_grid - f0  # Frequency offset from center

# Compute PSD evolution
# a_v is already in monotonic (fftshifted) order: DC at index N//2
#
# FFT convention: a_v = FFT{a_t} * dt, where a_t has units sqrt(W) (field amplitude)
# Therefore |a_v|^2 has units W*s^2 per frequency bin
#
# Energy check: sum(|a_v|^2) * dv = E_time [J]
#   - |a_v|^2 units: W*s^2
#   - dv units: Hz = 1/s
#   - Product units: W*s = J (energy)  ✓
#
# For power spectral density in W/Hz:
#   psd_w_hz = |a_v|^2 / T  [W/Hz]
#
# where T = N*dt is the time window (in seconds).
#
# Equivalently: psd_w_hz = |a_v|^2 * dv  (since dv = 1/T)
psd_x = np.abs(a_v[:, 0, :])**2 / (grid.n * grid.dt)
psd_y = np.abs(a_v[:, 1, :])**2 / (grid.n * grid.dt)
psd_total = psd_x + psd_y

# Apply loss compensation (gain compensation) for signal region
signal_margin = 200e9
freq_min = channel_freqs[0] - f0 - signal_margin
freq_max = channel_freqs[-1] - f0 + signal_margin

signal_mask = (freq_axis >= freq_min) & (freq_axis <= freq_max)
print(f"Signal region: {(freq_min/1e9):.1f} to {(freq_max/1e9):.1f} GHz")
print(f"Signal points: {np.sum(signal_mask)} / {len(freq_axis)}")

# Alpha array (already computed, in Np/m)
# alpha_array is indexed in MONOTONIC order (same as grid.v_grid)
# So it aligns directly with a_v and freq_axis - no shift needed!
alpha_aligned = alpha_array

# Compute compensation factors
comp_factors = np.zeros((len(z_axis), len(freq_axis)))
comp_factors[:, signal_mask] = np.exp(
    alpha_aligned[signal_mask] * z_axis[:, np.newaxis]
)

# Apply compensation
psd_comp = psd_total * comp_factors

# Extract signal region
signal_indices = np.where(signal_mask)[0]
freq_signal = freq_axis[signal_indices]
psd_signal = psd_comp[:, signal_indices]

# Convert alpha to dB/km for export
alpha_db_km = alpha_aligned[signal_indices] * 1000 * 10 / np.log(10)

# Export to npz
output_file = "manakov_wdm_evolution.npz"
np.savez_compressed(
    output_file,
    z_m=z_axis,
    f_hz=freq_signal,
    psd_w_hz=psd_signal.astype(np.float32),
    ch_freq_hz=channel_freqs,
    ch_width_hz=ch_width,
    center_freq_hz=f0,
    ch_spacing_hz=spacing_ghz * 1e9,
    alpha_db_km=alpha_db_km.astype(np.float32),
    # Include full grid info
    v_grid_hz=grid.v_grid,
    t_grid_s=grid.t_grid,
    # # Full a_v and a_t for detailed analysis
    # a_v_complex=a_v.astype(np.complex64),
    # a_t_complex=a_t.astype(np.complex64),
)

file_size_mb = psd_signal.nbytes / 1024**2
print(f"Evolution data saved to: {output_file}")
print(f"Signal PSD array: {psd_signal.shape} = {file_size_mb:.1f} MB (float32)")

# Also save metadata
metadata = {
    "N": N,
    "fs_hz": fs,
    "L_m": L,
    "num_channels": num_channels,
    "spacing_hz": spacing_ghz * 1e9,
    "ch_width_hz": ch_width,
    "P_per_channel_dbm": -10.0,
    "D_pmd_ps_sqrtkm": D_pmd,
    "L_scatter_m": L_scatter,
    "beta2_s2_m": beta2,
    "beta3_s3_m": beta3,
    "n2_m2_W": n_2_fiber,
    "A_eff_um2": A_eff_ref * 1e12,
    "manakov_factor": manakov_factor,
    "fr": fr,
    "tau1_fs": tau1 * 1e15,
    "tau2_fs": tau2 * 1e15,
    "tol": tol,
    "total_time_s": elapsed_total,
    "total_steps": steps_count,
}

import json
with open("manakov_wdm_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Metadata saved to: manakov_wdm_metadata.json")
print("\n=== Simulation Complete ===")
