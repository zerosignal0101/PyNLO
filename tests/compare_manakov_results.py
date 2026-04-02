# -*- coding: utf-8 -*-
"""
Compare PyNLO Manakov simulation with reference implementation.

This script compares the PyNLO Manakov solver results with the reference
implementation in D:\C-Codes\Optical-Networks\isrs-gn-2023\manakov-wdm-cw-cupy.py

Required files:
- D:/C-Codes/Optical-Networks/isrs-gn-2023/ssfm_evolution.npz (reference)
- pynlo_manakov_evolution.npz (PyNLO output, from run_pynlo_manakov.py)
"""

# %% Imports
import numpy as np
from scipy.constants import c, pi
import matplotlib.pyplot as plt
from matplotlib import gridspec

# %% Load Data
print("=== Loading Data ===")

# Load reference data
ref_path = "D:/C-Codes/Optical-Networks/isrs-gn-2023/ssfm_evolution.npz"
ref_data = np.load(ref_path)

ref_z_m = ref_data["z_m"]
ref_f_hz = ref_data["f_hz"]
ref_psd_w_hz = ref_data["psd_w_hz"]
ref_ch_freq_hz = ref_data["ch_freq_hz"]
ref_center_freq_hz = ref_data["center_freq_hz"]
ref_alpha_db = ref_data["alpha_db"]

print(f"Reference data loaded from: {ref_path}")
print(f"  z range: {ref_z_m[0]:.1f} to {ref_z_m[-1]:.1f} m ({len(ref_z_m)} points)")
print(f"  f range: {ref_f_hz[0]/1e12:.3f} to {ref_f_hz[-1]/1e12:.3f} THz relative")
print(f"  PSD shape: {ref_psd_w_hz.shape}")

# Load PyNLO data
pynlo_path = "pynlo_manakov_evolution.npz"
pynlo_data = np.load(pynlo_path)

pynlo_z_m = pynlo_data["z_m"]
pynlo_f_hz = pynlo_data["f_hz"]
pynlo_psd_w_hz = pynlo_data["psd_w_hz"]
pynlo_ch_freq_hz = pynlo_data["ch_freq_hz"]
pynlo_center_freq_hz = pynlo_data["center_freq_hz"]
pynlo_alpha_db = pynlo_data["alpha_db"]

print(f"PyNLO data loaded from: {pynlo_path}")
print(f"  z range: {pynlo_z_m[0]:.1f} to {pynlo_z_m[-1]:.1f} m ({len(pynlo_z_m)} points)")
print(f"  f range: {pynlo_f_hz[0]/1e12:.3f} to {pynlo_f_hz[-1]/1e12:.3f} THz relative")
print(f"  PSD shape: {pynlo_psd_w_hz.shape}")

# %% Comparison Parameters
print("\n=== Comparison Setup ===")

# Select points for comparison (if PyNLO has fewer points)
ref_indices = [0, len(ref_z_m)//2, len(ref_z_m)-1]
ref_labels = ["Start", "Middle", "End"]

# Find matching PyNLO indices
pynlo_indices = []
pynlo_labels = []
for z_val, label in zip([ref_z_m[i] for i in ref_indices], ref_labels):
    # Find closest z point in PyNLO
    idx = np.argmin(np.abs(pynlo_z_m - z_val))
    pynlo_indices.append(idx)
    pynlo_labels.append(f"{label} (z={pynlo_z_m[idx]/1000:.1f}km)")

print(f"Comparison points:")
for label, z_ref, z_pynlo in zip(ref_labels, [ref_z_m[i] for i in ref_indices], [pynlo_z_m[i] for i in pynlo_indices]):
    print(f"  {label}: ref={z_ref/1000:.1f}km, pynlo={z_pynlo/1000:.1f}km")

# %% Helper Functions
def normalize_psd(psd):
    """Normalize PSD to 0 dB peak"""
    psd_dB = 10 * np.log10(psd + 1e-20)
    return psd_dB - psd_dB.max()

def interpolate_to_ref_grid(pynlo_psd_slice, pynlo_f, ref_f):
    """Interpolate PyNLO PSD to reference frequency grid"""
    return np.interp(ref_f, pynlo_f, pynlo_psd_slice, left=1e-20, right=1e-20)

# %% Plot Comparison - Spectral Profiles
print("\n=== Plotting Spectral Profiles ===")

fig1 = plt.figure("Spectral Profile Comparison", figsize=(14, 8))
gs = gridspec.GridSpec(3, 3)

for i, (ref_idx, pynlo_idx, label) in enumerate(zip(ref_indices, pynlo_indices, pynlo_labels)):
    # Get PSD slices
    ref_psd_slice = ref_psd_w_hz[ref_idx, :]
    pynlo_psd_slice = pynlo_psd_w_hz[pynlo_idx, :]

    # Normalize
    ref_psd_norm = normalize_psd(ref_psd_slice)
    pynlo_psd_norm = normalize_psd(pynlo_psd_slice)

    # Interpolate PyNLO to reference grid
    pynlo_on_ref = interpolate_to_ref_grid(pynlo_psd_w_hz[pynlo_idx, :], pynlo_f_hz, ref_f_hz)
    pynlo_on_ref_norm = normalize_psd(pynlo_on_ref)

    # Plot spectra
    ax = fig1.add_subplot(gs[0, i])
    ax.plot(ref_f_hz/1e12, ref_psd_norm, 'r-', label='Reference', linewidth=2, alpha=0.8)
    ax.plot(ref_f_hz/1e12, pynlo_on_ref_norm, 'b--', label='PyNLO', linewidth=1.5, alpha=0.8)
    ax.set_ylim(bottom=-40, top=5)
    ax.set_xlabel('Frequency Offset (THz)')
    ax.set_ylabel('Power (dB)')
    ax.set_title(label)
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(loc='upper right')

    # Calculate difference
    ax_diff = fig1.add_subplot(gs[1, i])
    diff = pynlo_on_ref_norm - ref_psd_norm

    # Mask out low power regions
    power_threshold = -60  # dB
    valid_mask = (ref_psd_norm > power_threshold) | (pynlo_on_ref_norm > power_threshold)
    diff_masked = np.where(valid_mask, diff, np.nan)

    ax_diff.plot(ref_f_hz/1e12, diff_masked, 'k-', linewidth=1)
    ax_diff.set_ylim(bottom=-20, top=20)
    ax_diff.set_xlabel('Frequency Offset (THz)')
    ax_diff.set_ylabel('Difference (dB)')
    ax_diff.set_title('Difference (PyNLO - Ref)')
    ax_diff.axhline(0, color='gray', linestyle=':', alpha=0.5)
    ax_diff.grid(True, alpha=0.3)

    # Statistics
    ax_stat = fig1.add_subplot(gs[2, i])
    max_diff = np.nanmax(np.abs(diff_masked))
    mean_diff = np.nanmean(np.abs(diff_masked))
    std_diff = np.nanstd(diff_mask)

    # Bar chart of statistics
    stats_names = ['Max\nDiff', 'Mean\n|Diff|', 'Std\nDiff']
    stats_values = [max_diff, mean_diff, std_diff]
    colors = ['red', 'orange', 'blue'] if max_diff > 1 else ['green', 'green', 'green']

    bars = ax_stat.bar(range(3), stats_values, color=colors, alpha=0.7)
    ax_stat.set_xticks(range(3))
    ax_stat.set_xticklabels(stats_names)
    ax_stat.set_ylabel('dB')
    ax_stat.set_title('Statistics')
    ax_stat.set_ylim(bottom=0, top=max(5, max_diff * 1.1))
    ax_stat.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars, stats_values):
        height = bar.get_height()
        ax_stat.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    print(f"{label}: Max diff = {max_diff:.2f} dB, Mean |diff| = {mean_diff:.2f} dB")

plt.tight_layout()
plt.savefig("comparison_spectral_profiles.png", dpi=150, bbox_inches='tight')
print(f"✓ Spectral profiles saved to: comparison_spectral_profiles.png")
plt.show()

# %% Plot Comparison - Evolution Heatmaps
print("\n=== Plotting Evolution Heatmaps ===")

fig2 = plt.figure("Evolution Comparison", figsize=(14, 10))
gs2 = gridspec.GridSpec(3, 2)

# Reference evolution
ax1 = fig2.add_subplot(gs2[0, 0])
ref_psd_dB = normalize_psd(ref_psd_w_hz.T)
im1 = ax1.pcolormesh(ref_f_hz/1e12, ref_z_m/1000, ref_psd_dB.T,
                     vmin=-40, vmax=0, shading='auto', cmap='viridis')
ax1.set_ylabel('Distance (km)')
ax1.set_xlabel('Frequency Offset (THz)')
ax1.set_title('Reference Evolution')
plt.colorbar(im1, ax=ax1, label='Power (dB)')

# PyNLO evolution (interpolate to reference z grid if needed)
ax2 = fig2.add_subplot(gs2[0, 1])

# Interpolate PyNLO data to reference frequency and z grids
pynlo_psd_dB = normalize_psd(pynlo_psd_w_hz.T)
pynlo_ev_dB = np.zeros((len(ref_f_hz), len(ref_z_m)))

for i, z_val in enumerate(ref_z_m):
    # Find closest PyNLO z point
    idx = np.argmin(np.abs(pynlo_z_m - z_val))
    # Interpolate to reference frequency grid
    pynlo_ev_dB[:, i] = np.interp(ref_f_hz, pynlo_f_hz, pynlo_psd_dB[:, idx], left=-100, right=-100)

im2 = ax2.pcolormesh(ref_f_hz/1e12, ref_z_m/1000, pynlo_ev_dB,
                     vmin=-40, vmax=0, shading='auto', cmap='viridis')
ax2.set_ylabel('Distance (km)')
ax2.set_xlabel('Frequency Offset (THz)')
ax2.set_title('PyNLO Evolution (Interpolated)')
plt.colorbar(im2, ax=ax2, label='Power (dB)')

# Difference evolution
ax3 = fig2.add_subplot(gs2[1, :])
diff_evolution = pynlo_ev_dB - ref_psd_dB.T
im3 = ax3.pcolormesh(ref_f_hz/1e12, ref_z_m/1000, diff_evolution,
                     vmin=-10, vmax=10, shading='auto', cmap='RdBu_r')
ax3.set_ylabel('Distance (km)')
ax3.set_xlabel('Frequency Offset (THz)')
ax3.set_title('Difference (PyNLO - Reference)')
plt.colorbar(im3, ax=ax3, label='Difference (dB)')

# Alpha comparison
ax4 = fig2.add_subplot(gs2[2, :])
ax4.plot(ref_f_hz/1e12, ref_alpha_db, 'r-', label='Reference', linewidth=2)
# Interpolate PyNLO alpha to reference grid
pynlo_alpha_interp = np.interp(ref_f_hz, pynlo_f_hz, pynlo_alpha_db)
ax4.plot(ref_f_hz/1e12, pynlo_alpha_interp, 'b--', label='PyNLO', linewidth=1.5, alpha=0.8)
ax4.set_xlabel('Frequency Offset (THz)')
ax4.set_ylabel('Alpha (dB/m)')
ax4.set_title('Fiber Attenuation Comparison')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("comparison_evolution_heatmaps.png", dpi=150, bbox_inches='tight')
print(f"✓ Evolution heatmaps saved to: comparison_evolution_heatmaps.png")
plt.show()

# %% Summary Statistics
print("\n=== Summary Statistics ===")

# Calculate overall statistics
overall_diffs = []
for ref_idx, pynlo_idx in zip(ref_indices, pynlo_indices):
    pynlo_on_ref = interpolate_to_ref_grid(pynlo_psd_w_hz[pynlo_idx, :], pynlo_f_hz, ref_f_hz)
    ref_psd = ref_psd_w_hz[ref_idx, :]

    pynlo_dB = 10 * np.log10(pynlo_on_ref + 1e-20)
    ref_dB = 10 * np.log10(ref_psd + 1e-20)

    pynlo_norm = pynlo_dB - pynlo_dB.max()
    ref_norm = ref_dB - ref_dB.max()

    diff = pynlo_norm - ref_norm
    valid_mask = (ref_norm > -60) | (pynlo_norm > -60)

    overall_diffs.extend(diff[valid_mask])

overall_diffs = np.array(overall_diffs)

print(f"Overall statistics (over all comparison points and frequencies):")
print(f"  Mean absolute difference: {np.mean(np.abs(overall_diffs)):.3f} dB")
print(f"  Standard deviation: {np.std(overall_diffs):.3f} dB")
print(f"  Maximum absolute difference: {np.max(np.abs(overall_diffs)):.3f} dB")
print(f"  RMS difference: {np.sqrt(np.mean(overall_diffs**2)):.3f} dB")

print("\n=== Comparison Complete ===")