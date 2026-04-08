# -*- coding: utf-8 -*-
"""
Compare PyNLO Manakov WDM results with reference SSFM results.

Usage:
    python tests/test_compare_pynlo_vs_reference.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as P


def load_pynlo_data(npz_path='manakov_wdm_evolution.npz'):
    """Load PyNLO simulation data."""
    data = np.load(npz_path)
    return {
        'z': data['z_m'],
        'f': data['f_hz'],
        'psd': data['psd_w_hz'],
        'ch_freq': data['ch_freq_hz'],
        'center': data['center_freq_hz'],
        'ch_spacing': data['ch_spacing_hz'],
    }


def load_reference_data(npz_path='D:/C-Codes/Optical-Networks/isrs-gn-2023/ssfm_evolution_float32.npz'):
    """Load reference SSFM simulation data (float32 version)."""
    data = np.load(npz_path)
    return {
        'z': data['z_m'],
        'f': data['f_hz'],
        'psd': data['psd_w_hz'],
        'ch_freq': data['ch_freq_hz'],
        'center': data['center_freq_hz'],
    }


def compute_channel_indices(data):
    """Compute channel indices in the frequency grid."""
    ch_freq_rel = data['ch_freq'] - data['center']
    ch_idx = []
    for cf_rel in ch_freq_rel:
        idx = np.argmin(np.abs(data['f'] - cf_rel))
        ch_idx.append(idx)
    return np.array(ch_idx), ch_freq_rel


def compute_tilt(freq_rel, power_dbm):
    """Compute linear fit tilt in dB/THz."""
    coeffs = P.polyfit(freq_rel / 1e12, power_dbm, 1)
    return coeffs[1], coeffs


def compare_results():
    """Main comparison function."""

    # Load data
    print("Loading data...")
    pynlo = load_pynlo_data()
    ref = load_reference_data()

    print(f"PyNLO: z={pynlo['z'][-1]/1e3:.0f} km, channels={len(pynlo['ch_freq'])}")
    print(f"Ref:   z={ref['z'][-1]/1e3:.0f} km, channels={len(ref['ch_freq'])}")

    # Compute channel indices
    idx_pynlo, freq_pynlo = compute_channel_indices(pynlo)
    idx_ref, freq_ref = compute_channel_indices(ref)

    # Get channel powers at input and output
    power_pynlo_in = pynlo['psd'][0, idx_pynlo]
    power_pynlo_out = pynlo['psd'][-1, idx_pynlo]
    power_ref_in = ref['psd'][0, idx_ref]
    power_ref_out = ref['psd'][-1, idx_ref]

    # Convert to dBm
    power_pynlo_in_dbm = 10 * np.log10(power_pynlo_in * 1000 + 1e-20)
    power_pynlo_out_dbm = 10 * np.log10(power_pynlo_out * 1000 + 1e-20)
    power_ref_in_dbm = 10 * np.log10(power_ref_in * 1000 + 1e-20)
    power_ref_out_dbm = 10 * np.log10(power_ref_out * 1000 + 1e-20)

    # Compute tilts
    tilt_pynlo_in, _ = compute_tilt(freq_pynlo, power_pynlo_in_dbm)
    tilt_pynlo_out, _ = compute_tilt(freq_pynlo, power_pynlo_out_dbm)
    tilt_ref_in, _ = compute_tilt(freq_ref, power_ref_in_dbm)
    tilt_ref_out, _ = compute_tilt(freq_ref, power_ref_out_dbm)

    print("\n" + "=" * 60)
    print("POWER TILT COMPARISON")
    print("=" * 60)
    print(f"Reference:  Input tilt = {tilt_ref_in:+.4f} dB/THz,  Output tilt = {tilt_ref_out:+.4f} dB/THz")
    print(f"PyNLO:      Input tilt = {tilt_pynlo_in:+.4f} dB/THz,  Output tilt = {tilt_pynlo_out:+.4f} dB/THz")
    print(f"Difference: Output tilt diff = {(tilt_pynlo_out - tilt_ref_out):+.4f} dB/THz")

    # Compute tilt evolution
    print("\nComputing tilt evolution...")
    tilts_ref_z = []
    tilts_pynlo_z = []
    for i in range(len(ref['z'])):
        c_ref = P.polyfit(freq_ref / 1e12, 10 * np.log10(ref['psd'][i, idx_ref] * 1000 + 1e-20), 1)
        tilts_ref_z.append(c_ref[1])
    for i in range(len(pynlo['z'])):
        c_pynlo = P.polyfit(freq_pynlo / 1e12, 10 * np.log10(pynlo['psd'][i, idx_pynlo] * 1000 + 1e-20), 1)
        tilts_pynlo_z.append(c_pynlo[1])
    tilts_ref_z = np.array(tilts_ref_z)
    tilts_pynlo_z = np.array(tilts_pynlo_z)

    # Power difference (output - input) per channel
    diff_pynlo = power_pynlo_out_dbm - power_pynlo_in_dbm
    diff_ref = power_ref_out_dbm - power_ref_in_dbm

    # Create plots
    print("\nCreating plots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Input channel power comparison
    ax1 = axes[0, 0]
    ax1.plot(freq_ref / 1e9, power_ref_in_dbm, 'b.-', label=f'Reference (tilt={tilt_ref_in:.3f})', markersize=2)
    ax1.plot(freq_pynlo / 1e9, power_pynlo_in_dbm, 'r.--', label=f'PyNLO (tilt={tilt_pynlo_in:.3f})', markersize=2)
    ax1.set_xlabel('Relative Frequency (GHz)')
    ax1.set_ylabel('Power (dBm)')
    ax1.set_title('Input Channel Power')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Output channel power comparison
    ax2 = axes[0, 1]
    ax2.plot(freq_ref / 1e9, power_ref_out_dbm, 'b.-', label=f'Reference (tilt={tilt_ref_out:.3f})', markersize=2)
    ax2.plot(freq_pynlo / 1e9, power_pynlo_out_dbm, 'r.--', label=f'PyNLO (tilt={tilt_pynlo_out:.3f})', markersize=2)
    ax2.set_xlabel('Relative Frequency (GHz)')
    ax2.set_ylabel('Power (dBm)')
    ax2.set_title('Output Channel Power (200 km)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Power change (output - input)
    ax3 = axes[1, 0]
    ax3.plot(freq_ref / 1e9, diff_ref, 'b.-', label='Reference', markersize=2)
    ax3.plot(freq_pynlo / 1e9, diff_pynlo, 'r.--', label='PyNLO', markersize=2)
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Relative Frequency (GHz)')
    ax3.set_ylabel('Power Change (dB)')
    ax3.set_title('Power Change (Output - Input)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Tilt evolution
    ax4 = axes[1, 1]
    ax4.plot(ref['z'] / 1e3, tilts_ref_z, 'b.-', label='Reference', markersize=3)
    ax4.plot(pynlo['z'] / 1e3, tilts_pynlo_z, 'r.--', label='PyNLO', markersize=3)
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Distance (km)')
    ax4.set_ylabel('Power Tilt (dB/THz)')
    ax4.set_title('Power Tilt Evolution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('tests/power_comparison.png', dpi=150)
    print("Saved: tests/power_comparison.png")

    # Additional analysis plot
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # 1. PyNLO - Reference difference at output
    ax1 = axes2[0, 0]
    diff_abs = power_pynlo_out_dbm - power_ref_out_dbm
    ax1.plot(freq_ref / 1e9, diff_abs, 'b.-', markersize=2)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax1.axhline(y=np.mean(diff_abs), color='r', linestyle='-', alpha=0.5, label=f'Mean={np.mean(diff_abs):.3f} dB')
    ax1.set_xlabel('Relative Frequency (GHz)')
    ax1.set_ylabel('Power Difference (dB)')
    ax1.set_title('PyNLO - Reference Output Power')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Total power evolution
    ax2 = axes2[0, 1]
    dv = 128e12 / 1048576
    T = 1048576 / 128e12

    power_ref_z = np.array([np.sum(np.abs(ref['psd'][i])**2) * dv / T * 1000 for i in range(len(ref['z']))])
    power_pynlo_z = np.array([np.sum(np.abs(pynlo['psd'][i])**2) * dv / T * 1000 for i in range(len(pynlo['z']))])

    ax2.semilogy(ref['z'] / 1e3, power_ref_z, 'b.-', label='Reference', markersize=3)
    ax2.semilogy(pynlo['z'] / 1e3, power_pynlo_z, 'r.--', label='PyNLO', markersize=3)
    ax2.set_xlabel('Distance (km)')
    ax2.set_ylabel('Total Power (mW)')
    ax2.set_title('Total Power vs Distance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Selected channel evolution
    ax3 = axes2[1, 0]
    ch_edge_idx = 0
    ch_center_idx = 200
    ch_edge_high_idx = 399

    for idx, label, ls in [(ch_edge_idx, f'{freq_ref[ch_edge_idx]/1e9:.0f} GHz (edge)', '-'),
                            (ch_center_idx, f'{freq_ref[ch_center_idx]/1e9:.0f} GHz (center)', '--'),
                            (ch_edge_high_idx, f'{freq_ref[ch_edge_high_idx]/1e9:.0f} GHz (edge high)', ':')]:
        ax3.semilogy(ref['z'] / 1e3, ref['psd'][:, idx_ref[idx]] * 1000, 'b' + ls,
                     label=f'Ref {label}', alpha=0.7)
        ax3.semilogy(pynlo['z'] / 1e3, pynlo['psd'][:, idx_pynlo[idx]] * 1000, 'r' + ls,
                     label=f'PyNLO {label}', alpha=0.7)

    ax3.set_xlabel('Distance (km)')
    ax3.set_ylabel('Channel Power (mW)')
    ax3.set_title('Selected Channel Power Evolution')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. Noise/fluctuation analysis
    ax4 = axes2[1, 1]
    # Compute deviation from linear trend at output
    valid = power_pynlo_out > 1e-20
    coeffs = P.polyfit(freq_pynlo[valid] / 1e9, power_pynlo_out_dbm[valid], 1)
    trend = P.polyval(freq_pynlo[valid] / 1e9, coeffs)
    noise = power_pynlo_out_dbm[valid] - trend
    ax4.plot(freq_pynlo[valid] / 1e9, noise, 'b.-', markersize=2)
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Relative Frequency (GHz)')
    ax4.set_ylabel('Deviation (dB)')
    ax4.set_title(f'PyNLO Channel Power Fluctuation (std={np.std(noise):.3f} dB)')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('tests/power_analysis.png', dpi=150)
    print("Saved: tests/power_analysis.png")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("FLUCTUATION ANALYSIS")
    print("=" * 60)
    print(f"PyNLO vs Reference output difference:")
    print(f"  Mean:  {np.mean(diff_abs):+.4f} dB")
    print(f"  Std:   {np.std(diff_abs):.4f} dB")
    print(f"  Range: [{np.min(diff_abs):+.4f}, {np.max(diff_abs):+.4f}] dB")

    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    tilt_diff = abs(tilt_pynlo_out - tilt_ref_out)
    if tilt_diff < 0.01:
        print(f"✓ Power tilt MATCH: PyNLO={tilt_pynlo_out:.4f}, Ref={tilt_ref_out:.4f} dB/THz")
    else:
        print(f"⚠ Power tilt DIFFERENCE: PyNLO={tilt_pynlo_out:.4f}, Ref={tilt_ref_out:.4f} dB/THz")

    if np.std(diff_abs) < 0.5:
        print(f"✓ Channel power fluctuation LOW (std={np.std(diff_abs):.3f} dB)")
    else:
        print(f"⚠ Channel power fluctuation HIGH (std={np.std(diff_abs):.3f} dB)")

    return {
        'tilt_ref_out': tilt_ref_out,
        'tilt_pynlo_out': tilt_pynlo_out,
        'diff_mean': np.mean(diff_abs),
        'diff_std': np.std(diff_abs),
    }


if __name__ == '__main__':
    results = compare_results()
    print("\nDone!")
