# -*- coding: utf-8 -*-
"""
Compare VPI and PyNLO Manakov WDM simulation results for power tilt validation.

Usage:
    python tests/test_compare_vpi_vs_pynlo.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as P


def load_attenuation_data():
    """Load VPI frequency-dependent attenuation data."""
    att_freq = []
    att_val = []
    with open('D:/A-Study/Course-Workspace/本科毕业设计/202601 前期进展/VPI_projects/attenuation.txt', 'r') as f:
        for line in f:
            if line.startswith('#') or line.strip() == '':
                continue
            parts = line.split()
            if len(parts) >= 2:
                att_freq.append(float(parts[0]))
                att_val.append(float(parts[1]))
    return np.array(att_freq), np.array(att_val)


def load_vpi_data_original():
    """Load VPI simulation data from OriginalSignal CSV files with dynamic loss compensation."""
    import csv
    from scipy.interpolate import interp1d

    # Load attenuation data
    att_freq, att_val = load_attenuation_data()
    att_interp = interp1d(att_freq, att_val, kind='linear', fill_value='extrapolate')
    fiber_length = 200e3  # 200 km

    # Input file (power_in_data_OriginalSignal.csv)
    in_freq = []
    in_power = []
    with open('D:/A-Study/Course-Workspace/本科毕业设计/202601 前期进展/VPI_projects/power_in_data_OriginalSignal.csv', 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0].startswith('//') == False and row[0].startswith('#') == False and row[0].strip() != '':
                try:
                    freq = float(row[0])
                    power = float(row[1])
                    in_freq.append(freq)
                    in_power.append(power)
                except:
                    pass

    # Output file (power_tilt_data_OriginalSignal.csv)
    out_freq = []
    out_power = []
    with open('D:/A-Study/Course-Workspace/本科毕业设计/202601 前期进展/VPI_projects/power_tilt_data_OriginalSignal.csv', 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2 and row[0].startswith('//') == False and row[0].startswith('#') == False and row[0].strip() != '':
                try:
                    freq = float(row[0])
                    power = float(row[1])
                    out_freq.append(freq)
                    out_power.append(power)
                except:
                    pass

    in_freq = np.array(in_freq)
    in_power = np.array(in_power)
    out_freq = np.array(out_freq)
    out_power = np.array(out_power)

    # Compute dynamic loss compensation from attenuation file
    # Loss(dB) = attenuation(dB/m) × length(m)
    alpha_db = att_interp(out_freq)  # dB/m
    loss_db = alpha_db * fiber_length  # dB

    # Convert to THz for plotting
    in_freq_thz = in_freq / 1e12
    out_freq_thz = out_freq / 1e12

    # Convert power from W to dBm
    in_power_dbm = 10 * np.log10(in_power * 1000 + 1e-20)
    out_power_dbm = 10 * np.log10(out_power * 1000 + 1e-20)

    # Apply dynamic loss compensation: P_comp = P_output + loss
    out_power_comp_dbm = out_power_dbm + loss_db

    print(f"VPI Input: {len(in_freq)} points, {in_freq_thz.min():.3f} to {in_freq_thz.max():.3f} THz")
    print(f"VPI Output: {len(out_freq)} points, {out_freq_thz.min():.3f} to {out_freq_thz.max():.3f} THz")
    print(f"VPI Input power range: {in_power_dbm.min():.2f} to {in_power_dbm.max():.2f} dBm")
    print(f"VPI Output power range: {out_power_dbm.min():.2f} to {out_power_dbm.max():.2f} dBm")
    print(f"VPI Loss range: {loss_db.min():.2f} to {loss_db.max():.2f} dB (for 200 km)")
    print(f"VPI Output (compensated) power range: {out_power_comp_dbm.min():.2f} to {out_power_comp_dbm.max():.2f} dBm")

    return {
        'in_freq': in_freq,
        'out_freq': out_freq,
        'in_freq_thz': in_freq_thz,
        'out_freq_thz': out_freq_thz,
        'in_power_w': in_power,
        'out_power_w': out_power,
        'in_power_dbm': in_power_dbm,
        'out_power_dbm': out_power_dbm,
        'out_power_comp_dbm': out_power_comp_dbm,
        'loss_db': loss_db,
    }


def load_pynlo_data(npz_path='tests/manakov_wdm_evolution.npz'):
    """Load PyNLO simulation data."""
    data = np.load(npz_path)
    return {
        'z': data['z_m'],
        'f': data['f_hz'],
        'psd': data['psd_w_hz'],
        'ch_freq': data['ch_freq_hz'],
        'center': data['center_freq_hz'],
        'ch_spacing': data['ch_spacing_hz'],
        'ch_width': data['ch_width_hz'],
        'dv': float(np.diff(data['f_hz'][:2])[0]),
    }


def compute_channel_indices(data):
    """Compute channel indices in the frequency grid.

    Note: f_hz is RELATIVE frequency (centered at 0)
          ch_freq_hz is ABSOLUTE frequency
    We need to convert f_hz to absolute by adding center frequency.
    """
    # Convert relative f_hz to absolute frequency
    f_abs = data['f'] + data['center']
    ch_freq = data['ch_freq']  # Absolute frequency in Hz

    ch_idx = []
    for cf in ch_freq:
        idx = np.argmin(np.abs(f_abs - cf))
        ch_idx.append(idx)
    return np.array(ch_idx), ch_freq


def integrate_channel_power(psd, ch_idx, dv, ch_width):
    """
    Integrate PSD over channel bandwidth to get channel power.

    PSD units: W/Hz
    Channel power: PSD * dv * n_bins ≈ PSD * ch_bandwidth (W)
    """
    half_bw = ch_width / 2

    channel_power = np.zeros(len(ch_idx))
    for i, idx in enumerate(ch_idx):
        freq_offset = np.abs(np.arange(len(psd)) - idx)
        mask = freq_offset < (half_bw / dv)
        if np.any(mask):
            channel_power[i] = np.sum(psd[mask]) * dv

    return channel_power


def compute_tilt(freq_rel, power_dbm):
    """Compute linear fit tilt in dB/THz."""
    coeffs = P.polyfit(freq_rel / 1e12, power_dbm, 1)
    return coeffs[1], coeffs


def compare_results():
    """Main comparison function."""

    # Load data
    print("Loading VPI data...")
    vpi = load_vpi_data_original()

    print("\nLoading PyNLO data...")
    pynlo = load_pynlo_data()

    print(f"\nPyNLO: z={pynlo['z'][-1]/1e3:.0f} km, channels={len(pynlo['ch_freq'])}")
    print(f"PyNLO center: {pynlo['center']/1e12:.3f} THz, spacing: {pynlo['ch_spacing']/1e9:.1f} GHz")

    # Compute channel indices for PyNLO
    idx_pynlo, freq_pynlo = compute_channel_indices(pynlo)

    # Integrate PyNLO PSD to get channel powers
    power_pynlo_in = integrate_channel_power(pynlo['psd'][0], idx_pynlo, pynlo['dv'], pynlo['ch_width'])
    power_pynlo_out = integrate_channel_power(pynlo['psd'][-1], idx_pynlo, pynlo['dv'], pynlo['ch_width'])

    # Convert to dBm
    power_pynlo_in_dbm = 10 * np.log10(power_pynlo_in * 1000 + 1e-20)
    power_pynlo_out_dbm = 10 * np.log10(power_pynlo_out * 1000 + 1e-20)

    # Compute tilts (use compensated output for VPI)
    tilt_vpi_in, _ = compute_tilt(vpi['in_freq'], vpi['in_power_dbm'])
    tilt_vpi_out, _ = compute_tilt(vpi['out_freq'], vpi['out_power_comp_dbm'])
    tilt_pynlo_in, _ = compute_tilt(freq_pynlo, power_pynlo_in_dbm)
    tilt_pynlo_out, _ = compute_tilt(freq_pynlo, power_pynlo_out_dbm)

    print("\n" + "=" * 60)
    print("POWER TILT COMPARISON (VPI with dynamic loss compensation)")
    print("=" * 60)
    print(f"VPI:       Input tilt = {tilt_vpi_in:+.4f} dB/THz,  Output tilt = {tilt_vpi_out:+.4f} dB/THz")
    print(f"PyNLO:     Input tilt = {tilt_pynlo_in:+.4f} dB/THz,  Output tilt = {tilt_pynlo_out:+.4f} dB/THz")
    print(f"Difference: Output tilt diff = {(tilt_pynlo_out - tilt_vpi_out):+.4f} dB/THz")

    # Power change (output - input) per channel
    diff_vpi = vpi['out_power_comp_dbm'] - vpi['in_power_dbm']
    diff_pynlo = power_pynlo_out_dbm - power_pynlo_in_dbm

    print(f"\nVPI power change range: {diff_vpi.min():.2f} to {diff_vpi.max():.2f} dB")
    print(f"PyNLO power change range: {diff_pynlo.min():.2f} to {diff_pynlo.max():.2f} dB")

    # Create plots
    print("\nCreating plots...")

    # freq_pynlo is now absolute frequency in Hz
    freq_pynlo_thz = freq_pynlo / 1e12

    # Compute frequency offset between VPI and PyNLO
    vpi_center = (vpi['out_freq'].min() + vpi['out_freq'].max()) / 2
    pynlo_center = (freq_pynlo.min() + freq_pynlo.max()) / 2
    freq_offset = vpi_center - pynlo_center
    print(f"Frequency offset: VPI({vpi_center/1e12:.3f} THz) - PyNLO({pynlo_center/1e12:.3f} THz) = {freq_offset/1e9:.3f} GHz")

    # Apply frequency offset to align PyNLO with VPI
    freq_pynlo_aligned_thz = freq_pynlo_thz + freq_offset / 1e12

    # Create main comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Input spectrum comparison
    ax1 = axes[0, 0]
    ax1.plot(vpi['in_freq_thz'], vpi['in_power_dbm'], 'b.-', label=f'VPI Input (tilt={tilt_vpi_in:.3f})', markersize=2)
    ax1.plot(freq_pynlo_aligned_thz, power_pynlo_in_dbm, 'r.--', label=f'PyNLO Input (tilt={tilt_pynlo_in:.3f})', markersize=2)
    ax1.set_xlabel('Frequency (THz)')
    ax1.set_ylabel('Power (dBm)')
    ax1.set_title('Input Channel Power')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Output spectrum comparison (VPI compensated, aligned frequency)
    ax2 = axes[0, 1]
    ax2.plot(vpi['out_freq_thz'], vpi['out_power_comp_dbm'], 'b.-', label=f'VPI Output (comp, tilt={tilt_vpi_out:.3f})', markersize=2)
    ax2.plot(freq_pynlo_aligned_thz, power_pynlo_out_dbm, 'r.--', label=f'PyNLO Output (tilt={tilt_pynlo_out:.3f})', markersize=2)
    # Add linear fit lines
    vpi_fit = P.polyval(vpi['out_freq_thz'], [tilt_vpi_out * 1e12, np.mean(vpi['out_power_comp_dbm'])])
    pynlo_fit = P.polyval(freq_pynlo_aligned_thz, [tilt_pynlo_out * 1e12, np.mean(power_pynlo_out_dbm)])
    ax2.plot(vpi['out_freq_thz'], vpi_fit, 'b-', alpha=0.5, linewidth=2, label='VPI fit')
    ax2.plot(freq_pynlo_aligned_thz, pynlo_fit, 'r--', alpha=0.5, linewidth=2, label='PyNLO fit')
    ax2.set_xlabel('Frequency (THz)')
    ax2.set_ylabel('Power (dBm)')
    ax2.set_title('Output Channel Power (Aligned, with Linear Fit)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Power change (output - input) - aligned
    ax3 = axes[1, 0]
    ax3.plot(vpi['out_freq_thz'], diff_vpi, 'b.-', label='VPI', markersize=2)
    ax3.plot(freq_pynlo_aligned_thz, diff_pynlo, 'r.--', label='PyNLO', markersize=2)
    ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Frequency (THz)')
    ax3.set_ylabel('Power Change (dB)')
    ax3.set_title('Power Change (Output - Input, Aligned)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Normalized output for tilt comparison (VPI compensated)
    ax4 = axes[1, 1]
    # Normalize to compare shapes (not absolute values)
    vpi_norm = vpi['out_power_comp_dbm'] - np.mean(vpi['out_power_comp_dbm'])
    pynlo_norm = power_pynlo_out_dbm - np.mean(power_pynlo_out_dbm)
    ax4.plot(vpi['out_freq_thz'], vpi_norm, 'b.-', label='VPI (normalized)', markersize=2)
    ax4.plot(freq_pynlo_aligned_thz, pynlo_norm, 'r.--', label='PyNLO (normalized)', markersize=2)
    ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Frequency (THz)')
    ax4.set_ylabel('Normalized Power (dB)')
    ax4.set_title('Normalized Output (Shape Comparison, Aligned)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('vpi_pynlo_comparison.png', dpi=150)
    print("Saved: vpi_pynlo_comparison.png")

    # Additional analysis
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Absolute Power Tilt Comparison (bar chart)
    ax1 = axes2[0, 0]
    x = np.arange(2)
    widths = 0.6
    bars = ax1.bar(x, [tilt_vpi_out, tilt_pynlo_out], width=widths, color=['blue', 'red'], alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(['VPI', 'PyNLO'])
    ax1.set_ylabel('Power Tilt (dB/THz)')
    ax1.set_title('Absolute Power Tilt Comparison')
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, [tilt_vpi_out, tilt_pynlo_out]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. VPI input vs output (compensated)
    ax2 = axes2[0, 1]
    ax2.plot(vpi['in_freq_thz'], vpi['in_power_dbm'], 'g.-', label='Input', markersize=2)
    ax2.plot(vpi['out_freq_thz'], vpi['out_power_dbm'], 'b.-', label='Output (raw)', markersize=2)
    ax2.plot(vpi['out_freq_thz'], vpi['out_power_comp_dbm'], 'r.--', label='Output (comp)', markersize=2)
    ax2.set_xlabel('Frequency (THz)')
    ax2.set_ylabel('Power (dBm)')
    ax2.set_title('VPI Input vs Output')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. PyNLO channel power evolution at selected channels
    ax3 = axes2[1, 0]
    ch_edge_idx = 0
    ch_center_idx = 200
    ch_edge_high_idx = 399

    for idx, label, ls in [(ch_edge_idx, f'{freq_pynlo[ch_edge_idx]/1e9:.0f} GHz (edge)', '-'),
                            (ch_center_idx, f'{freq_pynlo[ch_center_idx]/1e9:.0f} GHz (center)', '--'),
                            (ch_edge_high_idx, f'{freq_pynlo[ch_edge_high_idx]/1e9:.0f} GHz (edge high)', ':')]:
        ax3.semilogy(pynlo['z'] / 1e3, pynlo['psd'][:, idx_pynlo[idx]] * 1000, 'b' + ls,
                     label=f'PyNLO {label}', alpha=0.7)

    ax3.set_xlabel('Distance (km)')
    ax3.set_ylabel('Channel Power (mW)')
    ax3.set_title('PyNLO Channel Power Evolution')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. Summary table
    ax4 = axes2[1, 1]
    ax4.axis('off')
    summary_text = f"""
    POWER TILT SUMMARY
    ==================

    VPI Results:
      Input tilt:  {tilt_vpi_in:+.4f} dB/THz
      Output tilt: {tilt_vpi_out:+.4f} dB/THz
      Power change: {np.mean(diff_vpi):.2f} dB (avg)

    PyNLO Results:
      Input tilt:  {tilt_pynlo_in:+.4f} dB/THz
      Output tilt: {tilt_pynlo_out:+.4f} dB/THz
      Power change: {np.mean(diff_pynlo):.2f} dB (avg)

    Tilt Difference:
      PyNLO - VPI = {(tilt_pynlo_out - tilt_vpi_out):+.4f} dB/THz

    Notes:
      - VPI uses Scalar model (single polarization)
      - PyNLO uses Manakov model (dual polarization)
      - Raman scattering causes negative tilt
    """
    ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center', transform=ax4.transAxes)

    plt.tight_layout()
    plt.savefig('vpi_pynlo_analysis.png', dpi=150)
    print("Saved: vpi_pynlo_analysis.png")

    # Print conclusion
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    tilt_diff = abs(tilt_pynlo_out - tilt_vpi_out)
    if tilt_diff < 0.01:
        print(f"✓ Power tilt MATCH: PyNLO={tilt_pynlo_out:.4f}, VPI={tilt_vpi_out:.4f} dB/THz")
    else:
        print(f"⚠ Power tilt DIFFERENCE: PyNLO={tilt_pynlo_out:.4f}, VPI={tilt_vpi_out:.4f} dB/THz")
        print(f"   This may be due to:")
        print(f"   - VPI Scalar vs PyNLO Manakov (polarization modeling)")
        print(f"   - Different Raman effect implementations")

    return {
        'tilt_vpi_out': tilt_vpi_out,
        'tilt_pynlo_out': tilt_pynlo_out,
        'tilt_diff': tilt_pynlo_out - tilt_vpi_out,
    }


if __name__ == '__main__':
    results = compare_results()
    print("\nDone!")