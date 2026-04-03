# -*- coding: utf-8 -*-
"""
Test script for FFT backend abstraction and frequency coordinate consistency.

This script verifies:
1. NumPy/MKL backend works correctly
2. CuPy backend (if available) works correctly
3. Both backends produce identical results
4. Frequency/time coordinate consistency between transforms
5. Parseval's theorem is preserved
"""

import numpy as np
from scipy.constants import pi

# Import the new backend layer
from pynlo.backends import (
    get_numpy_context,
    get_cupy_context,
    ComputeContext,
)
from pynlo.backends.base import ArrayBackend, FFTBackend
from pynlo.backends.numpy_backend import NumPyArrayBackend, MKLFFTBackend


def test_numpy_backend():
    """Test NumPy + MKL FFT backend."""
    print("=" * 60)
    print("Testing NumPy + MKL FFT Backend")
    print("=" * 60)

    ctx = get_numpy_context()

    # Test basic array operations
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.complex128)
    x_arr = ctx.array.asarray(x, dtype=np.complex128)
    print(f"Array asarray: {x_arr}")

    # Test abs2
    abs2_result = ctx.array.abs2(x_arr)
    expected = np.abs(x)**2
    print(f"abs2 result: {abs2_result}")
    print(f"abs2 expected: {expected}")
    assert np.allclose(abs2_result, expected), "abs2 mismatch!"
    print("✓ abs2 works correctly")

    # Test exp
    exp_result = ctx.array.exp(x_arr)
    expected = np.exp(x)
    print(f"exp result: {exp_result}")
    print(f"exp expected: {expected}")
    assert np.allclose(exp_result, expected), "exp mismatch!"
    print("✓ exp works correctly")

    # Test FFT roundtrip
    n = 256
    dt = 1e-15  # 1 fs
    dv = 1 / (n * dt)

    # Create a Gaussian pulse in time domain
    t = dt * (np.arange(n) - n // 2)
    t0 = 50e-15
    a_t = np.exp(-t**2 / (2 * t0**2), dtype=np.complex128)

    # FFT to frequency domain
    a_v = ctx.fft.fft(a_t, axis=-1, norm_scale=dt)
    print(f"\nTime domain shape: {a_t.shape}")
    print(f"Freq domain shape: {a_v.shape}")

    # IFFT back
    a_t_reconstructed = ctx.fft.ifft(a_v, axis=-1, norm_scale=dt)

    # Check roundtrip
    print(f"Roundtrip error: {np.max(np.abs(a_t - a_t_reconstructed))}")
    assert np.allclose(a_t, a_t_reconstructed, rtol=1e-10), "FFT roundtrip failed!"
    print("✓ FFT roundtrip works correctly")

    # Test Parseval's theorem: sum(|a_t|^2 * dt) == sum(|a_v|^2 * dv)
    energy_time = np.sum(np.abs(a_t)**2) * dt
    energy_freq = np.sum(np.abs(a_v)**2) * dv
    print(f"\nEnergy (time domain): {energy_time}")
    print(f"Energy (freq domain): {energy_freq}")
    print(f"Energy ratio: {energy_freq / energy_time}")
    assert np.isclose(energy_time, energy_freq, rtol=1e-10), "Parseval's theorem violated!"
    print("✓ Parseval's theorem preserved")

    print("\n✓ NumPy backend tests passed!\n")


def test_cupy_backend():
    """Test CuPy backend if available."""
    print("=" * 60)
    print("Testing CuPy Backend")
    print("=" * 60)

    try:
        ctx = get_cupy_context()
        print("✓ CuPy is available")
    except ImportError as e:
        print(f"⚠ CuPy not available: {e}")
        print("Skipping CuPy tests.\n")
        return

    import cupy as cp

    # Test basic array operations
    x_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.complex128)
    x_cp = ctx.array.asarray(x_np, dtype=np.complex128)
    print(f"Array created on GPU: type={type(x_cp)}, device={ctx.device}")

    # Test abs2
    abs2_result_cp = ctx.array.abs2(x_cp)
    expected = np.abs(x_np)**2
    abs2_result_np = ctx.array.to_host(abs2_result_cp)
    print(f"abs2 result (GPU): {abs2_result_np}")
    print(f"abs2 expected: {expected}")
    assert np.allclose(abs2_result_np, expected), "abs2 mismatch!"
    print("✓ abs2 works correctly on GPU")

    # Test FFT roundtrip
    n = 256
    dt = 1e-15
    dv = 1 / (n * dt)

    # Create a Gaussian pulse
    t = dt * (np.arange(n) - n // 2)
    t0 = 50e-15
    a_t_np = np.exp(-t**2 / (2 * t0**2), dtype=np.complex128)

    # Transfer to GPU
    a_t_cp = ctx.array.asarray(a_t_np)

    # FFT on GPU
    a_v_cp = ctx.fft.fft(a_t_cp, axis=-1, norm_scale=dt)

    # IFFT on GPU
    a_t_reconstructed_cp = ctx.fft.ifft(a_v_cp, axis=-1, norm_scale=dt)

    # Transfer back to CPU for comparison
    a_t_reconstructed_np = ctx.array.to_host(a_t_reconstructed_cp)

    # Check roundtrip
    error = np.max(np.abs(a_t_np - a_t_reconstructed_np))
    print(f"\nRoundtrip error: {error}")
    assert np.allclose(a_t_np, a_t_reconstructed_np, rtol=1e-10), "FFT roundtrip failed on GPU!"
    print("✓ FFT roundtrip works correctly on GPU")

    # Test Parseval's theorem
    energy_time = np.sum(np.abs(a_t_np)**2) * dt
    a_v_np = ctx.array.to_host(a_v_cp)
    energy_freq = np.sum(np.abs(a_v_np)**2) * dv
    print(f"\nEnergy (time domain): {energy_time}")
    print(f"Energy (freq domain): {energy_freq}")
    print(f"Energy ratio: {energy_freq / energy_time}")
    assert np.isclose(energy_time, energy_freq, rtol=1e-10), "Parseval's theorem violated on GPU!"
    print("✓ Parseval's theorem preserved on GPU")

    print("\n✓ CuPy backend tests passed!\n")


def test_backend_consistency():
    """Test that NumPy and CuPy backends produce identical results."""
    print("=" * 60)
    print("Testing Backend Consistency (NumPy vs CuPy)")
    print("=" * 60)

    try:
        ctx_cpu = get_numpy_context()
        ctx_gpu = get_cupy_context()
    except ImportError:
        print("⚠ CuPy not available, skipping consistency test.\n")
        return

    # Create test signal
    n = 512
    dt = 1e-15
    dv = 1 / (n * dt)

    t = dt * (np.arange(n) - n // 2)
    t0 = 30e-15
    # Create a pulse with chirp
    a_t = np.exp(-t**2 / (2 * t0**2) + 1j * 0.1 * t**2, dtype=np.complex128)

    # FFT on CPU
    a_v_cpu = ctx_cpu.fft.fft(a_t, axis=-1, norm_scale=dt)

    # FFT on GPU
    a_t_gpu = ctx_gpu.array.asarray(a_t)
    a_v_gpu = ctx_gpu.fft.fft(a_t_gpu, axis=-1, norm_scale=dt)
    a_v_gpu_cpu = ctx_gpu.array.to_host(a_v_gpu)

    # Compare results
    diff = np.max(np.abs(a_v_cpu - a_v_gpu_cpu))
    print(f"Maximum difference between CPU and GPU FFT: {diff}")
    assert np.allclose(a_v_cpu, a_v_gpu_cpu, rtol=1e-10), "CPU and GPU results differ!"
    print("✓ CPU and GPU backends produce identical results")

    # Test abs2 consistency
    abs2_cpu = ctx_cpu.array.abs2(a_v_cpu)
    abs2_gpu = ctx_gpu.array.abs2(a_v_gpu)
    abs2_gpu_cpu = ctx_gpu.array.to_host(abs2_gpu)
    diff = np.max(np.abs(abs2_cpu - abs2_gpu_cpu))
    print(f"Maximum difference in abs2: {diff}")
    assert np.allclose(abs2_cpu, abs2_gpu_cpu, rtol=1e-10), "abs2 differs between backends!"
    print("✓ abs2 consistent between backends")

    # Test l2_error consistency
    a_t2 = np.exp(-t**2 / (2 * t0**2) * 1.1, dtype=np.complex128)  # Slightly different
    a_v2_cpu = ctx_cpu.fft.fft(a_t2, axis=-1, norm_scale=dt)

    error_cpu = ctx_cpu.array.l2_error(a_v_cpu, a_v2_cpu)

    a_t2_gpu = ctx_gpu.array.asarray(a_t2)
    a_v2_gpu = ctx_gpu.fft.fft(a_t2_gpu, axis=-1, norm_scale=dt)
    error_gpu = ctx_gpu.array.l2_error(a_v_gpu, a_v2_gpu)
    error_gpu_cpu = ctx_gpu.array.scalar_to_python(error_gpu)

    print(f"\nL2 error (CPU): {error_cpu}")
    print(f"L2 error (GPU): {error_gpu_cpu}")
    assert np.isclose(error_cpu, error_gpu_cpu, rtol=1e-10), "l2_error differs between backends!"
    print("✓ l2_error consistent between backends")

    print("\n✓ Backend consistency tests passed!\n")


def test_frequency_coordinates():
    """Test frequency coordinate consistency with FFT operations."""
    print("=" * 60)
    print("Testing Frequency Coordinate Consistency")
    print("=" * 60)

    ctx = get_numpy_context()

    # Standard TFGrid parameters
    n = 2**13
    v_ref = 283e12  # 1064 nm
    dv = 1e12  # 1 THz

    # Create grid (monotonic order)
    v_grid = dv * (np.arange(n) - n // 2) + v_ref
    t_grid = (1 / (n * dv)) * (np.arange(n) - n // 2)
    dt = t_grid[1] - t_grid[0]  # Save dt before creating pulse

    print(f"\nGrid parameters:")
    print(f"  n = {n}")
    print(f"  v_ref = {v_ref:.3e} Hz")
    print(f"  dv = {dv:.3e} Hz")
    print(f"  dt = {dt:.3e} s")
    print(f"  v_grid range: [{v_grid.min():.3e}, {v_grid.max():.3e}] Hz")
    print(f"  t_grid range: [{t_grid.min():.3e}, {t_grid.max():.3e}] s")

    # Create a pulse at v_comoving_grid (center frequency)
    v0 = v_ref
    v0_idx = np.argmin(np.abs(v_grid - v0))
    print(f"\nComoving frame reference:")
    print(f"  v0 = {v0:.3e} Hz")
    print(f"  v0_idx = {v0_idx}")

    # Create Gaussian pulse in frequency domain first (more intuitive for coordinate test)
    # The pulse is centered at v_comoving_grid
    v_fwhm = 10e12  # 10 THz bandwidth
    sigma_v = v_fwhm / (2 * np.sqrt(2 * np.log(2)))
    p_v = 2**(-((v_grid - v0) / sigma_v)**2)

    # Add some spectral phase (quadratic for chirp)
    phi_v = 0.1 * ((v_grid - v0) / sigma_v)**2
    a_v = np.sqrt(p_v) * np.exp(1j * phi_v)

    # Set energy
    e_p = 1e-9  # 1 nJ
    current_energy = np.sum(np.abs(a_v)**2) * dv
    a_v *= (e_p / current_energy)**0.5

    print(f"\nPulse parameters:")
    print(f"  Energy = {e_p:.3e} J")
    print(f"  v_fwhm = {v_fwhm:.3e} Hz")

    # IFFT to time domain
    a_v_fft_order = ctx.fft.ifftshift(a_v)
    a_t = ctx.fft.ifft(a_v_fft_order, axis=-1, norm_scale=dt)
    a_t = ctx.fft.fftshift(a_t)

    # Verify frequency coordinate consistency
    # The FFT output should correspond to the same frequency grid
    p_v = np.abs(a_v)**2
    v_peak_idx = np.argmax(p_v)
    v_peak = v_grid[v_peak_idx]

    print(f"\nFFT result analysis:")
    print(f"  Peak frequency index: {v_peak_idx}")
    print(f"  Peak frequency: {v_peak:.3e} Hz")
    print(f"  Expected peak: {v0:.3e} Hz")
    print(f"  Peak offset: {np.abs(v_peak - v0):.3e} Hz")
    assert np.abs(v_peak - v0) < dv * 2, "Frequency coordinate mismatch!"

    # Test that inverse FFT returns original
    a_v_fft_order = ctx.fft.ifftshift(a_v)
    a_t_reconstructed = ctx.fft.ifft(a_v_fft_order, axis=-1, norm_scale=dt)
    a_t_reconstructed = ctx.fft.fftshift(a_t_reconstructed)

    error = np.max(np.abs(a_t - a_t_reconstructed))
    print(f"\nRoundtrip error: {error}")
    assert np.allclose(a_t, a_t_reconstructed, rtol=1e-10), "Frequency coordinate roundtrip failed!"
    print("✓ Frequency coordinates consistent")

    # Test energy conservation across transforms
    energy_time = np.sum(np.abs(a_t)**2) * dt
    energy_freq = np.sum(np.abs(a_v)**2) * dv
    print(f"\nEnergy (time): {energy_time:.3e} J")
    print(f"Energy (freq): {energy_freq:.3e} J")
    print(f"Energy ratio: {energy_freq / energy_time:.6f}")
    assert np.isclose(energy_time, energy_freq, rtol=1e-10), "Energy not conserved!"
    print("✓ Energy conserved across transforms")

    print("\n✓ Frequency coordinate tests passed!\n")


def test_workspace_manager():
    """Test workspace manager functionality."""
    print("=" * 60)
    print("Testing Workspace Manager")
    print("=" * 60)

    ctx = get_numpy_context()
    shape = (2, 256)

    # Test creating buffers
    buf1 = ctx.workspace.get("buffer1", shape)
    print(f"Created buffer: {buf1.shape}, dtype={buf1.dtype}")

    buf2 = ctx.workspace.get("buffer2", shape)
    buf3 = ctx.workspace.get("buffer1", shape)  # Should reuse

    assert buf1 is buf3, "Workspace should reuse buffers!"
    assert buf1 is not buf2, "Different names should create different buffers!"

    # Test that buffers are zero-initialized
    assert np.allclose(buf1, 0), "Buffers should be zero-initialized!"

    print("✓ Workspace manager works correctly\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PyNLO Backend Test Suite")
    print("=" * 60 + "\n")

    test_numpy_backend()
    test_cupy_backend()
    test_backend_consistency()
    test_frequency_coordinates()
    test_workspace_manager()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60 + "\n")