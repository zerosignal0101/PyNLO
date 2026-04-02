# -*- coding: utf-8 -*-
"""
Spectrogram diagnostics.

"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pynlo.utility import fft

if TYPE_CHECKING:
    from typing import Any, Tuple, Optional


@dataclass
class SpectrogramResult:
    """Spectrogram diagnostic results.

    Attributes
    ----------
    v_grid : ndarray of float
        The frequency grid [Hz].
    t_grid : ndarray of float
        The time grid for delays [s].
    spg : ndarray of float
        The amplitude of the spectrogram. The first axis corresponds to
        frequency and the second axis to time.
    extent : tuple of float
        A bounding box suitable for use with `matplotlib`'s `imshow`
        function with the `origin` keyword set to "lower".

    """
    v_grid: np.ndarray
    t_grid: np.ndarray
    spg: np.ndarray
    extent: tuple


def spectrogram(
    a_v: np.ndarray,
    t_grid: np.ndarray,
    dt: float,
    v_grid: np.ndarray,
    dv: float,
    t_fwhm: float | None = None,
    v_range: tuple[float, float] | None = None,
    n_t: int | str | None = None,
    t_range: tuple[float, float] | None = None,
    v_width_rms: float | None = None,
) -> SpectrogramResult:
    """
    Calculate the spectrogram of the pulse through convolution with a Gaussian window.

    Parameters
    ----------
    a_v : ndarray of complex
        The root-power spectrum in monotonic order.
    t_grid : ndarray of float
        The time grid [s].
    dt : float
        The time grid step size [s].
    v_grid : ndarray of float
        The frequency grid [Hz].
    dv : float
        The frequency grid step size [Hz].
    t_fwhm : float, optional
        The full width at half maximum of the Gaussian window. The default
        derives a fwhm from the bandwidth of the power spectrum.
    v_range : array_like of float, optional
        The target range of frequencies to sample. This should be given as
        (min, max) values. The default takes the full range of `v_grid`.
    n_t : int or str, optional
        The number of sampled delays. Setting to "equal" gives the same
        number of delays as points in `v_grid`. The default samples 4
        points per fwhm of the Gaussian window.
    t_range : array_like of float, optional
        The range of delays to sample. This should be given as (min, max)
        values. The default takes the full range of the `t_grid`.
    v_width_rms : float, optional
        The RMS spectral width, used to derive t_fwhm if not provided.

    Returns
    -------
    SpectrogramResult
        A dataclass containing spectrogram data and extent.

    Notes
    -----
    The resolution in both the time and frequency domains is limited by the
    time-bandwidth product of the Gaussian window. The full width at half
    maximum of the Gaussian window should be similar to the full width at
    half maximum of the pulse in order to evenly distribute resolution
    bandwidth between the time and frequency domains.

    """
    n = len(v_grid)

    #---- Resample
    if v_range is None:
        v_grid_out = v_grid
        t_grid_out = t_grid
        dt_out = dt
        a_t = fft.fftshift(fft.ifft(fft.ifftshift(a_v), fsc=dt))
    else:
        v_range = np.asarray(v_range)
        assert (v_range.min() >= v_grid.min()), (
            "The minimum frequency cannot be less than the minimum possible frequency.")
        assert (v_range.max() <= v_grid.max()), (
            "The maximum frequency cannot be greater than the maximum possible frequency.")

        v_min_selector = np.argmin(np.abs(v_grid - v_range.min()))
        v_max_selector = np.argmin(np.abs(v_grid - v_range.max()))
        v_grid_out = v_grid[v_min_selector:v_max_selector+1]
        n = len(v_grid_out)
        dt_out = 1/(n*dv)

        a_v_slice = a_v[v_min_selector:v_max_selector+1]
        a_t = fft.fftshift(fft.ifft(fft.ifftshift(a_v_slice), fsc=dt_out, overwrite_x=True))
        t_grid_out = dt_out*(np.arange(n) - (n//2))

    #---- Set Gate
    if t_fwhm is None:
        if v_width_rms is None:
            # Calculate spectral width if not provided
            p_v = np.abs(a_v)**2
            p_norm = np.sum(p_v*dv)
            v_avg = np.sum(v_grid*p_v*dv)/p_norm
            v_var = np.sum((v_grid - v_avg)**2 * p_v*dv)/p_norm
            v_width_rms = 2 * v_var**0.5
        t_fwhm = np.log(4)**0.5 / (2*np.pi*v_width_rms)

    g_t = (2**(-(2*t_grid_out/t_fwhm)**2))**0.5
    g_t /= np.sum(np.abs(g_t)**2 * dt_out)**0.5
    g_v = fft.fftshift(fft.fft(fft.ifftshift(g_t), fsc=dt_out))

    #---- Set Delays
    if t_range is None:
        t_min, t_max = t_grid_out.min(), t_grid_out.max()
    else:
        t_range = np.asarray(t_range)
        assert (t_range.min() >= t_grid_out.min()), (
            "The minimum delay cannot be less than the minimum possible delay.")
        assert (t_range.max() <= t_grid_out.max()), (
            "The maximum delay cannot be greater than the maximum possible delay.")
        t_min, t_max = t_range

    if n_t is None:
        n_t = int(4*round((t_max - t_min)/t_fwhm))
    elif isinstance(n_t, str):
        assert (n_t in ["equal"]), (
            f"'{n_t}' is not a valid string argument for n_t")
        n_t = n
    else:
        assert isinstance(n_t, (int, np.integer)), "The number of points must be an integer."
        assert (n_t > 1), "The number of points must be greater than 1."
    delay_t_grid = np.linspace(t_min, t_max, n_t)
    delay_dt = (t_max - t_min)/(n_t - 1)

    gate_pulses_v = (g_v[:, np.newaxis]
                     * np.exp(-1j*2*np.pi*delay_t_grid[np.newaxis, :]*v_grid_out[:, np.newaxis]))
    gate_pulses_t = fft.fftshift(fft.ifft(
        fft.ifftshift(gate_pulses_v, axis=0), fsc=dt_out, axis=0, overwrite_x=True), axis=0)

    #---- Spectrogram
    spg_t = a_t[:, np.newaxis] * gate_pulses_t
    spg_v = fft.fftshift(fft.fft(
        fft.ifftshift(spg_t, axis=0), fsc=dt_out, axis=0, overwrite_x=True), axis=0)
    p_spg = spg_v.real**2 + spg_v.imag**2

    #---- Extent
    extent = (delay_t_grid.min()-0.5*delay_dt, delay_t_grid.max()+0.5*delay_dt,
              v_grid_out.min()-0.5*dv, v_grid_out.max()+0.5*dv)

    return SpectrogramResult(v_grid=v_grid_out, t_grid=delay_t_grid, spg=p_spg, extent=extent)