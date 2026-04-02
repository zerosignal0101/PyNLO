# -*- coding: utf-8 -*-
"""
Autocorrelation diagnostics.

"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pynlo.utility import fft, resample_t

if TYPE_CHECKING:
    from typing import Any, Tuple


@dataclass
class AutocorrelationResult:
    """Autocorrelation diagnostic results.

    Attributes
    ----------
    t_grid : ndarray of float
        The time grid [s].
    ac_t : ndarray of float
        The amplitude of the intensity autocorrelation.
    fwhm : float
        Full width at half maximum of the intensity autocorrelation.
    rms : float
        Full root-mean-square width of the intensity autocorrelation.
    eff : float
        Effective width of the intensity autocorrelation.

    """
    t_grid: np.ndarray
    ac_t: np.ndarray
    fwhm: float
    rms: float
    eff: float


def autocorrelation(
    p_t: np.ndarray,
    t_grid: np.ndarray,
    dt: float,
    m: int | None = None,
) -> AutocorrelationResult:
    """
    Calculate the intensity autocorrelation and related diagnostic information.

    The intensity autocorrelation is normalized to a max amplitude of 1.

    Parameters
    ----------
    p_t : ndarray of float
        The power envelope [J/s] in monotonic order.
    t_grid : ndarray of float
        The time grid [s] in monotonic order.
    dt : float
        The time grid step size [s].
    m : int, optional
        The multiplicative number of points at which to resample the
        intensity autocorrelation. The default is to not resample.

    Returns
    -------
    AutocorrelationResult
        A dataclass containing autocorrelation data and width metrics.

    """
    #---- Convert to FFT order for computation
    _p_t = fft.ifftshift(p_t)

    #---- Intensity Autocorrelation
    ac_v = np.abs(fft.fftshift(fft.fft(_p_t, fsc=dt)))**2
    ac_t = fft.fftshift(fft.ifft(fft.ifftshift(ac_v), fsc=dt, overwrite_x=True).real)

    #---- Resample
    if m is None:
        n = len(t_grid)
        t_grid_out = t_grid
        dt_out = dt
    else:
        assert m > 0, "The point multiplier must be greater than 0."
        n = round(m * len(t_grid))
        resampled = resample_t(t_grid, ac_t, n)
        ac_t = resampled.f_t
        t_grid_out = resampled.t_grid
        dt_out = resampled.dt
    ac_t /= ac_t.max()

    #---- FWHM
    ac_max = ac_t.max()
    t_selector = t_grid_out[ac_t >= 0.5 * ac_max]
    t_fwhm = dt_out + (t_selector.max() - t_selector.min())

    #---- RMS
    ac_norm = np.sum(ac_t * dt_out)
    t_avg = np.sum(t_grid_out * ac_t * dt_out) / ac_norm
    t_var = np.sum((t_grid_out - t_avg) ** 2 * ac_t * dt_out) / ac_norm
    t_rms = 2 * t_var**0.5

    #---- Effective
    t_eff = 1 / np.sum((ac_t / ac_norm) ** 2 * dt_out)

    return AutocorrelationResult(t_grid=t_grid_out, ac_t=ac_t, fwhm=t_fwhm, rms=t_rms, eff=t_eff)