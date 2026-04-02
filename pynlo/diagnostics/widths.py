# -*- coding: utf-8 -*-
"""
Width calculations for spectral and temporal pulses.

These functions are extracted from the Pulse class to provide standalone
diagnostic capabilities.

"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any, Tuple

from pynlo.utility import resample_v, resample_t


@dataclass
class SpectralWidth:
    """Spectral width metrics.

    Attributes
    ----------
    fwhm : float
        Full width at half maximum of the power spectrum.
    rms : float
        Full root-mean-square width of the power spectrum.
    eff : float
        Effective width of the power spectrum.

    """
    fwhm: float
    rms: float
    eff: float


@dataclass
class TemporalWidth:
    """Temporal width metrics.

    Attributes
    ----------
    fwhm : float
        Full width at half maximum of the power envelope.
    rms : float
        Full root-mean-square width of the power envelope.
    eff : float
        Effective width of the power envelope.

    """
    fwhm: float
    rms: float
    eff: float


def spectral_width(
    v_grid: np.ndarray,
    p_v: np.ndarray,
    dv: float,
    m: float | None = None,
) -> SpectralWidth:
    """
    Calculate the width of the pulse in the frequency domain.

    Parameters
    ----------
    v_grid : ndarray of float
        The frequency grid in monotonic order [Hz].
    p_v : ndarray of float
        The power spectrum [J/Hz].
    dv : float
        The frequency grid step size [Hz].
    m : float, optional
        The multiplicative number of points at which to resample the power
        spectrum. The default is to not resample.

    Returns
    -------
    SpectralWidth
        A dataclass containing fwhm, rms, and eff width metrics.

    """
    #---- Power
    p_v = np.asarray(p_v)

    #---- Resample
    if m is None:
        n = len(v_grid)
        v_grid_out = v_grid
        dv_out = dv
    else:
        assert m > 0, "The point multiplier must be greater than 0."
        n = round(m * len(v_grid))
        resampled = resample_v(v_grid, p_v, n)
        p_v = resampled.f_v
        v_grid_out = resampled.v_grid
        dv_out = resampled.dv

    #---- FWHM
    p_max = p_v.max()
    v_selector = v_grid_out[p_v >= 0.5 * p_max]
    v_fwhm = dv_out + (v_selector.max() - v_selector.min())

    #---- RMS
    p_norm = np.sum(p_v * dv_out)
    v_avg = np.sum(v_grid_out * p_v * dv_out) / p_norm
    v_var = np.sum((v_grid_out - v_avg) ** 2 * p_v * dv_out) / p_norm
    v_rms = 2 * v_var**0.5

    #---- Effective
    v_eff = 1 / np.sum((p_v / p_norm) ** 2 * dv_out)

    return SpectralWidth(fwhm=v_fwhm, rms=v_rms, eff=v_eff)


def temporal_width(
    t_grid: np.ndarray,
    p_t: np.ndarray,
    dt: float,
    m: float | None = None,
) -> TemporalWidth:
    """
    Calculate the width of the pulse in the time domain.

    Parameters
    ----------
    t_grid : ndarray of float
        The time grid [s].
    p_t : ndarray of float
        The power envelope [J/s].
    dt : float
        The time grid step size [s].
    m : float, optional
        The multiplicative number of points at which to resample the power
        envelope. The default is to not resample.

    Returns
    -------
    TemporalWidth
        A dataclass containing fwhm, rms, and eff width metrics.

    """
    #---- Power
    p_t = np.asarray(p_t)

    #---- Resample
    if m is None:
        n = len(t_grid)
        t_grid_out = t_grid
        dt_out = dt
    else:
        assert m > 0, "The point multiplier must be greater than 0."
        n = round(m * len(t_grid))
        resampled = resample_t(t_grid, p_t, n)
        p_t = resampled.f_t
        t_grid_out = resampled.t_grid
        dt_out = resampled.dt

    #---- FWHM
    p_max = p_t.max()
    t_selector = t_grid_out[p_t >= 0.5 * p_max]
    t_fwhm = dt_out + (t_selector.max() - t_selector.min())

    #---- RMS
    p_norm = np.sum(p_t * dt_out)
    t_avg = np.sum(t_grid_out * p_t * dt_out) / p_norm
    t_var = np.sum((t_grid_out - t_avg) ** 2 * p_t * dt_out) / p_norm
    t_rms = 2 * t_var**0.5

    #---- Effective
    t_eff = 1 / np.sum((p_t / p_norm) ** 2 * dt_out)

    return TemporalWidth(fwhm=t_fwhm, rms=t_rms, eff=t_eff)