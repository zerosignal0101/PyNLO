# -*- coding: utf-8 -*-
"""
Invariant quantity calculations.

"""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any, Tuple


def energy(
    p_v: np.ndarray,
    dv: float,
) -> float:
    """
    Calculate pulse energy from power spectrum.

    Parameters
    ----------
    p_v : ndarray of float
        The power spectrum [J/Hz].
    dv : float
        The frequency grid step size [Hz].

    Returns
    -------
    float
        The pulse energy [J].

    """
    return np.sum(p_v * dv)


def bandwidth(
    v_grid: np.ndarray,
    p_v: np.ndarray,
    dv: float,
    kind: str = "rms",
) -> float:
    """
    Calculate spectral bandwidth.

    Parameters
    ----------
    v_grid : ndarray of float
        The frequency grid [Hz].
    p_v : ndarray of float
        The power spectrum [J/Hz].
    dv : float
        The frequency grid step size [Hz].
    kind : str, optional
        The type of bandwidth measure: "rms", "fwhm", or "eff".
        Default is "rms".

    Returns
    -------
    float
        The spectral bandwidth [Hz].

    """
    from pynlo.diagnostics.widths import spectral_width

    widths = spectral_width(v_grid, p_v, dv)
    return getattr(widths, kind)


def peak_power(
    p_t: np.ndarray,
) -> float:
    """
    Calculate peak power from power envelope.

    Parameters
    ----------
    p_t : ndarray of float
        The power envelope [J/s].

    Returns
    -------
    float
        The peak power [W].

    """
    return np.max(p_t)