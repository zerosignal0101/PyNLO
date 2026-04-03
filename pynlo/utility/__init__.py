# -*- coding: utf-8 -*-
"""
Time and frequency grid utilities and other miscellaneous helper functions.

The submodules contain calculator-type functions for converting between
physically relevant parameters related to the linear and nonlinear
susceptibilities, as well as an efficient interface to fast Fourier transforms.

"""

__all__ = ["chi1", "chi2", "chi3",
           "vacuum", "taylor_series",
          ]


# %% Imports

import math

import numpy as np
from scipy.constants import h

from pynlo.utility import chi1, chi2, chi3


# %% Routines

def taylor_series(x0, fn):
    """
    Calculate a Taylor series expansion given the derivatives of a function
    about a point.

    Parameters
    ----------
    x0 : float
        The center point of the Taylor series expansion.
    fn : array_like
        The value and derivatives of the function evaluated at `x0`. The
        coefficients must be given in order of increasing degree, i.e.
        ``[f(x0), f'(x0), f''(x0), ...]``.

    Returns
    -------
    pwr_series : numpy.polynomial.Polynomial
        A NumPy `Polynomial` object representing the Taylor series expansion.

    """
    window = np.array([-1, 1])
    domain = window + x0
    poly_coefs = [coef/math.factorial(n) for (n, coef) in enumerate(fn)]
    pwr_series = np.polynomial.Polynomial(poly_coefs, domain=domain, window=window)
    return pwr_series

def vacuum(v_grid, rng=None):
    """
    Generate a root-power spectrum due to quantum vacuum fluctuations.

    Parameters
    ----------
    v_grid : array_like of float
        The frequency grid.
    rng : np.random.Generator, optional
        A NumPy random number generator. The default initializes a new
        `Generator` on each function call.

    Notes
    -----
    The combined noise of a coherent state's amplitude and phase quadratures is
    equal to that of the vacuum. A coherent state :math:`|\\alpha\\rangle` is
    defined by the displacement :math:`\\alpha = x_1 + i \\, x_2`, where
    :math:`x_1` and :math:`x_2` are the "amplitude" and "phase" (real and
    imaginary) quadrature amplitudes. In the number state basis
    :math:`|n\\rangle`, a coherent state takes the form of a Poissonian
    distribution:

    ..  math::
        |\\alpha\\rangle = e^{-\\frac{|\\alpha|^2}{2}}
            \sum_{n=0}^\\infty \\frac{\\alpha^n}{\sqrt{n!}} |n\\rangle

    The probability :math:`P[\\alpha]` of measuring displacement
    :math:`\\alpha` from a coherent state with average displacement
    :math:`\\beta`, a simultaneous measurement of :math:`x_1` and :math:`x_2`,
    is as follows:

    ..  math::
        P[\\alpha] = \\frac{1}{\\pi} |\\langle \\alpha | \\beta\\rangle|^2
            = \\frac{1}{\\pi} e^{-|\\alpha - \\beta|^2}

    This probability distribution is Gaussian, and its noise can be completely
    described by calculating the variance of each quadrature component. Scaled
    to the number of photons (:math:`N=\\alpha^2`), the combined noise from
    both quadratures gives a total variance of one photon per measurement:

    ..  math:: \\sigma_{x_1}^2 = \\sigma_{x_2}^2 = \\frac{1}{2}

    ..  math:: \\sigma_\\alpha^2 = \\sigma_{x_1}^2 + \\sigma_{x_2}^2 = 1

    The width of the probability distribution is independent of the coherent
    state's average displacement, which can be zero. This means that the
    root-photon noise can be generated independent of the state by sampling a
    normal distribution centered about zero mean. Also, since the Fourier
    transform of Gaussian noise is also Gaussian noise, the root-photon noise
    can be equivalently generated in either the time or frequency domains.
    Normalizing to the number of photons per measurement interval, the root
    photon noise for both quadratures becomes ``1/(2 * dt)**0.5`` for the time
    domain and ``1/(2 * dv)**0.5`` for the frequency domain. The final
    root-power noise is found by multiplying the frequency domain root-photon
    noise by the square root of the photon energy associated with each bin's
    frequency.

    Returns
    -------
    a_v : ndarray of complex
        The randomly-generated vacuum state root-power spectrum.

    """
    if rng is None:
        rng = np.random.default_rng()

    v_grid = np.asarray(v_grid, dtype=float)
    dv = np.mean(np.diff(v_grid))
    n = v_grid.size

    a_v = ((h*v_grid)/(2*dv))**0.5 * (rng.standard_normal(n) + 1j*rng.standard_normal(n))
    return a_v
