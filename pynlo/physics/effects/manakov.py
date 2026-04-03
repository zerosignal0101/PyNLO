# -*- coding: utf-8 -*-
"""
Manakov nonlinear effects for dual-polarization propagation.

The Manakov equation describes pulse propagation in fibers with random
birefringence, using a statistical average that includes cross-phase
modulation (XPM) between orthogonal polarizations.

The Manakov equation uses total intensity |A|² = |Aₓ|² + |Aᵧ|² for
both self-phase modulation (SPM) and cross-phase modulation (XPM),
with a Manakov factor of 8/9.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot


class ManakovKerrEffect:
    """
    Manakov Kerr nonlinear effect (SPM + XPM for both polarizations).

    The Manakov equation computes nonlinear effects using total intensity:
        |A|² = |Aₓ|² + |Aᵧ|²

    Both polarizations see the same nonlinear phase shift from the total
    intensity, implementing cross-phase modulation (XPM) alongside self-phase
    modulation (SPM).

    Parameters
    ----------
    gamma : float
        Nonlinear parameter (in 1/(W*m)), including Manakov factor.
        Should be in FFT order (for direct multiplication in frequency domain).

    """

    def __init__(self, gamma: float):
        self.gamma = gamma

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """
        Evaluate the Manakov Kerr nonlinear effect.

        Computes: N(a) = -1j*gamma * [aₓ * |A|², aᵧ * |A|²]
        where |A|² = |Aₓ|² + |Aᵧ|² is the total intensity.

        Parameters
        ----------
        a_v : array, shape (2, n)
            Field in FFT order (both polarizations).
        snapshot : MediumSnapshot
            Medium properties (gamma may be overridden from this if z-dependent).
        grid : Grid
            The frequency/time grid.
        ctx : ComputeContext
            Compute context.
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array, shape (2, n)
            The action of the Manakov nonlinear operator in frequency domain.

        """
        # Get gamma from snapshot if z-dependent
        if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
            init_gamma = self.gamma
            if np.isscalar(init_gamma) and np.isscalar(snapshot.gamma):
                if snapshot.gamma != init_gamma:
                    gamma_array = ctx.array.asarray(snapshot.gamma)
                    if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
                        gamma = ctx.fft.ifftshift(gamma_array)
                    else:
                        gamma = gamma_array
                else:
                    gamma = init_gamma
            else:
                gamma = init_gamma
        else:
            gamma = self.gamma

        # IFFT both polarizations to time domain
        a_x_t = ctx.fft.ifft(a_v[0], axis=-1, norm_scale=grid.dt, out=out)
        a_y_t = ctx.fft.ifft(a_v[1], axis=-1, norm_scale=grid.dt)

        # Compute intensities
        I_x = ctx.array.abs2(a_x_t)
        I_y = ctx.array.abs2(a_y_t)

        # Total intensity (SPM + XPM)
        I_total = I_x + I_y

        # Nonlinear terms for each polarization
        nl_x_t = a_x_t * I_total
        nl_y_t = a_y_t * I_total

        # FFT back to frequency domain
        nl_x_v = ctx.fft.fft(nl_x_t, axis=-1, norm_scale=grid.dt)
        nl_y_v = ctx.fft.fft(nl_y_t, axis=-1, norm_scale=grid.dt)

        # Apply gamma: -1j * gamma * nl_v
        return -1j * gamma * np.stack([nl_x_v, nl_y_v], axis=0)


class ManakovKerrRamanEffect:
    """
    Manakov Kerr effect with Raman scattering.

    Implements the Manakov equation with Raman scattering, where the
    total intensity (both polarizations) is convolved with the Raman
    response before applying the nonlinear phase shift.

    Parameters
    ----------
    gamma : float
        Nonlinear parameter (in 1/(W*m)), including Manakov factor.
    r3 : array or None
        Raman response in frequency domain. None to disable Raman.

    """

    def __init__(self, gamma: float, r3: Any | None = None):
        self.gamma = gamma
        self._r3_static = r3

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """
        Evaluate the Manakov Kerr+Raman nonlinear effect.

        Parameters
        ----------
        a_v : array, shape (2, n)
            Field in FFT order (both polarizations).
        snapshot : MediumSnapshot
            Medium properties.
        grid : Grid
            The frequency/time grid.
        ctx : ComputeContext
            Compute context.
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array, shape (2, n)
            The action of the Manakov Kerr+Raman operator.

        """
        # Get gamma and Raman from snapshot or initialization
        if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
            init_gamma = self.gamma
            if np.isscalar(init_gamma) and np.isscalar(snapshot.gamma):
                if snapshot.gamma != init_gamma:
                    gamma_array = ctx.array.asarray(snapshot.gamma)
                    if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
                        gamma = ctx.fft.ifftshift(gamma_array)
                    else:
                        gamma = gamma_array
                else:
                    gamma = init_gamma
            else:
                gamma = init_gamma
        else:
            gamma = self.gamma

        if hasattr(snapshot, 'r3') and snapshot.r3 is not None:
            r3 = snapshot.r3
        else:
            r3 = self._r3_static

        # IFFT both polarizations to time domain
        a_x_t = ctx.fft.ifft(a_v[0], axis=-1, norm_scale=grid.dt, out=out)
        a_y_t = ctx.fft.ifft(a_v[1], axis=-1, norm_scale=grid.dt)

        # Compute intensities
        I_x = ctx.array.abs2(a_x_t)
        I_y = ctx.array.abs2(a_y_t)

        # Total intensity (SPM + XPM)
        I_total = I_x + I_y

        # Apply Raman convolution if available
        if r3 is not None:
            # RFFT of total intensity
            I_rv = ctx.fft.rfft(I_total, axis=-1, norm_scale=grid.dt)

            # Convolve with Raman response
            Ir_rv = r3 * I_rv

            # IRFFT back to time domain
            I_total = ctx.fft.irfft(Ir_rv, n=grid.n, axis=-1, norm_scale=grid.dt)

        # Nonlinear terms for each polarization
        nl_x_t = a_x_t * I_total
        nl_y_t = a_y_t * I_total

        # FFT back to frequency domain
        nl_x_v = ctx.fft.fft(nl_x_t, axis=-1, norm_scale=grid.dt)
        nl_y_v = ctx.fft.fft(nl_y_t, axis=-1, norm_scale=grid.dt)

        # Apply gamma: -1j * gamma * nl_v
        return -1j * gamma * np.stack([nl_x_v, nl_y_v], axis=0)