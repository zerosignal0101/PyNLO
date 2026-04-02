# -*- coding: utf-8 -*-
"""
Kerr nonlinear effects (SPM, XPM) with optional Raman.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot


class ScalarKerrEffect:
    """
    Scalar Kerr nonlinear effect (self-phase modulation only).

    Parameters
    ----------
    gamma : float or array
        Nonlinear parameter (in 1/(W*m)).
        If an array, it should be in FFT order (for direct multiplication in frequency domain).

    """

    def __init__(self, gamma: float):
        self.gamma = gamma
        # Store gamma in FFT order for direct multiplication with nl_v
        # If gamma is a scalar, no conversion needed
        # If gamma is an array, it should already be in FFT order

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """
        Evaluate the Kerr nonlinear effect: N(a) = -1j*gamma*|a|^2*a.

        Parameters
        ----------
        a_v : array
            Field in FFT order.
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
        array
            The action of the Kerr nonlinear operator in frequency domain.

        """
        # Get gamma from snapshot if z-dependent, otherwise use initialization value
        if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
            # Check if snapshot gamma is z-dependent (differs from init gamma)
            init_gamma = self.gamma
            # For scalar gamma, check if values differ
            if np.isscalar(init_gamma) and np.isscalar(snapshot.gamma):
                if snapshot.gamma != init_gamma:
                    # Z-dependent gamma - convert to FFT order
                    gamma_array = ctx.array.asarray(snapshot.gamma)
                    if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
                        gamma = ctx.fft.ifftshift(gamma_array)
                    else:
                        gamma = gamma_array
                else:
                    # Same as init, use init gamma (already in right order)
                    gamma = init_gamma
            else:
                # Array gamma - use init gamma (already in FFT order)
                gamma = init_gamma
        else:
            gamma = self.gamma

        # IFFT to time domain
        a_t = ctx.fft.ifft(a_v, axis=-1, norm_scale=grid.dt, out=out)

        # Compute intensity: I_t = |a_t|^2
        I_t = ctx.array.abs2(a_t)

        # Nonlinear term in time domain: a_t * I_t
        nl_t = a_t * I_t

        # FFT back to frequency domain
        nl_v = ctx.fft.fft(nl_t, axis=-1, norm_scale=grid.dt)

        # Apply gamma: -1j * gamma * nl_v
        return -1j * gamma * nl_v


class ScalarKerrRamanEffect:
    """
    Scalar Kerr effect with Raman scattering.

    This implements the fused Kerr+Raman computation where the Raman
    response is applied via convolution in the time domain.

    Parameters
    ----------
    gamma : float
        Nonlinear parameter (in 1/(W*m)).
    r3 : array or None
        Raman response in frequency domain. None to disable Raman.

    """

    def __init__(self, gamma: float, r3: Any | None = None):
        self.gamma = gamma
        self._r3_static = r3  # For z-independent Raman

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """
        Evaluate the Kerr+Raman nonlinear effect.

        Parameters
        ----------
        a_v : array
            Field in FFT order.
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
        array
            The action of the Kerr+Raman nonlinear operator.

        """
        # Get gamma and Raman from snapshot or initialization
        if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
            # Check if snapshot gamma is z-dependent (differs from init gamma)
            init_gamma = self.gamma
            # For scalar gamma, check if values differ
            if np.isscalar(init_gamma) and np.isscalar(snapshot.gamma):
                if snapshot.gamma != init_gamma:
                    # Z-dependent gamma - convert to FFT order
                    gamma_array = ctx.array.asarray(snapshot.gamma)
                    if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
                        gamma = ctx.fft.ifftshift(gamma_array)
                    else:
                        gamma = gamma_array
                else:
                    # Same as init, use init gamma (already in right order)
                    gamma = init_gamma
            else:
                # Array gamma - use init gamma (already in FFT order)
                gamma = init_gamma
        else:
            gamma = self.gamma
        if hasattr(snapshot, 'r3') and snapshot.r3 is not None:
            r3 = snapshot.r3
        else:
            r3 = self._r3_static

        # IFFT to time domain
        a_t = ctx.fft.ifft(a_v, axis=-1, norm_scale=grid.dt, out=out)

        # Compute intensity
        I_t = ctx.array.abs2(a_t)

        # Apply Raman convolution if available
        if r3 is not None:
            # RFFT of intensity
            I_rv = ctx.fft.rfft(I_t, axis=-1, norm_scale=grid.dt)

            # Convolve with Raman response
            Ir_rv = r3 * I_rv

            # IRFFT back to time domain
            I_t = ctx.fft.irfft(Ir_rv, n=grid.n, axis=-1, norm_scale=grid.dt)

        # Nonlinear term in time domain
        nl_t = a_t * I_t

        # FFT back to frequency domain
        nl_v = ctx.fft.fft(nl_t, axis=-1, norm_scale=grid.dt)

        # Apply gamma: -1j * gamma * nl_v
        return -1j * gamma * nl_v