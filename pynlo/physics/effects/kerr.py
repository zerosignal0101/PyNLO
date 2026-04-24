# -*- coding: utf-8 -*-
"""
Kerr nonlinear effects (SPM, XPM) with optional Raman.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.effects")

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot


def _resolve_gamma(gamma_init, snapshot: MediumSnapshot, ctx: ComputeContext) -> Any:
    """Resolve gamma from snapshot (z-dependent) or initialization value."""
    if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
        if snapshot.gamma_fft is not None:
            return snapshot.gamma_fft
        gamma_array = ctx.array.asarray(snapshot.gamma)
        if hasattr(gamma_array, 'shape') and len(gamma_array.shape) > 0:
            gamma = ctx.fft.ifftshift(gamma_array)
        else:
            gamma = gamma_array
        snapshot.gamma_fft = gamma
        return gamma
    return gamma_init


def _resolve_r3(r3_static, snapshot: MediumSnapshot) -> Any:
    """Resolve r3 from snapshot or static value."""
    if hasattr(snapshot, 'r3') and snapshot.r3 is not None:
        return snapshot.r3
    return r3_static


def _inplace_multiply_complex_real(a_t, I_t, xp):
    """In-place: a_t *= I_t where I_t is real-valued."""
    xp.multiply(a_t.real, I_t, out=a_t.real)
    xp.multiply(a_t.imag, I_t, out=a_t.imag)


class ScalarKerrEffect:
    """
    Scalar Kerr nonlinear effect (self-phase modulation only).

    Parameters
    ----------
    gamma : float or array
        Nonlinear parameter (in 1/(W*m)).

    """

    def __init__(self, gamma: float):
        self.gamma = gamma

    def init_workspace(self, grid: Grid, ctx: ComputeContext) -> None:
        """Pre-allocate workspace buffers for zero-allocation evaluate()."""
        ws = ctx.workspace
        n = grid.n
        ws.get("kerr.a_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("kerr.I_t", shape=(n,), dtype=ctx.real_dtype)
        ws.get("kerr.result", shape=(n,), dtype=ctx.complex_dtype)
        _log.debug(f"Kerr init: n={n}, WS={ws.summary()}")

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """Evaluate the Kerr nonlinear effect: N(a) = -1j*gamma*|a|^2*a."""
        ws = ctx.workspace
        xp = ctx.array.xp
        gamma = _resolve_gamma(self.gamma, snapshot, ctx)

        # Get workspace buffers
        a_t = ws.get("kerr.a_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        I_t = ws.get("kerr.I_t", shape=(grid.n,), dtype=ctx.real_dtype)
        result = out if out is not None else ws.get("kerr.result", shape=(grid.n,), dtype=ctx.complex_dtype)

        # IFFT to time domain → a_t
        ctx.fft.ifft(a_v, axis=-1, norm_scale=grid.dt, out=a_t)

        # Intensity: |a_t|^2 → I_t
        ctx.array.abs2_into(a_t, I_t)

        # In-place: a_t *= I_t
        _inplace_multiply_complex_real(a_t, I_t, xp)

        # FFT back to frequency domain → result
        ctx.fft.fft(a_t, axis=-1, norm_scale=grid.dt, out=result)

        # Apply gamma in-place: result *= -1j * gamma
        xp.multiply(result, -1j * gamma, out=result)

        return result


class ScalarKerrRamanEffect:
    """
    Scalar Kerr effect with Raman scattering.

    Parameters
    ----------
    gamma : float
        Nonlinear parameter (in 1/(W*m)).
    r3 : array or None
        Raman response in frequency domain. None to disable Raman.

    """

    def __init__(self, gamma: float, r3: Any | None = None):
        self.gamma = gamma
        self._r3_static = r3

    def init_workspace(self, grid: Grid, ctx: ComputeContext) -> None:
        """Pre-allocate workspace buffers for zero-allocation evaluate()."""
        ws = ctx.workspace
        n = grid.n
        ws.get("kerr_raman.a_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("kerr_raman.I_t", shape=(n,), dtype=ctx.real_dtype)
        ws.get("kerr_raman.I_rv", shape=(n // 2 + 1,), dtype=ctx.complex_dtype)
        ws.get("kerr_raman.result", shape=(n,), dtype=ctx.complex_dtype)

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """Evaluate the Kerr+Raman nonlinear effect."""
        ws = ctx.workspace
        xp = ctx.array.xp
        gamma = _resolve_gamma(self.gamma, snapshot, ctx)
        r3 = _resolve_r3(self._r3_static, snapshot)

        # Get workspace buffers
        a_t = ws.get("kerr_raman.a_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        I_t = ws.get("kerr_raman.I_t", shape=(grid.n,), dtype=ctx.real_dtype)
        result = out if out is not None else ws.get("kerr_raman.result", shape=(grid.n,), dtype=ctx.complex_dtype)

        # IFFT to time domain → a_t
        ctx.fft.ifft(a_v, axis=-1, norm_scale=grid.dt, out=a_t)

        # Intensity: |a_t|^2 → I_t
        ctx.array.abs2_into(a_t, I_t)

        # Apply Raman convolution if available
        if r3 is not None:
            I_rv = ws.get("kerr_raman.I_rv", shape=(grid.n // 2 + 1,), dtype=ctx.complex_dtype)

            # RFFT of intensity → I_rv
            ctx.fft.rfft(I_t, axis=-1, norm_scale=grid.dt, out=I_rv)

            # Convolve with Raman response (in-place)
            xp.multiply(I_rv, r3, out=I_rv)

            # IRFFT back → I_t (overwrite)
            ctx.fft.irfft(I_rv, n=grid.n, axis=-1, norm_scale=grid.dt, out=I_t)

        # In-place: a_t *= I_t
        _inplace_multiply_complex_real(a_t, I_t, xp)

        # FFT back to frequency domain → result
        ctx.fft.fft(a_t, axis=-1, norm_scale=grid.dt, out=result)

        # Apply gamma in-place: result *= -1j * gamma
        xp.multiply(result, -1j * gamma, out=result)

        return result
