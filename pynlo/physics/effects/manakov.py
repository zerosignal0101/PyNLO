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

from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.effects")

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot

from pynlo.physics.effects.kerr import _resolve_gamma, _resolve_r3, _inplace_multiply_complex_real


class ManakovKerrEffect:
    """
    Manakov Kerr nonlinear effect (SPM + XPM for both polarizations).

    Parameters
    ----------
    gamma : float
        Nonlinear parameter (in 1/(W*m)), including Manakov factor.

    """

    def __init__(self, gamma: float):
        self.gamma = gamma

    def init_workspace(self, grid: Grid, ctx: ComputeContext) -> None:
        """Pre-allocate workspace buffers for zero-allocation evaluate()."""
        ws = ctx.workspace
        n = grid.n
        ws.get("manakov.a_x_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("manakov.a_y_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("manakov.I_total", shape=(n,), dtype=ctx.real_dtype)
        ws.get("manakov.I_scratch", shape=(n,), dtype=ctx.real_dtype)
        ws.get("manakov.result", shape=(2, n), dtype=ctx.complex_dtype)
        _log.debug(f"ManakovKerrEffect init: n={n}, shape=(2,{n}), WS={ws.summary()}")

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """Evaluate the Manakov Kerr nonlinear effect.

        Computes: N(a) = -1j*gamma * [aₓ * |A|², aᵧ * |A|²]
        where |A|² = |Aₓ|² + |Aᵧ|².
        """
        ws = ctx.workspace
        xp = ctx.array.xp
        gamma = _resolve_gamma(self.gamma, snapshot, ctx)

        # Get workspace buffers
        a_x_t = ws.get("manakov.a_x_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        a_y_t = ws.get("manakov.a_y_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        I_total = ws.get("manakov.I_total", shape=(grid.n,), dtype=ctx.real_dtype)
        I_scratch = ws.get("manakov.I_scratch", shape=(grid.n,), dtype=ctx.real_dtype)
        result = out if out is not None else ws.get("manakov.result", shape=(2, grid.n), dtype=ctx.complex_dtype)

        # IFFT both polarizations to time domain
        ctx.fft.ifft(a_v[0], axis=-1, norm_scale=grid.dt, out=a_x_t)
        ctx.fft.ifft(a_v[1], axis=-1, norm_scale=grid.dt, out=a_y_t)

        # Intensities: |a_x_t|^2 → I_total, |a_y_t|^2 → I_scratch
        ctx.array.abs2_into(a_x_t, I_total)
        ctx.array.abs2_into(a_y_t, I_scratch)

        # Total intensity: I_total = I_x + I_y
        xp.add(I_total, I_scratch, out=I_total)

        # In-place: a_x_t *= I_total, a_y_t *= I_total
        _inplace_multiply_complex_real(a_x_t, I_total, xp)
        _inplace_multiply_complex_real(a_y_t, I_total, xp)

        # FFT back to frequency domain → result rows
        ctx.fft.fft(a_x_t, axis=-1, norm_scale=grid.dt, out=result[0])
        ctx.fft.fft(a_y_t, axis=-1, norm_scale=grid.dt, out=result[1])

        # Apply gamma in-place: result *= -1j * gamma
        xp.multiply(result, -1j * gamma, out=result)

        return result


class ManakovKerrRamanEffect:
    """
    Manakov Kerr effect with Raman scattering.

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

    def init_workspace(self, grid: Grid, ctx: ComputeContext) -> None:
        """Pre-allocate workspace buffers for zero-allocation evaluate()."""
        ws = ctx.workspace
        n = grid.n
        ws.get("manakov_raman.a_x_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("manakov_raman.a_y_t", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("manakov_raman.I_total", shape=(n,), dtype=ctx.real_dtype)
        ws.get("manakov_raman.I_scratch", shape=(n,), dtype=ctx.real_dtype)
        ws.get("manakov_raman.I_rv", shape=(n // 2 + 1,), dtype=ctx.complex_dtype)
        ws.get("manakov_raman.result", shape=(2, n), dtype=ctx.complex_dtype)
        _log.debug(f"ManakovKerrRamanEffect init: n={n}, shape=(2,{n}), WS={ws.summary()}")

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """Evaluate the Manakov Kerr+Raman nonlinear effect."""
        ws = ctx.workspace
        xp = ctx.array.xp
        gamma = _resolve_gamma(self.gamma, snapshot, ctx)
        r3 = _resolve_r3(self._r3_static, snapshot)

        # Get workspace buffers
        a_x_t = ws.get("manakov_raman.a_x_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        a_y_t = ws.get("manakov_raman.a_y_t", shape=(grid.n,), dtype=ctx.complex_dtype)
        I_total = ws.get("manakov_raman.I_total", shape=(grid.n,), dtype=ctx.real_dtype)
        I_scratch = ws.get("manakov_raman.I_scratch", shape=(grid.n,), dtype=ctx.real_dtype)
        result = out if out is not None else ws.get("manakov_raman.result", shape=(2, grid.n), dtype=ctx.complex_dtype)

        # IFFT both polarizations to time domain
        ctx.fft.ifft(a_v[0], axis=-1, norm_scale=grid.dt, out=a_x_t)
        ctx.fft.ifft(a_v[1], axis=-1, norm_scale=grid.dt, out=a_y_t)

        # Intensities: |a_x_t|^2 → I_total, |a_y_t|^2 → I_scratch
        ctx.array.abs2_into(a_x_t, I_total)
        ctx.array.abs2_into(a_y_t, I_scratch)

        # Total intensity: I_total = I_x + I_y
        xp.add(I_total, I_scratch, out=I_total)

        # Apply Raman convolution if available
        if r3 is not None:
            I_rv = ws.get("manakov_raman.I_rv", shape=(grid.n // 2 + 1,), dtype=ctx.complex_dtype)

            # RFFT of total intensity → I_rv
            ctx.fft.rfft(I_total, axis=-1, norm_scale=grid.dt, out=I_rv)

            # Convolve with Raman response (in-place)
            xp.multiply(I_rv, r3, out=I_rv)

            # IRFFT back → I_total (overwrite)
            ctx.fft.irfft(I_rv, n=grid.n, axis=-1, norm_scale=grid.dt, out=I_total)

        # In-place: a_x_t *= I_total, a_y_t *= I_total
        _inplace_multiply_complex_real(a_x_t, I_total, xp)
        _inplace_multiply_complex_real(a_y_t, I_total, xp)

        # FFT back to frequency domain → result rows
        ctx.fft.fft(a_x_t, axis=-1, norm_scale=grid.dt, out=result[0])
        ctx.fft.fft(a_y_t, axis=-1, norm_scale=grid.dt, out=result[1])

        # Apply gamma in-place: result *= -1j * gamma
        xp.multiply(result, -1j * gamma, out=result)

        return result
