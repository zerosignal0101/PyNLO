# -*- coding: utf-8 -*-
"""
UPE nonlinear effects: chi2 (2nd-order) + chi3 (3rd-order) combined.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any
import numpy as np

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot


class UPENonlinearEffect:
    """
    Unified Propagation Equation (UPE) nonlinear effect.

    This implements both 2nd-order (chi2) and 3rd-order (chi3) nonlinearities
    using the real-valued time-domain representation to correctly resolve
    harmonic frequencies without numerical aliasing.

    Parameters
    ----------
    gamma : float or array
        Nonlinear parameter (in 1/(W*m)). Must be in monotonic order.
    g2 : array or None
        2nd-order nonlinear parameter in monotonic order.
    g2_pol : float or None
        Polarity sign for chi2 (+1 or -1 for QPM).
    r3 : array or None
        Raman response in frequency domain (monotonic).
    alias : int
        Number of harmonics supported by the real-valued time domain grid.
        Default is 2 (necessary for resolving SHG).
    """

    def __init__(
        self,
        gamma: Any | None = None,
        g2: Any | None = None,
        g2_pol: float | None = None,
        r3: Any | None = None,
        alias: int = 2,
        ctx: Any = None,
    ):
        self.gamma = gamma
        self.g2 = g2
        self.g2_pol = g2_pol
        self._r3_static = r3
        self.alias = alias
        self._ctx = ctx

        self._rn_initialized = False
        # Pre-convert arrays to ctx format once
        if self._ctx is not None:
            if self.gamma is not None and hasattr(self.gamma, '__iter__'):
                self.gamma = self._ctx.array.asarray(self.gamma)
            if self.g2 is not None:
                self.g2 = self._ctx.array.asarray(self.g2)
            if self._r3_static is not None:
                self._r3_static = self._ctx.array.asarray(self._r3_static)

    def _init_grids(self, grid: Grid, ctx: ComputeContext):
        """Initialize the real-valued grid parameters and pre-allocate reusable buffers."""
        w_grid_ctx = ctx.array.asarray(2 * np.pi * grid.v_grid)
        self.w_grid_mono = w_grid_ctx
        self._w_grid_1p5 = 1.5 * w_grid_ctx

        ref_idx = round(grid.v_ref / grid.dv)
        if ref_idx < grid.n // 2 + 1:
            ref_idx = grid.n // 2 + 1
        min_idx = ref_idx - grid.n // 2
        max_idx = ref_idx + ((grid.n - 1) - grid.n // 2)

        self.rn_slice = slice(int(min_idx), int(max_idx) + 1)

        target_n_v = round(max_idx * self.alias)
        if self.alias == 1:
            rn_points = 2 * target_n_v - 1
        else:
            rn_points = 2 * (target_n_v - 1)

        self.rn_points = int(ctx.fft.next_fast_len(int(rn_points)))
        self.rdt = 1 / (self.rn_points * grid.dv)
        self._rn_initialized = True

    def init_workspace(self, grid: Grid, ctx: ComputeContext) -> None:
        """Pre-allocate workspace buffers for zero-allocation evaluate()."""
        self._init_grids(grid, ctx)
        ws = ctx.workspace
        n = grid.n
        n_rv = self.rn_points // 2 + 1

        # Monotonic-order frequency domain buffers
        ws.get("upe.a_v_mono", shape=(n,), dtype=ctx.complex_dtype)
        ws.get("upe.nl_v_mono", shape=(n,), dtype=ctx.complex_dtype)
        # Real-valued frequency domain (0 -> Nyquist)
        ws.get("upe.a_rv", shape=(n_rv,), dtype=ctx.complex_dtype)
        # Real-valued time domain
        ws.get("upe.a_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)
        ws.get("upe.a2_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)
        # RFFT of a2_rt (reused for chi2 and chi3 paths)
        ws.get("upe.a2_rv", shape=(n_rv,), dtype=ctx.complex_dtype)
        # For chi3 with Raman: a2r_rv and a2_rt_r3
        ws.get("upe.a2r_rv", shape=(n_rv,), dtype=ctx.complex_dtype)
        ws.get("upe.a2_rt_r3", shape=(self.rn_points,), dtype=ctx.real_dtype)
        # a3_rt and a3_rv
        ws.get("upe.a3_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)
        ws.get("upe.a3_rv", shape=(n_rv,), dtype=ctx.complex_dtype)
        # Final result buffer
        ws.get("upe.result", shape=(n,), dtype=ctx.complex_dtype)

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        if not self._rn_initialized:
            self._init_grids(grid, ctx)

        ws = ctx.workspace
        xp = ctx.array.xp

        # 1. Convert from FFT order to monotonic order
        a_v_mono = ctx.fft.fftshift(a_v, axes=-1)

        # 2. Map to real-valued frequency grid (0 -> Nyquist)
        a_rv = ws.get("upe.a_rv", shape=(self.rn_points // 2 + 1,), dtype=ctx.complex_dtype)
        a_rv.fill(0)
        a_rv[..., self.rn_slice] = a_v_mono

        # 3. IRFFT to real-valued time domain
        a_rt = ws.get("upe.a_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)
        ctx.fft.irfft(a_rv, n=self.rn_points, axis=-1, norm_scale=self.rdt * np.sqrt(2), out=a_rt)

        # 4. Square the real field
        a2_rt = ws.get("upe.a2_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)
        xp.multiply(a_rt, a_rt, out=a2_rt)

        # 5. Clear and prepare nl_v_mono accumulator
        nl_v_mono = ws.get("upe.nl_v_mono", shape=a_v.shape, dtype=ctx.complex_dtype)
        nl_v_mono.fill(0)

        # ---- 2nd-Order Nonlinearity (chi2) ----
        g2 = self._resolve_g2(snapshot)
        g2_pol = self._resolve_g2_pol(snapshot)

        if g2 is not None:
            a2_rv = ws.get("upe.a2_rv", shape=(self.rn_points // 2 + 1,), dtype=ctx.complex_dtype)
            ctx.fft.rfft(a2_rt, axis=-1, norm_scale=self.rdt * np.sqrt(2), out=a2_rv)
            sign = g2_pol if g2_pol is not None else 1.0
            # Accumulate: nl_v_mono -= sign * g2 * a2_rv[slice]
            # Use a2r_rv scratch for the product to avoid slice assignment issues
            scratch_rv = ws.get("upe.a2r_rv", shape=a2_rv.shape, dtype=ctx.complex_dtype)
            xp.multiply(g2, a2_rv[..., self.rn_slice], out=scratch_rv[..., self.rn_slice])
            xp.multiply(scratch_rv[..., self.rn_slice], -sign, out=scratch_rv[..., self.rn_slice])
            xp.add(nl_v_mono, scratch_rv[..., self.rn_slice], out=nl_v_mono)

        # ---- 3rd-Order Nonlinearity (chi3) ----
        g3 = self._resolve_g3(snapshot)
        r3 = self._resolve_r3(snapshot)

        if g3 is not None:
            a3_rt = ws.get("upe.a3_rt", shape=(self.rn_points,), dtype=ctx.real_dtype)

            if r3 is not None:
                a2r_rv = ws.get("upe.a2r_rv", shape=(self.rn_points // 2 + 1,), dtype=ctx.complex_dtype)
                a2_rt_r3 = ws.get("upe.a2_rt_r3", shape=(self.rn_points,), dtype=ctx.real_dtype)

                if g2 is not None:
                    # Reuse a2_rv from chi2, but need norm_scale/√2 adjustment
                    xp.multiply(a2_rv, 1.0 / np.sqrt(2), out=a2r_rv)
                else:
                    ctx.fft.rfft(a2_rt, axis=-1, norm_scale=self.rdt, out=a2r_rv)

                # Convolve with Raman
                xp.multiply(a2r_rv, r3, out=a2r_rv)

                # IRFFT back to time domain
                ctx.fft.irfft(a2r_rv, n=self.rn_points, axis=-1, norm_scale=self.rdt, out=a2_rt_r3)

                # a3_rt = a_rt * a2_rt_r3
                xp.multiply(a_rt, a2_rt_r3, out=a3_rt)
            else:
                xp.multiply(a_rt, a2_rt, out=a3_rt)

            a3_rv = ws.get("upe.a3_rv", shape=(self.rn_points // 2 + 1,), dtype=ctx.complex_dtype)
            ctx.fft.rfft(a3_rt, axis=-1, norm_scale=self.rdt * np.sqrt(2), out=a3_rv)

            # Accumulate: nl_v_mono -= g3 * a3_rv[slice]
            scratch_slice = a3_rv[..., self.rn_slice]  # reuse as temp
            xp.multiply(g3, scratch_slice, out=scratch_slice)
            xp.subtract(nl_v_mono, scratch_slice, out=nl_v_mono)

        # ---- Final Nonlinear Response ----
        # nl_v_mono *= 1j * w_grid_mono
        xp.multiply(nl_v_mono, 1j * self.w_grid_mono, out=nl_v_mono)

        # Convert back to FFT order
        result = out if out is not None else ws.get("upe.result", shape=a_v.shape, dtype=ctx.complex_dtype)
        nl_v_fft = ctx.fft.ifftshift(nl_v_mono, axes=-1)
        ctx.array.copyto(result, nl_v_fft)
        return result

    def _resolve_g3(self, snapshot: MediumSnapshot) -> Any:
        gamma = None
        if hasattr(snapshot, 'gamma') and snapshot.gamma is not None:
            gamma = snapshot.gamma
        elif self.gamma is not None and np.any(self.gamma != 0):
            gamma = self.gamma

        if gamma is not None:
            return gamma / self._w_grid_1p5
        return None

    def _resolve_g2(self, snapshot: MediumSnapshot) -> Any:
        if hasattr(snapshot, 'g2') and snapshot.g2 is not None:
            return snapshot.g2
        return self.g2

    def _resolve_g2_pol(self, snapshot: MediumSnapshot) -> float | None:
        if hasattr(snapshot, 'g2_pol') and snapshot.g2_pol is not None:
            return snapshot.g2_pol
        return self.g2_pol

    def _resolve_r3(self, snapshot: MediumSnapshot) -> Any:
        if hasattr(snapshot, 'r3') and snapshot.r3 is not None:
            return snapshot.r3
        return self._r3_static
