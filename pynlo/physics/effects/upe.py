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
        # Pre-compute 1.5 * w_grid_mono for g3 calculation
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

        # Pre-allocate reusable buffers
        self._buf_shape = None
        self._buf_nl_v_shape = None
        self._buf_a_rv = None
        self._buf_nl_v_mono = None

        self._rn_initialized = True

    def _ensure_buffers(self, a_v_mono_shape: tuple, ctx: ComputeContext):
        """Ensure reusable buffers are allocated for the given shape."""
        rv_shape = list(a_v_mono_shape)
        rv_shape[-1] = self.rn_points // 2 + 1
        rv_shape_t = tuple(rv_shape)

        if self._buf_a_rv is None or rv_shape_t != self._buf_shape:
            self._buf_a_rv = ctx.array.zeros(rv_shape_t, dtype=ctx.complex_dtype)
            self._buf_shape = rv_shape_t

        if self._buf_nl_v_mono is None or a_v_mono_shape != self._buf_nl_v_shape:
            self._buf_nl_v_mono = ctx.array.zeros(a_v_mono_shape, dtype=ctx.complex_dtype)
            self._buf_nl_v_shape = a_v_mono_shape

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

        # 1. 物理场转换：由 FFT order 转换回 Monotonic order 以对齐绝对频率位置
        a_v_mono = ctx.fft.fftshift(a_v, axes=-1)

        # 2. 确保缓冲区已分配
        self._ensure_buffers(a_v_mono.shape, ctx)

        # 3. 映射到实数频域网格 (0 -> Nyquist)
        self._buf_a_rv.fill(0)
        self._buf_a_rv[..., self.rn_slice] = a_v_mono
        a_rv = self._buf_a_rv

        # 4. 变换到真实电场的时域
        a_rt = ctx.fft.irfft(a_rv, n=self.rn_points, axis=-1, norm_scale=self.rdt * np.sqrt(2))

        # 求时域实数场的平方
        a2_rt = a_rt * a_rt

        # 5. 清零并复用 nl_v_mono 缓冲区
        self._buf_nl_v_mono.fill(0)
        nl_v_mono = self._buf_nl_v_mono

        # ---- 2nd-Order Nonlinearity (chi2) ----
        g2 = self._resolve_g2(snapshot)
        g2_pol = self._resolve_g2_pol(snapshot)

        if g2 is not None:
            a2_rv = ctx.fft.rfft(a2_rt, axis=-1, norm_scale=self.rdt * np.sqrt(2))
            sign = g2_pol if g2_pol is not None else 1.0
            nl_v_mono = nl_v_mono - sign * g2 * a2_rv[..., self.rn_slice]

        # ---- 3rd-Order Nonlinearity (chi3) ----
        g3 = self._resolve_g3(snapshot)
        r3 = self._resolve_r3(snapshot)

        if g3 is not None:
            if r3 is not None:
                a2_rv_r3 = ctx.fft.rfft(a2_rt, axis=-1, norm_scale=self.rdt) if g2 is None else a2_rv / np.sqrt(2)
                a2r_rv = r3 * a2_rv_r3
                a2_rt_r3 = ctx.fft.irfft(a2r_rv, n=self.rn_points, axis=-1, norm_scale=self.rdt)
                a3_rt = a_rt * a2_rt_r3
            else:
                a3_rt = a_rt * a2_rt

            a3_rv = ctx.fft.rfft(a3_rt, axis=-1, norm_scale=self.rdt * np.sqrt(2))
            nl_v_mono = nl_v_mono - g3 * a3_rv[..., self.rn_slice]

        # ---- Final Nonlinear Response ----
        nl_v_mono = 1j * self.w_grid_mono * nl_v_mono

        # 变回内部求解器使用的 FFT order
        nl_v_fft = ctx.fft.ifftshift(nl_v_mono, axes=-1)
        return nl_v_fft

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