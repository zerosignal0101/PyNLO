# -*- coding: utf-8 -*-
"""
Grid definitions for frequency and time domains.

"""

__all__ = ["Grid"]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any, Tuple


@dataclass(frozen=True)
class Grid:
    """
    Immutable grid definition for time and frequency domains.

    All arrays are in monotonic order for user-facing APIs.
    Internal solvers will use FFT order, with conversion at boundaries.

    Parameters
    ----------
    n : int
        Number of grid points.
    v_grid : ndarray of float
        Frequency grid in monotonic order [Hz].
    t_grid : ndarray of float
        Time grid in monotonic order [s].
    dv : float
        Frequency grid step size [Hz].
    dt : float
        Time grid step size [s].
    v_ref : float
        Reference frequency (central frequency) [Hz].
    v0 : float
        Comoving-frame reference frequency [Hz].
    v0_idx : int
        Array index of the comoving frame reference frequency.

    """
    n: int
    v_grid: np.ndarray
    t_grid: np.ndarray
    dv: float
    dt: float
    v_ref: float
    v0: float
    v0_idx: int

    @classmethod
    def create(
        cls,
        n: int,
        v_min: float,
        v_max: float,
        v0: float | None = None,
    ) -> 'Grid':
        """
        Create a grid from frequency range specification.

        Parameters
        ----------
        n : int
            Number of grid points.
        v_min : float
            Minimum frequency [Hz].
        v_max : float
            Maximum frequency [Hz].
        v0 : float, optional
            Comoving-frame reference frequency. Default is center frequency.

        Returns
        -------
        Grid
            A new Grid instance.

        """
        # 1. 计算频率步长 (dv)
        # 如果 v_min 到 v_max 是闭区间，则 dv = (v_max - v_min) / (n - 1)
        dv = (v_max - v_min) / (n - 1)

        # 2. 生成单调递增的频率网格
        v_grid = np.linspace(v_min, v_max, n)

        # 3. 计算时间步长 (dt)
        # 根据 FFT 关系: dt = 1 / (采样带宽)
        dt = 1.0 / (n * dv)

        # 4. 生成单调递增的时间网格
        # 通常时间网格从 0 开始，跨度为 (n-1)*dt
        t_grid = np.arange(n) * dt

        # 5. 计算参考频率 (v_ref)
        # v_ref 通常定义为带宽的中心
        v_ref = (v_min + v_max) / 2.0

        # 6. 处理共动框架参考频率 v0
        if v0 is None:
            # 默认取 v_grid 中间的元素
            v0 = v_grid[n // 2]

        # 寻找 v_grid 中最接近 v0 的索引
        v0_idx = int(np.argmin(np.abs(v_grid - v0)))

        return cls(
            n=int(n),
            v_grid=v_grid,
            t_grid=t_grid,
            dv=float(dv),
            dt=float(dt),
            v_ref=float(v_ref),
            v0=float(v0),
            v0_idx=v0_idx,
        )