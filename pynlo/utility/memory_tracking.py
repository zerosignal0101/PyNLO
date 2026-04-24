# -*- coding: utf-8 -*-
"""
Memory tracking utilities for PyNLO.
"""
from __future__ import annotations

from typing import Optional

from pynlo.utility.logger import get_logger

import numpy as np

try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False
    cp = None


_log = get_logger("pynlo.memory")


def get_memory_usage_mb() -> dict:
    """
    Get current memory usage for CPU and GPU.

    Returns
    -------
    dict
        Dictionary with memory usage info:
        - numpy_allocated_mb: NumPy/CuPy allocated memory (MB)
        - cupy_pool_used_mb: CuPy memory pool used (MB), 0 if unavailable
        - cupy_pool_total_mb: CuPy memory pool total (MB)
    """
    result = {}

    if _CUPY_AVAILABLE:
        # Get CuPy memory pool info
        mempool = cp.get_default_memory_pool()
        result["cupy_pool_used_mb"] = mempool.used_bytes() / 1e6
        result["cupy_pool_total_mb"] = mempool.total_bytes() / 1e6
    else:
        result["cupy_pool_used_mb"] = 0.0
        result["cupy_pool_total_mb"] = 0.0

    # NumPy allocation (approximate - tracks via CuPy if GPU used)
    result["numpy_allocated_mb"] = 0.0

    return result


def log_memory_usage(tag: str = "") -> dict:
    """
    Log current memory usage.

    Parameters
    ----------
    tag : str
        Tag to identify this measurement point.

    Returns
    -------
    dict
        Memory usage info.
    """
    mem = get_memory_usage_mb()

    cupy_used = mem["cupy_pool_used_mb"]
    cupy_total = mem["cupy_pool_total_mb"]

    msg = f"Memory [{tag}]"
    if cupy_total > 0:
        msg += f" | CuPy pool: {cupy_used:.1f} / {cupy_total:.1f} MB"
        if cupy_total > 0:
            msg += f" ({100*cupy_used/cupy_total:.0f}%)"
    else:
        msg += " | CuPy: N/A"

    _log.info(msg)
    return mem


def log_workspace_sizes(workspace, tag: str = "") -> None:
    """
    Log the sizes of all buffers in a WorkspaceManager.

    Parameters
    ----------
    workspace : WorkspaceManager
        The workspace to log.
    tag : str
        Tag to identify this measurement point.
    """
    if workspace is None:
        _log.warning(f"Workspace [{tag}] is None!")
        return

    buffers = workspace._buffers
    if not buffers:
        _log.info(f"Workspace [{tag}] is empty")
        return

    # Group by dtype and compute total sizes
    total_complex_mb = 0.0
    total_real_mb = 0.0
    buffer_info = []

    for key, arr in buffers.items():
        name, shape, dt = key
        size_mb = arr.nbytes / 1e6
        is_complex = np.iscomplexobj(arr) if hasattr(arr, 'dtype') else 'complex' in str(dt)

        if is_complex:
            total_complex_mb += size_mb
        else:
            total_real_mb += size_mb

        buffer_info.append((name, shape, size_mb, is_complex))

    # Log summary
    _log.info(f"Workspace [{tag}] buffers: {len(buffers)}, "
              f"complex={total_complex_mb:.1f} MB, real={total_real_mb:.1f} MB, "
              f"total={total_complex_mb + total_real_mb:.1f} MB")

    # Log top 10 largest buffers
    buffer_info.sort(key=lambda x: x[2], reverse=True)
    for name, shape, size_mb, is_complex in buffer_info[:10]:
        _log.debug(f"  {name}: shape={shape}, {size_mb:.2f} MB, dtype={'complex' if is_complex else 'real'}")


def track_stepper_memory(stepper, ctx, tag: str = "") -> None:
    """
    Log memory usage and stepper workspace sizes.

    Parameters
    ----------
    stepper : RK4IPStepper
        The stepper to track.
    ctx : ComputeContext
        The compute context.
    tag : str
        Tag for this measurement.
    """
    log_memory_usage(f"stepper {tag}")
    if ctx and ctx.workspace:
        log_workspace_sizes(ctx.workspace, f"stepper {tag}")