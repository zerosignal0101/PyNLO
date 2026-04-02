# -*- coding: utf-8 -*-
"""
Base classes for stepper results and caching.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynlo.physics.medium import MediumSnapshot


@dataclass
class StepCache:
    """
    Cache for reusing intermediate results between steps.

    This is used to enable "continuous" steps that can reuse the nonlinear
    operator evaluation from the previous step, reducing computational cost.

    Parameters
    ----------
    k5 : array or None
        The nonlinear action (k5) from the previous step. When provided,
        it allows advancing with one less call to the nonlinear operator.
    z_end : float or None
        The ending z-position from the previous step.
    snapshot_end : MediumSnapshot or None
        The medium snapshot at z_end.

    """

    k5: Any | None = None
    z_end: float | None = None
    snapshot_end: MediumSnapshot | None = None


@dataclass
class StepResult:
    """
    Result from a single ERK4(3)-IP step.

    Parameters
    ----------
    a4 : array
        The 4th-order result field in FFT order.
    a3 : array
        The 3rd-order result field in FFT order (for error estimation).
    error : float
        The estimated local truncation error.
    cache : StepCache
        Cache for potential reuse in next step.

    """

    a4: Any
    a3: Any
    error: float
    cache: StepCache