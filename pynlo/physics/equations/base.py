# -*- coding: utf-8 -*-
"""
Base propagation equation class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pynlo.physics import Grid
    from pynlo.physics.medium.profile import MediumProfile
    from pynlo.physics.effects.base import LinearOperator, NonlinearEffect


@dataclass
class PropagationEquation:
    """
    Base class for propagation equations.

    Combines medium properties, linear operator, and nonlinear effect
    into a single object that can be passed to the propagator.

    Parameters
    ----------
    grid : Grid
        The frequency/time grid.
    medium : MediumProfile
        Medium properties (may vary with z).
    linear : LinearOperator
        Linear operator for dispersion and loss.
    nonlinear : NonlinearEffect
        Nonlinear effect (Kerr, Raman, etc.).

    """

    grid: Grid
    medium: "MediumProfile"
    linear: "LinearOperator"
    nonlinear: "NonlinearEffect"