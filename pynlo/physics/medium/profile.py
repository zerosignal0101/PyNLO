# -*- coding: utf-8 -*-
"""
Medium profile protocol for z-dependent medium properties.
"""

from __future__ import annotations

from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from pynlo.physics.medium.snapshot import MediumSnapshot


class MediumProfile(Protocol):
    """
    Protocol for medium properties that can vary with z.

    """

    def evaluate(self, z: float) -> MediumSnapshot:
        """
        Evaluate medium properties at a specific z-position.

        Parameters
        ----------
        z : float
            The z-position (in meters).

        Returns
        -------
        MediumSnapshot
            Snapshot of medium properties at position z.

        """
        ...