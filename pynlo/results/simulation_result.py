# -*- coding: utf-8 -*-
"""
Simulation result data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimulationResult:
    """
    Container for propagation simulation results.

    Parameters
    ----------
    z : array_like
        Propagation distance positions (in meters).
    a_v : array_like or None
        Spectral field values at each z-position.
        Shape: (n_records, n_comp, n_points) or None if not recorded.
    a_t : array_like or None
        Time domain field values at each z-position.
        Shape: (n_records, n_comp, n_points) or None if not recorded.
    metadata : dict
        Additional simulation metadata.

    """

    z: Any
    a_v: Any | None = None
    a_t: Any | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate result consistency."""
        n_records = len(self.z)

        if self.a_v is not None:
            if len(self.a_v) != n_records:
                raise ValueError(f"a_v length {len(self.a_v)} != z length {n_records}")

        if self.a_t is not None:
            if len(self.a_t) != n_records:
                raise ValueError(f"a_t length {len(self.a_t)} != z length {n_records}")