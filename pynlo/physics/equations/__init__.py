# -*- coding: utf-8 -*-
"""
Propagation equations (NLSE, Manakov, etc.).
"""

__all__ = [
    "PropagationEquation",
    "ScalarNLSEquation",
]

from pynlo.physics.equations.base import PropagationEquation
from pynlo.physics.equations.scalar_nlse import ScalarNLSEquation