# -*- coding: utf-8 -*-
"""
Propagation equations (NLSE, Manakov, etc.).
"""

__all__ = [
    "PropagationEquation",
    "ScalarNLSEquation",
    "ManakovEquation",
    "UPEEquation",
]

from pynlo.physics.equations.base import PropagationEquation
from pynlo.physics.equations.scalar_nlse import ScalarNLSEquation
from pynlo.physics.equations.manakov import ManakovEquation
from pynlo.physics.equations.upe import UPEEquation