# -*- coding: utf-8 -*-
"""
Nonlinear and linear effects for propagation equations.
"""

__all__ = [
    "NonlinearEffect",
    "LinearOperator",
    "ScalarKerrEffect",
    "ScalarKerrRamanEffect",
]

from pynlo.physics.effects.base import NonlinearEffect, LinearOperator
from pynlo.physics.effects.linear import LinearOperatorImpl
from pynlo.physics.effects.kerr import ScalarKerrEffect, ScalarKerrRamanEffect