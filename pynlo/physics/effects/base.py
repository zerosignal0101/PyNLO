# -*- coding: utf-8 -*-
"""
Base protocols for linear and nonlinear effects.
"""
from __future__ import annotations

from typing import Protocol, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium.snapshot import MediumSnapshot


class NonlinearEffect(Protocol):
    """
    Protocol for nonlinear effects in the propagation equation.

    The evaluate method computes the action of the nonlinear operator
    on the field, typically returning -1j * gamma * nonlinear_term.

    """

    def evaluate(
        self,
        a_v: Any,
        snapshot: MediumSnapshot,
        grid: Grid,
        ctx: ComputeContext,
        out: Any | None = None,
    ) -> Any:
        """
        Evaluate the nonlinear effect.

        Parameters
        ----------
        a_v : array
            Field in FFT order.
        snapshot : MediumSnapshot
            Medium properties at current z-position.
        grid : Grid
            The frequency/time grid.
        ctx : ComputeContext
            Compute context.
        out : array, optional
            Output array for in-place computation.

        Returns
        -------
        array
            The action of the nonlinear operator.

        """
        ...


class LinearOperator(Protocol):
    """
    Protocol for linear operators (dispersion and loss).

    The linear operator is typically exp(-1j * (beta + i*alpha/2) * dz/2).

    """

    def half_step(self, dz: float) -> Any:
        """
        Compute the linear half-step operator exp(-1j*kappa*dz/2).

        Parameters
        ----------
        dz : float
            Step size.

        Returns
        -------
        array
            The linear half-step operator (multiplicative in frequency domain).

        """
        ...

    def full_step(self, dz: float) -> Any:
        """
        Compute the linear full-step operator exp(-1j*kappa*dz).

        Parameters
        ----------
        dz : float
            Step size.

        Returns
        -------
        array
            The linear full-step operator.

        """
        ...