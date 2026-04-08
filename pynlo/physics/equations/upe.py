# -*- coding: utf-8 -*-
"""
Unified Propagation Equation (UPE) for combined chi2 and chi3 nonlinearities.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynlo.physics.equations import PropagationEquation

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import Grid
    from pynlo.physics.medium import MediumProfile
    from pynlo.physics.effects.base import LinearOperator, NonlinearEffect


class UPEEquation(PropagationEquation):
    """
    Unified Propagation Equation (UPE) with both 2nd-order (chi2) and
    3rd-order (chi3) nonlinearities.

    The UPE models:
    - chi2: SHG, SFG, DFG processes
    - chi3: SPM, Raman processes

    Parameters
    ----------
    grid : Grid
        The frequency/time grid.
    medium : MediumProfile
        Medium properties (z-dependent).
    linear : LinearOperator
        Linear operator for dispersion and loss.
    nonlinear : NonlinearEffect
        Nonlinear effect (UPENonlinearEffect).

    """

    def __init__(
        self,
        grid: Grid,
        medium: "MediumProfile",
        linear: "LinearOperator",
        nonlinear: "NonlinearEffect",
    ):
        self.grid = grid
        self.medium = medium
        self.linear = linear
        self.nonlinear = nonlinear

    @classmethod
    def from_fiber(
        cls,
        grid: Grid,
        beta_comoving: Any,
        gamma: float = 0.0,
        alpha_comoving: Any | None = None,
        g2: Any | None = None,
        g2_pol: float | None = None,
        r3: Any | None = None,
        alias: int = 2,
        ctx: ComputeContext | None = None,
    ) -> "UPEEquation":
        """... (文档参数略微增加 alias, 其余不变) ..."""
        if ctx is None:
            from pynlo.backends import get_numpy_context
            ctx = get_numpy_context()

        # 均保持为 Monotonic order
        beta_comoving = ctx.array.asarray(beta_comoving)
        if alpha_comoving is not None:
            alpha_comoving = ctx.array.asarray(alpha_comoving)
        if g2 is not None:
            g2 = ctx.array.asarray(g2)
        if r3 is not None:
            r3 = ctx.array.asarray(r3)

        # Wave equation is dA/dz = (-alpha/2 + i*beta) * A = i*(beta - i*alpha/2)*A
        # kappa should be beta - i*alpha/2 for correct loss behavior
        if alpha_comoving is not None:
            kappa_comoving = beta_comoving - 1j * alpha_comoving / 2
        else:
            kappa_comoving = beta_comoving

        # LinearOperator 需要 FFT order
        kappa_comoving_fft = ctx.fft.ifftshift(kappa_comoving)

        from pynlo.physics.effects import LinearOperatorImpl
        linear = LinearOperatorImpl(kappa_comoving_fft, ctx)

        # UPE 的非线性效应需要严格基于 Monotonic 的参数进行数组映射计算
        # 不再提前对其进行 ifftshift
        from pynlo.physics.effects import UPENonlinearEffect
        nonlinear = UPENonlinearEffect(
            gamma=gamma,
            g2=g2,
            g2_pol=g2_pol,
            r3=r3,
            alias=alias,
            ctx=ctx,
        )

        from pynlo.physics.medium import ConstantMediumProfile
        medium = ConstantMediumProfile(beta_comoving, alpha_comoving, gamma, r3, g2, g2_pol, ctx=ctx)

        return cls(grid, medium, linear, nonlinear)