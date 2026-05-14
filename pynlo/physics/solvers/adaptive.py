# -*- coding: utf-8 -*-
"""
Adaptive step-size controller for ERK4(3)-IP.
"""
from __future__ import annotations

from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.controller")


class AdaptiveController:
    """
    Adaptive step-size controller based on embedded Runge-Kutta error.

    Uses the error estimate from ERK4(3)-IP to adjust the step size for
    the next iteration, ensuring the local error stays below a specified
    tolerance. This perfectly mirrors the original PyNLO implementation.

    Parameters
    ----------
    tol : float
        Target local error tolerance.

    References
    ----------
    .. [1] S. Balac and F. Mahé, "Embedded Runge–Kutta scheme for
        step-size control in the interaction picture method," Computer
        Physics Communications, Volume 184, Issue 4, 2013, Pages 1211-1219
        https://doi.org/10.1016/j.cpc.2012.12.020
    """

    def __init__(self, tol: float = 1e-5):
        self.tol = tol

    def update(
        self,
        dz: float,
        error: float,
        tol: float | None = None,
        final_step: bool = False,
        dz_adaptive: float | None = None,
    ) -> tuple[bool, float]:
        """
        Update step size based on error estimate.

        Parameters
        ----------
        dz : float
            Current step size that produced the error.
        error : float
            Estimated local truncation error.
        tol : float, optional
            Override tolerance for this step. If None, uses self.tol.
        final_step : bool, optional
            Whether this is the final step to a target z-position.
        dz_adaptive : float, optional
            The original adaptive step size prior to shrinking for a final_step.

        Returns
        -------
        accept : bool
            Whether to accept the step.
        next_dz : float
            Recommended step size for the next iteration.
        """
        if tol is None:
            tol = self.tol

        # Compute error ratio (includes the 1/4 power from RK4 embedded theory)
        error_ratio = (error / tol) ** 0.25

        if error_ratio > 2.0:
            # Step rejected: reduce step size by half
            next_dz = dz / 2.0
            _log.debug(f"  [CTRL] REJECT dz={dz:.4e} error={error:.2e} ratio={error_ratio:.2f} new_dz={next_dz:.4e}")
            return False, next_dz
        else:
            # Step accepted: potentially increase step size
            if (not final_step) or (error_ratio > 1.0):
                next_dz = dz / max(error_ratio, 0.5)
            else:
                # Return to the previous adaptive step size after hitting a target boundary
                next_dz = dz_adaptive if dz_adaptive is not None else dz
            _log.debug(f"  [CTRL] ACCEPT dz={dz:.4e} error={error:.2e} ratio={error_ratio:.2f} next_dz={next_dz:.4e}")
            return True, next_dz