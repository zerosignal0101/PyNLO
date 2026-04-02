# -*- coding: utf-8 -*-
"""
Adaptive step-size controller for ERK4(3)-IP.
"""
from __future__ import annotations

import numpy as np


class AdaptiveController:
    """
    Adaptive step-size controller based on embedded Runge-Kutta error.

    Uses the error estimate from ERK4(3)-IP to adjust the step size for
    the next iteration, ensuring the local error stays below a specified
    tolerance.

    Parameters
    ----------
    tol : float
        Target local error tolerance.
    min_factor : float, optional
        Minimum step size reduction factor. Default is 0.1.
    max_factor : float, optional
        Maximum step size increase factor. Default is 5.0.
    safety_factor : float, optional
        Safety factor to avoid repeated step rejections. Default is 0.9.

    References
    ----------
    .. [1] S. Balac and F. Mahé, "Embedded Runge–Kutta scheme for
        step-size control in the interaction picture method," Computer
        Physics Communications, Volume 184, Issue 4, 2013, Pages 1211-1219
        https://doi.org/10.1016/j.cpc.2012.12.020

    """

    def __init__(
        self,
        tol: float = 1e-5,
        min_factor: float = 0.1,
        max_factor: float = 5.0,
        safety_factor: float = 0.9,
    ):
        self.tol = tol
        self.min_factor = min_factor
        self.max_factor = max_factor
        self.safety_factor = safety_factor

    def update(
        self,
        dz: float,
        error: float,
        tol: float | None = None,
        final_step: bool = False,
    ) -> tuple[bool, float]:
        """
        Update step size based on error estimate.

        Parameters
        ----------
        dz : float
            Current step size.
        error : float
            Estimated local truncation error.
        tol : float, optional
            Override tolerance for this step. If None, uses self.tol.
        final_step : bool, optional
            Whether this is the final step to a target z-position.
            If True, returns to adaptive step size on next iteration.

        Returns
        -------
        accept : bool
            Whether to accept the step.
        next_dz : float
            Recommended step size for next iteration.

        """
        if tol is None:
            tol = self.tol

        # Compute error ratio
        error_ratio = error / tol

        if error_ratio > 1:
            # Step rejected: reduce step size
            factor = max(self.min_factor, self.safety_factor / error_ratio)
            next_dz = dz * factor
            return False, next_dz
        else:
            # Step accepted: potentially increase step size
            if error_ratio == 0:
                factor = self.max_factor
            else:
                factor = min(self.max_factor, self.safety_factor / error_ratio**0.2)

            if final_step:
                # Return to adaptive step size after final step
                next_dz = dz
            elif error_ratio > 0.5:
                # Moderate error: keep step size
                next_dz = dz
            else:
                # Small error: increase step size
                next_dz = dz * factor

            return True, next_dz