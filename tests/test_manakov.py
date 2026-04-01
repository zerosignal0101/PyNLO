# -*- coding: utf-8 -*-
"""
Basic test of Manakov equation solver implementation.
"""

import numpy as np
from scipy.constants import c, pi

from pynlo.light import Pulse
from pynlo.medium import Mode
from pynlo.model import Manakov


def test_manakov_init():
    """Test basic Manakov model initialization."""
    #---- Create two pulses (x and y polarizations)
    # Use Pulse.Gaussian class method
    pulse_x = Pulse.Gaussian(
        n=2**16,
        v_min=193.1e12 - 5e12,
        v_max=193.1e12 + 5e12,
        v0=193.1e12,
        e_p=0.1 * 50e-12,  # 0.1 W * 50 ps pulse
        t_fwhm=50e-12
    )

    pulse_y = Pulse.Gaussian(
        n=2**16,
        v_min=193.1e12 - 5e12,
        v_max=193.1e12 + 5e12,
        v0=193.1e12,
        e_p=0.01 * 50e-12,  # 0.01 W * 50 ps pulse
        t_fwhm=50e-12
    )

    #---- Fiber parameters (standard single-mode fiber)
    v_grid = pulse_x.v_grid
    v0 = pulse_x.v0

    # Dispersion: β2 = -21.67e-27 s^2/m, β3 = 0.12e-39 s^3/m
    beta2 = -21.67e-27
    beta3 = 0.12e-39
    dw = 2 * pi * (v_grid - v0)
    beta = beta2/2 * dw**2 + beta3/6 * dw**3

    mode = Mode(v_grid, beta)

    #---- Initialize Manakov model with dynamic alpha and gamma
    model = Manakov(
        [pulse_x, pulse_y], mode,
        n2=2.6e-20,  # n2 [m^2/W] for silica
        A_eff=80e-12,  # Effective area [m^2]
        fiber_type='ssmf',
        manakov_factor=8/9
    )

    #---- Verify properties
    assert model.gamma is not None, "Gamma should be set"
    assert hasattr(model, 'alpha_array'), "Dynamic alpha should be set"
    assert model.alpha_array.shape == v_grid.shape, "Alpha array should match grid"

    #---- Verify dynamic alpha values (around 1550nm should be ~0.16 dB/km)
    alpha_1550 = model.alpha_array[v_grid.size//2]
    alpha_1550_dbkm = alpha_1550 * 10 * np.log10(np.exp(1)) * 1000
    print(f"Alpha at 1550nm: {alpha_1550_dbkm:.3f} dB/km")
    assert 0.15 < alpha_1550_dbkm < 0.18, f"Expected ~0.16 dB/km at 1550nm, got {alpha_1550_dbkm:.3f}"

    #---- Verify dynamic gamma
    gamma_ref = model.gamma[v_grid.size//2]
    print(f"Gamma at 1550nm: {gamma_ref:.3e} 1/(W*m)")

    #---- Run a short simulation
    print("Running short simulation...")
    result = model.simulate(
        z_grid=np.linspace(0, 10, 11),  # 10 m
        local_error=1e-6
    )

    pulse_x_out, pulse_y_out = result.pulse
    print(f"X-pol peak power (in): {pulse_x.p_t.max():.3e} W")
    print(f"X-pol peak power (out): {pulse_x_out.p_t.max():.3e} W")
    print(f"Y-pol peak power (in): {pulse_y.p_t.max():.3e} W")
    print(f"Y-pol peak power (out): {pulse_y_out.p_t.max():.3e} W")

    print("Manakov test passed!")
    return True


if __name__ == "__main__":
    test_manakov_init()