# -*- coding: utf-8 -*-
"""
This example demonstrates supercontinuum generation due to soliton effects in
silica-based photonic crystal fiber. The simulation uses the nonlinear
Schrödinger equation (NLSE) and is based on the parameters given in part V-A of
Dudley et al. (2006).

References
----------
Dudley JM, Genty G, Coen S. Supercontinuum generation in photonic crystal
 fiber. Reviews of modern physics. 2006;78(4):1135-84.
 https://doi.org/10.1103/RevModPhys.78.1135

"""


# %% Imports
import numpy as np
from scipy.constants import pi, c
from matplotlib import pyplot as plt

from pynlo.physics import Grid, FieldState, create_sech
from pynlo.physics.equations import ScalarNLSEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.backends import get_numpy_context
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")


# %% Pulse Properties
n_points = 2**12
v_min = c/1500e-9   # 200 THz
v_max = c/500e-9    # 600 THz
v_center = (v_min + v_max) / 2
bandwidth = v_max - v_min

v0 = c/835e-9       # 360 THz
e_p = 285e-12       # 285 pJ
t_fwhm = 50e-15     # 50 fs

# Get context
ctx = get_numpy_context()

# Create pulse using new factory function
pulse = create_sech(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)


# %% Mode Properties
length = 15e-2 # 15 cm

#---- Phase Coefficient
beta_n = 11*[0]
beta_n[2] = -11.830 * 1e-12**2/1e3       # -11.830 ps**2 / km
beta_n[3] = 8.1038e-2 * 1e-12**3/1e3     # 8.1038e-2 ps**3 / km
beta_n[4] = -9.5205e-5 * 1e-12**4/1e3    # -9.5205e-5 ps**4 / km
beta_n[5] = 2.0737e-7 * 1e-12**5/1e3     # 2.0737e-7 ps**5 / km
beta_n[6] = -5.3943e-10 * 1e-12**6/1e3   # -5.3943e-10 ps**6 / km
beta_n[7] = 1.3486e-12 * 1e-12**7/1e3    # 1.3486e-12 ps**7 / km
beta_n[8] = -2.5495e-15 * 1e-12**8/1e3   # -2.5495e-15 ps**8 / km
beta_n[9] = 3.0524e-18 * 1e-12**9/1e3    # 3.0524e-18 ps**9 / km
beta_n[10] = -1.7140e-21 * 1e-12**10/1e3 # -1.7140e-21 ps**10 / km

beta_w = ut.taylor_series(2 * pi * pulse.grid.v_comoving_grid, beta_n)(2 * pi * pulse.grid.v_grid)

#---- Raman effect
r_weights = [0.245*(1-0.21), 12.2e-15, 32e-15] # resonant contribution
b_weights = [0.245*0.21, 96e-15] # boson contribution
rv_grid, raman = ut.chi3.raman(pulse.grid.n, pulse.grid.dt, r_weights, b_weights)

#---- Comoving frame transformation
def fdd(f, dx, idx):
    """2nd-order finite difference derivative."""
    if idx == f.size - 1:
        return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
    if idx == 0:
        return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
    return (f[idx+1] - f[idx-1]) / (2*dx)

dw = 2*pi * pulse.grid.dv
beta1_v0 = fdd(beta_w, dw, pulse.grid.v_comoving_idx)
w_grid_new = 2*pi*pulse.grid.v_grid
beta_comoving = beta_w - beta1_v0 * w_grid_new

#---- Kerr nonlinearity with self-steepening
gamma = 0.11        # 0.11 / W * m
t_shock = 0.56e-15  # 0.56 fs
v0_eff = 1/(2*pi*t_shock)
gamma_array = gamma * pulse.grid.v_grid / v0_eff


# %% Model and Simulation
equation = ScalarNLSEquation.from_fiber(
    grid=pulse.grid,
    beta_comoving=beta_comoving,
    gamma=gamma_array,
    alpha_comoving=None,
    r3=raman,
    ctx=ctx,
)

z_grid = np.linspace(0, length, 100)

stepper = RK4IPStepper(equation)
controller = AdaptiveController(tol=1e-7)
recorder = SpectralRecorder()
propagator = Propagator(enable_progress=True)

print("Simulating supercontinuum generation...")
result = propagator.run(
    initial_state=pulse,
    z_grid=z_grid,
    equation=equation,
    stepper=stepper,
    controller=controller,
    recorder=recorder,
    ctx=ctx,
)


# %% Plot Results
# Extract results
z = result.z
a_v = result.a_v  # shape: (n_records, 1, n)
a_v = a_v[:, 0, :]  # squeeze to (n_records, n)
a_t = np.zeros((len(z), a_v.shape[1]), dtype=np.complex128)
for i in range(len(z)):
    a_t[i] = ctx.fft.fftshift(ctx.fft.ifft(ctx.fft.ifftshift(a_v[i]), norm_scale=pulse.grid.dt))

v_grid = pulse.grid.v_grid
t_grid = pulse.grid.t_grid

fig = plt.figure("Simulation Results", clear=True)
ax0 = plt.subplot2grid((3,2), (0, 0), rowspan=1)
ax1 = plt.subplot2grid((3,2), (0, 1), rowspan=1)
ax2 = plt.subplot2grid((3,2), (1, 0), rowspan=2, sharex=ax0)
ax3 = plt.subplot2grid((3,2), (1, 1), rowspan=2, sharex=ax1)

dv_dl = v_grid**2/c  # power density conversion factor
p_l_dB = 10*np.log10(np.abs(a_v)**2 * dv_dl)
p_l_dB -= p_l_dB.max()
ax0.plot(1e9*c/v_grid, p_l_dB[0], color="b")
ax0.plot(1e9*c/v_grid, p_l_dB[-1], color="g")
ax2.pcolormesh(1e9*c/v_grid, 1e3*z, p_l_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax0.set_ylim(bottom=-50, top=10)
ax2.set_xlabel('Wavelength (nm)')

p_t_dB = 10*np.log10(np.abs(a_t)**2)
p_t_dB -= p_t_dB.max()
ax1.plot(1e12*t_grid, p_t_dB[0], color="b")
ax1.plot(1e12*t_grid, p_t_dB[-1], color="g")
ax3.pcolormesh(1e12*t_grid, 1e3*z, p_t_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax1.set_ylim(bottom=-50, top=10)
ax3.set_xlabel('Time (ps)')

ax0.set_ylabel('Power (dB)')
ax2.set_ylabel('Propagation Distance (mm)')
fig.tight_layout()
fig.show()
