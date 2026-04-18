# -*- coding: utf-8 -*-
"""
These examples demonstrate several effects due to the dynamics of second- and
higher-order solitons: self-compression and oscillation at the soliton period,
dispersive wave generation, and Raman-induced frequency shifts. These
simulations use the nonlinear Schrödinger equation (NLSE) and are designed to
highlight processes critical to supercontinuum generation in the anomalous
dispersion regime.

"""

# %% Imports
import numpy as np
from scipy.constants import pi
from matplotlib import pyplot as plt

from pynlo.physics import Grid, FieldState, create_sech
from pynlo.physics.equations import ScalarNLSEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.backends import get_numpy_context
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")

# %% Pulse Properties
N = 3 # soliton number

T0 = 50e-15                 # 50 fs
gamma = 1                   # 1 / W * m
beta2 = -10 * 1e-12**2/1e3 # -10 ps**2 / km


#---- Pulse Parameters
n_points = 2**11
v_min = 100e12  # 100 THz
v_max = 500e12  # 500 THz
v_center = (v_min + v_max) / 2
bandwidth = v_max - v_min
v0 = 300e12     # 300 THz

e_p = N**2 / (gamma/np.abs(beta2) * T0/2)
t_fwhm = np.arccosh(2**0.5) * 2*T0

# Get context (use numpy for this example)
ctx = get_numpy_context()

pulse = create_sech(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)


#---- Length Scales
L_D = T0**2/np.abs(beta2)
L_NL = 2*T0 / (gamma * e_p)
L_S = pi/2 * L_D
L_0 = 0.5*L_S/(N-1) # approximate, less accurate at large N

print("Soliton Number \t\t= {:.2g}".format((L_D/L_NL)**0.5))
print("Dispersion Length \t= {:.3g} m".format(L_D))
print("Nonlinear Length \t= {:.3g} m".format(L_NL))
print("Soliton Period \t\t= {:.3g} m".format(L_S))
print("Compression Length \t= {:.3g} m".format(L_0))


# Helper function to setup equation
def setup_nlse(pulse, beta_n, gamma_val, raman=None, ctx=None):
    """Setup NLSE equation from pulse and mode parameters."""
    if ctx is None:
        ctx = get_numpy_context()

    beta_w = ut.taylor_series(2 * pi * pulse.grid.v_comoving_grid, beta_n)(2 * pi * pulse.grid.v_grid)

    # Comoving frame
    def fdd(f, dx, idx):
        if idx == f.size - 1:
            return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
        if idx == 0:
            return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
        return (f[idx+1] - f[idx-1]) / (2*dx)

    dw = 2*pi * pulse.grid.dv
    beta1_v0 = fdd(beta_w, dw, pulse.grid.v_comoving_idx)
    w_grid = 2*pi*pulse.grid.v_grid
    beta_comoving = beta_w - beta1_v0 * w_grid

    equation = ScalarNLSEquation.from_fiber(
        grid=pulse.grid,
        beta_comoving=beta_comoving,
        gamma=gamma_val,
        alpha_comoving=None,
        r3=raman,
        ctx=ctx,
    )
    return equation


def simulate(equation, pulse, z_grid, tol=1e-6, ctx=None):
    """Run simulation and return results."""
    if ctx is None:
        ctx = get_numpy_context()
    stepper = RK4IPStepper(equation)
    controller = AdaptiveController(tol=tol)
    recorder = SpectralRecorder()
    propagator = Propagator(enable_progress=False)

    result = propagator.run(
        initial_state=pulse,
        z_grid=z_grid,
        equation=equation,
        stepper=stepper,
        controller=controller,
        recorder=recorder,
        ctx=ctx,
    )
    return result


# %% Unperturbed Soliton Dynamics
length = L_S * 2
z_grid = np.linspace(0, length, 100)

# Phase Coefficient
beta_n = 3*[0]
beta_n[2] = beta2

# 3rd-Order Nonlinearity (no self-steepening for simplicity)
gamma_val = gamma  # scalar gamma

equation = setup_nlse(pulse, beta_n, gamma_val, ctx=ctx)
result = simulate(equation, pulse, z_grid, ctx=ctx)

# Extract results
z = result.z
a_v = result.a_v
a_v = a_v[:, 0, :]  # squeeze: (n_records, 1, n) -> (n_records, n)
v_grid = pulse.grid.v_grid
t_grid = pulse.grid.t_grid

fig = plt.figure("Soliton Dynamics", clear=True)
ax0 = plt.subplot2grid((3,2), (0, 0), rowspan=1)
ax1 = plt.subplot2grid((3,2), (0, 1), rowspan=1)
ax2 = plt.subplot2grid((3,2), (1, 0), rowspan=2, sharex=ax0)
ax3 = plt.subplot2grid((3,2), (1, 1), rowspan=2, sharex=ax1)

p_v_dB = 10*np.log10(np.abs(a_v)**2)
p_v_dB -= p_v_dB.max()
ax0.plot(1e-12*v_grid, p_v_dB[0], color="b", label=r"$z_{start}$")
ax0.plot(1e-12*v_grid, p_v_dB[-1], color="g", label=r"$z_{stop}$")
ax2.pcolormesh(1e-12*v_grid, z/L_S, p_v_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax0.set_ylim(bottom=-45, top=5)
ax2.set_xlabel('Frequency (THz)')

L_C_idx = np.argmin(np.abs(z - L_0))
ax0.plot(1e-12*v_grid, p_v_dB[L_C_idx], color="k", label=r"$z_{comp}$")
ax2.axhline(z[L_C_idx]/L_S, color="k", linestyle=":")
ax0.legend(loc=2, fontsize="small")

# Compute time domain
ctx = get_numpy_context()
a_t = np.zeros_like(a_v)
for i in range(len(z)):
    a_t[i] = ctx.fft.fftshift(ctx.fft.ifft(ctx.fft.ifftshift(a_v[i]), norm_scale=pulse.grid.dt))

p_t_dB = 10*np.log10(np.abs(a_t)**2)
p_t_dB -= p_t_dB.max()
ax1.plot(1e12*t_grid, p_t_dB[0], color="b")
ax1.plot(1e12*t_grid, p_t_dB[-1], color="g")
ax3.pcolormesh(1e12*t_grid, z/L_S, p_t_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax1.set_ylim(bottom=-45, top=5)
ax3.set_xlabel('Time (ps)')

ax0.set_ylabel('Power (dB)')
ax2.set_ylabel('Propagation Distance ($L_S$)')
fig.tight_layout()
fig.show()


# %% Dispersive Wave Generation
length = L_S * 2
z_grid = np.linspace(0, length, 100)

# Phase Coefficient with 3rd-order dispersion
beta_n = 4*[0]
beta_n[2] = beta2
beta_n[3] = 0.1 * 1e-12**3/1e3 # 0.1 ps**3/km

# Reset pulse
pulse = create_sech(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)

equation = setup_nlse(pulse, beta_n, gamma_val, ctx=ctx)
result = simulate(equation, pulse, z_grid, ctx=ctx)

z = result.z
a_v = result.a_v
a_v = a_v[:, 0, :]  # squeeze: (n_records, 1, n) -> (n_records, n)

fig = plt.figure("Dispersive Wave Generation", clear=True)
ax0 = plt.subplot2grid((3,2), (0, 0), rowspan=1)
ax1 = plt.subplot2grid((3,2), (0, 1), rowspan=1)
ax2 = plt.subplot2grid((3,2), (1, 0), rowspan=2, sharex=ax0)
ax3 = plt.subplot2grid((3,2), (1, 1), rowspan=2, sharex=ax1)

p_v_dB = 10*np.log10(np.abs(a_v)**2)
p_v_dB -= p_v_dB.max()
ax0.plot(1e-12*v_grid, p_v_dB[0], color="b", label=r"$z_{start}$")
ax0.plot(1e-12*v_grid, p_v_dB[-1], color="g", label=r"$z_{stop}$")
ax2.pcolormesh(1e-12*v_grid, z/L_S, p_v_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax0.set_ylim(bottom=-45, top=5)
ax2.set_xlabel('Frequency (THz)')

L_C_idx = np.argmin(np.abs(z - L_0))
ax0.plot(1e-12*v_grid, p_v_dB[L_C_idx], color="k", label=r"$z_{comp}$")
ax2.axhline(z[L_C_idx]/L_S, color="k", linestyle=":")
ax0.legend(loc=2, fontsize="small")

a_t = np.zeros_like(a_v)
for i in range(len(z)):
    a_t[i] = ctx.fft.fftshift(ctx.fft.ifft(ctx.fft.ifftshift(a_v[i]), norm_scale=pulse.grid.dt))

p_t_dB = 10*np.log10(np.abs(a_t)**2)
p_t_dB -= p_t_dB.max()
ax1.plot(1e12*t_grid, p_t_dB[0], color="b")
ax1.plot(1e12*t_grid, p_t_dB[-1], color="g")
ax3.pcolormesh(1e12*t_grid, z/L_S, p_t_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax1.set_ylim(bottom=-45, top=5)
ax3.set_xlabel('Time (ps)')

ax0.set_ylabel('Power (dB)')
ax2.set_ylabel('Propagation Distance ($L_S$)')
fig.tight_layout()
fig.show()


# %% Raman-Induced Frequency Shift
length = L_S * 2
z_grid = np.linspace(0, length, 100)

# Phase Coefficient
beta_n = 3*[0]
beta_n[2] = beta2

# Reset pulse
pulse = create_sech(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)

# Raman effect
r_weights = [0.245*(1-0.21), 12.2e-15, 32e-15] # resonant contribution
b_weights = [0.245*0.21, 96e-15] # boson contribution
rv_grid, raman = ut.chi3.raman(pulse.grid.n, pulse.grid.dt, r_weights, b_weights)

equation = setup_nlse(pulse, beta_n, gamma_val, raman=raman, ctx=ctx)
result = simulate(equation, pulse, z_grid, ctx=ctx)

z = result.z
a_v = result.a_v
a_v = a_v[:, 0, :]  # squeeze: (n_records, 1, n) -> (n_records, n)

fig = plt.figure("Raman-Induced Frequency Shift", clear=True)
ax0 = plt.subplot2grid((3,2), (0, 0), rowspan=1)
ax1 = plt.subplot2grid((3,2), (0, 1), rowspan=1)
ax2 = plt.subplot2grid((3,2), (1, 0), rowspan=2, sharex=ax0)
ax3 = plt.subplot2grid((3,2), (1, 1), rowspan=2, sharex=ax1)

p_v_dB = 10*np.log10(np.abs(a_v)**2)
p_v_dB -= p_v_dB.max()
ax0.plot(1e-12*v_grid, p_v_dB[0], color="b", label=r"$z_{start}$")
ax0.plot(1e-12*v_grid, p_v_dB[-1], color="g", label=r"$z_{stop}$")
ax2.pcolormesh(1e-12*v_grid, z/L_S, p_v_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax0.set_ylim(bottom=-45, top=5)
ax2.set_xlabel('Frequency (THz)')

L_C_idx = np.argmin(np.abs(z - L_0))
ax0.plot(1e-12*v_grid, p_v_dB[L_C_idx], color="k", label=r"$z_{comp}$")
ax2.axhline(z[L_C_idx]/L_S, color="k", linestyle=":")
ax0.legend(loc=1, fontsize="small")

a_t = np.zeros_like(a_v)
for i in range(len(z)):
    a_t[i] = ctx.fft.fftshift(ctx.fft.ifft(ctx.fft.ifftshift(a_v[i]), norm_scale=pulse.grid.dt))

p_t_dB = 10*np.log10(np.abs(a_t)**2)
p_t_dB -= p_t_dB.max()
ax1.plot(1e12*t_grid, p_t_dB[0], color="b")
ax1.plot(1e12*t_grid, p_t_dB[-1], color="g")
ax3.pcolormesh(1e12*t_grid, z/L_S, p_t_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax1.set_ylim(bottom=-45, top=5)
ax3.set_xlabel('Time (ps)')

ax0.set_ylabel('Power (dB)')
ax2.set_ylabel('Propagation Distance ($L_S$)')
fig.tight_layout()
fig.show()