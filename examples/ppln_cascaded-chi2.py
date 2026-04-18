# -*- coding: utf-8 -*-
"""
This example demonstrates supercontinuum generation due to phase-mismatched
second harmonic generation (SHG) in periodically poled lithium niobate (PPLN).
The simulation uses the unidirectional propagation equation (UPE) and is based
on the parameters given for the second example in part III of Conforti et al.
(2010).

References
----------
Conforti M, Baronio F, De Angelis C. Nonlinear envelope equation for broadband
 optical pulses in quadratic media. Physical review. A, Atomic, molecular, and
 optical physics. 2010;81(5).
 https://doi.org/10.1103/PhysRevA.81.053841

"""


# %% Imports
import numpy as np
from scipy.constants import pi, c
from matplotlib import pyplot as plt

from pynlo.physics import Grid, FieldState, create_gaussian
from pynlo.physics.equations import UPEEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.physics.medium import PoledMediumProfile
from pynlo.physics.effects import LinearOperatorImpl, UPENonlinearEffect
from pynlo.backends import get_numpy_context, get_cupy_context
from pynlo import utility as ut

import warnings
warnings.filterwarnings("ignore", message="iCCP")


# %% Pulse Properties
"""
We first initialize a Gaussian pulse using the new `create_gaussian` factory
function. The first few parameters constrain the frequency grid, the
number of points and the frequency range, while the last three set the initial
pulse properties, its center frequency, pulse energy, and pulse width. Since we
are going to be simulating 2nd-order effects, the `alias` parameter of the
UPE equation is set to 2 to support two alias-free Nyquist zones.

"""
n_points = 2**14
v_min = c/3500e-9   # c / 3500 nm
v_max = c/450e-9    # c / 450 nm
bandwidth = v_max - v_min
# Align v_center with CDFredrick grid: round to nearest grid point
dv = bandwidth / (n_points - 1)
v_center = round(0.5 * (v_min + v_max) / dv) * dv

v0 = c/1580e-9      # c / 1580 nm
e_p = 1e-9          # 1 nJ
t_fwhm = 50e-15     # 50 fs

# Get compute context
ctx = get_cupy_context()

# Create pulse using new factory function
pulse = create_gaussian(n_points, v_center, bandwidth, v0, e_p, t_fwhm, ctx)


# %% Mode Properties
"""
In this example we use the refractive index, effective area, and nonlinear
susceptibility to calculate the linear and nonlinear properties of the mode.
The material used in this case is congruent lithium niobate, and we use the
Sellmeier equations from Jundt (1997) for the refractive index. The generalized
2nd-order nonlinear parameter is weighted for second-harmonic generation using
the `g2_shg` function from the `utility.chi2` submodule. Poling is implemented
by indicating the location of each domain inversion. This is calculated using
the `domain_inversion` function of the `utility.chi2` submodule. This example
only uses a constant poling period, but the function also supports the
generation of arbitrarily chirped poling periods.

"""
length = 7e-3 # 7 mm
a_eff = 15e-6 * 15e-6 # 15 um * 15 um

#---- Phase Coefficient
def n_cLN(v, T=24.5):
    """
    Refractive index of congruent lithium niobate.

    References
    ----------
    Dieter H. Jundt, "Temperature-dependent Sellmeier equation for the index of
     refraction, ne, in congruent lithium niobate," Opt. Lett. 22, 1553-1555
     (1997). https://doi.org/10.1364/OL.22.001553

    """
    a1 = 5.35583
    a2 = 0.100473
    a3 = 0.20692
    a4 = 100.
    a5 = 11.34927
    a6 = 1.5334e-2
    b1 = 4.629e-7
    b2 = 3.862e-8
    b3 = -0.89e-8
    b4 = 2.657e-5

    wvl = c/v * 1e6 # um
    f = (T-24.5)*(T+570.82)
    n2 = (a1 + b1*f + (a2 + b2*f)/(wvl**2 - (a3 + b3*f)**2)
          + (a4 + b4*f)/(wvl**2 - a5**2) - a6*wvl**2)
    return n2**0.5
n_eff = n_cLN(pulse.grid.v_grid)

beta = n_eff * 2*pi*pulse.grid.v_grid/c

#---- 2nd-order nonlinearity
d_eff = 27e-12 # 27 pm / V
chi2_eff = 2 * d_eff
g2 = ut.chi2.g2_shg(v0, pulse.grid.v_grid, n_eff, a_eff, chi2_eff)

# Poling
p0 = 30e-6 # 30 um poling period
z_invs, domains, poled = ut.chi2.domain_inversions(length, 2*pi/p0)


# %% Setup Equation and Simulation
"""
The UPE equation is set up with the pulse and medium properties defined above.
The equation uses a PoledMediumProfile to handle the quasi-phase-matching (QPM)
through periodic domain inversions.

"""
grid = pulse.grid

# Compute beta1 at v_comoving_grid for comoving frame transformation
dw = 2*pi * grid.dv
def fdd(f, dx, idx):
    if idx == f.size - 1:
        return (3*f[idx] - 4*f[idx-1] + f[idx-2]) / (2*dx)
    if idx == 0:
        return (-3*f[idx] + 4*f[idx+1] - f[idx+2]) / (2*dx)
    return (f[idx+1] - f[idx-1]) / (2*dx)

beta1_v0 = fdd(beta, dw, grid.v_comoving_idx)

# Comoving frame transformation
w_grid = 2*pi*grid.v_grid
beta_comoving = beta - beta1_v0 * w_grid

# Linear operator
kappa_comoving_fft = ctx.fft.ifftshift(beta_comoving)
linear = LinearOperatorImpl(kappa_comoving_fft, ctx)

# Nonlinear effect (chi2 only, no chi3 for pure cascaded chi2 simulation)
nonlinear = UPENonlinearEffect(
    gamma=0.0,  # No SPM/XPM for pure chi2
    g2=g2,
    g2_pol=1.0,
    r3=None,
    alias=2,  # Anti-aliasing for chi2
)

# Poled medium profile for QPM
medium = PoledMediumProfile(
    beta_comoving=beta_comoving,
    alpha_comoving=None,
    gamma=0.0,
    r3=None,
    g2=g2,
    z_invs=z_invs,
    default_pol=1.0,
    ctx=ctx,
)

# Create equation
equation = UPEEquation(grid, medium, linear, nonlinear)


# %% Simulate
"""
The propagator runs the simulation. We input the total propagation length,
the local error tolerance, and the number of simulation steps we wish to record.
We receive the output pulse and the propagation distance, pulse spectrum,
and complex envelope at each record point.

"""
# Simulation parameters
local_error = 1e-6
n_records = 100

# Set up propagator
z_grid = np.linspace(0, length, n_records)
stepper = RK4IPStepper(equation)
controller = AdaptiveController(tol=local_error)
recorder = SpectralRecorder()
propagator = Propagator(enable_progress=True)

print("Simulating supercontinuum generation in PPLN...")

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
"""
The results are plotted in the time and frequency domains. Although the
3rd-order nonlinearity is not directly included in the propagation model we see
several 3rd-order phenomena due to cascaded 2nd-order effects. Phase-mismatched
SHG yields an effective Kerr effect (see DeSalvo et al. (1992)), which leads to
soliton and dispersive wave generation. Additionally, the high frequency spike
is third-harmonic generation due to cascaded second-harmonic and sum-frequency
generation from the pump frequency. The other spike is due to SHG quasi-phase
matched off of the 3rd-order spatial harmonic of the poling structure.

References
----------
R. DeSalvo, D. J. Hagan, M. Sheik-Bahae, G. Stegeman, E. W. Van Stryland, and
 H. Vanherzeele, "Self-focusing and self-defocusing by cascaded second-order
 effects in KTP," Opt. Lett. 17, 28-30 (1992)

"""
z = result.z
a_v = result.a_v  # shape: (n_records, 1, n)
a_v = a_v[:, 0, :]  # squeeze to (n_records, n)

# Compute time domain
a_t = np.zeros((len(z), a_v.shape[1]), dtype=np.complex128)
for i in range(len(z)):
    a_t_i = ctx.fft.fftshift(ctx.fft.ifft(ctx.fft.ifftshift(a_v[i]), norm_scale=grid.dt))
    if hasattr(a_t_i, 'get'):
        a_t_i = a_t_i.get()
    a_t[i] = a_t_i

v_grid = grid.v_grid
t_grid = grid.t_grid

fig = plt.figure("Simulation Results", clear=True)
ax0 = plt.subplot2grid((3,2), (0, 0), rowspan=1)
ax1 = plt.subplot2grid((3,2), (0, 1), rowspan=1)
ax2 = plt.subplot2grid((3,2), (1, 0), rowspan=2, sharex=ax0)
ax3 = plt.subplot2grid((3,2), (1, 1), rowspan=2, sharex=ax1)

p_v_dB = 10*np.log10(np.abs(a_v)**2)
p_v_dB -= p_v_dB.max()
ax0.plot(1e-12*v_grid, p_v_dB[0], color="b")
ax0.plot(1e-12*v_grid, p_v_dB[-1], color="g")
ax2.pcolormesh(1e-12*v_grid, 1e3*z, p_v_dB,
               vmin=-40.0, vmax=0, shading="auto")
ax0.set_ylim(bottom=-50, top=10)
ax2.set_xlabel('Frequency (THz)')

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