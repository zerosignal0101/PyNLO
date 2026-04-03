# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## PyNLO: Python Nonlinear Optics

PyNLO simulates light propagation through optical media using envelope equations:

- **NLSE**: 3rd-order (Kerr, Raman) nonlinearities
- **UPE** (Unified Propagation Equation): Both 2nd- and 3rd-order nonlinearities

All quantities use base SI units (Hz, s, J).

## Commands

### Installation

```bash
pip install -e . --no-deps
```

### Running Tests

Tests are plain Python scripts:

```bash
python tests/test_new_framework.py
python tests/test_backends.py
```

### Running Examples

```bash
python examples/silica-pcf_supercontinuum.py   # NLSE with Raman
python examples/ppln_cascaded-chi2.py           # UPE with 2nd-order
python examples/phase-matching.py
python examples/optical-solitons.py
```

## Architecture

### Modular Propagation Framework

The new framework separates concerns into distinct layers:

1. **Grid & Field** (`pynlo/physics/grid.py`, `pynlo/physics/field.py`)
   - `Grid`: Manages time-frequency grids with comoving frame support
   - `FieldState`: Pulse envelope in frequency domain (FFT-shifted internally)

2. **Equations** (`pynlo/physics/equations/`)
   - `ScalarNLSEquation`: 3rd-order NLSE
   - `UPEEquation`: Unified propagation equation for χ² + χ³
   - `ManakovEquation`: Manakov equation for polarization-multiplexed

3. **Effects** (`pynlo/physics/effects/`)
   - Linear operators (dispersion, loss)
   - Nonlinear effects (Kerr, Raman, χ²)
   - Effects are composed into equations

4. **Solvers** (`pynlo/physics/solvers/`)
   - `Propagator`: Main simulation driver
   - `RK4IPStepper`: Embedded Runge-Kutta 4(3) stepper (ERK4(3)-IP from Balac & Mahé 2013)
   - `AdaptiveController`: Automatic step-size adjustment based on local error tolerance
   - `SpectralRecorder`/`FullRecorder`: Record fields at z-points

5. **Medium** (`pynlo/physics/medium/`)
   - `ConstantMediumProfile`: Uniform medium
   - `PoledMediumProfile`: Quasi-phase-matched materials (e.g., PPLN)

6. **Backends** (`pynlo/backends/`)
   - Pluggable array/FFT implementations
   - `get_numpy_context()`: NumPy + MKL-FFT (CPU, default)
   - `get_cupy_context()`: CuPy (GPU, optional)

### Usage Pattern

```python
from pynlo.physics import Grid, FieldState, create_gaussian
from pynlo.physics.equations import ScalarNLSEquation
from pynlo.physics.solvers import Propagator, RK4IPStepper, AdaptiveController, SpectralRecorder
from pynlo.backends import get_numpy_context

ctx = get_numpy_context()
pulse = create_gaussian(n, v_min, v_max, v0, energy, t_fwhm)

equation = ScalarNLSEquation.from_fiber(
    grid=pulse.grid, beta_comoving=beta_comoving, gamma=gamma, alpha_comoving=None, r3=raman, ctx=ctx
)

result = Propagator(enable_progress=True).run(
    initial_state=pulse,
    z_grid=np.linspace(0, length, n_records),
    equation=equation,
    stepper=RK4IPStepper(equation),
    controller=AdaptiveController(tol=1e-7),
    recorder=SpectralRecorder(),
    ctx=ctx,
)
```

### Utility Modules (`pynlo/utility/`)

- `chi1.py`, `chi2.py`, `chi3.py`: Susceptibility calculators
- `chi2.g2_shg()`: 2nd-order nonlinear parameter for SHG
- `chi2.domain_inversions()`: Poling period generator for QPM
- `chi3.raman()`: Raman response function

## Key Design Patterns

1. **FFT Order**: Public APIs use monotonically ordered grids; internal FFT operations use `ifftshift`/`fftshift`
2. **Factory Functions**: `create_gaussian()`, `create_sech()`, `create_parabolic()`, `create_lorentzian()`, `create_cw()`
3. **Z-Dependent Parameters**: Medium properties can be arrays (constant) or callable functions of z
4. **Adaptive Step-Size**: The `AdaptiveController` adjusts step size based on computed error estimate

## Branch Strategy

- `main`: Stable branch
- `develop`: Integration branch for new contributions
