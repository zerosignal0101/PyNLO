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

## Grid and FFT Ordering

### Frequency Grid Mapping

There are **two different frequency orderings** that must not be confused:

| Ordering | Description | Example (n=4, dv=100 THz, v_center=250 THz) |
|:---------|:------------|:---------------------------------------------|
| `v_grid` (monotonic) | User-facing, monotonically increasing | `[150, 200, 250, 300]` THz at indices `[0,1,2,3]` |
| FFT frequency bins | Internal FFT ordering | `[0, 100, -200, -100]` THz at indices `[0,1,2,3]` |

**Critical**: FFT index ≠ v_grid index. For the example above:

- `v_grid[2]` = 250 THz
- FFT bin[2] = -200 THz

### FFT Shift Operations

```python
# Monotonic to FFT order (used before FFT)
a_v_fft = np.fft.ifftshift(a_v_monotonic)   # [a,b,c,d] → [c,d,a,b]

# FFT to Monotonic order (used after IFFT)
a_v_mono = np.fft.fftshift(a_v_fft)           # [c,d,a,b] → [a,b,c,d]
```

### FieldState Internal Representation

- `FieldState.a_v`: Stored in **FFT order** internally (after `ifftshift`)
- `FieldState.a_v_monotonic`: Property that returns data in **monotonic order** (after `fftshift`)

When accessing spectral data directly, use `a_v_monotonic` for human-readable frequencies.

### Absolute vs Relative Frequency Indices

| Property | Description |
|:---------|:------------|
| `grid.v_grid[i]` | Absolute frequency at index i (monotonic order) |
| `grid.v_comoving_grid` | Comoving reference frequency (snapped to nearest v_grid point) |
| `grid.v_comoving_idx` | Index of comoving frequency in v_grid |
| `grid.v_comoving_exact` | Original comoving frequency before grid snapping |
| `grid.dv` | Frequency step between adjacent grid points |
| `grid.v_ref` | Center/reference frequency of the grid |

### Grid Creation Formula

```python
# Grid.create uses this formula:
dv = bandwidth / (n - 1)
v_grid = v_center + dv * (np.arange(n) - n // 2)
t_grid = dt * (np.arange(n) - n // 2)
dt = 1.0 / (n * dv)
```

### Common Pitfalls

1. **Mismatched indexing**: FFT bin i does NOT correspond to v_grid[i]. Always use `grid.v_grid` to find the actual frequency at index i.

2. **Even n asymmetry**: For even n (e.g., n=4), the grid is asymmetric around v_center:
   - Indices left of center: `n // 2` points
   - Indices right of center: `n // 2 - 1` points

   Use odd n if symmetric frequency coverage is required.

3. **Phase calculations**: When computing phase as `phi = 2π * (v - v_ref) * t`, ensure v and t use matching indices. Phase should be calculated from `v_grid` (monotonic) paired with `t_grid` (monotonic).

4. **Creating CW fields**: The frequency v0 is NOT necessarily at index `n//2`. It is placed at the nearest grid point, and `v_comoving_idx` records this location.

## FFT Normalization and Units

### FFT Convention

The codebase uses a specific FFT normalization convention defined in `pynlo/backends/base.py`:

```python
"""
All transforms use the convention that the forward scale factor (fwd_scale/norm_scale)
is applied such that Parseval's theorem is preserved:

    sum(|x|^2 * dt) == sum(|X|^2 * dv)

where dt = 1/(n*dv).
"""
```

The actual FFT implementation (`pynlo/physics/field.py:242`):

```python
a_v = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(a_t))) * grid.dt
```

**Key**: `A_v = FFT(a_t) × dt` (each frequency bin scaled by dt)

### Unit Evolution

| Quantity | Expression | Units |
|:---------|:-----------|:------|
| `a_t` | Field amplitude | √W |
| `\|a_t\|²` | Power | W |
| `\|a_t\|² · dt` | Energy | W·s = J |
| `A_v` | FFT of field | √W·s |
| `\|A_v\|²` | Energy density | W·s² |
| `\|A_v\|² · dv` | Energy | W·s²·Hz = W·s = J ✓ |

### Parseval's Theorem (Code Version)

```text
Σ|a_t|² · dt = Σ|A_v|² · dv = E  [J]
```

Verified: Energy calculated in time domain equals energy in frequency domain.

### Power Spectral Density (PSD)

**Definition**: `PSD = dP/df` [W/Hz]

**In DFT terms**: `PSD[k] · dv = P[k]` (power in bin k)

**Formula**: `PSD = |A_v|² / T` where `T = N·dt` is the time window

**Verification**:

```python
psd = |a_v|² / (grid.n * grid.dt)  # W/Hz
sum(psd) * dv = P_avg  [W] ✓
```

### Unit Flow Diagram

```text
┌─────────────────────────────────────────────────────────┐
│ Time Domain: a_t                                         │
│   |a_t|² = W (power)                                    │
│   |a_t|² · dt = J (energy)                              │
└─────────────────────┬───────────────────────────────────┘
                      │ FFT × dt
                      ▼
┌─────────────────────────────────────────────────────────┐
│ Frequency Domain: A_v = FFT(a_t) × dt                   │
│   |A_v|² = W·s² (energy density)                        │
│   |A_v|² · dv = J (energy) ✓                           │
└─────────────────────┬───────────────────────────────────┘
                      │ / T
                      ▼
┌─────────────────────────────────────────────────────────┐
│ Power Spectral Density: PSD = |A_v|² / T               │
│   Units: W/Hz                                           │
│   sum(PSD) · dv = W (average power) ✓                 │
└─────────────────────────────────────────────────────────┘
```

## Branch Strategy

- `main`: Stable branch
- `develop`: Integration branch for new contributions
