# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## PyNLO: Python Nonlinear Optics

PyNLO is a fork of the original nonlinear optics simulation package that adds 2nd-order nonlinearities (χ²) to pulse propagation models. The package simulates light propagation through optical media using the nonlinear Schrödinger equation (NLSE) for 3rd-order effects and the Unified Propagation Equation (UPE) for both 2nd- and 3rd-order nonlinearities.

## Common Commands

### Installation
The package uses standard pip with `pyproject.toml`:
```bash
pip install -e .
```
Or add to sys.path and import directly.

### Running Tests
Tests are simple Python scripts that can be run directly:
```bash
python tests/test_light.py
python tests/test_utility.py
```

### Examples
Example scripts demonstrate usage patterns:
```bash
python examples/silica-pcf_supercontinuum.py
python examples/phase-matching.py
python examples/ppln_cascaded-chi2.py
```

### Building Documentation
```bash
cd docs
./build.bat  # On Windows
# or use the Makefile on Unix-like systems
```

## Architecture

### Core Modules

- **`pynlo/light.py`**: `Pulse` class represents optical pulses with complementary time/frequency grids. Uses `TFGrid` base class for grid management. Supports standard pulse shapes (Gaussian, Sech, Parabolic, Lorentzian, CW) and provides methods for spectral analysis.

- **`pynlo/medium.py`**: `Mode` class defines optical modes in waveguides. All properties (beta, alpha, g2, g3, r3) are effective values integrated over transverse spatial dependence. Parameters can be z-dependent functions or arrays.

- **`pynlo/model.py`**: Simulation models using adaptive step-size algorithm (ERK4(3)-IP):
  - `Model`: Base class with linear effects only
  - `NLSE`: Implements 3rd-order Kerr and Raman effects
  - `UPE`: Implements both 2nd- and 3rd-order nonlinearities

- **`pynlo/utility/`**: Utility modules for:
  - `fft.py`: Fast Fourier transform interface using mkl_fft
  - `chi1.py`, `chi2.py`, `chi3.py`: Calculator functions for susceptibility-related parameters
  - Grid utilities (`TFGrid`, `resample_v`, `resample_t`)

### Key Design Patterns

1. **Time-Frequency Grids**: The `TFGrid` class manages complementary time and frequency grids. Public methods use monotonically ordered grids; private methods use standard FFT order (with `ifftshift`).

2. **SI Units**: All quantities use base SI units (Hz, s, J).

3. **Numba JIT**: Core computation functions are JIT-compiled with `@njit` decorators for performance. Look for JIT-compiled functions in `model.py` (linear operators, Runge-Kutta steps).

4. **Adaptive Step-Size**: The `simulate()` method uses an embedded Runge-Kutta scheme with automatic step-size adjustment based on local error tolerance.

5. **Z-Dependent Parameters**: Medium properties can be either arrays or callable functions with `z` as first argument. The simulation handles updates at each propagation step.

### Real-Time Visualization

The `simulate()` method supports real-time plotting via the `plot` parameter (`"time"`, `"frq"`, `"wvl"`). The visualization updates at each recorded z-position.

## Branch Strategy

- `main`: Primary branch
- `develop`: Development branch for new contributions

## Dependencies

Required: numpy, scipy, numba, mkl_fft
Optional: matplotlib (for visualization and examples)

## Notes

- The `device.py` module is currently a stub with commented-out code for future pulse shaper and compressor implementations.
- All frequency grids are aligned to origin for real FFT compatibility.
- The package uses root-power spectra (square root of power) rather than power directly.