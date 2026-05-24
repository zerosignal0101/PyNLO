PyNLO: Python Nonlinear Optics
==============================
PyNLO is a Python package for simulating nonlinear pulse propagation in optical media. It solves envelope equations (NLSE, UPE, Manakov) using the ERK4(3)-IP adaptive step-size method, supporting both 2nd-order (χ²) and 3rd-order (χ³) nonlinearities.

All quantities use base SI units (Hz, s, J, W, m).

Propagation Equations
---------------------
- **Scalar NLSE** — Nonlinear Schrödinger equation with Kerr (SPM), Raman scattering, self-steepening, and arbitrary dispersion/loss.
- **Unified Propagation Equation (UPE)** — Real-valued time-domain model supporting both χ² (SHG, SFG, DFG) and χ³ nonlinearities with anti-aliased harmonic resolution.
- **Manakov Equation** — Dual-polarization propagation with SPM, XPM (Manakov factor 8/9), and optional Raman.

Numerical Solver
----------------
- ERK4(3)-IP (embedded Runge-Kutta 4(3) interaction picture method), Balac & Mahé 2013.
- Adaptive step-size control with configurable local error tolerance.
- Pre-allocated workspace for zero-allocation stepping.
- Step caching for continuous-step optimization.

Medium Models
-------------
- **ConstantMediumProfile** — z-independent dispersion, loss, and nonlinearity.
- **PoledMediumProfile** — z-dependent χ² polarity for quasi-phase matching (QPM) with arbitrary domain inversion patterns.

Compute Backends
----------------
- **NumPy + MKL-FFT** (CPU, default)
- **CuPy + cuFFT** (GPU, required for Manakov)

Utility Modules
---------------
- ``chi1`` — Refractive index / beta conversion, GVD (β₂) / D-parameter conversion.
- ``chi2`` — g2 calculation for SHG, SFG, DFG; QPM poling period design (periodic and aperiodic); dominant path analysis; SHG conversion efficiency.
- ``chi3`` — Raman response (analytical multi-resonance model and experimental data import); gamma/g3 and n₂/gamma conversion.
- ``taylor_series`` — Taylor expansion for dispersion from βₙ coefficients.
- ``vacuum`` — Quantum vacuum fluctuation noise generation.

Pulse Factory Functions
-----------------------
``create_gaussian``, ``create_sech``, ``create_parabolic``, ``create_lorentzian``, ``create_cw``

Each creates a ``FieldState`` with an auto-configured ``Grid`` in a single call.

Data Model
----------
- **Grid** — Immutable time-frequency grid with comoving frame support. Monotonic ordering for user APIs; FFT-shifted ordering internally.
- **FieldState** — Frequency-domain envelope (root-power spectrum). Stored internally in FFT order; ``a_v_monotonic`` property for external I/O.
- FFT normalization preserves Parseval's theorem: ``∑|a(t)|²·dt = ∑|A(ν)|²·dν = energy``.
- **SimulationResult** — Container for recorded z, A(ν), and a(t) across the propagation.

Recording
---------
- **SpectralRecorder** — Frequency-domain only (memory-efficient).
- **FullRecorder** — Both frequency and time domains.

Examples
--------
- ``silica-pcf_supercontinuum.py`` — SC generation in PCF (NLSE + Raman)
- ``ppln_cascaded-chi2.py`` — Cascaded χ² in PPLN waveguide (UPE)
- ``optical-solitons.py`` — Soliton dynamics, dispersive wave generation, Raman self-frequency shift (NLSE)
- ``phase-matching.py`` — SHG coherence length, QPM, pump depletion (UPE)

Installation
------------
::

    pip install -e . --no-deps

Requires Python 3, NumPy, SciPy, and mkl_fft. CuPy is optional (GPU acceleration).

Running Tests
-------------
::

    python tests/test_backends.py
    python tests/test_new_framework.py

License
-------
GNU LGPLv3. See COPYING.LESSER.txt.
