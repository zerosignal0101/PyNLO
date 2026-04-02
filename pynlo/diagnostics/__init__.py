# -*- coding: utf-8 -*-
"""
Diagnostic functions for pulse analysis.

This module provides standalone functions for computing various diagnostic
metrics from pulse data. All functions operate on grid/field data rather than
requiring Pulse instances, making them suitable for GPU backends.

"""

__all__ = [
    "spectral_width",
    "temporal_width",
    "autocorrelation",
    "spectrogram",
    "energy",
    "bandwidth",
    "peak_power",
]

from pynlo.diagnostics.widths import spectral_width, temporal_width
from pynlo.diagnostics.autocorrelation import autocorrelation
from pynlo.diagnostics.spectrogram import spectrogram
from pynlo.diagnostics.invariants import energy, bandwidth, peak_power