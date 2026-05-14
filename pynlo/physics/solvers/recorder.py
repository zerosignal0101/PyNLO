# -*- coding: utf-8 -*-
"""
Recording functionality for propagation simulations.
"""
from __future__ import annotations

from typing import Protocol, TYPE_CHECKING

from pynlo.utility.logger import get_logger

_log = get_logger("pynlo.recorder")

if TYPE_CHECKING:
    from pynlo.backends import ComputeContext
    from pynlo.physics import FieldState
    from pynlo.results import SimulationResult


class Recorder(Protocol):
    """
    Protocol for recording simulation results.

    """

    def initialize(self, n_records: int, state: FieldState) -> None:
        """
        Initialize storage for recording.

        Parameters
        ----------
        n_records : int
            Expected number of records.
        state : FieldState
            Initial field state (provides grid and n_comp).

        """
        ...

    def record(
        self,
        z: float,
        state: FieldState,
        ctx: ComputeContext,
    ) -> None:
        """
        Record field state at current z-position.

        Parameters
        ----------
        z : float
            Current propagation distance.
        state : FieldState
            Current field state.
        ctx : ComputeContext
            Compute context for backend operations.

        """
        ...

    def finalize(self) -> SimulationResult:
        """
        Finalize recording and return results.

        Returns
        -------
        SimulationResult
            The recorded simulation results.

        """
        ...


class SpectralRecorder:
    """
    Recorder that stores only spectral data (a_v).

    More memory-efficient when only spectral evolution is needed.

    Parameters
    ----------
    device : str, optional
        Storage device ("cpu" or "gpu"). Default is "cpu".
    copy_to_host : bool, optional
        Whether to copy arrays to host memory. Default is True.

    """

    def __init__(self, device: str = "cpu", copy_to_host: bool = True):
        self.device = device
        self.copy_to_host = copy_to_host
        self._z = []
        self._a_v = []
        self._grid = None
        self._n_comp = 1

    def initialize(self, n_records: int, state: FieldState) -> None:
        """Initialize recording storage."""
        self._grid = state.grid
        self._n_comp = state.n_comp
        _log.info(f"[{self.__class__.__name__}] initialize: n_records={n_records}, n_comp={state.n_comp}, grid.n={state.grid.n}")
        # Pre-allocate if possible (for CPU)
        if self.device == "cpu" and self.copy_to_host:
            import numpy as np
            shape = (n_records, self._n_comp, self._grid.n)
            self._z = np.zeros(n_records)
            self._a_v = np.zeros(shape, dtype=np.complex128)
            self._idx = 0
            self._pre_allocated = True
        else:
            self._z = []
            self._a_v = []
            self._pre_allocated = False

    def record(
        self,
        z: float,
        state: FieldState,
        ctx: ComputeContext,
    ) -> None:
        """Record spectral field at current z."""
        a_v = state.a_v_monotonic

        if self._pre_allocated:
            self._z[self._idx] = z
            self._a_v[self._idx] = ctx.array.to_host(a_v) if self.copy_to_host else a_v
            self._idx += 1
        else:
            if self.copy_to_host:
                z_val = float(z) if not isinstance(z, float) else z
                a_v_host = ctx.array.to_host(a_v)
                self._z.append(z_val)
                self._a_v.append(a_v_host)
            else:
                self._z.append(z)
                self._a_v.append(a_v)

    def finalize(self) -> SimulationResult:
        """Return recorded results."""
        from pynlo.results import SimulationResult
        import numpy as np

        if self._pre_allocated:
            z = self._z[:self._idx]
            a_v = self._a_v[:self._idx]
            n_actual = self._idx
        else:
            z = np.array(self._z) if len(self._z) > 0 else np.array([])
            if len(self._a_v) > 0:
                # Arrays are already in host format if copy_to_host=True was used
                # Otherwise they're still on device
                if self.copy_to_host:
                    a_v = np.stack(self._a_v)
                else:
                    # For GPU arrays, convert to numpy for the result
                    a_v_list = []
                    try:
                        import cupy as cp
                        for x in self._a_v:
                            if isinstance(x, cp.ndarray):
                                a_v_list.append(cp.asnumpy(x))
                            else:
                                a_v_list.append(x)
                    except ImportError:
                        a_v_list = self._a_v
                    a_v = np.stack(a_v_list)
            else:
                a_v = np.array([])
            n_actual = len(z)

        _log.info(f"[SpectralRecorder] finalize: recorded {n_actual} points, shape={a_v.shape}")
        return SimulationResult(
            z=z,
            a_v=a_v,
            a_t=None,
            metadata={"recorder": "SpectralRecorder", "device": self.device},
        )


class FullRecorder:
    """
    Recorder that stores both spectral (a_v) and time (a_t) data.

    Parameters
    ----------
    device : str, optional
        Storage device ("cpu" or "gpu"). Default is "cpu".
    copy_to_host : bool, optional
        Whether to copy arrays to host memory. Default is True.

    """

    def __init__(self, device: str = "cpu", copy_to_host: bool = True):
        self.device = device
        self.copy_to_host = copy_to_host
        self._z = []
        self._a_v = []
        self._a_t = []
        self._grid = None
        self._n_comp = 1

    def initialize(self, n_records: int, state: FieldState) -> None:
        """Initialize recording storage."""
        self._grid = state.grid
        self._n_comp = state.n_comp
        _log.info(f"[{self.__class__.__name__}] initialize: n_records={n_records}, n_comp={state.n_comp}, grid.n={state.grid.n}")
        # Pre-allocate if possible (for CPU)
        if self.device == "cpu" and self.copy_to_host:
            import numpy as np
            shape = (n_records, self._n_comp, self._grid.n)
            self._z = np.zeros(n_records)
            self._a_v = np.zeros(shape, dtype=np.complex128)
            self._a_t = np.zeros(shape, dtype=np.complex128)
            self._idx = 0
            self._pre_allocated = True
        else:
            self._z = []
            self._a_v = []
            self._a_t = []
            self._pre_allocated = False

    def record(
        self,
        z: float,
        state: FieldState,
        ctx: ComputeContext,
    ) -> None:
        """Record both spectral and time fields at current z."""
        a_v = state.a_v_monotonic
        a_t = state.to_time(ctx)  # to_time already returns monotonic order

        if self._pre_allocated:
            self._z[self._idx] = z
            self._a_v[self._idx] = ctx.array.to_host(a_v) if self.copy_to_host else a_v
            self._a_t[self._idx] = ctx.array.to_host(a_t) if self.copy_to_host else a_t
            self._idx += 1
        else:
            if self.copy_to_host:
                z_val = float(z) if not isinstance(z, float) else z
                a_v_host = ctx.array.to_host(a_v)
                a_t_host = ctx.array.to_host(a_t)
                self._z.append(z_val)
                self._a_v.append(a_v_host)
                self._a_t.append(a_t_host)
            else:
                self._z.append(z)
                self._a_v.append(a_v)
                self._a_t.append(a_t)

    def finalize(self) -> SimulationResult:
        """Return recorded results."""
        from pynlo.results import SimulationResult
        import numpy as np

        if self._pre_allocated:
            z = self._z[:self._idx]
            a_v = self._a_v[:self._idx]
            a_t = self._a_t[:self._idx]
            n_actual = self._idx
        else:
            z = np.array(self._z) if len(self._z) > 0 else np.array([])
            if len(self._a_v) > 0:
                # Arrays are already in host format if copy_to_host=True was used
                # Otherwise they're still on device
                if self.copy_to_host:
                    a_v = np.stack(self._a_v)
                    a_t = np.stack(self._a_t)
                else:
                    # For GPU arrays, convert to numpy for the result
                    try:
                        import cupy as cp
                        a_v_list = []
                        a_t_list = []
                        for x in self._a_v:
                            if isinstance(x, cp.ndarray):
                                a_v_list.append(cp.asnumpy(x))
                            else:
                                a_v_list.append(x)
                        for x in self._a_t:
                            if isinstance(x, cp.ndarray):
                                a_t_list.append(cp.asnumpy(x))
                            else:
                                a_t_list.append(x)
                        a_v = np.stack(a_v_list)
                        a_t = np.stack(a_t_list)
                    except ImportError:
                        a_v = np.stack(self._a_v)
                        a_t = np.stack(self._a_t)
            else:
                a_v = np.array([])
                a_t = np.array([])
            n_actual = len(z)

        _log.info(f"[FullRecorder] finalize: recorded {n_actual} points, a_v.shape={a_v.shape}, a_t.shape={a_t.shape}")
        return SimulationResult(
            z=z,
            a_v=a_v,
            a_t=a_t,
            metadata={"recorder": "FullRecorder", "device": self.device},
        )