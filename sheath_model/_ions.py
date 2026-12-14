"""Fixed-entry ion fluid transport, including Sana & Mishra (2026)'s pressure term.

The coefficient is pressure_factor * T_i, held constant as in their Eq. (17).
This is a fluid density closure; it does not specify an ion velocity distribution.
"""

import ctypes as ct

import numpy as np

from . import _native


def ion_critical_potential(entry_energy_ev: float, pressure_energy_ev: float = 0.0) -> float:
    """Largest potential [V] on the supersonic root connected to upstream.

    entry_energy_ev = m_i*u_0**2/(2*e); pressure_energy_ev = pressure_factor*T_i.
    The upstream speed must exceed the ion thermal sound speed.
    """
    value = ct.c_double()
    fn = _native.bind("sm_critical", ct.c_double, ct.c_double, ct.POINTER(ct.c_double))
    fn(entry_energy_ev, pressure_energy_ev, ct.byref(value))
    if not np.isfinite(value.value):
        raise ValueError("ion entry energy must be positive and exceed half the pressure energy")
    return value.value


def ion_density_ratio(potential_v, entry_energy_ev: float, pressure_energy_ev: float = 0.0):
    """Return n_i/n_i,infinity, choosing the root continuous from n_i(0)=n_i,infinity.

    In log-density x, energy conservation is
    K*expm1(-2*x) + a*x + phi = 0. The other warm-fluid root is excluded.
    Potentials above the sonic turning point raise ValueError.
    """
    phi = np.asarray(potential_v, dtype=float)
    flat = _native.vector(phi.ravel())
    density = np.empty_like(flat)
    if not flat.size:
        ion_critical_potential(entry_energy_ev, pressure_energy_ev)
    fn = _native.bind("sm_ion_density", ct.c_double, ct.c_double, ct.c_int, _native.vec, _native.vec)
    fn(entry_energy_ev, pressure_energy_ev, flat.size, flat, density)
    if not np.all(np.isfinite(density)):
        raise ValueError("potential blocks the upstream-connected ion flow")
    return density.reshape(phi.shape)[()]
