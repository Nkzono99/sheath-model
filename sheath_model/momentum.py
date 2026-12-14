"""Voltage from local electron momentum transport in a magnetized planar column.

The ions supply a uniform, constant density and current. Integrate the
electron momentum equation and Gauss's law from the measurement plane to
undisturbed wind. With tau = omega_pe*t, b = e*B/(m*omega_pe), and P the
integrated excess electron number flux times e/(eps0*omega_pe), in volts,

    dPhi/dtau = normal . P
    dP/dtau   = F - normal * Phi + b x P.

F contains the local momentum flux excess, electric stress and the
motional field correction. Only the initial state is set to zero.
"""
from dataclasses import dataclass
import ctypes as ct

import numpy as np

from . import _native
from ._constants import ME


@dataclass(frozen=True)
class ColumnVoltage:
    """Voltage [V] at N+1 times and its mean and contributions on N intervals.

    The interval mean equals normal_stress_v + magnetic_v + inertia_v.
    Inertia includes the nonstationary change in normal momentum.
    integrated_current_a_m is the interval mean of the total particle
    current density integrated from the plane out to the wind [A/m].
    Its normal component is -eps0 times the mean voltage time derivative.
    """

    potential_v: np.ndarray
    mean_potential_v: np.ndarray
    normal_stress_v: np.ndarray
    magnetic_v: np.ndarray
    integrated_current_a_m: np.ndarray

    @property
    def inertia_v(self) -> np.ndarray:
        return self.mean_potential_v - self.normal_stress_v - self.magnetic_v


def reconstruct_column_voltage(normal, wind_velocity_mps, magnetic_field_t, density_m3: float, step_s: float,
                               momentum_flux_excess_pa, normal_field_v_m, *, electron_mass_kg: float = ME) -> ColumnVoltage:
    """Reconstruct the voltage at a fixed plane relative to the wind.

    All vectors are Cartesian in the body frame. normal is an outward unit
    vector. Supply a uniform wind velocity U, constant B, electron density
    of the undisturbed wind and a uniform time step. Initial plasma is
    neutral, current free and undisturbed. Ions maintain constant density
    and velocity. The only electric field besides -U x B is the normal
    electrostatic perturbation. No collisions or transverse gradients.

    momentum_flux_excess_pa has shape (N,3), one interval mean of

        m_e integral v (v . normal) [f_local(v) - f_wind(v)] d^3v

    in Pa. Include both signs of the normal velocity and all origins.
    Use velocities in the body frame, not central moments. normal_field_v_m
    gives the normal perturbation at N+1 interval endpoints starting at
    zero. Use trapezoidal means of E and E^2 and propagate the mean forcing
    on each interval exactly. Refine step_s to test the input sampling.
    The identity does not establish the existence of a distribution or
    a sheath supplying these data.
    """
    axes = [_native.vector(v) for v in (normal, wind_velocity_mps, magnetic_field_t)]
    if any(v.size != 3 for v in axes):
        raise ValueError("supply Cartesian vectors with three components")
    flux = np.asarray(momentum_flux_excess_pa, dtype=float)
    electric = _native.vector(normal_field_v_m)
    n = electric.size - 1
    if n < 1 or flux.shape != (n, 3):
        raise ValueError("require N momentum flux vectors and N+1 normal fields")
    result = ColumnVoltage(np.empty(n+1), np.empty(n), np.empty(n), np.empty(n), np.empty((n, 3)))
    v, d = _native.vec, ct.c_double
    fn = _native.bind("sm_column", _native.error_ptr, v, v, v, d, d, ct.c_int, v, v, d, v, v, v, v, v)
    error = _native._Error()
    fn(ct.byref(error), *axes, density_m3, step_s, n, _native.vector(flux.ravel()), electric, electron_mass_kg,
       result.potential_v, result.mean_potential_v, result.normal_stress_v, result.magnetic_v,
       result.integrated_current_a_m.ravel())
    error.check()
    return result
