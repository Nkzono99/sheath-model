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
import math

import numpy as np
from scipy.linalg import expm

from ._constants import EPS0, ME, QE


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


def _propagator(normal, gyro, step):
    # The three blocks are exp(A*h), its average from 0 to h, and
    # integral_0^1 (1-s) exp(A*h*s) ds. A is skew-symmetric. No inverse
    # of A is needed for a tangential or vanishing magnetic field.
    x, y, z = gyro
    a = np.zeros((12, 12))
    a[0, 1:4] = normal
    a[1:4, 0] = -normal
    a[1:4, 1:4] = [[0., -z, y], [z, 0., -x], [-y, x, 0.]]
    a[:4, :4] *= step
    a[:8, 4:] = np.eye(8)
    return np.hsplit(expm(a)[:4], 3)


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
    n, wind, field = (np.asarray(v, dtype=float) for v in (normal, wind_velocity_mps, magnetic_field_t))
    if (any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (n, wind, field))
            or abs(math.hypot(*n) - 1.) > 1.e-12):
        raise ValueError("supply a unit normal and finite Cartesian wind and magnetic field vectors")
    if not all(math.isfinite(a) and a > 0 for a in (electron_mass_kg, density_m3, step_s)):
        raise ValueError("electron mass, density and time step must be positive and finite")
    flux = np.asarray(momentum_flux_excess_pa, dtype=float)
    e = np.asarray(normal_field_v_m, dtype=float)
    if (flux.ndim != 2 or flux.shape[1] != 3 or not len(flux) or e.shape != (len(flux)+1,)
            or e[0] != 0. or not np.all(np.isfinite(flux)) or not np.all(np.isfinite(e))):
        raise ValueError("require N finite momentum flux vectors and N+1 normal fields starting at zero")

    with np.errstate(over="raise", divide="raise", invalid="raise"):
        charge = QE*density_m3
        omega = math.sqrt((charge/EPS0)*(QE/electron_mass_kg))
        if not (0 < omega < math.inf and 0 < omega*step_s < math.inf):
            raise ArithmeticError("plasma frequency or time step out of range")
        gyro = (QE/electron_mass_kg)*field/omega
        dt = omega*step_s
        advance, average, integral = _propagator(n, gyro, dt)
        electric = .25*EPS0*(e[1:]**2+e[:-1]**2)
        stress = (flux-electric[:, None]*n)/charge
        # Integral of n_e-n0 above the plane is eps0*E/e.
        correction = (.5*(e[1:]+e[:-1])/omega)[:, None]*np.cross(gyro, wind)
        impulse = np.zeros((len(flux), 4))
        impulse[:, 1:] = dt*(stress-correction)
        state = np.zeros((len(flux)+1, 4))
        for i, jump in enumerate(impulse @ average.T):
            state[i+1] = advance @ state[i] + jump
        mean = state[:-1] @ average.T + impulse @ integral.T
        magnetic = mean[:, 1:] @ np.cross(n, gyro) - correction @ n
        current = (-EPS0*omega)*mean[:, 1:]
        if not all(np.all(np.isfinite(v)) for v in (state, mean, magnetic, current)):
            raise ArithmeticError("nonfinite voltage response")
    return ColumnVoltage(state[:, 0].copy(), mean[:, 0].copy(), stress @ n, magnetic, current)
