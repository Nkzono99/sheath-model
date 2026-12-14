"""Steady linear response of the magnetized quasineutral exterior of a sphere.

This is a distinct weak-field limit, not a continuation of a nonlinear
Debye layer. A single Maxwellian streams past a convex surface in a
uniform magnetic field. At the *outer* edge of the magnetic transition
use a truncated Gaussian or the escaping part of a surface Maxwellian.
Its normalization follows from regularity of the incoming distribution.
"""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._constants import ME
from ._native import _collect, _Sink, bind, error_ptr, vec
from .geometry import MagneticConnection


@dataclass(frozen=True)
class SphericalResponse:
    """First-order polarization potentials, excluding the motional field.

    The edge is the present footprint, not the material wall. Multiply
    edge_outward_flux_per_density_mps by the wind density to obtain the
    outward guiding-centre number flux per unit surface area there.
    phase_speed_mps is parallel to line.outward in the *wind* frame.
    Each ray starts at one row of source_positions_m. Its signed, weighted
    contribution_v is a potential, not a number of particles. Their sum
    gives potential_v at the observer. The lower speed bound corresponds
    to tangency. The mismatch fractions at the footprint and each ray
    origin integrate |outgoing distribution - wind| over emerging speeds,
    divided by the *full* upstream density. They diagnose the imposed
    perturbation. They do not bound the error of the linearization.
    """

    edge_potential_v: float
    edge_outward_flux_per_density_mps: float
    edge_mismatch_fraction: float
    minimum_phase_speed_mps: float
    phase_speed_mps: np.ndarray
    source_positions_m: np.ndarray
    source_mismatch_fraction: np.ndarray
    contribution_v: np.ndarray

    @property
    def potential_v(self):
        return float(self.contribution_v.sum())


def linear_spherical_response(line: MagneticConnection, electron_temperature_ev: float,
                              outward_temperature_ev: float, *, outward_center_mps: float | None = None,
                              gyro_emission: bool = False,
                              electron_mass_kg: float = ME) -> SphericalResponse:
    """First-order exterior potential of a convecting, connected field line.

    Use trace_magnetic_connection at a point above the inflow side.
    The perpendicular wind must be nonzero. The input temperatures
    describe a single upstream parallel Maxwellian and the *emerging*
    Maxwellian truncated to the outward half in each moving footprint
    frame. By default its center follows each footprint. To specify a
    common center in the body frame, give its signed velocity along
    line.outward (zero for a stationary source). It includes all
    returning and emitted particles. Its temperature need not equal the
    wall temperature. With gyro_emission=True, instead use the shape
    escaping from a body-fixed isotropic thermal emitter through a thin
    monotone retarding sheath, with no reflected solar wind electrons.
    Its normalization still follows from the exterior. The presence of
    such a sheath must be checked separately. Ion density is held fixed.
    Electron gyroradii must be
    small compared with the exterior variation scale, the ion Mach
    number large, and the departure from the undisturbed wind small.
    These physical orderings are not implied by numerical convergence.
    """
    if not isinstance(line, MagneticConnection):
        raise ValueError("require a magnetic connection")
    fn = bind("sm_spherical_response", error_ptr, vec, ct.c_double, ct.c_double,
              ct.POINTER(ct.c_double), ct.c_bool, ct.c_double, _Sink)
    center = None if outward_center_mps is None else ct.c_double(outward_center_mps)
    a = _collect(fn, line._packed(), electron_temperature_ev, outward_temperature_ev, center,
                 gyro_emission, electron_mass_kg)
    return SphericalResponse(*a["edge"], a["speeds"], a["positions"].reshape(-1, 3),
                             a["mismatch"], a["contribution"])
