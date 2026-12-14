"""Escape from a locally planar emitter through a uniform oblique magnetic field.

The footpoint frame has zero motional electric field. The wall Maxwellian
is at rest in the body frame, not in that moving frame. The outgoing
distribution weights only launches which never recross the plane.
"""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._constants import ME
from ._native import _collect, _Sink, bind, error_ptr, vec, vector
from .branch import MaxwellianEmission
from .geometry import MagneticConnection


@dataclass(frozen=True)
class GyroEscape:
    """Emission split into three number fluxes per area of the material surface.

    outward_vdf_s_m4 is the escaping gyro-averaged density per parallel
    velocity at the requested speeds in the moving footpoint frame.
    Integrate with the projected speed u * (outward . normal) to recover
    outward_flux_m2_s. Magnetic returns have already crossed the barrier.
    """

    outward_vdf_s_m4: np.ndarray
    outward_flux_m2_s: float
    magnetic_return_flux_m2_s: float
    barrier_return_flux_m2_s: float


def maxwellian_gyro_escape(line: MagneticConnection, emission: MaxwellianEmission, parallel_speed_mps, *,
                            potential_drop_v: float = 0., electron_mass_kg: float = ME) -> GyroEscape:
    """Follow escaping electrons from a Maxwellian emitter at rest on the body.

    parallel_speed_mps is a vector of nonnegative speeds along line.outward
    relative to the moving footpoint. At zero return the limit from above.
    potential_drop_v is the nonnegative wall minus outer voltage of a thin,
    monotone, retarding sheath. Ignore gyration inside it and assume an
    absorbing return, uniform B and only the motional electric field outside.
    The gyroradius must be small compared with macroscopic variation scales.
    This local escape test does not solve for charge or floating potential.
    """
    if not isinstance(line, MagneticConnection) or not isinstance(emission, MaxwellianEmission):
        raise ValueError("require a magnetic connection and Maxwellian emission")
    speed = vector(parallel_speed_mps)
    fn = bind("sm_gyro_escape", error_ptr, vec, ct.c_double, ct.c_double, ct.c_int, vec,
              ct.c_double, ct.c_double, _Sink)
    a = _collect(fn, line._packed(), emission.flux_m2_s, emission.temperature_ev, speed.size, speed,
                 potential_drop_v, electron_mass_kg)
    return GyroEscape(a["vdf"], *a["flux"])
