"""First returns from a time-dependent planar exterior in a uniform magnetic field."""

import math
from dataclasses import dataclass

import numpy as np

from . import _transient_native
from ._constants import ME


@dataclass(frozen=True)
class ExteriorFlight:
    """Motion from an outward crossing to the first exit or the end of the record.

    returned means an inward crossing of the launch plane. reached_top
    means an outward crossing of the upper plane, not escape to infinity.
    If neither is true the electron is still in flight. Displacement is
    relative to the launch point in the body frame. The sum of the two
    electric works is the change in *total* kinetic energy, in eV.
    """

    returned: bool
    reached_top: bool
    flight_time_s: float
    maximum_height_m: float
    displacement_m: np.ndarray
    velocity_mps: np.ndarray
    field_work_ev: float
    convection_work_ev: float


class PlanarExterior:
    """A prescribed field history above a matching plane.

    height_m lists increasing heights starting at the plane. time_s gives
    the increasing edges of the time intervals. potential_v has shape
    (len(time_s)-1, len(height_m)), one perturbation potential per interval,
    linear in height. Only differences within each row enter. The total
    electric field also includes -wind_velocity_mps x magnetic_field_t.

    Each arc uses the exact nonrelativistic Lorentz solution in its slab.
    Refine the heights and times to test the supplied field representation.
    The orbit does not itself change the supplied field.
    """

    def __init__(self, normal, wind_velocity_mps, magnetic_field_t, height_m, time_s,
                 potential_v, *, electron_mass_kg: float = ME):
        n, u, b = (np.array(a, dtype=float) for a in (normal, wind_velocity_mps, magnetic_field_t))
        if (any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in (n, u, b))
                or abs(math.hypot(*n)-1.) > 1.e-12):
            raise ValueError("supply a unit normal and finite Cartesian wind and field vectors")
        if not 0 < electron_mass_kg < math.inf:
            raise ValueError("electron mass must be positive and finite")
        z, t = (np.array(a, dtype=float) for a in (height_m, time_s))
        phi = np.asarray(potential_v, dtype=float)
        if (any(a.ndim != 1 or len(a) < 2 or not np.all(np.isfinite(a))
                or np.any(a[1:] <= a[:-1]) for a in (z, t)) or z[0] < 0.
                or phi.shape != (len(t)-1, len(z)) or not np.all(np.isfinite(phi))):
            raise ValueError("require increasing nonnegative heights, increasing times and one profile per interval")
        self._history = _transient_native.Exterior(n, u, b, z, t, phi, electron_mass_kg)

    def trace_electron(self, velocity_mps, launch_time_s: float, *, end_time_s: float | None = None) -> ExteriorFlight:
        """Launch outward from the lowest height, at any time inside the record."""
        v = np.asarray(velocity_mps, dtype=float)
        if v.shape != (3,):
            raise ValueError("require a Cartesian velocity")
        return ExteriorFlight(*self._history.flight(v, launch_time_s, end_time_s))
