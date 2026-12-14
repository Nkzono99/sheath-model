"""Magnetic contact, electron orbits and a local sheath in the body frame."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._constants import ME
from ._native import _collect, _Sink, bind, error_ptr, vec, vector
from .branch import MaxwellianElectrons
from .connection import ConnectionSolution


def _xyz(value):
    a = vector(value)
    if a.size != 3:
        raise ValueError("expected a three-dimensional vector")
    return a


@dataclass(frozen=True)
class ElectronProjection:
    """Two incident fluxes per surface area for an undisturbed bi-Maxwellian.

    normal is its exact marginal along the surface normal. The first
    flux counts all inward crossings of a plane in that distribution.
    The second counts inward guiding centres crossing a uniform oblique
    field's footprint. Neither includes reflection or an electric barrier.
    """

    normal: MaxwellianElectrons
    inward_flux_m2_s: float
    guiding_center_flux_m2_s: float


@dataclass(frozen=True)
class BallisticSource:
    """First surface intersection along a backward guiding-centre trajectory."""

    position_m: np.ndarray
    flight_time_s: float


@dataclass(frozen=True)
class MagneticConnection:
    """A straight field line crossing a sphere, convecting with the wind.

    outward is the unit vector along the field towards the observer on
    this side of the sphere, independent of magnetic polarity.
    field_polarity is +1 for B along outward and -1 otherwise.
    The footpoint moves tangentially. parallel_inflow_mps is measured in
    its frame, positive towards the surface. age_s is the time since first
    tangency, infinite for a stationary line in this constant-wind model.
    """

    footpoint_m: np.ndarray
    outward: np.ndarray
    field_polarity: int
    normal: np.ndarray
    distance_m: float
    convection_mps: np.ndarray
    footpoint_velocity_mps: np.ndarray
    normal_inflow_mps: float
    parallel_inflow_mps: float
    age_s: float

    def _packed(self):
        # Match unpack_line in geometry_bindings. Fields may be strided views.
        return np.array([*_xyz(self.footpoint_m), *_xyz(self.outward), self.field_polarity,
                         *_xyz(self.normal), self.distance_m, *_xyz(self.convection_mps),
                         *_xyz(self.footpoint_velocity_mps), self.normal_inflow_mps,
                         self.parallel_inflow_mps, self.age_s], dtype=float)

    def project_electrons(self, density_m3: float, parallel_temperature_ev: float,
                          perpendicular_temperature_ev: float, *, inward_drift_mps: float = 0.,
                          electron_mass_kg: float = ME) -> ElectronProjection:
        """Project a gyrotropic Gaussian at the footpoint.

        inward_drift_mps is relative to the wind, positive along -outward.
        Compare the direct half-space flux with the field-aligned supply
        in the translating footpoint frame. Their mismatch diagnoses the
        limits of a local unmagnetized planar approximation. It supplies
        no prescription for replacing lost electrons.
        """
        fn = bind("sm_project_electrons", error_ptr, vec, *([ct.c_double] * 5), _Sink)
        a = _collect(fn, self._packed(), density_m3, parallel_temperature_ev, perpendicular_temperature_ev,
                     inward_drift_mps, electron_mass_kg)["projection"]
        return ElectronProjection(MaxwellianElectrons(*a[:3]), *a[3:])

    def ballistic_source(self, parallel_velocity_mps: float) -> BallisticSource | None:
        """Backtrace an outward guiding centre in the undisturbed convective field.

        The parallel velocity is in the body frame along outward. The
        transverse velocity is E x B / B^2. A miss returns None. This
        geometric test omits parallel fields, scattering and gyromotion.
        """
        fn = bind("sm_ballistic", error_ptr, vec, ct.c_double, _Sink)
        a = _collect(fn, self._packed(), parallel_velocity_mps).get("source")
        return None if a is None else BallisticSource(a[:3], a[3])


def trace_magnetic_connection(observer_position_m, wind_velocity_mps, magnetic_field_t,
                              body_radius_m: float) -> MagneticConnection | None:
    """Trace the instantaneous line and its previous tangency to a sphere.

    Supply three Cartesian vectors in a common body-centred frame. The
    observer must be on or outside the sphere. A line that misses the body
    or is tangent returns None. A varying or draped field would require a
    different history. Only for a normal field do the normal and parallel
    speeds coincide and directly specify a one-dimensional wind.
    """
    fn = bind("sm_trace_line", error_ptr, vec, vec, vec, ct.c_double, _Sink)
    a = _collect(fn, _xyz(observer_position_m), _xyz(wind_velocity_mps), _xyz(magnetic_field_t),
                 body_radius_m).get("line")
    if a is None:
        return None
    return MagneticConnection(a[:3], a[3:6], int(a[6]), a[7:10], a[10], a[11:14], a[14:17], *a[17:])


@dataclass(frozen=True)
class SheathTransit:
    """One flight from a matching sphere through a local planar sheath.

    The end is the wall or, after reflection, the original height.
    Displacement follows the tracing direction. Velocity at the end
    keeps its physical sign. Time and displacement cover only the layer.
    """

    reaches_wall: bool
    closest_height_m: float
    flight_time_s: float
    displacement_m: np.ndarray
    velocity_mps: np.ndarray


@dataclass(frozen=True)
class ElectronCrossing:
    """First intersection with a sphere. Velocity keeps its physical sign.

    normal_energy_ev can be compared with a local, thin electrostatic
    barrier at the intersection, in the rest frame of the surface.
    """

    position_m: np.ndarray
    velocity_mps: np.ndarray
    flight_time_s: float
    normal_energy_ev: float

    def through_sheath(self, profile: ConnectionSolution, height_m: float) -> SheathTransit:
        """Continue a first encounter inward in a frozen mean potential.

        The sphere used in trace_electron_orbit must be at height_m above
        the wall. Use a profile appropriate to the actual encounter point.
        Keep tangential velocity constant and integrate each linear segment
        exactly. Ignore curvature, gyromotion and tangential forces within
        the layer. Check the displacement and flight time against these
        assumptions. A positive physical normal velocity means backtracing.
        """
        z, phi = vector(profile.z_m), vector(profile.potential_v)
        if not z.size or z.size != phi.size:
            raise ValueError("expected a solved column with matching heights and potentials")
        fn = bind("sm_transit", error_ptr, vec, vec, ct.c_double, ct.c_int, vec, vec, ct.c_double, _Sink)
        a = _collect(fn, _xyz(self.position_m), _xyz(self.velocity_mps), self.normal_energy_ev,
                     z.size, z, phi, height_m)["transit"]
        return SheathTransit(bool(a[0]), a[1], a[2], a[3:6], a[6:])


def trace_electron_orbit(position_m, velocity_mps, wind_velocity_mps, magnetic_field_t,
                         body_radius_m: float, *, backward: bool = True,
                         electron_mass_kg: float = ME) -> ElectronCrossing | None:
    """Trace an electron in constant B and E = -wind x B to a sphere.

    Supply position and physical velocity in the body frame. By default
    trace back to a possible source. With backward=False, trace forward
    e.g. from an emitting surface to its next encounter. A departure
    from the sphere is not counted. Return None on a miss. This geometric
    control omits plasma polarization, a sheath and scattering.
    """
    fn = bind("sm_trace_orbit", error_ptr, vec, vec, vec, vec, ct.c_double, ct.c_bool, ct.c_double, _Sink)
    a = _collect(fn, _xyz(position_m), _xyz(velocity_mps), _xyz(wind_velocity_mps), _xyz(magnetic_field_t),
                 body_radius_m, backward, electron_mass_kg).get("hit")
    return None if a is None else ElectronCrossing(a[:3], a[3:6], a[6], a[7])
