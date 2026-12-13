"""Magnetic contact, electron orbits and a local sheath in the body frame."""

from dataclasses import dataclass
import math

import numpy as np

from ._constants import ME, QE
from .branch import MaxwellianElectrons
from .connection import ConnectionSolution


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
        if not (math.isfinite(perpendicular_temperature_ev) and perpendicular_temperature_ev > 0
                and math.isfinite(electron_mass_kg) and electron_mass_kg > 0):
            raise ValueError("require positive finite perpendicular temperature and mass")
        cosine = min(1., float(self.normal @ self.outward))
        parallel = MaxwellianElectrons(density_m3, parallel_temperature_ev,
                                       self.parallel_inflow_mps + inward_drift_mps)
        temperature = cosine**2 * parallel_temperature_ev + (1 - cosine**2) * perpendicular_temperature_ev
        normal = MaxwellianElectrons(density_m3, temperature, self.normal_inflow_mps + inward_drift_mps * cosine)
        unit = math.sqrt(2 * QE / electron_mass_kg)
        return ElectronProjection(normal, normal.inward_flux(0., unit), cosine * parallel.inward_flux(0., unit))

    def ballistic_source(self, parallel_velocity_mps: float) -> BallisticSource | None:
        """Backtrace an outward guiding centre in the undisturbed convective field.

        The parallel velocity is in the body frame along outward. The
        transverse velocity is E x B / B^2. A miss returns None. This
        geometric test omits parallel fields, scattering and gyromotion.
        """
        if not math.isfinite(parallel_velocity_mps) or parallel_velocity_mps <= 0:
            raise ValueError("require a positive finite outward parallel velocity")
        velocity = self.convection_mps + parallel_velocity_mps * self.outward
        observer = self.footpoint_m + self.distance_m * self.outward
        # Solve |r - v*t|^2 = R^2 using the smaller root, also near the surface.
        height2 = self.distance_m * (self.distance_m + 2 * (self.footpoint_m @ self.outward))
        rv = observer @ velocity
        discriminant = rv**2 - (velocity @ velocity) * height2
        if rv <= 0 or discriminant <= 0:
            return None
        time = float(height2 / (rv + math.sqrt(discriminant)))
        return BallisticSource(observer - time * velocity, time)


def trace_magnetic_connection(observer_position_m, wind_velocity_mps, magnetic_field_t,
                              body_radius_m: float) -> MagneticConnection | None:
    """Trace the instantaneous line and its previous tangency to a sphere.

    Supply three Cartesian vectors in a common body-centred frame. The
    observer must be on or outside the sphere. A line that misses the body
    or is tangent returns None. A varying or draped field would require a
    different history. Only for a normal field do the normal and parallel
    speeds coincide and directly specify a one-dimensional wind.
    """
    r, wind, b = (np.asarray(v, dtype=float) for v in
                  (observer_position_m, wind_velocity_mps, magnetic_field_t))
    if any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (r, wind, b)):
        raise ValueError("require finite three-dimensional vectors")
    radius = body_radius_m
    size = np.linalg.norm(r)
    if not math.isfinite(radius) or radius <= 0 or size < radius * (1 - 8 * np.finfo(float).eps):
        raise ValueError("require a positive radius and an observer outside or on the body")
    strength = np.linalg.norm(b)
    if not 0 < strength < math.inf:
        raise ValueError("a magnetic direction is required")
    b = b / strength
    polarity = -1 if r @ b < 0 else 1
    b *= polarity
    rho = r - (r @ b) * b
    half2 = radius**2 - rho @ rho
    if half2 <= 0:
        return None
    half = math.sqrt(half2)
    foot = rho + half * b
    normal = foot / radius
    distance = max(0., float(r @ b - half))
    convection = wind - (wind @ b) * b
    speed = np.linalg.norm(convection)
    age = math.inf
    if speed > 8 * np.finfo(float).eps * np.linalg.norm(wind):
        # |rho - convection*age| = radius at first contact.
        a = rho @ convection / speed
        root = math.sqrt(a**2 + half2)
        age = (a + root if a >= 0 else half2 / (root - a)) / speed
    inward = float(-wind @ normal)
    parallel = inward * radius / half
    return MagneticConnection(foot, b, polarity, normal, distance, convection, wind + parallel * b,
                              inward, parallel, float(age))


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
        local = profile.barriers_at(height_m, -1).height_potential_v
        radius = np.linalg.norm(self.position_m)
        if not (0 <= height_m < radius and math.isfinite(radius)
                and 0 < self.normal_energy_ev < math.inf):
            raise ValueError("require a crossing at positive normal energy above a positive wall radius")
        normal = self.position_m / radius
        vn = self.velocity_mps @ normal
        if not (0 < abs(vn) < math.inf and np.all(np.isfinite(self.velocity_mps))):
            raise ValueError("require a nontangential crossing")
        tangent = self.velocity_mps - vn * normal
        speed = abs(vn)
        time = 0.
        z, energy = height_m, self.normal_energy_ev
        for j in range(np.searchsorted(profile.z_m, height_m) - 1, -1, -1):
            target = profile.z_m[j]
            delta = profile.potential_v[j] - local
            end = self.normal_energy_ev + delta
            # At a barrier maximum in potential energy the flight can
            # be singular. A rounded sign cannot decide transmission.
            tol = 32 * np.finfo(float).eps * (self.normal_energy_ev + abs(local) + abs(delta))
            if abs(end) <= tol and (j == 0 or profile.potential_v[j-1] >= profile.potential_v[j]):
                raise ArithmeticError("Normal energy is indistinguishable from the barrier")
            if end <= 0.:
                path = (z - target) * energy / (energy - end)
                time = 2 * (time + 2 * path / speed)
                drift = -math.copysign(time, vn) * tangent
                return SheathTransit(False, z - path, time, drift, tangent - vn * normal)
            new_speed = abs(vn) * math.sqrt(end / self.normal_energy_ev)
            time += 2 * (z - target) / (speed + new_speed)
            z, speed, energy = target, new_speed, end
        displacement = -math.copysign(time, vn) * tangent - height_m * normal
        return SheathTransit(True, 0., time, displacement, tangent + math.copysign(speed, vn) * normal)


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
    r, v, wind, field = (np.asarray(a, dtype=float) for a in
                         (position_m, velocity_mps, wind_velocity_mps, magnetic_field_t))
    if any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in (r, v, wind, field)):
        raise ValueError("require finite three-dimensional vectors")
    radius, mass = body_radius_m, electron_mass_kg
    size = np.linalg.norm(r)
    if (not math.isfinite(radius) or radius <= 0 or size < radius * (1 - 8 * np.finfo(float).eps)
            or not math.isfinite(mass) or mass <= 0):
        raise ValueError("require positive radius and mass and a start on or outside the body")
    sign = -1. if backward else 1.

    def crossing(x, velocity, time):
        normal = float(x @ velocity) / radius
        return ElectronCrossing(x, velocity, float(time), mass * normal**2 / (2 * QE))

    strength = np.linalg.norm(field)
    if strength > 0:
        b = field / strength
        gyration = (v - wind) - ((v - wind) @ b) * b
        speed = np.linalg.norm(gyration)
    else:
        speed = 0.
    if speed <= 8 * np.finfo(float).eps * np.linalg.norm(v - wind):
        # Straight flight, also the zero-field limit.
        height2 = max(0., (size - radius) * (size + radius))
        inward = -sign * (r @ v)
        disc = inward**2 - (v @ v) * height2
        if inward <= 0 or disc <= 0:
            return None
        time = height2 / (inward + math.sqrt(disc))
        return crossing(r + sign * time * v, v, time)

    omega = QE * strength / mass
    turn = np.cross(b, gyration)
    drift = v - gyration
    bulk = np.linalg.norm(drift)
    rho = speed / omega
    acceleration = omega * speed
    # The centre translates uniformly. Once it has travelled farther
    # than this bound the entire orbit is beyond the body. For a fixed
    # centre a single revolution suffices.
    end = (size + radius + 2*rho) / bulk if bulk > 0 else 2*math.pi / omega
    time = 0.
    tol = 1.e-12 * radius
    for _ in range(4096):
        phase = sign * omega * time
        sine, versine = math.sin(phase), 2 * math.sin(.5 * phase)**2
        x = r + sign * time * drift + (sine * gyration + versine * turn) / omega
        velocity = v - versine * gyration + sine * turn
        length = np.linalg.norm(x)
        height = length - radius
        radial = sign * (x @ velocity) / length
        if height <= tol and radial < 0:
            return crossing(x, velocity, time)
        # The radial acceleration is at least -|a|. The first positive
        # root of height + radial*t - |a|*t^2/2 bounds a safe jump.
        gap = max(height, 0.)
        root = math.sqrt(radial**2 + 2 * acceleration * gap)
        step = (root + radial) / acceleration if radial >= 0 else 2 * gap / (root - radial)
        # At any gyro phase the nearest possible point on the circle
        # is also a lower bound. Its distance changes at most at |drift|.
        centre = r + turn / omega + sign * time * drift
        along = centre @ b
        clearance = math.hypot(along, np.linalg.norm(centre - along*b) - rho) - radius
        margin = tol + 32 * np.finfo(float).eps * (size + rho + bulk * time)
        if clearance > margin:
            if bulk == 0:
                return None
            step = max(step, (clearance - margin) / bulk)
        if time + step <= time:
            raise ArithmeticError("unresolved grazing electron orbit")
        time += step
        if time > end:
            return None
    raise ArithmeticError("electron orbit did not resolve a crossing or escape")
