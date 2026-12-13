"""Floating, plane-parallel sheath with an oblique field and three velocities.

A local high-Mach-number limit: ions stream at fixed density and velocity.
The normal field follows charge, the imposed fields are B and -U x B.
No outer electron source, returning probability or replacement is specified.
"""

from dataclasses import dataclass, field
import math
from numbers import Integral

import numpy as np

from ._characteristics import advance, emitted_samples, inject, move, volume_field, wind_samples
from ._constants import EPS0, ME, QE
from .branch import MaxwellianEmission, _check_spectrum


def _vector(a):
    v = np.asarray(a, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("expected a finite Cartesian vector")
    return v


def _unit(v):
    v = _vector(v)
    size = math.hypot(*v)
    if not 0 < size < math.inf:
        raise ValueError("a nonzero direction is required")
    return v/size


@dataclass(frozen=True)
class GyrotropicElectrons:
    """Drifting bi-Maxwellian. Positive drifts follow the axis in the wind frame."""

    density_m3: float
    parallel_temperature_ev: float
    perpendicular_temperature_ev: float
    parallel_drift_mps: float = 0.

    def __post_init__(self):
        if not (0 < self.density_m3 < math.inf and 0 < self.parallel_temperature_ev < math.inf
                and 0 < self.perpendicular_temperature_ev < math.inf and math.isfinite(self.parallel_drift_mps)):
            raise ValueError("require positive densities and temperatures and finite drifts")


@dataclass(frozen=True)
class GyrotropicWind:
    """Neutral, current-free plasma. Velocity is in the body frame.

    Electrons and singly charged ions have the same total density and
    bulk velocity. The axis also specifies the symmetry of the initial
    electron distribution in the control calculation with zero field.
    """

    velocity_mps: tuple[float, float, float]
    axis: tuple[float, float, float]
    electrons: tuple[GyrotropicElectrons, ...]

    def __post_init__(self):
        object.__setattr__(self, "axis", tuple(_unit(self.axis)))
        object.__setattr__(self, "velocity_mps", tuple(_vector(self.velocity_mps)))
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not all(isinstance(e, GyrotropicElectrons) for e in self.electrons):
            raise ValueError("require at least one gyrotropic component")
        flux = [e.density_m3*e.parallel_drift_mps for e in self.electrons]
        if not all(map(math.isfinite, flux)) or abs(sum(flux)) > 1.e-10*max(1., sum(map(abs, flux))):
            raise ValueError("the density-weighted mean drift relative to the wind must vanish")


@dataclass(frozen=True)
class LambertianSpectrum:
    """Outward hemispheric number flux in *total* energy bins.

    Constant phase-space density in each shell. Use lambertian_emission
    for a projection on normal kinetic energy in a one-velocity model.
    """

    total_energy_edges_ev: tuple[float, ...]
    bin_flux_m2_s: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "total_energy_edges_ev", tuple(self.total_energy_edges_ev))
        object.__setattr__(self, "bin_flux_m2_s", tuple(self.bin_flux_m2_s))
        _check_spectrum(self.total_energy_edges_ev, self.bin_flux_m2_s)


@dataclass(frozen=True)
class MagnetizedOptions:
    """Quadrature and propagation controls in local plasma units.

    Spatial unit v0/omega_pe with v0 = sqrt(e T_parallel,core / m_e)
    using the densest component. The voltage reference averages the
    outer fifth of the reported interval. Increase reference_speed
    (units of v0) and guard_sigma (thermal widths) independently to
    check contamination by escaping electrons and the incoming cutoff.
    """

    cells_per_debye: int = 8
    samples_per_cell: int = 64
    max_step_omega_pe_t: float = 0.0625
    average_fraction: float = 0.4
    reference_speed: float = 5.
    guard_sigma: float = 5.5
    sequence: int = 1

    def __post_init__(self):
        for value in (self.cells_per_debye, self.samples_per_cell, self.sequence):
            if not isinstance(value, Integral) or not 1 <= value <= 2147483647:
                raise ValueError("resolution and sequence must be positive integers")
        if not (0 < self.max_step_omega_pe_t <= 1 and 0 <= self.average_fraction <= 1
                and 0 < self.reference_speed < math.inf and 0 < self.guard_sigma < math.inf):
            raise ValueError("invalid magnetized integration controls")


@dataclass(frozen=True)
class ReturnResponse:
    """First return of electrons emitted at the wall and crossing the monitor outward.

    Fluences are numbers per unit area. The kernel is normalized to all
    first departures in the selected interval. Mean delay and RMS lateral
    distance refer only to observed returns and are zero for an empty
    return group. Lost fluence counts trajectories cut off before a first
    return during follow-up. It is not identified with escape to infinity.
    """

    outgoing_m2: float
    returned_m2: float
    reabsorbed_m2: float
    lost_m2: float
    kernel: complex
    mean_delay_s: float
    rms_displacement_m: float


@dataclass(frozen=True)
class MagnetizedSolution:
    """Finite-age 1D3V result. E and potential exclude the uniform convection field.

    potential_v integrates the face field given by Gauss's law.
    force_potential_v integrates the linear field used to accelerate
    the characteristics. Both use the same convention at the far end.
    Their difference diagnoses the spatial discretization near steep
    charge layers. Voltage, field and densities are time averaged. Charge and the
    integrated wall fluxes extend to the final instant. The reference
    spread is the RMS voltage variation within the outer reference band,
    not an error bound. The high-Mach approximation neglects ion slowing,
    transverse electromagnetic perturbations and lateral gradients.
    """

    end_time_s: float
    mean_time_s: float
    plasma_frequency_rad_s: float
    reference_length_m: float
    monitor_height_m: float
    height_m: np.ndarray
    potential_v: np.ndarray
    force_potential_v: np.ndarray
    field_v_m: np.ndarray
    wind_density_m3: np.ndarray
    emitted_density_m3: np.ndarray
    surface_charge_c_m2: float
    ion_inflow_m2: float
    emitted_m2: float
    wind_absorbed_m2: float
    reabsorbed_m2: float
    reference_rms_v: float
    reference_emitted_fraction: float
    _axes: np.ndarray = field(repr=False)
    _events: np.ndarray = field(repr=False)
    _fluence: float = field(repr=False)

    def return_response(self, start_s, stop_s, delay_s, *, wavevector_rad_m=(0., 0., 0.),
                        angular_frequency_rad_s=0.) -> ReturnResponse:
        """First outward passages in [start, stop), each followed for delay_s.

        Each return contributes exp(i omega delay - i k · displacement).
        k is tangential. This diagnoses transport through the computed
        planar field, without feedback from a transverse perturbation.
        """
        k = _vector(wavevector_rad_m)
        if abs(self._axes[0] @ k) > 1.e-10*math.hypot(*k):
            raise ValueError("the wavevector must be tangent to the surface")
        if not (math.isfinite(angular_frequency_rad_s) and 0 <= start_s < stop_s
                and 0 <= delay_s and stop_s + delay_s <= self.end_time_s*(1 + 1.e-12)):
            raise ValueError("require a nonempty interval and complete follow-up by end_time_s")
        t, back, absorbed, lost, y, z = self._events
        group = (t >= start_s) & (t < stop_s)
        count = np.count_nonzero(group)
        if count == 0:
            raise ValueError("no first outward passages in the selected window")
        returned = group & (back >= 0) & (back <= t+delay_s)
        wall = group & (absorbed >= 0) & (absorbed <= t+delay_s)
        cut = group & (lost >= 0) & (lost <= t+delay_s) & ~returned
        ky, kz = self._axes[1:] @ k
        dt = back[returned]-t[returned]
        displacement_sq = y[returned]**2+z[returned]**2
        phase = angular_frequency_rad_s*dt - ky*y[returned] - kz*z[returned]
        scale = self._fluence
        return ReturnResponse(count*scale, len(dt)*scale, np.count_nonzero(wall)*scale, np.count_nonzero(cut)*scale,
                              np.exp(1j*phase).sum()/count, float(np.mean(dt)) if len(dt) else 0.,
                              math.sqrt(np.mean(displacement_sq)) if len(dt) else 0.)



def _orientation(wind, normal):
    n = _unit(normal)
    b = np.asarray(wind.axis)
    tangent = b - n*(n @ b)
    if np.linalg.norm(tangent) < 1.e-12:
        # Use a deterministic frame for the exactly parallel limit too.
        ref = np.eye(3)[np.argmin(np.abs(n))]
        tangent = ref - n*(ref @ n)
    t = _unit(tangent)
    axes = np.stack([n, t, np.cross(n, t)])
    c, s = np.clip(axes[:2] @ b, -1., 1.)
    return axes, c, s


def _source(emission, temp):
    if isinstance(emission, MaxwellianEmission):
        return emission.flux_m2_s, emission.temperature_ev/temp, None
    if not isinstance(emission, LambertianSpectrum):
        raise ValueError("specify a half Maxwellian or a Lambertian total energy spectrum")
    cumulative = np.cumsum(emission.bin_flux_m2_s, dtype=float)
    if not math.isfinite(cumulative[-1]):
        raise ValueError("nonfinite total flux")
    if cumulative[-1] == 0:
        return 0., 0., None
    return cumulative[-1], 0., (np.asarray(emission.total_energy_edges_ev)/temp, cumulative/cumulative[-1])


def solve_magnetized_connection(wind: GyrotropicWind, emission: MaxwellianEmission | LambertianSpectrum,
                                normal, axial_field_t: float, *, end_omega_pe_t: float, monitor_height_m: float,
                                options: MagnetizedOptions = MagnetizedOptions()) -> MagnetizedSolution:
    """Evolve a neutral wind after contact with a floating, emitting plane.

    B = axial_field_t * unit(wind.axis). Reversing the sign reverses
    the field but keeps the supplied distribution fixed. normal points
    away from the wall. The constant ion flux is -n0 U · normal.
    end_omega_pe_t is the elapsed time in inverse electron plasma frequencies.
    monitor_height_m records the first outward and return crossings of
    *wall-origin* electrons. It imposes no boundary condition.

    This is a finite quadrature, with both discrete noise and a finite
    spatial cutoff. Check the reference band, increase the quadrature
    order and vary the digital shift before interpreting small voltages.
    """
    if not isinstance(wind, GyrotropicWind) or not isinstance(options, MagnetizedOptions):
        raise ValueError("require a GyrotropicWind and MagnetizedOptions")
    if not (math.isfinite(axial_field_t) and 0 < end_omega_pe_t < math.inf and 0 < monitor_height_m < math.inf):
        raise ValueError("require a finite field and positive finite age and monitor height")
    axes, c, s = _orientation(wind, normal)
    raw = np.array([(e.density_m3, e.parallel_temperature_ev, e.perpendicular_temperature_ev,
                     e.parallel_drift_mps) for e in wind.electrons], dtype=float)
    density = float(np.sum(raw[:, 0]))
    temp = raw[raw[:, 0].argmax(), 1]
    v0 = math.sqrt(QE*temp/ME)
    wp = math.sqrt(density*QE**2/(ME*EPS0))
    if not (0 < v0 < math.inf and 0 < wp < math.inf):
        raise ValueError("wind outside representable scales")
    length = v0/wp
    velocity = (axes @ wind.velocity_mps)/v0
    if not velocity[0] < 0:
        raise ValueError("require wind incident on the plane")
    rotation = (QE*axial_field_t/(ME*wp), c, s)
    components = raw / [density, temp, temp, v0]
    flux, ratio, shells = _source(emission, temp)
    grid = int(options.cells_per_debye)
    per_cell = int(options.samples_per_cell)
    h = 1./grid
    scale = grid*per_cell
    rate = flux/(density*v0)*scale
    height = monitor_height_m/length*grid
    age = float(end_omega_pe_t)
    # The far truncation retreats faster than the relevant incoming tail.
    # Extending the guard and extending the voltage reference are different tests.
    thermal = np.sqrt(c*c*components[:, 1] + s*s*components[:, 2])
    guard = np.max(abs(velocity[0]+c*components[:, 3]) + options.guard_sigma*thermal)
    outer = max((20+options.reference_speed*age)*grid, (height+4*grid)/.8)
    steps = age*max(1./options.max_step_omega_pe_t, abs(rotation[0])*8)
    if (not all(map(math.isfinite, (steps, rate, outer, guard, ratio))) or
            not max(steps, age*rate, (outer + guard*age*grid + 2)*per_cell) < 2147483647):
        raise ValueError("requested integration exceeds index range")
    steps = max(1, math.ceil(steps))
    dt = age/steps
    last = math.ceil(outer)
    initial = (last+math.ceil(guard*age*grid))*per_cell
    total = int(age*rate+0.5)
    wind_pop = ((np.arange(initial)+.5)/per_cell, wind_samples(initial, int(options.sequence), components, c, s), None)
    wind_pop = (wind_pop[0], advance(wind_pop[1], -0.5*dt, 0., *rotation), None)
    wall_pop = (np.empty(0), np.empty((3, 0)), np.empty(0, dtype=np.intp))
    launch = emitted_samples(total, int(options.sequence), ratio, shells)
    events = np.zeros((6, total))
    events[:4] = -1.
    surface = 0.
    field_nodes = np.zeros(initial//per_cell+1)
    outgoing = absorbed = returned = 0
    profile = np.zeros((5, last+1))
    reference = slice(last*4//5, last+1)
    time_sum = norm = far_m2 = 0.
    duration = options.average_fraction*age

    for j in range(1, steps+1):
        time = j*dt if j < steps else age
        cells = last + math.ceil(guard*(age-time)*grid)
        args = (cells, time, dt, grid, velocity, rotation, height, events)
        wind_pop, loss = move(wind_pop, field_nodes, *args)
        absorbed += loss
        wall_pop, loss = move(wall_pop, field_nodes, *args)
        returned += loss
        count = int(time*rate+0.5)
        wall_pop, loss = inject(wall_pop, launch, outgoing, count, rate, surface, *args)
        returned += loss
        outgoing = count
        surface = (outgoing - absorbed - returned)/scale - time*velocity[0]
        x = np.concatenate([wind_pop[0], wall_pop[0]])
        field_nodes, faces, counts = volume_field(x, cells, per_cell, h, surface)
        if duration <= dt:
            weight = float(j == steps)
        elif 0 < age-time < duration:
            weight = math.sin(math.pi*(age-time)/duration)**2
        else:
            continue
        if weight:
            # The face integral gives the voltage of each node relative to the wall.
            potential = np.r_[0., -h*np.cumsum(faces[:last])]
            potential -= np.mean(potential[reference])
            far_m2 += weight*np.mean(potential[reference]**2)
            profile[0] += weight*potential
            # The work of the interpolated field differs from the
            # face integral by -h Q_i/4 plus a gauge constant.
            node = field_nodes[:last+1]
            force = np.r_[0., -.5*h*np.cumsum(node[:-1]+node[1:])]
            profile[4] += weight*(force-np.mean(force[reference]))
            profile[1] += weight*field_nodes[:last+1]
            profile[1, 0] += weight*(surface - field_nodes[0])
            profile[2] += weight*counts[:last+1]/per_cell
            w = wall_pop[0]
            i = w.astype(np.intp)
            wall = (np.bincount(i, 1-(w-i), minlength=last+1)[:last+1]
                    + np.bincount(i+1, w-i, minlength=last+1)[:last+1])
            profile[3] += weight*wall/per_cell
            if cells == last:
                profile[2, last] += weight*counts[last]/per_cell
                profile[3, last] += weight*wall[last]/per_cell
            norm += weight
            time_sum += weight*time

    if not norm > 0 or not np.all(np.isfinite(profile)):
        raise ArithmeticError("invalid magnetized time average")
    profile /= norm
    profile[2] = np.maximum(0., profile[2]-profile[3])
    profile[2:4, 0] *= 2
    events[:4] /= wp
    events[4:] *= length
    fluence = density*length/scale
    return MagnetizedSolution(age/wp, time_sum/(norm*wp), wp, length, monitor_height_m,
                              np.arange(last+1)*(h*length), temp*profile[0], temp*profile[4],
                              temp/length*profile[1],
                              density*profile[2], density*profile[3], QE*density*length*surface,
                              -velocity[0]*age*density*length, outgoing*fluence, absorbed*fluence, returned*fluence,
                              temp*math.sqrt(far_m2/norm), float(np.mean(profile[3, reference])), axes, events, fluence)
