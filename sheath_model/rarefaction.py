"""Negative wall in a wind whose normal speed is below the ion sound speed.

A wall that absorbs both species meets a uniform plasma at t = 0. Where the
ions approach slower than sound, or recede, the wall launches a quasineutral
rarefaction wave into the plasma. The wave depends on height / elapsed time
alone and ends at the sheath edge, where the ions reach the local sound
speed. The Debye sheath below it carries the ion flux to the wall, and the
wall floats where the electron flux equals the ion flux plus the emitted
flux.

Electrons are at rest along the normal: each Maxwellian of the wind enters
the wave from above, is reflected by the falling potential or absorbed by
the wall. The potential rises monotonically from the wall, so every emitted
electron leaves through the sheath and the wave. The wind densities are
scaled by one factor so that the plasma above the wave is neutral at 0 V
with the emitted electrons in it. Ions are the fluid of the other models,
with the pressure coefficient pressure_factor * T_i held constant.
"""

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfcx, roots_legendre

from ._constants import EPS0, ME, MP, QE
from ._ions import ion_density_ratio
from .branch import MaxwellianElectrons, MaxwellianEmission


@dataclass(frozen=True)
class RarefactionWind:
    """Plasma above an absorbing wall. The ion density is the sum of the electron densities.

    ion_speed_mps is the normal speed of the unperturbed ions, positive toward
    the wall and negative where the wall faces away from the flow. The electron
    components must have no drift: their thermal speed is taken to be large
    compared with the normal flow speed.
    """

    electrons: tuple[MaxwellianElectrons, ...]
    ion_speed_mps: float
    ion_temperature_ev: float = 0.0
    ion_pressure_factor: float = 1.0
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME

    def __post_init__(self):
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not all(
                isinstance(c, MaxwellianElectrons) and c.drift_mps == 0 for c in self.electrons):
            raise ValueError("the rarefaction wind requires Maxwellian electron components without drift")
        values = (self.ion_speed_mps, self.ion_temperature_ev, self.ion_pressure_factor,
                  self.ion_mass_kg, self.electron_mass_kg)
        if (not all(map(math.isfinite, values)) or self.ion_temperature_ev < 0
                or min(self.ion_pressure_factor, self.ion_mass_kg, self.electron_mass_kg) <= 0):
            raise ValueError("require a finite ion speed, a nonnegative ion temperature and positive factor and masses")

    @property
    def ion_density_m3(self):
        return sum(c.density_m3 for c in self.electrons)

    @property
    def ion_pressure_ev(self):
        return self.ion_pressure_factor * self.ion_temperature_ev


@dataclass(frozen=True)
class RarefactionProfile:
    """Debye sheath between the wall and the sheath edge. E is positive outward."""

    height_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    electron_density_m3: np.ndarray
    ion_density_m3: np.ndarray


@dataclass(frozen=True)
class RarefactionSheath:
    """Negative wall, its sheath edge and the wave above. Voltages are relative to the unperturbed plasma.

    normal_mach is the unperturbed normal ion speed over the sound speed
    there. Below one the wave exists: the four wave arrays run from the sheath
    edge (similarity speed zero) to the head of the wave. A state of the wave
    sits at the height similarity speed * elapsed time, and the unperturbed
    plasma lies above the last one. At or above one the arrays are empty and
    the sheath edge is the unperturbed plasma. Ion speeds are positive toward
    the wall. edge_speed_mps is the sound speed at the edge when the wave
    exists.

    electron_normalization multiplies the electron densities of the input so
    that the plasma above the wave is neutral without the absorbed electrons
    and with the emitted ones. electron_flux_m2_s is the wind electron flux
    absorbed by the wall and emitted_flux_m2_s the flux leaving it; all of it
    escapes. net_current_a_m2 is the conventional current away from the wall,
    zero for a floating wall.
    ion_wall_energy_ev is the kinetic energy of the ion fluid at the wall.
    edge_debye_length_m uses the electron screening at the edge: the wave is
    quasineutral once its width, the head speed times the elapsed time,
    exceeds this length many times.
    """

    wind: RarefactionWind
    emission: MaxwellianEmission | None
    normal_mach: float
    wall_potential_v: float
    edge_potential_v: float
    edge_density_m3: float
    edge_speed_mps: float
    ion_flux_m2_s: float
    electron_flux_m2_s: float
    emitted_flux_m2_s: float
    net_current_a_m2: float
    electron_normalization: float
    wall_field_v_m: float
    ion_wall_energy_ev: float
    edge_debye_length_m: float
    wave_speed_mps: np.ndarray
    wave_potential_v: np.ndarray
    wave_density_m3: np.ndarray
    wave_ion_speed_mps: np.ndarray

    def profile(self, points: int = 200, closest: float = 1.e-3) -> RarefactionProfile:
        """Sheath from the wall to within closest of the wall-to-edge voltage span.

        The approach to a sonic edge is algebraic, so the edge has no finite
        height and the last point is not a fitted edge location.
        """
        if not isinstance(points, int) or points < 2 or not 0 < closest < 1:
            raise ValueError("require at least two points and 0 < closest < 1")
        electrons = _Electrons(self.wind, self.wall_potential_v, self.emission)
        span = self.edge_potential_v - self.wall_potential_v
        below = span * np.geomspace(1., closest, points)
        potential = self.edge_potential_v - below
        field_squared = _field_squared(self, electrons, potential)
        if np.any(field_squared <= 0):
            raise ArithmeticError("the sheath field vanishes below the requested point")
        nodes, weights = roots_legendre(12)
        log_step = np.diff(np.log(below))
        log_below = np.log(below[:-1, None]) + .5 * log_step[:, None] * (1 + nodes)
        inner = np.exp(log_below)
        inverse = inner / np.sqrt(_field_squared(self, electrons, self.edge_potential_v - inner))
        height = np.r_[0., np.cumsum(-.5 * log_step * (inverse @ weights))]
        return RarefactionProfile(
            height, potential, -np.sqrt(field_squared), electrons.density(potential),
            self.edge_density_m3 * _ion_ratio(self, potential),
        )


class _Electrons:
    """Wind electrons reflected by a monotone potential or absorbed by the wall at wall_v, and emitted electrons."""

    def __init__(self, wind, wall_v, emission=None):
        self.density_m3 = np.array([c.density_m3 for c in wind.electrons])
        self.temperature_ev = np.array([c.temperature_ev for c in wind.electrons])
        self.flux_speed = np.sqrt(QE * self.temperature_ev / (2 * math.pi * wind.electron_mass_kg))
        self.wall_v = wall_v
        self.emitted_flux = 0. if emission is None else emission.flux_m2_s
        self.emitted_temperature_ev = 1. if emission is None else emission.temperature_ev
        # Density at the wall of the outgoing half Maxwellian.
        self.emitted_density_m3 = self.emitted_flux * math.sqrt(
            math.pi * wind.electron_mass_kg / (2 * QE * self.emitted_temperature_ev))
        self.scale = 1.
        self.scale = (wind.ion_density_m3 - float(self._emitted(0.)[0])) / float(self._wind(0.))

    def _terms(self, potential_v):
        phi = np.asarray(potential_v, dtype=float)[..., None]
        depth = np.maximum(phi - self.wall_v, 0.) / self.temperature_ev
        return phi, depth, .5 * self.scale * self.density_m3 * np.exp(phi / self.temperature_ev)

    def _emitted(self, potential_v):
        """Density, slope and integral from the wall of the emitted electrons, accelerated by the rise from the wall."""
        gain = np.maximum(np.asarray(potential_v, dtype=float) - self.wall_v, 0.) / self.emitted_temperature_ev
        root = np.sqrt(gain)
        beam = self.emitted_density_m3 * erfcx(root)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(self.emitted_density_m3 > 0,
                             (beam - self.emitted_density_m3 / (math.sqrt(math.pi) * root))
                             / self.emitted_temperature_ev, 0.)
        integral = self.emitted_temperature_ev * (
            beam - self.emitted_density_m3 * (1 - 2 * root / math.sqrt(math.pi)))
        return beam, slope, integral

    def _wind(self, potential_v):
        _, depth, boltzmann = self._terms(potential_v)
        return np.sum(boltzmann * (1 + erf(np.sqrt(depth))), axis=-1)

    def density(self, potential_v):
        return self._wind(potential_v) + self._emitted(potential_v)[0]

    def slope(self, potential_v):
        """d density / d potential. Infinite at the wall, where the reflected electrons vanish."""
        _, depth, boltzmann = self._terms(potential_v)
        with np.errstate(divide="ignore"):
            turning = np.exp(-depth) / np.sqrt(math.pi * depth)
        return (np.sum(boltzmann / self.temperature_ev * (1 + erf(np.sqrt(depth)) + turning), axis=-1)
                + self._emitted(potential_v)[1])

    def pressure(self, potential_v):
        """Integral of the density over the potential [eV m^-3], up to a constant."""
        phi, depth, boltzmann = self._terms(potential_v)
        absorbed = .5 * self.scale * self.density_m3 * np.exp(self.wall_v / self.temperature_ev)
        return (np.sum(self.temperature_ev * (boltzmann * (1 + erf(np.sqrt(depth)))
                                              - 2 * absorbed * np.sqrt(depth / math.pi)), axis=-1)
                + self._emitted(potential_v)[2])

    def wall_flux(self):
        return float(np.sum(self.scale * self.density_m3 * self.flux_speed
                            * np.exp(self.wall_v / self.temperature_ev)))


def _sound_speed(wind, electrons, potential_v):
    slope = electrons.slope(potential_v)
    if np.any(slope <= 0):
        raise ArithmeticError("the electron density does not rise with the potential: the emitted electrons dominate")
    electron = QE / wind.ion_mass_kg * electrons.density(potential_v) / slope
    return np.sqrt(electron + QE * wind.ion_pressure_ev / wind.ion_mass_kg)


def _wave(wind, electrons):
    """Simple wave from the unperturbed plasma down to the sonic point.

    Along the wave the ion speed toward the wall v and the density obey
    dv = -c dn / n, with the electron density a function of the potential,
    so v is a quadrature over the potential. Returns the edge potential and
    speed, the sound speed of the unperturbed plasma and the sampled wave,
    or None for the wave when the unperturbed flow is already sonic.
    """
    head = float(_sound_speed(wind, electrons, 0.))
    if wind.ion_speed_mps >= head:
        return 0., wind.ion_speed_mps, head, None
    nodes, weights = roots_legendre(16)
    nodes, weights = .5 * (1 + nodes), .5 * weights

    def gain(start, stop):
        depth = start + (stop - start) * nodes
        rate = _sound_speed(wind, electrons, -depth) * electrons.slope(-depth) / electrons.density(-depth)
        return (stop - start) * float(weights @ rate)

    limit = -electrons.wall_v * (1 - 1.e-12)
    step = .25 * float(np.min(electrons.temperature_ev))
    start, speed = 0., wind.ion_speed_mps
    while True:
        stop = min(start + step, limit)
        reached = speed + gain(start, stop)
        if reached >= _sound_speed(wind, electrons, -stop):
            break
        if stop == limit:
            raise ArithmeticError("the ions do not reach the sound speed above the wall potential")
        start, speed = stop, reached
    edge = brentq(lambda depth: speed + gain(start, depth) - float(_sound_speed(wind, electrons, -depth)),
                  start, stop, xtol=1.e-14 * step, rtol=8 * np.finfo(float).eps)
    depth = edge * np.linspace(0., 1., 257)
    speed = wind.ion_speed_mps + np.r_[0., np.cumsum([gain(a, b) for a, b in zip(depth[:-1], depth[1:])])]
    sound = _sound_speed(wind, electrons, -depth)
    speed[-1] = sound[-1]
    depth, speed, sound = depth[::-1], speed[::-1], sound[::-1]
    similarity = sound - speed
    if np.any(np.diff(similarity) <= 0):
        raise ArithmeticError("the wave steepens into a rarefaction shock, which this model does not resolve")
    return -edge, float(speed[0]), head, (similarity, -depth, electrons.density(-depth), speed)


def _ion_ratio(sheath, potential_v):
    wind = sheath.wind
    energy = wind.ion_mass_kg * sheath.edge_speed_mps**2 / (2 * QE)
    return ion_density_ratio(np.minimum(np.asarray(potential_v, dtype=float) - sheath.edge_potential_v, 0.),
                             energy, wind.ion_pressure_ev)


def _ion_momentum(sheath, potential_v):
    """Minus the integral of the ion density over the potential [eV m^-3], up to a constant."""
    density = sheath.edge_density_m3 * _ion_ratio(sheath, potential_v)
    return (sheath.wind.ion_mass_kg * sheath.ion_flux_m2_s**2 / (QE * density)
            + sheath.wind.ion_pressure_ev * density)


def _field_squared(sheath, electrons, potential_v):
    """First integral of the Poisson equation from the edge, where the field vanishes."""
    ions = _ion_momentum(sheath, potential_v) - _ion_momentum(sheath, sheath.edge_potential_v)
    lost = electrons.pressure(sheath.edge_potential_v) - electrons.pressure(potential_v)
    return 2 * QE / EPS0 * (ions - lost)


def _floating_wall(wind, emission, flux):
    """Lowest wall potential at which the absorbed electron flux equals flux, the ion flux plus the emitted flux."""
    def excess(wall_v):
        electrons = _Electrons(wind, wall_v, emission)
        return math.log(electrons.wall_flux() / flux) if electrons.scale > 0 else -math.inf

    hottest = max(c.temperature_ev for c in wind.electrons)
    low = -hottest
    while excess(low) > 0:
        low *= 2
        if low < -1.e4 * hottest:
            raise ArithmeticError("no floating potential within 10^4 electron temperatures")
    # The emitted electrons can leave no room for the wind near 0 V: look for the lowest crossing.
    for high in low * np.linspace(1., 0., 65)[1:]:
        if excess(high) > 0:
            return brentq(excess, low, high, xtol=1.e-14 * hottest, rtol=8 * np.finfo(float).eps)
        low = high
    raise ArithmeticError("the ion and emitted fluxes exceed the electron flux: the wall is not below the plasma")


def _state(wind, emission, wall):
    """Sheath edge, wave and sheath field for a wall held at wall."""
    electrons = _Electrons(wind, wall, emission)
    if not electrons.scale > 0:
        raise ArithmeticError("the emitted electrons alone exceed the ion density above the wave")
    edge, speed, head, wave = _wave(wind, electrons)
    density = float(electrons.density(edge))
    empty = np.empty(0)
    sheath = RarefactionSheath(
        wind=wind, emission=emission, normal_mach=wind.ion_speed_mps / head, wall_potential_v=wall,
        edge_potential_v=edge, edge_density_m3=density, edge_speed_mps=speed, ion_flux_m2_s=density * speed,
        electron_flux_m2_s=electrons.wall_flux(), emitted_flux_m2_s=electrons.emitted_flux,
        net_current_a_m2=QE * (electrons.wall_flux() - density * speed - electrons.emitted_flux),
        electron_normalization=electrons.scale, wall_field_v_m=math.nan, ion_wall_energy_ev=math.nan,
        edge_debye_length_m=math.sqrt(EPS0 / (QE * float(electrons.slope(edge)))),
        wave_speed_mps=empty if wave is None else wave[0], wave_potential_v=empty if wave is None else wave[1],
        wave_density_m3=empty if wave is None else wave[2], wave_ion_speed_mps=empty if wave is None else wave[3],
    )
    if not wall < edge:
        raise ArithmeticError("the wall is not below the sheath edge")
    # The field vanishes to third order at a sonic edge, where rounding hides its sign.
    sample = edge - (edge - wall) * np.geomspace(1., 1.e-3, 97)
    field_squared = _field_squared(sheath, electrons, sample)
    if np.any(field_squared <= 0):
        raise ArithmeticError("the sheath field is not real between the wall and the edge: with emission, "
                              "a potential minimum forms in front of the wall, which this model does not resolve")
    wall_density = density * float(_ion_ratio(sheath, wall))
    wall_energy = wind.ion_mass_kg * (sheath.ion_flux_m2_s / wall_density)**2 / (2 * QE)
    return replace(sheath, wall_field_v_m=-math.sqrt(float(field_squared[0])), ion_wall_energy_ev=wall_energy)


def _check(wind, emission):
    if not isinstance(wind, RarefactionWind):
        raise ValueError("the rarefaction sheath requires a RarefactionWind")
    if emission is not None and not isinstance(emission, MaxwellianEmission):
        raise ValueError("the rarefaction sheath takes a MaxwellianEmission or no emission")
    return emission if emission is not None and emission.flux_m2_s > 0 else None


def solve_rarefaction_sheath(wind: RarefactionWind, emission: MaxwellianEmission | None = None) -> RarefactionSheath:
    """Floating potential of an absorbing wall and the ion rarefaction wave that feeds its sheath.

    Assumes a planar wall, collisionless unmagnetized ions as a fluid,
    electrons without normal drift that follow the potential at once, a
    quasineutral wave that depends on height / elapsed time only, and a
    potential that rises monotonically from the wall, so that every emitted
    electron escapes. With a normal Mach number of one or more no wave forms
    and the unperturbed ions enter the sheath directly.

    Raises ValueError for inputs outside the model and ArithmeticError when
    the wall would not be below the plasma, the ions do not reach the sound
    speed above the wall, the wave steepens (electron components of very
    different temperatures), the emitted electrons outweigh the wind or the
    sheath field is not real (a potential minimum in front of an emitting
    wall). A solution does not establish that the wave is stable.
    """
    emission = _check(wind, emission)
    emitted = 0. if emission is None else emission.flux_m2_s
    hottest = max(c.temperature_ev for c in wind.electrons)
    wall = -40. * hottest
    for _ in range(60):
        electrons = _Electrons(wind, wall, emission)
        if not electrons.scale > 0:
            raise ArithmeticError("the emitted electrons alone exceed the ion density above the wave")
        edge, speed, _, _ = _wave(wind, electrons)
        update = _floating_wall(wind, emission, float(electrons.density(edge)) * speed + emitted)
        if not update < edge:
            raise ArithmeticError("the floating wall is not below the sheath edge")
        converged = abs(update - wall) <= 1.e-13 * max(1., abs(update))
        wall = update
        if converged:
            return _state(wind, emission, wall)
    raise ArithmeticError("the wall potential did not converge")


def solve_rarefaction_at_wall(wind: RarefactionWind, wall_potential_v: float,
                              emission: MaxwellianEmission | None = None) -> RarefactionSheath:
    """The same sheath and wave for a wall held at wall_potential_v, with the wall current left free.

    net_current_a_m2 of the result is the current the wall draws. Raises as
    solve_rarefaction_sheath; the wall must lie below the sheath edge.
    """
    emission = _check(wind, emission)
    if not math.isfinite(wall_potential_v):
        raise ValueError("require a finite wall potential")
    if not wall_potential_v < 0:
        raise ArithmeticError("the wall is not below the plasma")
    return _state(wind, emission, float(wall_potential_v))
