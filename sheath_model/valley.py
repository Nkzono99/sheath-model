"""Inner layer of the cross-flow model: a floating Debye layer under constant ion density.

At constant ion density, quasineutrality transports the Cauchy transform
of the electron distribution along the same characteristics as f. This
constrains *both* parts of its boundary value at each incident velocity.
No elapsed time, relaxation rate or outer potential is prescribed.
"""

from dataclasses import dataclass
import math

import numpy as np

from . import _native
from ._constants import ME
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission


@dataclass(frozen=True)
class CrossflowSecondaries:
    """Sternglass yield for absorbed wind electrons, then half-Maxwellian emission.

    The total impact energy includes thermal motion perpendicular to the normal.
    A zero perpendicular_temperature_ev selects the wind temperature, requiring
    equal temperatures across components. A positive value sets one common
    perpendicular temperature. The transverse bulk speed only enters projection.
    """

    peak_yield: float
    peak_energy_ev: float = 350.
    temperature_ev: float = 3.
    perpendicular_temperature_ev: float = 0.

    def __post_init__(self):
        values = (self.peak_yield, self.peak_energy_ev, self.temperature_ev, self.perpendicular_temperature_ev)
        if not all(map(math.isfinite, values)) or min(values[0], values[3]) < 0 or min(values[1:3]) <= 0:
            raise ValueError("invalid cross-flow secondary yield, peak energy or temperature")


@dataclass(frozen=True)
class WallReflection:
    """Fraction of the electrons striking the wall that leave it again with the same normal energy.

    fraction is tabulated against the normal energy at the wall, energy_ev. Between the entries it is a
    monotone cubic with zero slope at both ends; outside them it keeps the end values. One entry is a
    constant fraction. The returned electrons cross the layer outward at the speeds they came in with. Where
    the layer moves over the surface (FieldLineWind), that holds in the frame of the surface.

    The absorbed electrons still have to carry the ion flux and the escaping emission: when the wall
    returns more than the difference between the electron and ion fluxes onto it, no steady layer exists.
    The wall does not tell emitted electrons that come back from those of the wind. The ones that turn
    before a potential minimum change neither the currents nor the potentials, but with every return
    they add to the density next to the wall. Fractions have to stay below 1.
    """

    energy_ev: tuple[float, ...]
    fraction: tuple[float, ...]

    def __post_init__(self):
        energy = np.array(self.energy_ev, dtype=float, ndmin=1)
        fraction = np.array(self.fraction, dtype=float, ndmin=1)
        if (energy.ndim != 1 or energy.shape != fraction.shape or not energy.size
                or not (np.isfinite(energy).all() and np.isfinite(fraction).all())
                or energy[0] < 0 or (np.diff(energy) <= 0).any() or fraction.min() < 0 or fraction.max() >= 1):
            raise ValueError("wall reflection requires increasing energies >= 0 and matching fractions from 0 to below 1")
        object.__setattr__(self, "energy_ev", tuple(energy.tolist()))
        object.__setattr__(self, "fraction", tuple(fraction.tolist()))


@dataclass(frozen=True)
class InnerLayer:
    """Floating Debye layer of the cross-flow model, voltages relative to the unperturbed wind.

    exterior is the edge condition the layer was solved with, "nonlinear" or
    "linear" (solve_crossflow_layer).
    branch is "A" (the lowest potential is a minimum inside the layer, at
    minimum_height_m), "C" (the potential rises from the wall:
    minimum_height_m is zero, minimum_potential_v equals wall_potential_v
    and the full emitted flux escapes) or "B" (the potential falls from the
    wall to the edge: minimum_potential_v equals edge_potential_v and
    minimum_height_m is the last z_m). The minimum is local to this layer
    and can lie above the voltage of the undisturbed wind. escaping_flux_m2_s
    is the emitted flux that crosses it. secondary_flux_m2_s counts all
    secondaries emitted before recapture. secondary_yield is this flux divided
    by the absorbed wind electron flux. With a WallReflection, reflected_flux_m2_s
    is the wind electron flux the wall sends back; these electrons are counted
    with the wind in electron_density_m3, and not in escaping_flux_m2_s or
    emitted_electron_density_m3. Emitted electrons that turn before the minimum
    are sent back as well; that is in emitted_electron_density_m3 only.

    In branch B the exterior returns the slowest of the escaping emitted
    electrons to the edge. returned_flux_m2_s is their flux and
    returned_speed_mps the inward speed at the edge below which the incident
    electrons are these; both are zero in the other branches. The wall
    current vanishes with the wind flux plus returned_flux_m2_s entering and
    escaping_flux_m2_s leaving.

    The three speed arrays are quadrature nodes at the sheath edge, their
    weights (in m/s) and the speed in the unperturbed wind of the orbit that
    enters at each node, all positive inward. inward_vdf_s_m4 is the reduced
    incident distribution per m/s at the nodes. With the linear exterior the
    wind speed holds to first order in the edge perturbation. The wind speed
    is NaN at the nodes of returned emitted electrons, and negative where the
    orbit left the wind moving outward and was overtaken by the disturbance.

    z_m runs from the wall and stops within 1e-4 of the edge-to-minimum
    voltage span (within 1e-3 of the wall-to-edge span in branch B, where
    the approach to the edge is algebraic): the outer tail of the profile is
    asymptotic, so the last point is not a fitted edge location. E is
    positive outward. Densities
    include both signs of the velocity; emitted electrons are a subset of
    all electrons. ion_density_change is the largest |n_i/n_0 - 1| the
    steady ion law would give at the three voltages. The calculation itself
    holds n_i fixed, and a large change invalidates this approximation.

    similarity_minimum_excluded tests a further hypothesis for branch A with
    the nonlinear exterior. True means neither an emitted nor a reflected
    orbit could match the wind at an interior global minimum of a smooth,
    strictly quasineutral exterior depending only on z/t. False is
    inconclusive, and is also returned where the test is not made. This
    numerical test does not apply to finite Debye length, other time
    dependences, or oblique fields.
    """

    exterior: str
    branch: str
    edge_potential_v: float
    minimum_potential_v: float
    wall_potential_v: float
    minimum_height_m: float
    escaping_flux_m2_s: float
    returned_flux_m2_s: float
    returned_speed_mps: float
    ion_density_change: float
    inward_speed_mps: np.ndarray
    speed_weights_mps: np.ndarray
    inward_vdf_s_m4: np.ndarray
    wind_inward_speed_mps: np.ndarray
    similarity_minimum_excluded: bool
    z_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    electron_density_m3: np.ndarray
    emitted_electron_density_m3: np.ndarray
    secondary_flux_m2_s: float
    secondary_yield: float
    reflected_flux_m2_s: float


def similarity_drop_lower_bound(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps: float,
                                *, electron_mass_kg: float = ME) -> float:
    """Necessary drop [V] from the edge to the lowest exterior potential.

    Supply two, three or four ordered, distinct edge velocities u and the
    initial wind velocities w on the same incident electron trajectories.
    Both axes are positive inward. The tests use separation, a ratio of
    separations, and the cross ratio respectively. Allow an independent
    absolute error in each w, holding u fixed. Use well-separated speeds
    and check convergence of w. Reserve zero error for exact data.

    Assumes a bounded planar potential depending only on z/t and direct
    access to the initial wind. No monotonicity or quasineutrality is
    imposed. A zero bound gives no exclusion. This cannot prove existence.
    """
    return _native.drop(inward_speed_mps, wind_inward_speed_mps, wind_speed_error_mps, electron_mass_kg)


def _layer(data, exterior):
    branch, edge, minimum, wall, height, escaping, returned, speed, change, excluded, secondary, yield_, reflected = (
        data["layer"].tolist())
    return InnerLayer(exterior, chr(int(branch)), edge, minimum, wall, height, escaping, returned, speed, change,
                      data["inward_speed_mps"], data["speed_weights_mps"], data["inward_vdf_s_m4"],
                      data["wind_inward_speed_mps"], bool(excluded), data["z_m"], data["potential_v"],
                      data["electric_field_v_m"], data["electron_density_m3"], data["emitted_electron_density_m3"],
                      secondary, yield_, reflected)


def solve_crossflow_layer(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                          exterior: str = "nonlinear", secondaries: CrossflowSecondaries | None = None,
                          reflection: WallReflection | None = None) -> InnerLayer:
    """Zero-current inner layer of the cross-flow model: wall, minimum and edge potentials.

    Assumes the field is normal or negligible, constant ion density, a
    quasineutral exterior and a locally stationary Debye layer. The Poisson
    first integral is integrated through the layer, from both sides of the
    minimum in branch A. exterior selects the condition on the electrons
    that enter at the sheath edge:

    "nonlinear" (default): each incident orbit leads back to the unperturbed
    wind, and both the distribution and its Cauchy transform are carried
    along it. No geometry, elapsed time or outer potential enters. In a cold
    wind the layer falls from the wall to the edge (branch B) and the
    slowest incident electrons are emitted electrons that the exterior has
    returned, related to their outgoing speed by the same two invariants.

    "linear": the steady linear response of the exterior to the edge
    perturbation, without incoming modes. solve_crossflow_sphere and
    solve_crossflow_disk build their exterior on this layer.

    Optional secondaries beside a binned primary emission require exterior='linear'. Their flux
    is solved together with the sheath, excluding reflected wind electrons
    and recaptured emission from the impacting population.

    Optional reflection makes the wall send back a fraction of the electrons
    that strike it, wherever they come from (WallReflection). The layer is
    then a valley or rises from the wall (branch A or C); the falling layer
    (branch B) and the similarity test are not implemented with it.
    Secondaries follow the absorbed wind electrons only.

    Raises ValueError for inputs outside the model and ArithmeticError when
    no layer is found or the root fails a physical test. A root does not
    establish that an exterior profile exists or that the layer is stable.
    Use solve_connection when these assumptions are in question.
    """
    data, _ = _native.solve(reservoir, emission, b"L", exterior, secondaries=secondaries, reflection=reflection)
    return _layer(data, exterior)
