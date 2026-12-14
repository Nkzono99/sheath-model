"""Inner layers of the cross-flow model at a prescribed wall potential.

The exterior is frozen at a zero-current root: the electrons entering at the sheath
edge keep that root's distribution in E = K - phi (K the normal energy where the
potential is phi), and the exterior stays at that root's edge potential. Only the
Debye layer answers the wall, so the wall current is free.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq

from ._constants import EPS0, QE
from ._fixed_orbits import NormalizedEmission
from ._orbits import unit_gauss
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission, _check_connection_wind
from .valley import InnerLayer, solve_crossflow_layer

_TOP_SCAN = 64
_CHECKS = 32
_ORDER = 32


@dataclass(frozen=True)
class CrossflowWallState:
    """Inner layer at a prescribed wall potential under a frozen exterior.

    Voltages are relative to the unperturbed wind. branch is "A" (the lowest
    potential is an interior valley, minimum_potential_v) or "C" (the potential
    rises from the wall, minimum_potential_v equals wall_potential_v).

    The layer ends where its field vanishes, at top_potential_v. When the frozen
    edge would be electron rich the top is the highest neutral potential below it,
    and top_charge_excess is zero: the exterior has to take up the remaining step
    to the frozen edge. Otherwise the top is the frozen edge potential and
    top_charge_excess = n_e/n_i - 1 <= 0 is the charge the frozen exterior does not
    neutralize. Both residuals vanish at the zero-current root.

    wall_field_v_m is positive outward. inward_flux_m2_s is the frozen incoming
    flux that passes the minimum and reaches the wall, escaping_flux_m2_s the
    emitted flux that passes it. net_current_a_m2 = e (inward - ion - escaping) is
    the conventional current along the outward normal. ion_density_change is the
    largest |n_i/n_0 - 1| the steady ion law would give at the three voltages; the
    calculation itself holds n_i fixed.
    """

    branch: str
    wall_potential_v: float
    minimum_potential_v: float
    top_potential_v: float
    top_charge_excess: float
    wall_field_v_m: float
    inward_flux_m2_s: float
    escaping_flux_m2_s: float
    net_current_a_m2: float
    ion_density_change: float


def edge_inward_table(layer: InnerLayer, electron_mass_kg: float):
    """Incoming electrons at the sheath edge, binned in E = K - phi [eV].

    Each Gauss node of the edge quadrature owns the speed interval between the
    cumulative weights, so the bins start at minus the edge potential, panel ends
    such as the barrier over the minimum are bin edges, and each bin carries the
    number flux u f w [m^-2 s^-1] of its node. A bin whose ends are not told
    apart in energy (the slowest nodes, graded towards a speed limit) joins the
    next one, so that the edges ascend strictly and the total flux is kept.
    Returns (edges, flux).
    """
    bound = np.r_[0., np.cumsum(layer.speed_weights_mps)]
    edges = .5*electron_mass_kg*bound**2/QE - layer.edge_potential_v
    flux = layer.inward_speed_mps*layer.inward_vdf_s_m4*layer.speed_weights_mps
    kept, joined, carried = [edges[0]], [], 0.
    for upper, value in zip(edges[1:], flux):
        carried += value
        if upper - kept[-1] > 1024*np.finfo(float).eps*max(abs(upper), abs(kept[-1])):
            kept.append(upper)
            joined.append(carried)
            carried = 0.
    if joined:
        joined[-1] += carried
    return np.array(kept), np.array(joined)


class _Frozen:
    """Moments in units of the ion density, with energies in eV and speeds in sqrt(2e/m)."""

    def __init__(self, reservoir, emission, layer):
        self.reservoir = reservoir
        self.unit = reservoir.speed_unit*reservoir.ion_density_m3
        edges, flux = edge_inward_table(layer, reservoir.electron_mass_kg)
        self.edges = edges
        # Uniform flux per energy within a bin: a constant phase-space density.
        self.rate = flux/self.unit/np.diff(edges)
        self.edge = layer.edge_potential_v
        self.ion_flux = reservoir.ion_flux_m2_s/self.unit
        self.emission = NormalizedEmission(emission, self.unit)
        self.field_unit = math.sqrt(2*QE*reservoir.ion_density_m3/EPS0)
        self.scale = max(reservoir.electrons, key=lambda c: c.density_m3).temperature_ev
        x, w = unit_gauss(_ORDER)
        angle = .5*math.pi*x
        # The sine map removes the square-root cusp of the densities at the lowest potential.
        self.node = np.sin(angle)**2
        self.weight = math.pi*np.sin(angle)*np.cos(angle)*w

    def table(self, psi, low, high):
        """Density and its potential integral of the incoming electrons with low <= E < high, one direction."""
        psi = np.asarray(psi, dtype=float)[..., None]
        floor = np.maximum(low, -psi)
        ceiling = np.maximum(high, floor)
        a = np.sqrt(np.maximum(np.clip(self.edges[:-1], floor, ceiling) + psi, 0.))
        b = np.sqrt(np.maximum(np.clip(self.edges[1:], floor, ceiling) + psi, 0.))
        return (2.*self.rate*(b-a)).sum(axis=-1), ((4./3.)*self.rate*(b**3-a**3)).sum(axis=-1)

    def inward(self, low):
        """Incoming flux with E >= low."""
        return float(self.rate @ (np.maximum(self.edges[1:], low)-np.maximum(self.edges[:-1], low)))

    def emitted(self, wall, lowest, psi, inside):
        """Density of the emitted electrons: those passing lowest, and inside it both ways of the rest."""
        value = self.emission.density(wall, psi, low=-lowest)
        if inside:
            value = value + 2.*self.emission.density(wall, psi, high=-lowest)
        return value

    def excess(self, wall, lowest, psi):
        """n_e/n_i - 1 between the lowest potential and the top."""
        passing = self.table(psi, -lowest, math.inf)[0]
        reflected = self.table(psi, -math.inf, -lowest)[0]
        return passing + 2.*reflected + self.emitted(wall, lowest, psi, False) - 1.

    def action(self, wall, lowest, psi, inside=False):
        """Integral of n_e/n_i - 1 from the lowest potential to psi: E^2 in units of 2 e n_i/eps0."""
        psi = np.asarray(psi, dtype=float)
        span = psi - lowest
        value = self.table(psi, -lowest, math.inf)[1] - self.table(lowest, -lowest, math.inf)[1] - span
        if not inside:
            value = value + 2.*self.table(psi, -math.inf, -lowest)[1]
        points = lowest + span[..., None]*self.node
        return value + span*(self.emitted(wall, lowest, points, inside) @ self.weight)

    def top(self, wall, lowest):
        """Potential where the layer over lowest ends, or None when it is electron rich throughout."""
        if self.excess(wall, lowest, self.edge) < 0.:
            return self.edge
        t = np.arange(1, _TOP_SCAN+1)/_TOP_SCAN
        trial = self.edge - (self.edge-lowest)*t*t
        ion_rich = np.flatnonzero(self.excess(wall, lowest, trial[:-1]) < 0.)
        if not ion_rich.size:
            return None
        k = ion_rich[0]
        return brentq(lambda p: self.excess(wall, lowest, p), trial[k], trial[k-1] if k else self.edge, xtol=1.e-14)

    def mean_excess(self, wall, lowest):
        """Mean charge excess between lowest and the top, zero for a field-free top; 1 without a top."""
        top = self.top(wall, lowest)
        if top is None or not top > lowest:
            return 1.
        return float(self.action(wall, lowest, top))/(top-lowest)

    def state(self, branch, wall, lowest, top):
        """Check that both first integrals stay positive and evaluate the wall."""
        t = np.arange(1, _CHECKS+1)/(_CHECKS+1)
        if branch == "A":
            if not self.excess(wall, lowest, lowest) > 0.:
                return None
            if np.any(self.action(wall, lowest, lowest+(top-lowest)*t) <= 0.):
                return None
            inner = self.action(wall, lowest, lowest+(wall-lowest)*np.r_[t, 1.]**2, inside=True)
            if np.any(inner <= 0.):
                return None
            field = math.sqrt(inner[-1])
        else:
            # From the field-free top down to the wall the layer is ion rich on average.
            total = float(self.action(wall, lowest, top))
            outer = np.r_[0., self.action(wall, lowest, lowest+(top-lowest)*t)] - total
            if np.any(outer <= 0.):
                return None
            field = -math.sqrt(outer[0])
        try:
            ions = self.reservoir.ion_density(np.array([top, lowest, wall]))/self.reservoir.ion_density_m3
        except ValueError:
            return None
        escaping = self.emission.flux_above(wall-lowest)
        inward = self.inward(-lowest)
        return CrossflowWallState(branch, float(wall), float(lowest), float(top), float(self.excess(wall, lowest, top)),
                                  field*self.field_unit, inward*self.unit, escaping*self.unit,
                                  QE*self.unit*(inward-self.ion_flux-escaping), float(np.max(abs(ions-1.))))

    def valleys(self, wall):
        """Every interior minimum found on a scan of its depth below the wall and the frozen edge."""
        high = min(wall, self.edge)
        # Deeper valleys than this let out a negligible part of the emission.
        reach = self.emission.barrier(1.e-4*self.inward(-math.inf)) + self.scale
        step = self.scale/48.
        depth = np.r_[self.scale*np.geomspace(1.e-5, .1, 40),
                      .1*self.scale + step*np.arange(1, math.ceil(reach/step)+1)]
        lowest = high - depth
        value = [self.mean_excess(wall, m) for m in lowest]
        found = []
        for a, b, fa, fb in zip(lowest[:-1], lowest[1:], value[:-1], value[1:]):
            if (fa > 0.) == (fb > 0.):
                continue
            m = brentq(lambda v: self.mean_excess(wall, v), b, a, xtol=1.e-13)
            top = self.top(wall, m)
            # A sign change across the loss of the top is not a root.
            if top is None or not top > m or abs(self.mean_excess(wall, m)) > 1.e-7:
                continue
            state = self.state("A", wall, m, top)
            if state is not None:
                found.append(state)
        return found

    def rising(self, wall):
        if not wall < self.edge:
            return None
        top = self.top(wall, wall)
        if top is None or not top > wall:
            return None
        return self.state("C", wall, wall, top)


def solve_crossflow_at_wall(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission,
                            wall_potential_v: float, *,
                            layer: InnerLayer | None = None) -> tuple[CrossflowWallState, ...]:
    """Inner layers at a prescribed wall potential [V] with the exterior frozen.

    layer is the inner layer of the zero-current root whose exterior is kept, from
    solve_crossflow_layer with either edge condition (or the layer of
    solve_crossflow_sphere or solve_crossflow_disk); by default it is solved for the same
    reservoir and emission with the nonlinear edge condition. Its
    incoming edge distribution is binned by edge_inward_table and kept fixed in
    E = K - phi, and the ions keep their far density. The Poisson first integral
    is then closed inside the layer: zero field at an interior minimum (A) and at
    the top of the layer. The top is the highest neutral potential at or below the
    frozen edge, or the frozen edge itself when the layer is ion rich there.

    Returns the A states found on a scan of the valley depth, ascending in depth,
    followed by the C state, and an empty tuple when there is none. A finite scan
    can miss roots. A branch B layer is refused (ValueError): the charge at its
    edge has no slope in the potential, and freezing the edge does not define the
    layer at another wall potential.
    The exterior answers the changed outflow only over the transit
    time of the body, so these states describe times much shorter than that; they
    are not steady states of the cross-flow model unless the current vanishes.
    """
    if not math.isfinite(wall_potential_v):
        raise ValueError("the prescribed wall potential must be finite")
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)) or emission.flux_above(0.) <= 0:
        raise ValueError("a steady layer requires positive Maxwellian or binned emission")
    _check_connection_wind(reservoir)
    if layer is None:
        layer = solve_crossflow_layer(reservoir, emission)
    if layer.branch == "B":
        raise ValueError("the frozen exterior needs a zero-current layer of branch A or C")
    model = _Frozen(reservoir, emission, layer)
    states = model.valleys(wall_potential_v)
    rising = model.rising(wall_potential_v)
    if rising is not None:
        states.append(rising)
    return tuple(states)
