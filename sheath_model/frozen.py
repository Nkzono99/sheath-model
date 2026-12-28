"""Inner layers of the cross-flow model at a prescribed wall potential.

The exterior is frozen at a zero-current root: the electrons entering at the sheath
edge keep that root's distribution in E = K - phi (K the normal energy where the
potential is phi), and the exterior stays at that root's edge potential. Only the
Debye layer answers the wall, so the wall current is free.
"""

from dataclasses import dataclass
import math

from . import _native
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission
from .valley import InnerLayer, solve_crossflow_layer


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
    return _native.table(layer, electron_mass_kg)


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
    layer at another wall potential. So is a layer solved with a WallReflection or
    CrossflowSecondaries, which the states here do not have.
    The exterior answers the changed outflow only over the transit
    time of the body, so these states describe times much shorter than that; they
    are not steady states of the cross-flow model unless the current vanishes.
    """
    if not math.isfinite(wall_potential_v):
        raise ValueError("the prescribed wall potential must be finite")
    if layer is None:
        layer = solve_crossflow_layer(reservoir, emission)
    states = _native.wall(reservoir, emission, layer, wall_potential_v)
    return tuple(CrossflowWallState(chr(int(branch)), *values) for branch, *values in states)
