"""Exterior of the cross-flow model above a layer of the nonlinear edge condition.

The collisionless, quasineutral potential is taken to depend only on height
over elapsed time. Write xi = z/t and y = (inward speed) + xi, in units of
sqrt(e T_e/m) and T_e. An electron obeys dy/dxi = 1 + phi'(xi)/y. phi is
piecewise linear on knots; in a cell of slope g an orbit keeps
Y - g ln|Y| - xi with Y = y + g. Every velocity node at every knot is
followed backwards in time to its origin: the unperturbed wind above the
last knot, or the edge, where it left as an emitted electron. A wind
electron mirrored by the valley of the layer is followed through the mirror.

The knot potentials are the unknowns. They are fitted to quasineutrality
n_e = n_0 at the knots together with the momentum balance phi = P - P_far
(P is the electron stress over n_0), which the exact solution satisfies too
and which fixes the changes of phi the density barely responds to.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from . import _native
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission
from .valley import CrossflowSecondaries, InnerLayer, _layer


@dataclass(frozen=True)
class CrossflowExterior:
    """Similarity profile of the exterior above a layer of the nonlinear edge condition.

    speed_mps are the knots of height over elapsed time, from the edge (zero)
    to the undisturbed wind, and potential_v the potential there relative to
    the wind; between knots it is linear. minimum_potential_v and
    minimum_speed_mps give the lowest knot.

    density_error is the largest |n_e/n_0 - 1| at the knots and
    pressure_error_v the largest |phi - (P - P_far)|. edge_mismatch is the
    difference between the incident edge distribution of the layer and the
    one that arrives along the exterior orbits, integrated over the inward
    speed and divided by the incident density. returned_speed_mps is the
    inward speed at the edge below which the electrons come back from the
    exterior along these orbits, to compare with that of the layer (zero
    when no electron returns to the edge).

    Above a layer without returned electrons (branches A and C, and B at the
    transition to A) the potential is fitted among the profiles that return
    no electron to the edge, as that edge condition assumes: either rising
    from the edge or falling gently below it without returning any electron
    (keeping the accepted fit with the smaller residual); where the fit
    holds a step at its bound, density_error measures how far this is from
    quasineutral. Above a layer with returned electrons (B) the potential
    first falls, down to the lowest knot or all the way to the wind. The fit
    is not a proof that a similarity solution exists, and says nothing about
    its stability.
    """

    layer: InnerLayer
    speed_mps: np.ndarray
    potential_v: np.ndarray
    minimum_potential_v: float
    minimum_speed_mps: float
    returned_speed_mps: float
    density_error: float
    pressure_error_v: float
    edge_mismatch: float


def _exterior(data, layer):
    return CrossflowExterior(layer, data["speed_mps"], data["exterior_v"], *data["exterior"].tolist())


def solve_crossflow_exterior(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                             secondaries: CrossflowSecondaries | None = None) -> CrossflowExterior:
    """Layer of the nonlinear edge condition and the similarity profile of the exterior above it.

    The source gives the flux per normal energy, as a half Maxwellian or
    integrated over energy bins. Above a layer without returned electrons,
    the exterior is fitted among profiles that return no electron to the
    edge. A profile is returned when the fit has ended, n_e/n_0 - 1 stays
    within 5e-3 at the knots and phi - (P - P_far) within 1e-2 T_e (with
    zero returned speed when the layer has none); otherwise ArithmeticError
    is raised. Errors of solve_crossflow_layer pass unchanged.
    """
    data, _ = _native.solve(reservoir, emission, b"E", "nonlinear", secondaries=secondaries)
    return _exterior(data, _layer(data, "nonlinear"))


def solve_crossflow_exteriors(
    cases: Iterable[tuple[FixedReservoir, MaxwellianEmission | BinnedEmission]], *,
    secondaries: CrossflowSecondaries | None = None,
) -> tuple[CrossflowExterior, ...]:
    """Solve independent nonlinear exteriors, returning a tuple in input order.

    Each pair contains a wind and a Maxwellian or binned source. Different
    energy grids can be mixed in one call. Optional secondaries apply to all
    cases, solved independently. OpenMP builds distribute
    multiple cases across threads. An empty iterable gives an empty tuple.
    Invalid inputs raise ValueError. If a solve fails, the exception identifies
    the first failing index (zero based) and no partial tuple is returned.
    """
    return tuple(_exterior(data, _layer(data, "nonlinear")) for data in _native.crossflow_exteriors(cases, secondaries))
