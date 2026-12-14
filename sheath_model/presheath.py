"""Fixed far-wind sheath matched to an electron-replacement outer region."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from . import _fixed_native
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission


@dataclass(frozen=True)
class OuterWellSeed:
    """Continuation seed for the surface side of an outer minimum."""

    minimum_depth_v: float
    band_above_minimum_v: float
    minimum_tau: float
    escaping_flux_m2_s: float
    turning_path: tuple[tuple[float, float], ...] = ()


def replacement_targets(reservoir, energy_ev):
    """Outward and inward replacement targets of the outer region.

    Outputs are reduced distributions per velocity measured in sqrt(eV): the far outward and inward distributions,
    and for a negative far normal energy the far zero-speed value.
    """
    return _fixed_native.targets(reservoir, energy_ev)


@dataclass(frozen=True)
class PresheathSolution:
    """Thin collisionless sheath in m and outer region in replacement lengths tau.

    replacement is the replacement law of the outer region the solution was solved with ("time", "distance" or
    "conserving").

    outer_current_a_m2 is the normal current density at each outer node [A/m^2], with the sign of
    current_residual_a_m2 (electrons toward the wall positive): e (electron flux toward the wall - ion flux). The
    collisionless sheath carries the wall current to the edge (tau = 0). With "time" and "distance" the replacement
    creates and removes electrons but not ions, so the current changes across the outer region toward the far value
    e (n_e u_d - ion flux) of the far reservoir with electron drift u_d toward the wall; with "conserving" every
    node carries the current of the edge.

    outer_time_share and outer_amplitude describe the replacement on each interval between consecutive outer nodes:
    the share a of the rate that is fixed in time (1 for "time", 0 for "distance"), and the amplitude of the
    replacement targets of the outward and bound electrons (1 for "time" and "distance"). time_share_coefficient is
    kappa [V^-1/2] of a / (1 - a) = kappa sqrt(-phi) for "conserving", and None otherwise.

    replaced_return_* tabulate the emitted electrons that turn in the outer region and return replaced: far energies
    [eV], the number flux they bring back to the wall per unit far energy [m^-2 s^-1 eV^-1] and the number flux
    [m^-2 s^-1] between consecutive energies. All are empty when every emitted electron either turns inside the
    sheath or escapes.
    """

    branch: Literal["A", "B_out", "B_nw", "C"]
    replacement: Literal["time", "distance", "conserving"]
    wall_potential_v: float
    band_potential_v: float
    minimum_potential_v: float | None
    outer_tau: np.ndarray
    outer_potential_v: np.ndarray
    outer_current_a_m2: np.ndarray
    outer_time_share: np.ndarray
    outer_amplitude: np.ndarray
    time_share_coefficient: float | None
    sheath_z_m: np.ndarray
    sheath_potential_v: np.ndarray
    sheath_field_v_m: np.ndarray
    current_residual_a_m2: float
    outer_neutrality_residual_m3: float
    replaced_return_energy_ev: np.ndarray
    replaced_return_flux_m2_s_ev: np.ndarray
    replaced_return_bin_flux_m2_s: np.ndarray
    outer_well_seed: OuterWellSeed | None = None


def solve_presheath(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission,
                    branch: Literal["A", "B_out", "B_nw", "C"] | None = None, *,
                    seed: OuterWellSeed | None = None, nodes: int = 33, order: int = 96,
                    far_tau: float = 16.0,
                    replacement: Literal["time", "distance", "conserving"] = "time") -> PresheathSolution:
    """Solve the collisionless sheath plus quasi-neutral outer region with zero wall current.

    branch is A, B_out, B_nw or C. None returns the first branch that solves in the order C, A, B_nw, B_out when
    every emitted electron escapes at 0 V, otherwise A, B_out, B_nw, C; where classify_branch gives neither A nor
    no_minimum, B_out and B_nw go before A (C, B_nw, B_out, A and B_out, B_nw, A, C). The order only saves time:
    another branch can coexist, and the one returned is not selected for stability.
    The far reservoir is at 0 V with equal total electron and ion densities.
    The emission (half-Maxwellian or binned) is stationary. The outer coordinate tau is the distance from the neutral
    edge in replacement lengths l; the sheath profile starts at the wall and stops short of its asymptotic neutral
    edge. Along an orbit the deviation from the replacement target decays as exp(-theta). replacement chooses the law:
    "time" replaces electrons at a fixed rate in time, l = v_ref t_conv with v_ref = sqrt(2 e T_ref / m_e) and t_conv
    the replacement time, theta = int sqrt(T_ref) dtau / sqrt(E + phi) with T_ref the largest far electron (core)
    temperature in eV and E + phi the local normal kinetic energy; "distance" replaces them at a fixed rate per
    length, l the replacement length, theta = int dtau along the path, the same for every speed. "conserving"
    creates no net electrons at any height: the rate is [(1 - a) |v| + a v_ref] / l with the time share
    a / (1 - a) = kappa sqrt(-phi) below 0 V and a = 0 above (kappa follows from the far reservoir), and the targets
    of the outward and the bound (E < 0) electrons carry an amplitude on every interval between outer nodes, set by
    the same electron flux at every node; the incoming far electrons keep their far target. It needs a far reservoir
    without current (net electron flux toward the wall equal to the ion flux within 1e-6, else ValueError) and
    starts each branch from its solution with amplitude 1; an A edge at or above 0 V over a valley at or below 0 V
    is not solved.
    A numerical failure, or no branch solving, raises ArithmeticError. A nearby B_out solution's outer_well_seed
    continues an outer valley whose edge is a fold of the outer neutral curve.
    nodes counts the outer collocation nodes: of the B_out turning region between the valley and a fold edge, or of
    the whole outer profile for A with a positive valley, B_nw and B_out with a regular edge. "conserving" also puts
    the outer profile of A and C on nodes nodes, and continues a fold-edge B_out on nodes - 1 more beyond the valley.
    """
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)) or not emission.flux_above(0.0) > 0:
        raise ValueError("the presheath solver requires positive Maxwellian or binned emission")
    if not math.isclose(sum(c.density_m3 for c in reservoir.electrons), reservoir.ion_density_m3, rel_tol=1e-10):
        raise ValueError("the prescribed far reservoir must be neutral")
    if nodes < 9 or nodes % 2 != 1 or order < 24 or not math.isfinite(far_tau) or not 1 <= far_tau <= 50:
        raise ValueError("use an odd node count >= 9, quadrature order >= 24 and far_tau in [1, 50]")
    if seed is not None and branch not in ("B_out", None):
        raise ValueError("only B_out uses an outer-well seed")
    if branch not in ("A", "B_out", "B_nw", "C", None):
        raise ValueError("branch must be A, B_out, B_nw, C or None")
    if replacement not in ("time", "distance", "conserving"):
        raise ValueError("replacement must be time, distance or conserving")
    if seed is not None:
        if not all(math.isfinite(v) and v > 0 for v in (
            seed.minimum_depth_v, seed.band_above_minimum_v, seed.minimum_tau, seed.escaping_flux_m2_s
        )):
            raise ValueError("all outer-well seed parameters must be positive and finite")
        if seed.turning_path:
            path = np.asarray(seed.turning_path)
            if (path.ndim != 2 or path.shape[1] != 2 or not np.all(np.isfinite(path))
                    or path[0, 0] != 0 or path[-1, 0] != 1 or np.any(np.diff(path[:, 0]) <= 0)):
                raise ValueError("the outer-well seed path must have increasing coordinates from 0 to 1")
    return _fixed_native.presheath(reservoir, emission, branch, seed, nodes, order, far_tau, replacement)
