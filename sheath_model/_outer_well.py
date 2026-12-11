"""Quasineutral collocation between an outer valley and the sheath edge.

The potential nodes are fixed between the valley and the edge band and their distances tau are unknown, which
resolves the fold of the neutral curve at the edge. The profile is linear in tau between nodes; a cubic spline
through the nodes carries the fold condition and the monotonicity check. With the conserving replacement every
interval between nodes also has an amplitude of the replacement targets, set by the same electron flux at every node.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import root

from ._outer_kinetics import OuterProfile, ScaledProfile


@dataclass(frozen=True)
class OuterWellSeed:
    """Continuation seed for the surface side of an outer minimum."""

    minimum_depth_v: float
    band_above_minimum_v: float
    minimum_tau: float
    escaping_flux_m2_s: float
    turning_path: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class TurningRegion:
    """Collocated profile from the sheath edge (tau = 0) to the outer minimum."""

    seed: OuterWellSeed
    wall: float
    potential_v: np.ndarray
    tau: np.ndarray
    current: float
    neutrality_error: float
    profile: OuterProfile
    amplitude: np.ndarray | None = None


def replacement_targets(reservoir, energy_ev):
    """Outward and inward replacement targets of the outer region.

    Outputs are reduced distributions per velocity measured in sqrt(eV): the far outward and inward distributions,
    and for a negative far normal energy the far zero-speed value.
    """
    speed = np.sqrt(np.maximum(np.asarray(energy_ev, dtype=float), 0.0))
    return reservoir.phase(-speed), reservoir.phase(speed)


def _cosine_mesh(nodes):
    return (1 - np.cos(np.linspace(0, np.pi, nodes))) / 2


class _TurningGrid:
    """Cluster potential nodes at the endpoints and split at 0 V when crossed."""

    def __init__(self, nodes, split):
        self.split = split
        split_at = 2*nodes//3
        self.mesh = _cosine_mesh(nodes)
        self.left = _cosine_mesh(split_at+1)
        self.right = _cosine_mesh(nodes-split_at)

    def points(self, depth, gap):
        if not self.split:
            return self.mesh
        cross = math.sqrt(depth / gap)
        return np.r_[cross*self.left, cross + (1-cross)*self.right[1:]**2]

    def spline(self, depth, gap, tau, inspect=False):
        if not self.split:
            path = CubicSpline(self.mesh, tau)
            extrema = path.derivative().roots(extrapolate=False) if inspect else ()
            return path, path(1.0, 1), extrema
        cross = math.sqrt(depth / gap)
        left = CubicSpline(self.left, tau[:len(self.left)])
        right = CubicSpline(self.right, tau[len(self.left)-1:])

        def path(s):
            s = np.asarray(s)
            left_s = np.minimum(s/cross, 1)
            right_s = np.sqrt(np.maximum((s-cross)/(1-cross), 0))
            return np.where(s <= cross, left(left_s), right(right_s))

        extrema = ()
        if inspect:
            left_roots = left.derivative().roots(extrapolate=False)
            right_roots = right.derivative().roots(extrapolate=False)
            extrema = np.r_[cross*left_roots, cross, cross + (1-cross)*right_roots**2]
        return path, right(1.0, 1)/(2*(1-cross)), extrema


def _moments(orbits, path, s, depth, gap, wall, amplitude=None):
    """Net electron excess at the potential nodes, normalized wall current and the outer profile of a trial path.

    amplitude scales the replacement targets on the intervals, counted from the edge.
    """
    tau, potential = path(s), gap*s*s - depth
    band = float(potential[-1])
    if amplitude is None:
        profile = OuterProfile(orbits, tau[::-1], potential[::-1], 1.0, wall, band)
    else:
        profile = ScaledProfile(orbits, tau[::-1], potential[::-1], 1.0, wall, band, amplitude)
    density = profile.densities()[::-1]
    current = profile.wall_flux() - orbits.emission.flux_above(wall - band) - orbits.ion_flux
    return density - orbits.ions(potential), current, profile


def solve_turning_region(orbits, seed, nodes, conserve=False):
    """Solve neutrality, the edge fold and wall current for the turning path.

    With conserve the amplitude of every interval is solved as well, from the same electron flux at every node as at
    the edge. The wall equation sets that flux; comparing every node with the ion flux instead would mix the
    quadratures of the wall and the node fluxes, and a thin interval answers their difference with a large amplitude.
    """
    d0, gap0 = seed.minimum_depth_v, seed.band_above_minimum_v
    grid = _TurningGrid(nodes, gap0 > d0)
    free = nodes - 1 if conserve else 0
    # The path is solved in units of the seed's minimum distance, so a thin turning region keeps its resolution:
    # first as logarithms of its node increments, which keeps the nodes ordered and avoids spurious reversed roots,
    # then as the node distances themselves, which converge better from a seed close to a very thin region.
    unit = seed.minimum_tau
    logarithmic = True

    def nodes_tau(path_pars):
        if logarithmic:
            return unit*np.r_[np.cumsum(np.exp(path_pars[::-1]))[::-1], 0.0]
        return unit*np.r_[path_pars, 0.0]

    def split(pars):
        """Path parameters, logarithmic levels and amplitudes of a parameter vector."""
        return pars[:nodes - 1], pars[nodes - 1:nodes + 2], pars[nodes + 2:] if conserve else None

    def residual(pars):
        path_pars, levels, amplitude = split(pars)
        if (not np.all(np.isfinite(pars)) or np.max(np.abs(path_pars)) > 60 or np.any(np.abs(levels) > 27)):
            return np.full(pars.shape, 1e3)
        depth, gap, barrier = np.exp(levels)
        if gap-depth >= orbits.ion_limit or barrier <= depth or (grid.split and gap <= depth):
            return np.full(pars.shape, 1e3)
        if conserve and not 0 < np.min(amplitude) <= np.max(amplitude) <= 3:
            return np.full(pars.shape, 1e3)
        path, fold, _ = grid.spline(depth, gap, nodes_tau(path_pars))
        excess, current, profile = _moments(orbits, path, grid.points(depth, gap), depth, gap, barrier - depth,
                                            amplitude)
        values = np.r_[excess, fold/unit, current]
        if conserve:
            flux = profile.node_fluxes()
            values = np.r_[values, flux[1:] - flux[0]]
        return values

    def jacobian(pars):
        base = residual(pars)
        increments = 1e-7 * np.maximum(1.0, np.abs(pars))
        return np.column_stack([(residual(pars + step) - base) / dv
                                for step, dv in zip(np.diag(increments), increments)])

    b0 = orbits.emission.barrier(seed.escaping_flux_m2_s / (orbits.speed*orbits.density))
    s0 = grid.points(d0, gap0)
    tau0 = seed.minimum_tau*(1-s0[:-1])**2
    if seed.turning_path:
        path_seed = np.asarray(seed.turning_path)
        tau0 = np.interp(s0[:-1], path_seed[:, 0], path_seed[:, 1])
    increments = -np.diff(np.r_[tau0, 0.0])
    if np.any(increments <= 0) and seed.turning_path:
        # An accepted path may reverse by up to 1e-3 of its length; start from the parabola then.
        tau0 = seed.minimum_tau*(1-s0[:-1])**2
        increments = -np.diff(np.r_[tau0, 0.0])
    if np.any(increments <= 0):
        raise ArithmeticError("the outer-well seed path must decrease toward the edge")
    levels = np.r_[np.log([d0, gap0, max(b0, 1.001*d0)]), np.ones(free)]
    # Quadrature noise leaves about 1e-9 of the far density in a thin turning region.
    sol = root(residual, np.r_[np.log(increments/unit), levels], jac=jacobian, options={"xtol": 3e-10})
    if not np.max(np.abs(residual(sol.x))) <= 1e-8:
        logarithmic = False
        sol = root(residual, np.r_[tau0/unit, levels], jac=jacobian, options={"xtol": 3e-10})
    if not np.max(np.abs(residual(sol.x))) <= 1e-8:
        raise ArithmeticError(f"outer minimum collocation did not converge: {sol.message}")
    path_pars, levels, amplitude = split(sol.x)
    depth, gap, barrier = np.exp(levels)
    mesh = grid.points(depth, gap)
    path, _, critical = grid.spline(depth, gap, nodes_tau(path_pars), inspect=True)
    tau = path(mesh)
    escaping = orbits.emission.flux_above(barrier)*orbits.speed*orbits.density
    new_seed = OuterWellSeed(depth, gap, tau[0], escaping, tuple(zip(mesh, tau)))
    if not grid.split and gap > depth:
        return solve_turning_region(orbits, new_seed, nodes, conserve)
    sample = np.unique(np.r_[np.linspace(0, 1, 4*nodes), mesh, critical[np.isfinite(critical)]])
    smooth = path(sample)
    reversal = max(np.max(np.maximum.accumulate(smooth[::-1])[::-1] - smooth), np.max(np.diff(tau), initial=0.0))
    # The spline wiggles between nodes by about 1e-4 of a thin region; a spurious root reverses by a percent.
    if tau[0] <= 0 or reversal > 1e-3*tau[0]:
        raise ArithmeticError(f"outer minimum path reverses by {reversal:g} in tau")
    excess, current, profile = _moments(orbits, path, mesh, depth, gap, barrier - depth, amplitude)
    return TurningRegion(new_seed, barrier - depth, (gap*mesh**2 - depth)[::-1], tau[::-1], current,
                         np.max(np.abs(excess)), profile, None if amplitude is None else np.array(amplitude))
