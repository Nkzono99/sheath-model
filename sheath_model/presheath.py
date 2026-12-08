"""Fixed far-wind sheath matched to an electron-replacement outer region."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from ._constants import EPS0, QE
from ._fixed_orbits import FixedReservoirOrbits
from ._outer_well import OuterWellSeed, replacement_targets as replacement_targets, returning, solve_turning_region
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission, classify_branch


@dataclass(frozen=True)
class PresheathSolution:
    """Thin collisionless sheath in m and outer region in optical distance tau."""

    branch: Literal["A", "B_out", "B_nw", "C"]
    wall_potential_v: float
    band_potential_v: float
    minimum_potential_v: float | None
    outer_tau: np.ndarray
    outer_potential_v: np.ndarray
    sheath_z_m: np.ndarray
    sheath_potential_v: np.ndarray
    sheath_field_v_m: np.ndarray
    current_residual_a_m2: float
    outer_neutrality_residual_m3: float
    outer_well_seed: OuterWellSeed | None = None


class _Presheath(FixedReservoirOrbits):
    def upward(self, depth, wall, tau_start, psi_start, extent):
        """March from the band or valley toward the fixed far reservoir."""
        taus, depths = [tau_start], [psi_start]
        psi = np.asarray(psi_start)
        photo = self.photo_density(wall, -psi, depth)
        replacement = self.passing(psi, depth, -1)
        reflected = self.panel(lambda v: self.wind(psi+v*v, 1)-self.wind(psi+v*v, -1),
                               0.0, math.sqrt(depth-psi))
        incoming = self.passing(psi, 0.0, 1)
        initial = incoming + self.passing(psi, 0.0, -1) + reflected + np.exp(-tau_start)*(photo-replacement)
        step, max_error = 0.002, abs(initial-self.ions(-psi))
        while taus[-1] < extent and depths[-1] > 1e-8:
            tau = min(taus[-1] + step, extent)
            old_psi = np.array(depths[::-1])
            old_tau = np.array(taus[::-1])

            def excess(psi):
                history = np.r_[psi, old_psi]
                times = np.r_[tau, old_tau]
                cuts = np.unique(np.sqrt(np.maximum(np.r_[history, depth] - psi, 0.0)))
                speeds = cuts[:-1, None] + np.diff(cuts)[:, None]*self.x
                energy = psi + speeds**2
                turn = np.interp(energy, history, times)
                reflected = (self.wind(energy, 1) - self.wind(energy, -1))*np.exp(turn-tau)
                excess_reflected = np.sum(reflected * np.diff(cuts)[:, None] * self.w)
                passing_delta = self.photo_density(wall, -psi, depth) - self.passing(np.asarray(psi), depth, -1)
                return (self.passing(np.asarray(psi), 0, 1) + self.passing(np.asarray(psi), 0, -1)
                        + excess_reflected + np.exp(-tau)*passing_delta - self.ions(-psi))

            psi = _first_root_below(excess, depths[-1], 0.0, max(depths[-1]*1e-4, 1e-12))
            if psi is None:
                raise ArithmeticError(f"lost the upward neutral branch at tau={tau:g}")
            max_error = max(max_error, abs(excess(psi)))
            taus.append(tau)
            depths.append(psi)
            step = min(0.05, step * 1.3)
        return np.array(taus), -np.array(depths), max_error

    def above_positive_edge(self, depth, wall, band, extent):
        """Follow the outer neutral potential from a positive edge band toward the far reservoir.

        While the outer potential stays positive, no far electron with E >= 0 turns outside the sheath, so
        the outward electrons only relax from the edge population toward the far wind; the band
        -phi <= E < 0 stays trapped at the zero-speed far value.
        """
        def excess(phi, tau):
            phi = np.asarray(phi, dtype=float)
            psi = -phi
            steady = (self.passing(psi, 0.0, 1) + self.passing(psi, 0.0, -1) + self.trapped_density(phi)
                      - self.ions(phi))
            reflected = self.panel(lambda v: self.wind(v*v - phi[..., None], 1) - self.wind(v*v - phi[..., None], -1),
                                   np.sqrt(phi), np.sqrt(phi + depth))
            edge = self.photo_density(wall, phi, depth) - self.passing(psi, depth, -1) + reflected
            return steady + math.exp(-tau)*edge

        taus, phis = [0.0], [band]
        step, max_error = 0.002, abs(float(excess(band, 0.0)))
        while taus[-1] < extent:
            tau = min(taus[-1] + step, extent)
            phi = _rising_root_near(lambda p: excess(p, tau), phis[-1], 0.0, 0.95*self.ion_limit)
            if phi is None:
                raise ArithmeticError(f"the outer potential reaches 0 V at tau={tau:g}, where far electrons "
                                      "would turn outside the sheath")
            if abs(phi - phis[-1]) > 0.05*phis[-1] + 1e-12:
                if step < 1e-7:
                    raise ArithmeticError(f"the outer neutral branch folds at tau={taus[-1]:g}")
                step /= 4
                continue
            max_error = max(max_error, abs(float(excess(phi, tau))))
            taus.append(tau)
            phis.append(phi)
            step = min(0.05, step * 1.3)
        return np.array(taus), np.array(phis), max_error

    def edge_above_valley(self, depth):
        """Neutral edge height above a valley at -depth and the mean charge excess below it.

        The edge is the first rise of the excess to zero. An edge above 0 V is searched only when none lies
        below it.
        """
        if not 0 < self.escape_for_zero_current(depth) <= self.source:
            return math.nan, math.nan
        wall = self.barrier(depth) - depth

        def excess(h):
            return self.upstream_edge_excess(np.asarray(h), depth, wall)

        h = depth * np.linspace(0, 1, 750)**2
        values = excess(h)
        indices = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
        if not indices.size:
            top = 0.95*self.ion_limit
            h = depth + np.r_[0.0, np.geomspace(1e-12*top, top, 400)]
            values = excess(h)
            indices = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
        if not indices.size:
            return math.nan, math.nan
        i = indices[0]
        edge = brentq(excess, h[i], h[i+1], xtol=1e-15)
        if edge <= depth:
            y = math.sqrt(edge)*self.x
            integral = math.sqrt(edge) * np.dot(2*y*self.w, excess(y*y))
        else:
            # The trapped density has a square-root cusp at 0 V, so integrate each side separately.
            integral = np.sum(self.panel(excess, np.array([0.0, depth]), np.array([depth, edge])))
        return edge, integral / edge

    def inside_well(self, depth_hint, extent):
        candidate = self.edge_above_valley
        # An edge above 0 V can sit over a valley much shallower than the seed.
        scan = depth_hint * np.r_[np.geomspace(1e-4, 0.4, 30, endpoint=False), 1 - np.geomspace(0.6, 1e-10, 90)]
        values = np.array([candidate(d)[1] for d in scan])
        def boundary_window(shallow, deep):
            # The edge appears at a depth with a positive mean excess; a scan step can jump past that window.
            left, right = shallow, deep
            for _ in range(60):
                mid = (left + right) / 2
                if mid in (left, right):
                    break
                value = candidate(mid)[1]
                if not math.isfinite(value):
                    left = mid
                elif value < 0:
                    right = mid
                else:
                    return mid, value
            return shallow, math.nan

        def closing_window(shallow, deep):
            # The edge disappears again where it reaches the far potential; the last depths before that have a
            # negative mean excess, and a scan step can jump past them as well.
            left, right = shallow, deep
            for _ in range(60):
                mid = (left + right) / 2
                if mid in (left, right):
                    break
                value = candidate(mid)[1]
                if not math.isfinite(value):
                    right = mid
                elif value > 0:
                    left = mid
                else:
                    return mid, value
            return deep, math.nan

        bracket = None
        for i in range(len(scan) - 1):
            if np.isfinite(values[i] + values[i+1]) and np.signbit(values[i]) != np.signbit(values[i+1]):
                bracket = scan[i], scan[i+1]
                break
            if not np.isfinite(values[i]) and np.isfinite(values[i+1]) and values[i+1] < 0:
                depth, value = boundary_window(scan[i], scan[i+1])
                if math.isfinite(value):
                    bracket = depth, scan[i+1]
                    break
            if np.isfinite(values[i]) and values[i] > 0 and not np.isfinite(values[i+1]):
                depth, value = closing_window(scan[i], scan[i+1])
                if math.isfinite(value):
                    bracket = scan[i], depth
                    break
        if bracket is None:
            raise ArithmeticError("no neutral, field-free edge found above the inner valley")
        d = brentq(lambda d: candidate(d)[1], *bracket, xtol=1e-15)
        h, _ = candidate(d)
        band = h - d
        wall = self.barrier(d) - d
        self.check_wall(wall, -d)
        if band > 0:
            tau, outer_phi, err = self.above_positive_edge(d, wall, band, extent)
        else:
            tau, outer_phi, err = self.upward(d, wall, 0, -band, extent)

        left = self.sheath_segment(lambda h: self.surface_excess(h, d, wall), -d, wall, 1)
        right = self.sheath_segment(lambda h: self.upstream_edge_excess(h, d, wall), -d, band, 1,
                                    asymptotic=True)
        z = np.r_[left[0][-1] - left[0][::-1], left[0][-1] + right[0][1:]]
        phi = np.r_[left[1][::-1], right[1][1:]]
        field = np.r_[left[2][::-1], -right[2][1:]]
        return self.result("A", wall, band, -d, tau, outer_phi, (z, phi, field), 0, err)

    def outer_well(self, seed, nodes, extent):
        region = solve_turning_region(self, seed, nodes)
        depth = region.seed.minimum_depth_v
        wall = region.wall
        band = region.seed.band_above_minimum_v - depth
        self.check_wall(wall, band)
        tau_min = region.seed.minimum_tau
        far_tau, far_phi, err = self.upward(depth, wall, tau_min, depth, tau_min+extent)
        inner = self.monotone_wall(band, wall, depth, lambda energy: region.returning_phase(self, energy))
        return self.result("B_out", wall, band, -depth, np.r_[region.tau[::-1], far_tau[1:]],
                           np.r_[region.potential_v[::-1], far_phi[1:]], inner, region.current,
                           max(err, region.neutrality_error), region.seed)

    def no_well(self, extent):
        # Without a valley every far electron reaches the wall and returning electrons only add to them, so the
        # wall current is at least escape(0) - source: it cannot vanish when every emitted electron escapes at 0 V.
        if self.escape_for_zero_current(0) > self.source:
            raise ArithmeticError("every emitted electron escapes at 0 V, so no monotone outer solution carries "
                                  "zero current")
        g0 = self.wind(0.0, 1)
        far_outward = self.passing(np.asarray(0.0), 0, -1)

        def march(wall):
            taus, depths = [extent + 6, extent], [0.0, 0.0]
            err = 0.0
            while taus[-1] > 0:
                tau = max(0.0, taus[-1] - (0.1 if taus[-1] > 1.0 else 0.02))
                past_psi = np.array(depths[::-1])
                past_tau = np.array(taus[::-1])

                def back(energy, psi):
                    turn = np.interp(energy, np.r_[psi, past_psi], np.r_[tau, past_tau])
                    return returning(self.photo(energy, wall), g0, g0, turn, tau)

                def excess(psi):
                    cuts = np.sqrt(np.maximum(np.r_[psi, past_psi] - psi, 0))
                    below = np.sum(self.split_panel(lambda v: back(psi+v*v, psi), cuts[:-1], cuts[1:], -psi, wall))
                    wind = self.passing(np.asarray(psi), 0, 1) + (1-np.exp(-tau))*(
                        self.passing(np.asarray(psi), 0, -1) + g0*math.sqrt(-psi))
                    return (wind + np.exp(-tau)*self.photo_density(wall, -psi)
                            + below - self.ions(-psi))

                floor = max(depths[-1] - 4, -0.999999*self.ion_limit)
                psi = _first_root_below(excess, depths[-1], floor, max(1e-14, abs(depths[-1])*1e-3))
                if psi is None:
                    return None
                err = max(err, abs(excess(psi)))
                taus.append(tau)
                depths.append(psi)
            psi = depths[-1]
            cuts = np.sqrt(np.maximum(np.asarray(depths[::-1])-psi, 0))
            flux = np.sum(self.split_panel(lambda v: v*back(psi+v*v, psi), cuts[:-1], cuts[1:], -psi, wall))
            current = self.influx(0) + flux - self.emission.flux_above(wall + psi) - self.ion_flux
            return current, np.array(taus[::-1]), np.array(depths[::-1]), err

        def current(wall):
            profile = march(wall)
            return profile[0] if profile is not None else math.nan

        def wall_at(fraction):
            # Escaping emission at 0 V as a fraction of the outward far-wind density.
            def gap(wall):
                return self.photo_density(wall, 0.0, 0.0) - fraction*far_outward

            if gap(0.0) <= 0:
                return math.nan
            top = 1.0
            while gap(top) > 0 and top < 1e6:
                top *= 2
            return brentq(gap, 0.0, top, xtol=1e-14)

        grid = np.r_[np.linspace(0.02, 0.98, 18), np.arange(0.981, 0.996, 0.001)]
        previous = None
        for fraction in reversed(grid):
            wall = wall_at(fraction)
            value = current(wall) if math.isfinite(wall) else math.nan
            if math.isfinite(value):
                if previous is not None and (value == 0 or np.signbit(value) != np.signbit(previous[1])):
                    wall = brentq(current, previous[0], wall, xtol=1e-12)
                    break
                previous = wall, value
            else:
                previous = None
        else:
            raise ArithmeticError("no current-balanced monotone outer solution found")
        residual, tau, psi, err = march(wall)
        band = -psi[0]
        self.check_wall(wall, band)

        def back(energy):
            turn = np.interp(energy, psi, tau)
            return returning(self.photo(energy, wall), g0, g0, turn, 0)

        inner = self.monotone_wall(band, wall, 0, back)
        return self.result("B_nw", wall, band, None, tau[:-1], -psi[:-1], inner, residual, err)

    def weak_emission(self, extent):
        def balance(depth):
            return self.escape_for_zero_current(depth) - self.source

        top = 1.0
        while balance(top) > 0 and top < 1e12:
            top *= 2
        if balance(0) <= 0 or balance(top) >= 0:
            raise ArithmeticError("no negative wall potential balances the fixed reservoir and source")
        d = brentq(balance, 0, top, xtol=1e-13)
        # The sheath edge is where the charge turns from ion rich to neutral; an electron-rich layer at the wall
        # (a plane just above a valley) lies inside the sheath and only lowers the wall field.
        edge = _first_rising_root_below(lambda psi: self.upstream_edge_excess(np.asarray(d-psi), d, -d),
                                        d, 0.0, max(d*1e-5, 1e-12))
        if edge is None or edge >= d:
            raise ArithmeticError("no negative-potential neutral edge found above the wall")
        tau, outer_phi, err = self.upward(d, -d, 0, edge, extent)
        inner = self.sheath_segment(
            lambda x: -self.upstream_edge_excess(d-edge-x, d, -d), -edge, -d, -1,
            asymptotic_start=True
        )
        z, phi, field = inner
        return self.result("C", -d, -edge, -d, tau, outer_phi,
                           (z[-1]-z[::-1], phi[::-1], -field[::-1]), balance(d), err)

    def check_wall(self, wall, lower):
        if not lower < wall < self.ion_limit:
            raise ArithmeticError("wall is outside the unblocked positive-drop ion fluid branch")

    def monotone_wall(self, band, wall, depth, back):
        def excess(delta):
            phi = band + delta
            zero = np.sqrt(np.maximum(phi, delta))
            low, top = np.sqrt(delta), np.sqrt(phi + depth)
            middle = np.clip(zero, low, top)
            returning = self.split_panel(lambda v: back(v*v-phi[:, None]), low, middle, phi, wall)
            returning += self.split_panel(lambda v: back(v*v-phi[:, None]), middle, top, phi, wall)
            photo = self.photo_density(wall, phi) + self.photo_density(wall, phi, high=-band)
            return self.passing(-phi, depth, 1) + photo + returning - self.ions(phi)

        z, phi, field = self.sheath_segment(excess, band, wall, 1, asymptotic_start=True)
        return z[-1]-z[::-1], phi[::-1], field[::-1]

    def sheath_segment(self, excess, start, end, direction, *, asymptotic=False, asymptotic_start=False):
        span = abs(end-start)
        y = np.linspace(0, math.sqrt(span), 1800)
        h = y*y
        density = excess(h)
        factor = 2*QE*self.density/EPS0
        field_squared = factor * cumulative_trapezoid(2*y*density, y, initial=0)
        # The field vanishes at a neutral edge, where only the trapezoid error is left. The half-resolution sum
        # measures that error, so a weak-field sheath is not rejected for it.
        coarse = factor * cumulative_trapezoid(2*y[::2]*density[::2], y[::2], initial=0)
        quadrature_error = np.max(np.abs(field_squared[::2] - coarse)) / 3
        floor = max(2e-9, np.max(np.abs(field_squared))*1e-8, 4*quadrature_error)
        if np.min(field_squared) < -floor:
            raise ArithmeticError("Poisson first integral is negative on the collisionless segment")
        stop = -4 if asymptotic else None
        begin = 8 if asymptotic_start else 0
        e = np.sqrt(np.maximum(field_squared[begin:stop], 0))
        y = y[begin:stop]
        if np.any(e[1:] <= 0) or (asymptotic_start and e[0] <= 0):
            raise ArithmeticError("collisionless segment has an unresolved zero field")
        integrand = np.empty_like(e)
        integrand[1:] = 2*y[1:]/e[1:]
        # At a simple minimum E is proportional to sqrt(phi-phi_min).
        integrand[0] = 2*y[0]/e[0] if y[0] else integrand[1]
        z = cumulative_trapezoid(integrand, y, initial=0)
        return z, start + direction*y*y, e

    def result(self, branch, wall, band, minimum, taus, outer, inner, current, error, seed=None):
        return PresheathSolution(branch, wall, band, minimum, taus, outer, *inner,
                                 current*QE*self.speed*self.density, error*self.density, seed)


def _first_root_below(function, upper, floor, step):
    right, f_right = upper, function(upper)
    while right > floor:
        left = max(right - step, floor)
        if left == right:
            return None
        f_left = function(left)
        if f_left == 0 or np.signbit(f_left) != np.signbit(f_right):
            return brentq(function, left, right, xtol=1e-15)
        right, f_right = left, f_left
        step *= 1.5
    return None


def _rising_root_near(function, guess, floor, ceiling):
    """Root next to guess where the function rises through zero, kept inside (floor, ceiling)."""
    value = function(guess)
    if value == 0:
        return guess
    step = max(abs(guess)*1e-4, 1e-12)
    near = guess
    upward = value < 0
    while True:
        far = min(near + step, ceiling) if upward else max(near - step, floor)
        if far == near:
            return None
        f_far = function(far)
        if (f_far >= 0) if upward else (f_far < 0):
            low, high = (near, far) if upward else (far, near)
            return brentq(function, low, high, xtol=1e-15)
        near = far
        step *= 1.5


def _first_rising_root_below(function, upper, floor, step):
    """First root below upper where the function turns from negative above it to nonnegative below it."""
    right, f_right = upper, function(upper)
    while right > floor:
        left = max(right - step, floor)
        if left == right:
            return None
        f_left = function(left)
        if f_right < 0 <= f_left:
            return left if f_left == 0 else brentq(function, left, right, xtol=1e-15)
        right, f_right = left, f_left
        step *= 1.5
    return None


def solve_presheath(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission,
                    branch: Literal["A", "B_out", "B_nw", "C"], *,
                    seed: OuterWellSeed | None = None, nodes: int = 65, order: int = 96,
                    far_tau: float = 16.0) -> PresheathSolution:
    """Solve one branch of the collisionless sheath plus quasi-neutral outer region.

    The far reservoir is at 0 V with equal total electron and ion densities.
    The emission (half-Maxwellian or binned) is stationary. The outer coordinate is measured
    from the neutral edge, while the sheath profile starts at the wall and
    stops short of its asymptotic neutral edge.
    A numerical failure raises ArithmeticError. Pass a nearby B_out solution's
    outer_well_seed for continuation, especially for shallow outer minima.
    """
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)) or not emission.flux_above(0.0) > 0:
        raise ValueError("the presheath solver requires positive Maxwellian or binned emission")
    if not math.isclose(sum(c.density_m3 for c in reservoir.electrons), reservoir.ion_density_m3, rel_tol=1e-10):
        raise ValueError("the prescribed far reservoir must be neutral")
    if nodes < 9 or nodes % 2 != 1 or order < 24 or not math.isfinite(far_tau) or not 1 <= far_tau <= 50:
        raise ValueError("use an odd node count >= 9, quadrature order >= 24 and far_tau in [1, 50]")
    if seed is not None and branch != "B_out":
        raise ValueError("only B_out uses an outer-well seed")
    model = _Presheath(reservoir, emission, order)
    if branch == "B_nw":
        return model.no_well(far_tau)
    if branch == "C":
        return model.weak_emission(far_tau)
    if branch not in ("A", "B_out"):
        raise ValueError("branch must be A, B_out, B_nw or C")
    if seed is None:
        marginal = classify_branch(reservoir, emission)
        if marginal.neutral_depth_v is None:
            raise ArithmeticError("could not seed the branch from the hypothetical neutral minimum")
        depth = marginal.neutral_depth_v
        if branch == "A":
            return model.inside_well(depth, far_tau)
        flux = reservoir.inward_flux(depth)-reservoir.ion_flux_m2_s
        seed = OuterWellSeed(depth, 0.035*depth, 0.04, flux)
        try:
            return model.outer_well(seed, nodes, far_tau)
        except ArithmeticError:
            seed = OuterWellSeed(0.4*depth, 0.9*depth, 0.8, flux)
    if not all(math.isfinite(v) and v > 0 for v in (
        seed.minimum_depth_v, seed.band_above_minimum_v, seed.minimum_tau, seed.escaping_flux_m2_s
    )):
        raise ValueError("all outer-well seed parameters must be positive and finite")
    if seed.turning_path:
        path = np.asarray(seed.turning_path)
        if (path.ndim != 2 or path.shape[1] != 2 or not np.all(np.isfinite(path))
                or path[0, 0] != 0 or path[-1, 0] != 1 or np.any(np.diff(path[:, 0]) <= 0)):
            raise ValueError("the outer-well seed path must have increasing coordinates from 0 to 1")
    return model.outer_well(seed, nodes, far_tau)
