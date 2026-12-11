"""Fixed far-wind sheath matched to an electron-replacement outer region."""

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, root
from ._constants import EPS0, QE
from ._fixed_orbits import FixedReservoirOrbits
from ._outer_kinetics import LocalReturn, OuterProfile, ScaledProfile, segment_exponents, since_turn
from ._outer_well import OuterWellSeed, replacement_targets as replacement_targets, solve_turning_region
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission, classify_branch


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


class _Presheath(FixedReservoirOrbits):
    def __init__(self, reservoir, emission, order, replacement):
        super().__init__(reservoir, emission, order)
        self.replacement = replacement
        self.conserving = replacement == "conserving"
        if self.conserving:
            # Every height can carry the ion flux only if the far reservoir does.
            far_flux = np.dot(self.weights*self.q, self.wind(self.q**2, 1) - self.wind(self.q**2, -1))
            if not abs(far_flux - self.ion_flux) <= 1e-6*self.ion_flux:
                raise ValueError("the conserving replacement needs a far reservoir without current: its net electron "
                                 f"flux toward the wall is {far_flux/self.ion_flux:.6g} of the ion flux")
        self.kappa = self.time_share_coefficient() if self.conserving else None

    def time_share_coefficient(self):
        """kappa [V^-1/2] of the conserving time share a / (1 - a) = kappa sqrt(-phi).

        Where only far electrons are present at a small negative potential -psi, the incoming ones hold their far
        values and the electron flux equals the ion flux, the replacement creates no net electrons if
        a / (1 - a) = D / H. D = 1/2 int_0^psi (F_in - F_out) dE is the net flux of the far electrons that do not
        reach -psi, which the outward electrons lack against their target, and H = c (n_i - n_F) is the clock times
        their density excess over the target (the far electrons carried to -psi). D / (H sqrt(psi)) tends to kappa
        as psi goes to 0; it is taken from two small depths.
        """
        def ratio(psi):
            root = math.sqrt(psi)
            q = root*self.x
            lacking = root*np.dot(self.w, q*(self.wind(q*q, 1) - self.wind(q*q, -1)))
            target = self.passing(np.asarray(psi), 0.0, 1) + self.passing(np.asarray(psi), 0.0, -1)
            return float(lacking/(self.clock*(self.ions(-psi) - target)*root))

        psi = 1e-3*self.clock**2
        kappa = 2*ratio(psi) - ratio(2*psi)
        if not (math.isfinite(kappa) and kappa >= 0):
            raise ArithmeticError("the conserving replacement has no time share: just below 0 V the far electrons "
                                  "carried there do not fall short of the ion density with a net flux toward the "
                                  "wall")
        return kappa

    def time_share(self, low, high):
        """Share of the replacement rate that is fixed in time on segments with the end potentials low and high."""
        if not self.conserving:
            return 1.0 if self.replacement == "time" else 0.0
        b = self.kappa*np.sqrt(np.maximum(-(np.asarray(low, dtype=float) + np.asarray(high, dtype=float))/2, 0.0))
        return b/(1 + b)

    def exponents(self, energy, low, high, dtau):
        """Replacement exponent of each linear segment (see segment_exponents)."""
        return segment_exponents(energy, low, high, dtau, self.clock, self.time_share(low, high))[0]

    def profile(self, tau, potential, tail, wall, floor, amplitude=None):
        """Orbit moments on an outer profile, with an amplitude of the replacement targets per interval if given."""
        if amplitude is None:
            return OuterProfile(self, tau, potential, tail, wall, floor)
        return ScaledProfile(self, tau, potential, tail, wall, floor, amplitude)

    def march(self, depth, wall, tau, potential, end):
        """Follow the outer neutral potential from the last point of a known profile to tau = end.

        Electrons with E >= depth leave the wall and escape, relaxing from the edge. Far electrons with
        max(0, -phi) <= E < depth turned behind the current point: inside the sheath, where they keep the far inward
        value, or on the profile. Orbits with E < 0 are closed at the far zero-speed value. Far electrons arriving
        from ahead are taken unchanged, so with a drifting reservoir the potential must not fall below 0 V.
        Returns the whole profile and the largest neutrality residual of the new points.
        """
        taus, phis = [float(t) for t in tau], [float(p) for p in potential]
        energy = depth + self.q**2
        ends = np.asarray(phis)
        low, high = np.minimum(ends[:-1], ends[1:]), np.maximum(ends[:-1], ends[1:])
        widths = np.diff(taus)
        theta = np.sum(self.exponents(energy[:, None], low, high, widths), axis=-1)
        change = self.weights*self.q*(self.photo(energy, wall) - self.wind(energy, -1))
        scale = max(abs(p) for p in phis) + 1e-12
        step, error = 0.002, 0.0
        while taus[-1] < end*(1 - 1e-14):
            dtau = min(step, end - taus[-1])
            last = phis[-1]

            def excess(phi):
                now = theta + self.exponents(energy, min(last, phi), max(last, phi), dtau)
                psi = np.asarray(-phi)
                value = (self.passing(psi, 0.0, 1) + self.passing(psi, 0.0, -1) + self.trapped_density(phi)
                         + np.sum(change*np.exp(-now)/np.sqrt(energy + phi)) - self.ions(phi))
                if not self.symmetric and depth > max(-phi, 0.0):
                    value += self.turned_back(phi, depth, np.r_[low, min(last, phi)], np.r_[high, max(last, phi)],
                                              np.r_[widths, dtau], last)
                return float(value)

            # Bracket around the linear extrapolation of the last two points.
            slope = (phis[-1] - phis[-2])/(taus[-1] - taus[-2]) if len(taus) > 1 and taus[-1] > taus[-2] else 0.0
            # Far electrons of a drifting reservoir would turn ahead below min(0, last): no root is taken there.
            floor = -depth if self.symmetric else max(-depth, min(0.0, last))
            guess = min(max(last + slope*dtau, floor), 0.95*self.ion_limit)
            phi = _root_near(excess, guess, floor, 0.95*self.ion_limit, 0.2*abs(slope*dtau))
            if phi is None and floor > -depth and _root_near(excess, guess, -depth, floor, 0.0) is not None:
                raise ArithmeticError(f"the outer potential falls below 0 V at tau={taus[-1] + dtau:g}, where far "
                                      "electrons of the drifting reservoir would turn ahead")
            if phi is None or abs(phi - last) > 0.05*scale:
                if dtau < 1e-7:
                    raise ArithmeticError(f"the outer neutral root vanishes at tau={taus[-1]:g} (phi={last:.3g} V): "
                                          "no potential nearby balances the replaced electrons, as near a sonic "
                                          "ion flow")
                step = dtau/4
                continue
            error = max(error, abs(excess(phi)))
            theta = theta + self.exponents(energy, min(last, phi), max(last, phi), dtau)
            low, high, widths = np.r_[low, min(last, phi)], np.r_[high, max(last, phi)], np.r_[widths, dtau]
            taus.append(taus[-1] + dtau)
            phis.append(phi)
            scale = max(scale, abs(phi))
            step = min(0.05, dtau*1.3)
        return np.array(taus), np.array(phis), error

    def turned_back(self, phi, depth, low, high, widths, last):
        """Excess of the far outward-moving electrons below depth that turned behind, over the far outward value."""
        bottom = max(0.0, -phi)
        speeds = np.sqrt(np.clip(np.r_[bottom, -last, depth] + phi, bottom + phi, depth + phi))
        speeds = np.unique(speeds)
        angle = np.pi*self.x/2
        speed = speeds[:-1, None] + np.diff(speeds)[:, None]*np.sin(angle)**2
        weight = np.diff(speeds)[:, None]*np.pi*np.sin(angle)*np.cos(angle)*self.w
        energy = speed*speed - phi
        theta = since_turn(energy, low, high, widths, self.clock, self.time_share(low, high))
        return np.sum(weight*(self.wind(energy, 1) - self.wind(energy, -1))*np.exp(-theta))

    def conserve_outer(self, tau, potential, wall, floor, start_tau, start_potential, amplitude, new):
        """Outer potentials and amplitudes on the last new nodes of tau that keep the electron flux of the node
        before them.

        potential and amplitude hold the nodes and intervals already solved (at least the edge). The equations are
        neutrality at every new node and the same electron flux there as at the last solved node, in one quadrature.
        The start is interpolated from a profile solved with amplitude 1. Returns the potentials, the amplitudes and
        the largest neutrality residual; neutrality is also checked halfway between the new nodes.
        """
        tau = np.asarray(tau, dtype=float)
        first = tau.size - new
        tail = max(1.0, 0.25*tau[-1])
        fixed, fixed_amplitude = np.asarray(potential, dtype=float), np.asarray(amplitude, dtype=float)

        def build(state):
            return self.profile(tau, np.r_[fixed, state[:new]], tail, wall, floor, np.r_[fixed_amplitude, state[new:]])

        def residual(state):
            if (not np.all(np.isfinite(state)) or np.max(state[:new]) >= self.ion_limit
                    or not 0 < np.min(state[new:]) <= np.max(state[new:]) <= 3):
                return np.full(state.shape, 1e2)
            profile = build(state)
            flux = profile.node_fluxes()
            return np.r_[profile.densities(range(first, tau.size)) - self.ions(state[:new]),
                         flux[first:] - flux[first - 1]]

        state, error = _solve_square(residual, np.r_[np.interp(tau[first:], start_tau, start_potential), np.ones(new)])
        if not error < 1e-8:
            raise ArithmeticError(f"the conserving outer collocation did not converge (residual {error:.2g})")
        profile = build(state)
        middle_tau = (tau[first - 1:-1] + tau[first:])/2
        middle = (profile.potential[first - 1:-1] + profile.potential[first:])/2
        where = range(first, tau.size)
        probe = self.profile(np.insert(tau, where, middle_tau), np.insert(profile.potential, where, middle), tail,
                             wall, floor, np.r_[fixed_amplitude, np.repeat(state[new:], 2)])
        mismatch = np.abs(probe.densities(range(first, probe.potential.size, 2)) - self.ions(middle))
        if np.max(mismatch) > 1e-2:
            raise ArithmeticError(f"the outer neutral potential jumps between nodes (midpoint residual "
                                  f"{np.max(mismatch):.2g} at tau={middle_tau[np.argmax(mismatch)]:.3g})")
        return profile.potential, profile.amplitude[:-1], float(np.max(np.abs(residual(state)[:new])))

    def conserve_decoupled(self, tau, potential, wall, floor, nodes, extent):
        """Conserving outer profile above a sheath that no outer electron but the incoming far ones enters (A with
        a negative edge, C): the wall, valley and edge stay, and the outer potential is solved on
        tau = extent * (k / (nodes - 1))**3 from a profile marched with amplitude 1."""
        grid = extent*np.linspace(0.0, 1.0, nodes)**3
        return (grid, *self.conserve_outer(grid, potential[:1], wall, floor, tau, potential, np.empty(0), nodes - 1))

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

    def inside_well(self, depth_hint, extent, nodes):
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
        if self.conserving and band >= 0:
            # Bound electrons then enter the sheath, whose valley, edge and outer amplitudes must be solved together.
            raise ArithmeticError("the conserving replacement does not solve an edge at or above 0 V over a valley "
                                  "at or below 0 V")
        tau, outer_phi, err = self.march(d, wall, [0.0], [band], extent)
        amplitude = None
        if self.conserving:
            tau, outer_phi, amplitude, err = self.conserve_decoupled(tau, outer_phi, wall, -d, nodes, extent)

        left = self.sheath_segment(lambda h: self.surface_excess(h, d, wall), -d, wall, 1)
        right = self.sheath_segment(lambda h: self.upstream_edge_excess(h, d, wall), -d, band, 1,
                                    asymptotic=True)
        z = np.r_[left[0][-1] - left[0][::-1], left[0][-1] + right[0][1:]]
        phi = np.r_[left[1][::-1], right[1][1:]]
        field = np.r_[left[2][::-1], -right[2][1:]]
        return self.result("A", wall, band, -d, tau, outer_phi, (z, phi, field), 0, err, amplitude=amplitude)

    def outer_well(self, seed, nodes, extent):
        """B_out whose edge is the fold of the outer neutral curve."""
        region = solve_turning_region(self, seed, nodes)
        depth = region.seed.minimum_depth_v
        # Beyond R = 1 the turning region closes onto the A solution: an edge on the valley to the solver tolerance.
        if region.seed.band_above_minimum_v <= 1e-9*depth:
            raise ArithmeticError("the fold edge lies on the outer valley (the A solution)")
        wall = region.wall
        band = region.seed.band_above_minimum_v - depth
        self.check_wall(wall, band)
        tau, phi, err = self.march(depth, wall, region.tau, region.potential_v, region.tau[-1] + extent)
        amplitude = None
        if self.conserving:
            # The solution with amplitude 1 seeds the turning region and the profile beyond the valley. Beyond it
            # the nodes are fixed and spaced quadratically: the density of the electrons turning at the valley varies
            # as a square root there, and a thin interval next to it makes the neutral root ill-conditioned.
            start_tau, start = tau[region.tau.size - 1:] - region.tau[-1], phi[region.tau.size - 1:]
            region = solve_turning_region(self, region.seed, nodes, conserve=True)
            depth = region.seed.minimum_depth_v
            if region.seed.band_above_minimum_v <= 1e-9*depth:
                raise ArithmeticError("the fold edge lies on the outer valley (the A solution)")
            wall = region.wall
            band = region.seed.band_above_minimum_v - depth
            self.check_wall(wall, band)
            tau = np.r_[region.tau, region.tau[-1] + extent*np.linspace(0.0, 1.0, nodes)[1:]**2]
            phi, amplitude, err = self.conserve_outer(tau, region.potential_v, wall, band, region.tau[-1] + start_tau,
                                                      start, region.amplitude, nodes - 1)
        inner = self.flip(self.sheath_segment(self.wall_side(band, wall, region.profile), band, wall, 1,
                                              asymptotic_start=True))
        return self.result("B_out", wall, band, -depth, tau, phi, inner, region.current,
                           max(err, region.neutrality_error), region.profile, region.seed, amplitude)

    def coupled(self, branch, nodes, extent):
        """A with a positive valley, B_nw, or B_out with a regular edge: sheath and outer profile solved together.

        The unknowns are the outer potentials at tau = extent * (k / (nodes - 1))**3, the wall potential and for A
        the valley potential; the equations are neutrality at every node, zero wall current and for A a field-free
        edge (zero Sagdeev area above the valley). Seeds come from the local closure with eta = 1, 0.5 and 0.
        """
        if branch == "B_nw" and self.escape_for_zero_current(0) > self.source:
            # Every far electron reaches the wall and returning electrons only add to them.
            raise ArithmeticError("every emitted electron escapes at 0 V, so no outer solution without a valley "
                                  "carries zero current")
        valley = branch == "A"
        tau = extent*np.linspace(0.0, 1.0, nodes)**3
        tail = max(1.0, 0.25*extent)
        count = nodes
        x, w = self.x, self.w

        base = count + 1 + valley

        def unpack(state):
            """Outer potentials, wall and lowest sheath potential, and the amplitudes if the state carries them."""
            p = state[:count]
            return p, state[count], state[count + 1] if valley else p[0], state[base:] if state.size > base else None

        def residual(state):
            p, wall, floor, amplitude = unpack(state)
            if (not np.all(np.isfinite(state)) or not 0 < floor <= p[0] < wall < self.ion_limit
                    or np.max(p) >= self.ion_limit or (valley and floor >= p[0])
                    or (amplitude is not None and not 0 < np.min(amplitude) <= np.max(amplitude) <= 3)):
                return np.full(state.shape, 1e2)
            profile = self.profile(tau, p, tail, wall, floor, amplitude)
            current = profile.wall_flux() - self.emission.flux_above(wall - floor) - self.ion_flux
            values = np.r_[profile.densities() - self.ions(p), current]
            if valley:
                span = p[0] - floor
                values = np.r_[values, np.dot(2*x*w, self.upstream_side(floor, wall, profile)(span*x*x))]
            if amplitude is not None:
                # The same electron flux at every node as at the edge, where the wall equation sets it.
                flux = profile.node_fluxes()
                values = np.r_[values, flux[1:] - flux[0]]
            return values

        seeds = []
        for eta in (1.0, 0.5, 0.0):
            try:
                seeds.append(self.local_valley(eta) if valley else self.local_edge(eta))
            except ArithmeticError:
                pass
        if not seeds:
            raise ArithmeticError(f"the local closure gives no seed for {branch}")
        failure = "the coupled outer collocation did not converge"
        for wall0, band0, floor0 in seeds:
            for bump in (0.0, 1.0):
                start = band0*np.exp(-tau) + bump*min(0.2*self.clock**2, max(0.3, wall0/2))*(
                    -np.expm1(-tau/0.2))*np.exp(-tau)
                state = np.r_[start, wall0, floor0] if valley else np.r_[start, wall0]
                fit = root(residual, state, method="hybr", options={"xtol": 1e-12})
                if not np.max(np.abs(residual(fit.x))) < 1e-9:
                    continue
                solved = fit.x
                if self.conserving:
                    solved, error = _solve_square(residual, np.r_[solved, np.ones(count - 1)])
                    if not error < 1e-8:
                        failure = f"the conserving outer collocation did not converge (residual {error:.2g})"
                        continue
                try:
                    return self.accept_coupled(branch, solved, tau, tail, unpack, residual)
                except ArithmeticError as error:
                    failure = str(error)
        raise ArithmeticError(failure)

    def accept_coupled(self, branch, state, tau, tail, unpack, residual):
        p, wall, floor, amplitude = unpack(state)
        dip = float(np.min(p))
        if branch != "A" and p[1] > p[0]:
            # The sheath falls to the edge, so a rising outer potential would make the edge a valley.
            raise ArithmeticError(f"the outer potential rises from the {branch} edge")
        if branch == "B_nw" and dip < -1e-6:
            raise ArithmeticError("the outer potential dips below 0 V: an outer valley (B_out)")
        if branch == "B_out" and dip >= -1e-6:
            raise ArithmeticError("the outer potential has no valley below 0 V (B_nw)")
        # A finite jump satisfies neutrality at every node; check the midpoints, which the solver never saw. A jump at
        # the edge leaves a residual in the first interval; a profile that switches between neutral roots from node to
        # node leaves one in later intervals, far above the interpolation error of a smooth profile (below 3e-3).
        middle_tau, middle = (tau[:-1] + tau[1:])/2, (p[:-1] + p[1:])/2
        inner_nodes = range(1, tau.size)
        probe = self.profile(np.insert(tau, inner_nodes, middle_tau), np.insert(p, inner_nodes, middle), tail,
                             wall, floor, None if amplitude is None else np.repeat(amplitude, 2))
        mismatch = np.abs(probe.densities(range(1, probe.potential.size, 2)) - self.ions(middle))
        if mismatch[0] > 1e-3:
            raise ArithmeticError(f"the outer neutral potential jumps at the {branch} edge (midpoint residual "
                                  f"{mismatch[0]:.2g})")
        if np.max(mismatch) > 1e-2:
            raise ArithmeticError(f"the outer neutral potential jumps between nodes (midpoint residual "
                                  f"{np.max(mismatch):.2g} at tau={middle_tau[np.argmax(mismatch)]:.3g})")
        profile = self.profile(tau, p, tail, wall, floor, amplitude)
        values = residual(state)
        self.check_wall(wall, floor)
        if branch == "A":
            left = self.sheath_segment(self.wall_side(floor, wall, profile), floor, wall, 1)
            right = self.sheath_segment(self.upstream_side(floor, wall, profile), floor, p[0], 1, asymptotic=True)
            z = np.r_[left[0][-1] - left[0][::-1], left[0][-1] + right[0][1:]]
            inner = z, np.r_[left[1][::-1], right[1][1:]], np.r_[left[2][::-1], -right[2][1:]]
            minimum = floor
        else:
            inner = self.flip(self.sheath_segment(self.wall_side(floor, wall, profile), floor, wall, 1,
                                                  asymptotic_start=True))
            minimum = dip if branch == "B_out" else None
        return self.result(branch, wall, p[0], minimum, tau, p, inner, values[len(p)],
                           np.max(np.abs(values[:len(p)])), profile, amplitude=amplitude)

    def local_wall(self, floor, eta):
        """Zero-current wall potential of the local closure with a positive lowest sheath potential."""
        need = self.influx(0.0) + 0.5*eta*self.wind(0.0, 1)*floor - self.ion_flux

        def gap(wall):
            return eta*self.emission.flux_above(wall - floor) + (1 - eta)*self.emission.flux_above(wall) - need

        if need <= 0 or gap(floor) < 0:
            return math.nan
        top = floor + 1.0
        while gap(top) > 0 and top < 1e6:
            top *= 2
        return brentq(gap, floor, top, xtol=1e-14) if gap(top) <= 0 else math.nan

    def local_edge(self, eta):
        """Wall, edge and edge potentials of the local closure without a valley."""
        def edge(band):
            wall = self.local_wall(band, eta)
            if not band < wall < self.ion_limit:
                return math.nan
            return float(self.wall_side(band, wall, LocalReturn(self, wall, band, eta))(np.zeros(1))[0])

        bracket = _sign_change(edge, min(0.8*self.ion_limit, 4*self.clock**2)*np.geomspace(1e-6, 1.0, 120))
        if bracket is None:
            raise ArithmeticError("the local closure has no neutral edge without a valley")
        band = brentq(edge, *bracket, xtol=1e-14)
        return self.local_wall(band, eta), band, band

    def local_valley(self, eta):
        """Wall, edge and valley potentials of the local closure with a positive valley."""
        def candidate(valley):
            wall = self.local_wall(valley, eta)
            if not valley < wall < self.ion_limit:
                return math.nan, math.nan
            excess = self.upstream_side(valley, wall, LocalReturn(self, wall, valley, eta))
            span = min(0.95*self.ion_limit, valley + 3*self.clock**2) - valley
            h = span*np.unique(np.r_[np.geomspace(1e-13, 1e-3, 30), np.linspace(0.0, 1.0, 300)**2])
            values = excess(h)
            if not values[0] > 0:
                return math.nan, math.nan
            rising = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
            if not rising.size:
                return math.nan, math.nan
            i = rising[0]
            edge = brentq(lambda v: float(excess(np.array([v]))[0]), h[i], h[i + 1], xtol=1e-15)
            return edge, np.dot(2*self.x*self.w, excess(edge*self.x**2))

        valleys = min(0.5*self.ion_limit, 4*self.clock**2)*np.geomspace(1e-4, 0.98, 120)
        bracket = _sign_change(lambda v: candidate(v)[1], valleys)
        if bracket is None:
            raise ArithmeticError("the local closure has no positive valley")
        valley = brentq(lambda v: candidate(v)[1], *bracket, xtol=1e-14)
        return self.local_wall(valley, eta), valley + candidate(valley)[0], valley

    def weak_emission(self, extent, nodes):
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
        tau, outer_phi, err = self.march(d, -d, [0.0], [-edge], extent)
        amplitude = None
        if self.conserving:
            tau, outer_phi, amplitude, err = self.conserve_decoupled(tau, outer_phi, -d, -d, nodes, extent)
        inner = self.sheath_segment(
            lambda x: -self.upstream_edge_excess(d-edge-x, d, -d), -edge, -d, -1,
            asymptotic_start=True
        )
        z, phi, field = inner
        return self.result("C", -d, -edge, -d, tau, outer_phi,
                           (z[-1]-z[::-1], phi[::-1], -field[::-1]), balance(d), err, amplitude=amplitude)

    def check_wall(self, wall, lower):
        if not lower < wall < self.ion_limit:
            raise ArithmeticError("wall is outside the unblocked positive-drop ion fluid branch")

    def wall_side(self, floor, wall, returns):
        """Charge excess between the lowest sheath potential floor and the wall, as a function of h = phi - floor.

        Emission below -floor turns inside the sheath and returns unchanged; above it the edge return comes back.
        """
        def excess(h):
            phi = floor + np.asarray(h, dtype=float)
            return (2*self.photo_density(wall, phi, high=-floor) + self.photo_density(wall, phi, low=-floor)
                    + returns.returning_density(phi, -floor, -math.inf) - self.ions(phi))
        return excess

    def upstream_side(self, valley, wall, returns):
        """Charge excess between a positive valley and the edge, as a function of h = phi - valley.

        Orbits below -valley are closed between the valley and the outer region, so both legs carry the edge return.
        """
        def excess(h):
            phi = valley + np.asarray(h, dtype=float)
            return (self.photo_density(wall, phi, low=-valley) + returns.returning_density(phi, -math.inf, -valley)
                    - self.ions(phi))
        return excess

    @staticmethod
    def flip(segment):
        z, phi, field = segment
        return z[-1] - z[::-1], phi[::-1], field[::-1]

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
        if asymptotic_start:
            # Next to a neutral edge the field vanishes to rounding; start past the last zero within 1e-3 of the span.
            near = np.flatnonzero((field_squared <= 0) & (h < 1e-3*span))
            begin = max(begin, near[-1] + 1 if near.size else 0)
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

    def result(self, branch, wall, band, minimum, taus, outer, inner, current, error, returns=None, seed=None,
               amplitude=None):
        end = float(outer[-1])
        if abs(end) > 0.01*self.clock**2:
            # The far reservoir can have another neutral potential, which the outer region then settles at.
            raise ArithmeticError(f"the outer potential settles at {end:.3g} V by tau={taus[-1]:g} instead of "
                                  "returning to the far 0 V")
        energy, phase, bins = returns.return_table() if returns is not None else (np.empty(0),)*3
        unit = self.speed*self.density
        taus, outer = np.asarray(taus, dtype=float), np.asarray(outer, dtype=float)
        # Emission above -floor leaves the sheath: the valley for A and the wall for C, the edge otherwise.
        floor = minimum if branch in ("A", "C") else band
        fluxes = self.profile(taus, outer, max(1.0, 0.25*taus[-1]), wall, floor, amplitude).node_fluxes()
        share = np.broadcast_to(self.time_share(np.minimum(outer[:-1], outer[1:]), np.maximum(outer[:-1], outer[1:])),
                                (taus.size - 1,)).copy()
        amplitude = np.ones(taus.size - 1) if amplitude is None else np.array(amplitude, dtype=float)
        return PresheathSolution(branch, self.replacement, wall, band, minimum, taus, outer,
                                 (fluxes - self.ion_flux)*QE*unit, share, amplitude, self.kappa, *inner,
                                 current*QE*unit, error*self.density, energy, 0.5*phase*unit, bins*unit, seed)


def _solve_square(residual, state):
    """Root of a square system and its largest residual. The far nodes barely feel their amplitudes, so where the
    hybrid step stalls a Levenberg-Marquardt pass is tried from its result (or from the start, if that went far)."""
    fit = root(residual, state, method="hybr", options={"xtol": 1e-12})
    error = np.max(np.abs(residual(fit.x)))
    if not error < 1e-9:
        other = root(residual, fit.x if error < 1e-4 else state, method="lm",
                     options={"xtol": 1e-13, "ftol": 1e-13, "maxiter": 60*len(state)})
        if np.max(np.abs(residual(other.x))) < error:
            fit = other
    return fit.x, float(np.max(np.abs(residual(fit.x))))


def _sign_change(function, grid):
    """First bracket of a sign change of function on grid; where it is undefined (nan) next to a defined value, the
    cell is bisected toward the undefined side, since a narrow defined window can hold the change."""
    values = [function(x) for x in grid]
    for i in range(len(grid) - 1):
        a, b, fa, fb = grid[i], grid[i + 1], values[i], values[i + 1]
        if math.isfinite(fa) and math.isfinite(fb):
            if fa == 0 or np.signbit(fa) != np.signbit(fb):
                return a, b
            continue
        if math.isfinite(fa) == math.isfinite(fb):
            continue
        defined, undefined, reference = (a, b, fa) if math.isfinite(fa) else (b, a, fb)
        for _ in range(50):
            middle = (defined + undefined)/2
            value = function(middle)
            if not math.isfinite(value):
                undefined = middle
            elif value == 0 or np.signbit(value) != np.signbit(reference):
                return min(defined, middle), max(defined, middle)
            else:
                defined = middle
    return None


def _root_near(function, guess, floor, ceiling, width=0.0):
    """Neutral root nearest to guess inside (floor, ceiling), from a bracket widened on both sides."""
    value = function(guess)
    if value == 0:
        return guess
    width = max(width, abs(guess)*1e-4, 1e-9)
    left = right = guess
    f_left = f_right = value
    for _ in range(80):
        lo, hi = max(floor, guess - width), min(ceiling, guess + width)
        if lo < left:
            f_lo = function(lo)
            if f_lo == 0 or np.signbit(f_lo) != np.signbit(f_left):
                return brentq(function, lo, left, xtol=1e-15)
            left, f_left = lo, f_lo
        if hi > right:
            f_hi = function(hi)
            if f_hi == 0 or np.signbit(f_hi) != np.signbit(f_right):
                return brentq(function, right, hi, xtol=1e-15)
            right, f_right = hi, f_hi
        if lo <= floor and hi >= ceiling:
            return None
        width *= 1.8
    return None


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


def _branch_order(reservoir, emission):
    """Branches in the order solve_presheath tries them when none is given (see its docstring)."""
    all_escape = reservoir.inward_flux(0.0) - reservoir.ion_flux_m2_s >= emission.flux_above(0.0)
    # Without an electron-rich valley at or below 0 V only a positive valley can be A, and A fails fast where it is
    # absent while B_out and B_nw do not.
    a_side = classify_branch(reservoir, emission).outcome in ("A", "no_minimum")
    if all_escape:
        return ("C", "A", "B_nw", "B_out") if a_side else ("C", "B_nw", "B_out", "A")
    return ("A", "B_out", "B_nw", "C") if a_side else ("B_out", "B_nw", "A", "C")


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
    if branch is None:
        failures = []
        for name in _branch_order(reservoir, emission):
            try:
                return _solve_branch(reservoir, emission, name, seed if name == "B_out" else None, nodes, order,
                                     far_tau, replacement)
            except ArithmeticError as error:
                failures.append(f"{name}: {error}")
        raise ArithmeticError("; ".join(failures))
    return _solve_branch(reservoir, emission, branch, seed, nodes, order, far_tau, replacement)


def _solve_branch(reservoir, emission, branch, seed, nodes, order, far_tau, replacement):
    model = _Presheath(reservoir, emission, order, replacement)
    if branch == "C":
        return model.weak_emission(far_tau, nodes)
    if branch == "B_nw":
        return model.coupled("B_nw", nodes, far_tau)
    if seed is not None:
        return model.outer_well(seed, nodes, far_tau)
    failures = []
    criterion = classify_branch(reservoir, emission)
    depth = criterion.neutral_depth_v
    if branch == "A":
        # A valley at or below 0 V decouples the sheath from the outer region; a positive one does not.
        if depth is not None:
            try:
                return model.inside_well(depth, far_tau, nodes)
            except ArithmeticError as error:
                failures.append(f"valley at or below 0 V: {error}")
        try:
            return model.coupled("A", nodes, far_tau)
        except ArithmeticError as error:
            failures.append(f"positive valley: {error}")
        raise ArithmeticError("; ".join(failures))
    if depth is not None:
        flux = reservoir.inward_flux(depth) - reservoir.ion_flux_m2_s
        # The valley lies near the neutral depth, with an edge r * depth above it at tau of about 0.06 r. The turning
        # region closes as the ratio of the emission to the far phase density at the valley rises to 1, about as
        # r = 1.5 (1 - ratio)^2.
        widths = [0.035, 0.15, 0.5, 2.0]
        if criterion.ratio is not None and criterion.ratio < 1:
            widths.insert(0, 1.5*(1 - criterion.ratio)**2)
        for width in widths:
            start = OuterWellSeed(depth, width*depth, min(0.2, max(1e-12, 0.06*width)), flux)
            try:
                return model.outer_well(start, nodes, far_tau)
            except ArithmeticError as error:
                failure = error
        failures.append(f"fold edge: {failure}")
    try:
        return model.coupled("B_out", nodes, far_tau)
    except ArithmeticError as error:
        failures.append(f"regular edge: {error}")
    raise ArithmeticError("; ".join(failures))
