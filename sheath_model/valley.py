"""Inner layer of the steady connected model: a floating Debye layer under constant ion density.

At constant ion density, quasineutrality transports the Cauchy transform
of the electron distribution along the same characteristics as f. This
constrains *both* parts of its boundary value at each incident velocity.
No elapsed time, relaxation rate or outer potential is prescribed.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np
from scipy.special import dawsn, roots_legendre

from ._constants import EPS0, ME, QE
from ._similarity import excludes_minimum
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission, _check_connection_wind


@dataclass(frozen=True)
class InnerLayer:
    """Floating Debye layer of the steady connected model, voltages relative to the unperturbed wind.

    exterior is the edge condition the layer was solved with, "nonlinear" or
    "linear" (solve_steady_layer).
    branch is "A" (the lowest potential is a minimum inside the layer, at
    minimum_height_m), "C" (the potential rises from the wall:
    minimum_height_m is zero, minimum_potential_v equals wall_potential_v
    and the full emitted flux escapes) or "B" (the potential falls from the
    wall to the edge: minimum_potential_v equals edge_potential_v and
    minimum_height_m is the last z_m). The minimum is local to this layer
    and can lie above the voltage of the undisturbed wind. escaping_flux_m2_s
    is the emitted flux that crosses it.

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
    u = np.asarray(inward_speed_mps, dtype=float)
    w = np.asarray(wind_inward_speed_mps, dtype=float)
    if (u.ndim != 1 or w.shape != u.shape or not 2 <= u.size <= 4
            or not np.all(np.isfinite(u)) or not np.all(np.isfinite(w))
            or not u[0] > 0 or np.any(u[1:] <= u[:-1]) or np.any(w[1:] <= w[:-1])):
        raise ValueError("supply two to four increasing pairs of finite velocities with positive edge speeds")
    if not (math.isfinite(wind_speed_error_mps) and wind_speed_error_mps >= 0
            and math.isfinite(electron_mass_kg) and electron_mass_kg > 0):
        raise ValueError("require finite nonnegative wind speed error and positive electron mass")

    # With xi=z/t, r=sqrt((xi+u)^2-2e(phi-phi_b)/m) measured from any
    # trial lower voltage phi_b, dr/dxi=sqrt(1+2e(phi-phi_b)/(m*r^2)).
    # Its first three derivatives in r have signs -, +, -. Hence the
    # following quantities cannot increase along xi.
    def invariant(d, error=0.):
        # For the cross ratio the minimizing shifts are (+,-,+,-)
        # times the error. The denominators stay fixed.
        result = max(0., d[0] - 2*error)
        if d.size >= 2:
            result /= d[0] + d[1]
        if d.size == 3:
            result *= max(0., d[2] - 2*error)/(d[1] + d[2])
        return result

    eps = wind_speed_error_mps + 16*np.finfo(float).eps*max(u[-1], abs(w[0]), abs(w[-1]))
    target = invariant(np.diff(w), eps)
    du = np.diff(u)
    if target <= invariant(du):
        return 0.
    # At xi=0 the invariant increases with the trial drop. Bisect in
    # units of the slowest edge kinetic energy. Rationalize differences
    # between square roots to retain precision for nearby velocities.
    lo, hi = 0., 1.
    for _ in range(52):
        x = .5*(lo + hi)
        r = u*np.sqrt(1 - x*(u[0]/u)**2)
        dr = du*((u[1:] + u[:-1])/(r[1:] + r[:-1]))
        if target > invariant(dr):
            lo = x
        else:
            hi = x
    return float(.5*(electron_mass_kg/QE)*u[0]*u[0]*lo)


@lru_cache(maxsize=8)
def _nodes(order):
    x, w = roots_legendre(order)
    return .5 * (x + 1), .5 * w


def _panels(edges, order):
    x, w = _nodes(order)
    dx = np.diff(edges)[:, None]
    return (edges[:-1, None] + dx * x).ravel(), (dx * w).ravel()


def _principal_value(u, w, b, order):
    """PV integral f(t)/(t-u) over incident t, minus the mirror on [0,b].

    Subtract f(u) throughout. At the pole the integrand is f'(u),
    computed by differentiating the interpolant on that Gauss panel.
    Restore the integral of the subtracted constant analytically.
    """
    x, wt = _nodes(order)
    bary = (-1.)**np.arange(order) * np.sqrt(x * (1 - x) * wt)
    delta = u[None, :] - u[:, None]
    np.fill_diagonal(delta, 1.)
    h = w[None, :] / delta
    for i in range(0, len(u), order):
        k = slice(i, i + order)
        h[k, k] -= w[k, None] / delta[k, k] * (bary[None, :] / bary[:, None])
    mirror = u < b
    h[:, mirror] -= w[None, mirror] / (u[:, None] + u[None, mirror])
    end = u[-1] + (1 - x[-1]) * w[-1] / wt[-1]
    h[np.diag_indices(len(u))] += np.log((end - u) / (u + b)) - h.sum(axis=1)
    return h


# Starts (scale of the incident speed shift, a, b) of the two branches: an inner valley, then a wall minimum (a = 0).
_STARTS = ((.3, .25, .4), (.1, .4, .5), (.15, 0., 1.35), (.05, 0., .55))
# Last starts of the inner valley, for a valley that nearly merges into the edge (cold wind, small b).
_SHALLOW_STARTS = ((.1, 1.5, .03), (.1, 1.5, .003))
def _ion_change(wind, potentials, density):
    """Largest |n_i/n_0 - 1| of the steady ion fluid at the potentials [V]; NaN where they stop the beam."""
    try:
        return np.max(abs(wind.ion_density(potentials) / density - 1.))
    except ValueError:
        return math.nan


# Edge-to-valley speeds b tried from the marginal layer, and the limit c of the returned electrons that stands for
# none in it.
_MARGINAL_DROPS = (.05, .02, .008, .003)
_MARGINAL_LIMIT = 1.e-6
# The marginal layer stands for an unresolved shallow valley up to this excess of the phase-space density ratio.
# Its wind map then folds below a speed of the order of the valley speed b, which stays under _MARGINAL_FOLD.
_MARGINAL_RATIO = 2.5e-3
_MARGINAL_FOLD = 2.e-2
# Below this excess the starts from the marginal layer are the only further ones tried.
_MARGINAL_SEEDED = .05


class _Valley:
    def __init__(self, wind, source, order, *, linear_exterior=False):
        self.linear_exterior = linear_exterior
        self.wind, self.source, self.order = wind, source, order
        self.temp = max(wind.electrons, key=lambda c: c.density_m3).temperature_ev
        self.v0 = math.sqrt(QE * self.temp / wind.electron_mass_kg)
        self.n0 = wind.ion_density_m3
        self.drift = wind.ion_speed_mps / self.v0
        self.components = [(c.density_m3 / self.n0, c.drift_mps / self.v0, math.sqrt(c.temperature_ev / self.temp))
                           for c in wind.electrons]
        self.far_stress = sum(p * (d*d + s*s) for p, d, s in self.components)
        # Split at the reflection threshold b and resolve small speeds
        # as well as the square root at the passing-orbit threshold.
        self.inner = np.array([0., .0001, .003, .04, .2, .6, 1.])
        if linear_exterior:
            # The outgoing modal density has an integrable logarithm
            # at the change of origin, approached here from below.
            self.inner = np.r_[self.inner[:-1], .92, .99, .999, .9999, .99999, .999999, 1.]
        tail = [.0003, .01, .08, .25, .75, 1.5, 3., 5., 8.]
        cutoff = max(d + 8.5 * s for _, d, s in self.components)
        while tail[-1] < cutoff:
            tail.append(1.5 * tail[-1])
        # A tenuous narrow strahl can be missed altogether by a panel
        # adequate for the core. Allow for a shift towards lower speeds
        # between the upstream and edge grids. The two-order check below
        # is still needed when the subdivision limit is reached.
        refined = [0.]
        for high in tail:
            low = refined[-1]
            parts = 1
            for _, d, sigma in self.components:
                if d + 8.5*sigma > low and d - 8.5*sigma - 2 < high:
                    parts = max(parts, math.ceil(min(5., (high - low) / (3.5*sigma))))
            refined.extend(np.linspace(low, high, parts + 1)[1:])
        self.tail = np.asarray(refined[1:])

    def _incident(self, speed):
        # Boundary values for a Gaussian mixture. real is minus the
        # PV integral of the wind distribution divided by (t-speed).
        f, df, real, derivative = np.zeros((4, len(speed)))
        for p, d, sigma in self.components:
            y = (speed - d) / sigma
            g = p / (sigma * math.sqrt(2*math.pi)) * np.exp(-.5 * y*y)
            r = p / sigma * math.sqrt(2.) * dawsn(y / math.sqrt(2.))
            f += g
            df -= y * g / sigma
            real += r
            derivative += (p / sigma - y * r) / sigma
        return f, df, real, derivative

    def _differential(self, energy):
        return self.source.differential_flux(energy * self.temp) * (self.temp / (self.n0 * self.v0))

    def _emitted(self, a):
        # Quadrature in speed at the minimum. Integrate the source on
        # its own energy bins, independently of the incident speed mesh.
        if isinstance(self.source, MaxwellianEmission):
            edges = np.array([0., .1, .5, 1.5, 3., 6., 10.]) * math.sqrt(self.source.temperature_ev / self.temp)
            q, w = _panels(edges, self.order)
        else:
            energy = np.asarray(self.source.energy_edges_ev) / self.temp - a
            # A broad bin spanning the barrier under-resolves q/hypot(q,b)
            # when b is small, creating a spurious near-zero barrier root.
            # Keep all source boundaries and resolve small passing speeds.
            edges = np.sqrt(2 * np.r_[0., energy[energy > 0]])
            cuts = np.array([.006, .02, .06, .15, .33, .72, 1.5, 3.])
            q, w = _panels(np.union1d(edges, cuts[cuts < edges[-1]]), self.order // 2)
        return q, w * q * self._differential(a + .5 * q*q)

    def _evaluate(self, x, wall_minimum, *, jacobian=False):
        # a = wall minus minimum, b^2/2 = edge minus minimum.
        b = math.exp(x[-1])
        a = 0. if wall_minimum else math.exp(x[-2])
        shift = x[:-1] if wall_minimum else x[:-2]
        u, w = _panels(np.r_[b * self.inner, b + self.tail], self.order)
        h = _principal_value(u, w, b, self.order)
        initial = u + shift
        if self.linear_exterior:
            # No incoming modes in the steady linear response. Parametrize
            # the edge perturbation tangent to the wind's complex Cauchy
            # transform, including where the derivative of the VDF vanishes.
            f, df, real, dr = self._incident(u)
            f += df*shift
            real += dr*shift
        else:
            f, df, real, dr = self._incident(initial)
        q, flux = self._emitted(a)
        v = np.hypot(q, b)
        mirror = u < b
        density = w * (1. + mirror)
        current = w * u * (~mirror)
        stress = density * u*u
        at_min = w * u * np.sqrt(np.maximum(0., u*u - b*b))
        edge = stress @ f + flux @ v - self.far_stress
        # Incident PV invariant, neutrality and zero current. The field
        # vanishes at an interior minimum only. At the wall a=0 takes
        # the place of this last stress constraint.
        residual = np.r_[h @ f - (flux/v) @ (1. / (v[:, None] + u)) + real,
                         density @ f + (flux/v).sum() - 1.,
                         current @ f - self.drift - flux.sum()]
        if not wall_minimum:
            residual = np.r_[residual, ((stress - at_min) @ f + flux @ (v - q)) / (b*b) - .5]
        if jacobian:
            rows = [h, density, current]
            if not wall_minimum:
                rows.append((stress - at_min) / (b*b))
            jac = np.vstack(rows) * df
            jac[np.diag_indices(len(u))] += dr
            return jac
        return residual, (u, w, initial, f, q, flux, a, b, edge)

    def solve(self):
        # An inner valley (A), a layer rising from the wall (C), or a layer
        # falling to the edge with emitted electrons returned by the exterior
        # (B). With the nonlinear exterior the marginal layer decides which
        # of A and B to try first: its valley lies on the edge and nothing
        # returns, and the phase-space density of the slowest emitted
        # electrons over that of the slowest wind electrons there is above
        # one on the side of A and below one on the side of B. There is no
        # marginal layer in a warm wind (A) or under weak emission (C). The
        # first root that passes the physical tests is returned; the first
        # failure is reported when none does.
        error = None
        returned = marginal = None
        if not self.linear_exterior:
            returned = _Returned(self)
            marginal = returned.marginal()
            if marginal is not None and marginal[0] < 1.:
                try:
                    return returned.solve(marginal[1])
                except ArithmeticError as exc:
                    error = exc
        for state in self._roots(marginal):
            try:
                return self._candidate(*state)
            except ArithmeticError as exc:
                error = error or exc
        if returned is not None and marginal is None:
            # No marginal layer was found: a falling layer is unlikely, and is the last attempt.
            try:
                return returned.solve()
            except ArithmeticError as exc:
                error = error or exc
        if error is not None:
            raise error
        raise ArithmeticError("no resolved layer from the edge conditions")

    def marginal_layer(self):
        """The marginal layer as the result where neither a valley nor returned electrons are resolved.

        Next to the transition between A and B the valley lies within a
        fraction of a millivolt of the edge, or the returned electrons are
        slower than 1e-5 of the thermal speed, and either enters the
        equations below their tolerance. The marginal layer then stands for
        the root, as a falling layer without returned electrons: below a
        ratio of one when it passes the tests of a falling layer, and above
        it up to 1 + _MARGINAL_RATIO, where its wind map folds below the
        speed of the unresolved valley. Against resolved A roots its wall
        potential is within 2e-5 V and its edge within 1.5 times the
        edge-to-valley drop, 0.6 mV at the upper end of the range.
        """
        returned = _Returned(self)
        marginal = returned.marginal()
        if marginal is None or marginal[0] >= 1. + _MARGINAL_RATIO:
            raise ArithmeticError("no marginal layer at the transition between an inner valley and a falling layer")
        return returned.solve(marginal=marginal)

    def _roots(self, marginal=None):
        """Converged roots from the fixed starts, the marginal layer and, for the nonlinear exterior, the linear roots.

        A narrow drifting component can make the first Newton step
        ill-conditioned, so each branch has two fixed starts. The nonlinear
        equations can also converge to a root with returning incident orbits
        or not at all from these. Where a marginal layer exists, a cold wind
        has brought the valley close to the edge: its incident speeds and
        barrier with a small edge-to-valley drop start the next attempts.
        The root of the linear exterior on the same grid is also close to
        the physical one and starts a further attempt. The last starts have
        a small edge-to-valley drop and the default profile.
        """
        found = []

        def new(state, known):
            key = np.array([state[6], state[7]])
            if any(np.allclose(key, other, rtol=1.e-7, atol=1.e-9) for other in known):
                return False
            known.append(key)
            return True

        def seeded():
            ratio, _, e = marginal
            # The valley deepens with the ratio: begin with the nearer drops.
            for b in _MARGINAL_DROPS if ratio > 1.01 else _MARGINAL_DROPS[::-1]:
                state = self._iterate(lambda v, u=e["u"], shift=e["shift"]: np.interp(v, u, shift), e["a"] + .5*b*b, b)
                if state is not None and new(state, found):
                    yield state

        # So close to the transition the valley is reached from the marginal layer first.
        near = marginal is not None and marginal[0] < 1. + _MARGINAL_SEEDED
        if near:
            yield from seeded()
            if marginal[0] < 1. + _MARGINAL_RATIO:
                # The marginal layer stands for a valley these starts do not resolve.
                return
        for guess in _STARTS:
            state = self._iterate(*guess)
            if state is not None and new(state, found):
                yield state
        if self.linear_exterior:
            yield from self._shallow(found, new)
            return
        if near:
            return
        if marginal is not None:
            yield from seeded()
        linear = _Valley(self.wind, self.source, self.order, linear_exterior=True)
        seeds = []
        for guess in _STARTS:
            seed = linear._iterate(*guess)
            if seed is None or not new(seed, seeds):
                continue
            u, _, initial, _, _, _, a, b, _ = seed
            state = self._iterate(lambda v, u=u, shift=initial-u: np.interp(v, u, shift), a, b)
            if state is not None and new(state, found):
                yield state
        yield from self._shallow(found, new)

    def _shallow(self, found, new):
        for guess in _SHALLOW_STARTS:
            state = self._iterate(*guess)
            if state is not None and new(state, found):
                yield state

    def _iterate(self, shift, a, b):
        # shift is the scale of the default profile of the incident speed
        # shift, or a function of the node speeds returning it.
        u, _ = _panels(np.r_[b * self.inner, b + self.tail], self.order)
        wall_minimum = a == 0.
        x = np.r_[shift(u) if callable(shift) else shift / (u + .85), np.log([b] if wall_minimum else [a, b])]
        for _ in range(24):
            r, state = self._evaluate(x, wall_minimum)
            if np.max(abs(r)) < 1.e-8:
                return state
            # Only barrier columns require numerical derivatives.
            jac = self._evaluate(x, wall_minimum, jacobian=True)
            for j in range(len(u), len(x)):
                h = np.zeros_like(x)
                h[j] = 1.e-5
                deriv = (self._evaluate(x + h, wall_minimum)[0]
                         - self._evaluate(x - h, wall_minimum)[0]) / (2.e-5)
                jac = np.column_stack([jac, deriv])
            scale = np.linalg.norm(jac, axis=0)
            if not np.all(scale > 0):
                break
            jac /= scale
            # One redundant continuum constraint. Minimize the discretized residual.
            step = np.linalg.lstsq(jac, -r, rcond=None)[0] / scale
            for _ in range(16):
                trial = x + step
                if ((wall_minimum or -10 < trial[-2] < 3) and -6 < trial[-1] < 2
                        and np.linalg.norm(self._evaluate(trial, wall_minimum)[0]) < np.linalg.norm(r)):
                    x = trial
                    break
                step *= .5
            else:
                break
        return None

    def _candidate(self, u, w, initial, f, q, flux, a, b, edge):
        if np.any(f < 0):
            raise ArithmeticError("negative incident electron distribution at the sheath edge")
        if not self.linear_exterior and (initial[0] <= 0 or not np.all(np.diff(initial) > 0)):
            raise ArithmeticError("the incident branch folds or contains returning orbits")
        escaping = self.source.flux_above(a * self.temp)
        if abs(escaping / (self.n0 * self.v0) - flux.sum()) > 1.e-7:
            raise ArithmeticError("unresolved escape flux")
        low = edge - .5*b*b
        potentials = np.array([edge, low, low + a]) * self.temp
        z, phi, field, ne, photo = self._profile(u, w, f, q, flux, a, b, low)
        length = math.sqrt(EPS0 * self.temp / (QE * self.n0))
        excluded = (not self.linear_exterior and a > 0.
                    and excludes_minimum(self, u, w, initial, f, q, flux, a, b))
        ion_change = _ion_change(self.wind, potentials, self.n0)
        return InnerLayer("linear" if self.linear_exterior else "nonlinear", "A" if a else "C", *potentials,
                          z[_INTERVALS if a else 0]*length, escaping, 0., 0., float(ion_change), u*self.v0,
                          w*self.v0, f*(self.n0/self.v0), initial*self.v0, bool(excluded),
                          z*length, phi*self.temp, field*(self.temp/length), ne*self.n0, photo*self.n0)

    def _profile(self, u, w, f, q, flux, a, b, low):
        """Integrate the two branches of Poisson's first integral.

        h is the speed gained since the minimum, y=h^2/2. Use h on
        the wall side, and h=b*tanh(x) on the edge side to resolve
        both zeros of the field. Each interval includes its midpoint.
        """
        m = 2*_INTERVALS if a else 0
        t = np.linspace(0., 1., 2*_INTERVALS+1)
        xmax = math.acosh(100.)
        x = xmax*t if a else xmax*t*t
        c = b/np.cosh(x)
        top = math.sqrt(2*a)
        h = np.r_[top*t[m:0:-1], b*np.tanh(x)]
        y = .5*h*h
        mirror = u < b
        v, weights, g = u[~mirror], w[~mirror], f[~mirror]
        speed = np.sqrt(v*v-b*b)
        # Particles passing through the minimum. For each stream the
        # pressure rise divided by y is 2*dJ/(v_local+v_min).
        nsw, sw = _passing(h, speed, weights*v*g)
        nph, ph = _passing(h, q, flux)
        # Integrate the constant term of the first incident panel
        # analytically at the square-root threshold.
        r = self.order
        end = math.sqrt(self.tail[0]*(2*b+self.tail[0]))
        _correct_threshold(h, speed[:r], weights[:r]*v[:r], end, g[0], nsw, sw)
        if len(q):
            r = self.order if isinstance(self.source, MaxwellianEmission) else self.order//2
            nodes, weights = _nodes(r)
            end = q[0]/nodes[0]
            _correct_threshold(h, q[:r], end*weights*q[:r], end, flux[0]/(end*weights[0]*q[0]), nph, ph)

        # Reflected particles: wall emission on the inside, incident
        # wind on the outside. Their pressure at the minimum is zero.
        nr, pr = self._reflected(c, b, f[mirror])
        nsw[m:] += nr
        if not a:
            # At a wall minimum the field need not vanish. Integrate
            # from the neutral edge, including the full wall stress.
            action = _edge_action(c, pr, u, w, f, mirror, b, q, flux)
            if not np.all(action > 0):
                raise ArithmeticError("a rising profile requires a positive Poisson first integral")
            field = -.5*c*c*np.sqrt(2.*action)
            z = _distance(2.*xmax*t*np.tanh(x)*np.sqrt(2./action))
            if not np.all(np.diff(z) > 0):
                raise ArithmeticError("unresolved rising profile")
            return z, low + y[::2], field[::2], (nsw+nph)[::2], nph[::2]

        nw, pw = self._returning(h[:m], a)
        nph[:m] += nw
        action = sw + ph - 1.
        action[:m] += pw/y[:m]
        action[m+1:] += pr[1:]/y[m+1:]
        # Near the edge subtract the exactly neutral state there before
        # integrating. Directly subtracting the minimum is ill conditioned.
        j = np.searchsorted(h[m:], .5*b)
        drop = .5*c[j:]**2
        d = _edge_action(c[j:], pr[j:], u, w, f, mirror, b, q, flux)
        action[m+j:] = d * drop**2 / y[m+j:]
        if not np.all(action > 0):
            raise ArithmeticError("the valley requires a positive Poisson first integral on both sides")
        root = np.sqrt(action)
        wall = _distance(top/root[m::-1])
        outside = _distance(xmax*b/np.cosh(x)**2/root[m:])
        z = np.r_[wall[-1]-wall[:0:-1], wall[-1]+outside]
        if not np.all(np.diff(z) > 0) or np.any(nsw < 0) or np.any(nph < 0):
            raise ArithmeticError("unresolved inner profile")
        field = h*root
        field[m:] *= -1
        return z, low + y[::2], field[::2], (nsw+nph)[::2], nph[::2]

    def _returning(self, h, a):
        """Moments of emitted electrons which turn before the minimum."""
        start = np.maximum(0., a - .5*h*h)
        if isinstance(self.source, MaxwellianEmission):
            x, w = _nodes(32)
            width = np.minimum(h, 12*math.sqrt(self.source.temperature_ev/self.temp))[:, None]
            p = width*x
            part = 2*width*w*self._differential(start[:, None]+.5*p*p)
            return part.sum(axis=1), (part*p*p).sum(axis=1)
        # Split the local speed integral at every source bin boundary.
        edges = np.asarray(self.source.energy_edges_ev)/self.temp
        edges = edges[edges < a]
        n, pressure = np.empty((2, len(h)))
        for j, k in enumerate(start):
            breaks = np.sqrt(2*(edges[edges > k]-k))
            p, w = _panels(np.r_[0., breaks, h[j]], self.order//2)
            part = 2*w*self._differential(k+.5*p*p)
            n[j], pressure[j] = part.sum(), part @ (p*p)
        return n, pressure

    def _reflected(self, c, b, f):
        """At edge speed u>=c the local speed is p=sqrt(u^2-c^2).

        Integrate in p to remove the singular density Jacobian. Evaluate
        the incident distribution on its original Gauss panels using
        barycentric interpolation, so the reflected moments at c=0
        reproduce those used for neutrality and stress.
        """
        x, w = _nodes(32)
        t, wt = _nodes(self.order)
        bary = (-1.)**np.arange(self.order)*np.sqrt(t*(1-t)*wt)
        density, pressure = np.zeros((2, len(c)))
        for g, lo, hi in zip(f.reshape(-1, self.order), b*self.inner, b*self.inner[1:]):
            use = c < hi
            cut = c[use, None]
            left = np.sqrt(np.maximum(lo*lo-cut*cut, 0.))
            width = np.sqrt(hi*hi-cut*cut)-left
            p = left+width*x
            diff = ((np.hypot(cut, p)-lo)/(hi-lo))[:, :, None]-t
            i, j, k = np.where(np.abs(diff) < 1.e-14)
            diff[i, j, k] = 1.
            matrix = bary/diff
            value = (matrix @ g)/matrix.sum(axis=2)
            value[i, j] = g[k]
            if np.any(value < -1.e-12):
                raise ArithmeticError("negative interpolation of the reflected wind distribution")
            part = 2*width*w*np.maximum(value, 0.)
            density[use] += part.sum(axis=1)
            pressure[use] += (part*p*p).sum(axis=1)
        return density, pressure


_INTERVALS = 128


def _distance(integrand):
    """Cumulative Simpson integral at the ends of equal panels on [0,1]."""
    pieces = integrand[:-1:2] + 4*integrand[1::2] + integrand[2::2]
    return np.r_[0., np.cumsum(pieces)/(6*_INTERVALS)]


def _passing(h, speed, flux):
    density, action = np.zeros((2, len(h)))
    for j in range(0, len(speed), 128):
        v = speed[j:j+128]
        f = flux[j:j+128]
        local = np.hypot(h[:, None], v)
        density += (1./local) @ f
        action += (2./(local+v)) @ f
    return density, action


def _correct_threshold(h, v, weights, end, value, density, action):
    local = np.hypot(h[:, None], v)
    high = np.hypot(h, end)
    density += value*(high-h - (1./local) @ weights)
    action += value*((2./3.)*(high-h + end**2/(high+end)) - (2./(local+v)) @ weights)


def _edge_action(c, reflected, u, w, f, mirror, b, q, flux):
    """First integral divided by the square of the drop from the edge.

    At drop y=c^2/2 subtract each stream's constant and linear pressure
    terms. The passing kernel is then -2/(v+sqrt(v^2-c^2))^2.
    """
    r = u[mirror]
    part = 2*w[mirror]*f[mirror]
    y = .5*c*c
    value = (reflected - part @ (r*r) + y*part.sum())/y**2
    v = np.hypot(q, b)
    for speed, density in [(u[~mirror], w[~mirror]*f[~mirror]), (v, flux/v)]:
        for j in range(0, len(speed), 128):
            s = speed[j:j+128]
            local = np.sqrt(s*s-c[:, None]**2)
            value -= (2./(s+local)**2) @ density[j:j+128]
    return value


class _Returned:
    """Layer falling from the wall to the edge (Type B), with emitted electrons returned by the exterior.

    Write the edge distribution over the inward speed x as F(x). Emitted
    electrons that pass the edge leave with speed q, F(-q) = g(q). The
    exterior returns those slower than a limit: for 0 < x < c the incident
    electrons are emitted electrons, F(x) = g(q(x)), where q(x) is the speed
    with which they left. For x > c they come from the wind, F(x) = M(w(x)).
    T(x) = PV int F(x')/(x' - x) dx' is carried along exterior orbits like F:

        wind       T(u) = T_wind(w(u))
        returned   T(u) = T(-q(u))

    With a neutral edge and zero wall current these determine w(u), q(u),
    a = wall - edge and c. The returned-electron equation as u -> 0 is the
    marginal Bohm condition at the edge, which fixes c.

    w(u) and a are solved on the nodes (Newton) for a given c and return
    map. The map is q/u = exp(x(p1 + p2 x + p3 x^2 + p4 L + p5 L^2)) with
    x = u/c and L = 1/(1 + ln(1/(1 - x))): both maps approach the limit c
    like 1/ln, which powers of x alone cannot follow. c and p minimize the
    weighted square of the returned-electron equation over the band. This
    is a fit, not a root: its residual is the measure of the closure, and a
    candidate is refused when it is not small.
    """

    _TOLERANCE = 2.e-3

    def __init__(self, valley):
        self.valley = v = valley
        if isinstance(v.source, MaxwellianEmission):
            ratio = math.sqrt(v.source.temperature_ev / v.temp)
        else:
            # The flux-weighted mean energy of the bins takes the place of the temperature.
            energy, flux = np.asarray(v.source.energy_edges_ev), np.asarray(v.source.bin_flux_m2_s)
            ratio = math.sqrt(.5*(energy[:-1] + energy[1:]) @ flux / flux.sum() / v.temp)
        decades = np.array([1.e-8, 1.e-7, 1.e-6, 1.e-5, 1.e-4])
        # The wind map varies like 1/ln(u - c): grade the panels up to the first ones of the wind grid.
        self.s_edges = np.union1d(np.r_[0., decades, 1.e-3, 3.e-3], v.tail)
        self.s, self.ws = _panels(self.s_edges, v.order)
        self.hw = _principal_value(self.s, self.ws, 0., v.order)
        self.x_edges = np.r_[0., .4, .8, .95, 1. - np.array([1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7, 1.e-8]), 1.]
        self.x, self.wx = _panels(self.x_edges, v.order)
        self.hx = _principal_value(self.x, self.wx, 0., v.order)
        self.q_edges = np.r_[0., decades, 1.e-3, np.array([.1, .5, 1.5, 3., 6., 10.]) * ratio]
        self.q, self.wq = _panels(self.q_edges, v.order)

    @staticmethod
    def _ratio(p, x):
        with np.errstate(divide="ignore"):
            inverse = 1. / (1. - np.log(1. - x))
        return np.exp(x * (p[0] + x*(p[1] + x*p[2]) + inverse*(p[3] + inverse*p[4])))

    def _evaluate(self, z, y):
        """Residuals for the band z = (ln c, p) and the wind unknowns y = (shifts of the wind speed, ln a)."""
        v = self.valley
        c, a, shift = math.exp(z[0]), math.exp(y[-1]), y[:-1]
        s, w, q, wq = self.s, self.ws, self.q, self.wq
        u = c + s
        fw, df, real, dr = v._incident(u + shift)
        t, wt = c*self.x, c*self.wx
        left = t*self._ratio(z[1:], self.x)
        fb = v._differential(a + .5*left*left)
        g = v._differential(a + .5*q*q)
        g0 = float(v._differential(a))
        limit = c*math.exp(z[1] + z[2] + z[3])
        gc = float(v._differential(a + .5*limit*limit))
        q_end, u_end = self.q_edges[-1], c + self.s_edges[-1]

        def outgoing(x):
            return (wq*(g - g0)) @ (1. / (q[:, None] + x)) + g0*np.log((q_end + x) / x)

        with np.errstate(invalid="ignore", divide="ignore"):
            wind = (self.hw @ fw + (wt*(fb - gc)) @ (1. / (t[:, None] - u)) + gc*np.log(s / u) - outgoing(u) + real)
            at_t = (self.hx @ fb + (w*(fw - fw[0])) @ (1. / (u[:, None] - t))
                    + fw[0]*np.log((u_end - t) / (c*(1. - self.x))) - outgoing(t))
            incoming = ((wt*(fb - g0)) @ (1. / (t[:, None] + left)) + g0*np.log((c + left) / left)
                        + (w*fw) @ (1. / (u[:, None] + left)))
            difference = q[:, None] - left
            close = np.abs(difference) < 1.e-13
            quotient = np.where(close, 0., (g[:, None] - fb) / np.where(close, 1., difference))
            at_left = incoming - (wq @ quotient + fb*np.log((q_end - left) / left))
            band = (at_t - at_left) / (t + left)
        return dict(c=c, a=a, p=z[1:], u=u, w=w, shift=shift, fw=fw, df=df, dr=dr, t=t, wt=wt, left=left, fb=fb, g=g,
                    wind=wind, band=band, neutrality=w @ fw + wt @ fb + wq @ g - 1.,
                    current=(w*u) @ fw + (wt*t) @ fb - v.drift - (wq*q) @ g,
                    edge=(w*u*u) @ fw + (wt*t*t) @ fb + (wq*q*q) @ g - v.far_stress)

    def marginal(self):
        """Layer without returned electrons, the common limit of A and B; None when there is none.

        Returns the phase-space density of the slowest emitted electrons at
        the edge over that of the slowest wind electrons, and the wind
        unknowns and state. It converges within eight Newton steps where it
        exists.
        """
        z = np.r_[math.log(_MARGINAL_LIMIT), np.zeros(5)]
        solved = self._wind(z, np.r_[.03 / (self.s + .85), math.log(2.3)], stalls=True)
        if solved is None:
            return None
        y, e = solved
        return float(self.valley._differential(e["a"])) / e["fw"][0], y, e

    def _wind(self, z, y, stalls=False):
        """Newton iteration in the wind shifts and ln a for a given band; None when it does not converge.

        With stalls, a step that lowers the residual by less than 2 % ends
        the iteration: where there is no marginal layer the residual stays
        of order one.
        """
        n = len(self.s)

        def residual(y):
            e = self._evaluate(z, y)
            r = np.r_[e["wind"], e["neutrality"], e["current"]]
            return (r if np.all(np.isfinite(r)) else None), e

        r, e = residual(y)
        for _ in range(40):
            if r is None:
                return None
            if np.max(abs(r)) < 2.e-9:
                return y, e
            jac = np.empty((n + 2, n + 1))
            jac[:n, :n] = self.hw*e["df"]
            jac[np.arange(n), np.arange(n)] += e["dr"]
            jac[n, :n] = e["w"]*e["df"]
            jac[n + 1, :n] = e["w"]*e["u"]*e["df"]
            h = np.zeros_like(y)
            h[-1] = 1.e-6
            high, low = residual(y + h)[0], residual(y - h)[0]
            if high is None or low is None:
                return None
            jac[:, n] = (high - low) / 2.e-6
            scale = np.linalg.norm(jac, axis=0)
            if not np.all(scale > 0):
                return None
            jac /= scale
            try:
                step = np.linalg.solve(jac.T @ jac, -jac.T @ r) / scale
            except np.linalg.LinAlgError:
                return None
            for _ in range(30):
                trial = y + step
                if -3 < trial[-1] < 4:
                    new, e_new = residual(trial)
                    if new is not None and np.linalg.norm(new) < np.linalg.norm(r):
                        stalled = stalls and np.linalg.norm(new) > .98*np.linalg.norm(r)
                        y, r, e = trial, new, e_new
                        break
                step *= .5
            else:
                return None
            if stalled:
                return None
        return None

    def _band(self, z, y):
        """Weighted residual of the returned-electron equation, with the wind solved from the start y."""
        if not (-15 < z[0] < 0 and np.all(np.abs(z[1:]) < 12)):
            return None
        solved = self._wind(z, y)
        if solved is None:
            return None
        y, e = solved
        rho = np.sqrt(self.wx)*e["band"]
        return (rho, y, e) if np.all(np.isfinite(rho)) else None

    def _fit(self, y=None):
        """Levenberg-Marquardt fit of the band from the best mirror band (q = u); y starts the wind unknowns."""
        best = None
        for c in (1.e-5, 3.e-5, 1.e-4, 3.e-4, 1.e-3, 3.e-3, 1.e-2, 3.e-2, 1.e-1, 3.e-1):
            z = np.r_[math.log(c), np.zeros(5)]
            trial = None
            for a in ([] if y is None else [None]) + [2.3, 1., 5., .4]:
                start = y if a is None else np.r_[.03 / (self.s + .85), math.log(a)]
                trial = self._band(z, start)
                if trial is not None:
                    break
            if trial is None:
                continue
            y = trial[1]
            if best is None or trial[0] @ trial[0] < best[1][0] @ best[1][0]:
                best = (z, trial)
        if best is None:
            raise ArithmeticError("no layer with returned emitted electrons from the edge conditions")
        z, (rho, y, e) = best
        damping = 1.e-2
        previous = None
        for _ in range(60):
            jac = np.empty((len(rho), len(z)))
            for j in range(len(z)):
                h = np.zeros_like(z)
                h[j] = 1.e-4
                trial = self._band(z + h, y)
                if trial is None:
                    h[j] = -1.e-4
                    trial = self._band(z + h, y)
                if trial is None:
                    return e, rho
                jac[:, j] = (trial[0] - rho) / h[j]
            scale = np.linalg.norm(jac, axis=0)
            if not np.all(scale > 0):
                return e, rho
            jac /= scale
            normal, gradient = jac.T @ jac, -jac.T @ rho
            cost = rho @ rho
            while True:
                step = np.linalg.solve(normal + damping*np.eye(len(z)), gradient) / scale
                trial = self._band(z + step, y)
                if trial is not None and trial[0] @ trial[0] < cost:
                    break
                damping *= 10.
                if damping > 1.e8:
                    return e, rho
            z = z + step
            rho, y, e = trial
            damping = max(.1*damping, 1.e-6)
            if np.max(abs(step)) < 1.e-7 or cost - rho @ rho < 1.e-10*cost:
                break
            # The residual does not vanish at the minimum, so these steps
            # converge linearly. When two successive steps are nearly
            # parallel, sum the geometric series they begin.
            if previous is not None:
                rate = (step @ previous) / (previous @ previous)
                if .2 < rate < .95 and step @ previous > .9*math.sqrt((step @ step)*(previous @ previous)):
                    trial = self._band(z + step*rate/(1. - rate), y)
                    if trial is not None and trial[0] @ trial[0] < rho @ rho:
                        z = z + step*rate/(1. - rate)
                        rho, y, e = trial
                        step = None
            previous = step
        return e, rho

    def solve(self, y=None, marginal=None):
        """Fitted layer, or with marginal (the result of marginal()) the layer without returned electrons."""
        v = self.valley
        if marginal is None:
            e, rho = self._fit(y)
            if math.sqrt(rho @ rho) > self._TOLERANCE:
                raise ArithmeticError("no layer with returned emitted electrons from the edge conditions")
        else:
            e = marginal[2]
        a, c, u, fw, fb = e["a"], e["c"], e["u"], e["fw"], e["fb"]
        initial = u + e["shift"]
        if np.any(fw < 0) or np.any(fb < 0):
            raise ArithmeticError("negative incident electron distribution at the sheath edge")
        resolved = self.s > (_MARGINAL_FOLD if marginal is not None and marginal[0] >= 1. else 1.e-5)
        if not np.all(np.diff(initial[resolved]) > 0):
            raise ArithmeticError("the incident branch folds")
        escaping = v.source.flux_above(a * v.temp)
        if abs(escaping / (v.n0 * v.v0) - (self.wq*self.q) @ e["g"]) > 1.e-7:
            raise ArithmeticError("unresolved escape flux")
        potentials = np.array([e["edge"], e["edge"], e["edge"] + a]) * v.temp
        z, phi, field, ne, photo = self._profile(e)
        length = math.sqrt(EPS0 * v.temp / (QE * v.n0))
        ion_change = _ion_change(v.wind, potentials, v.n0)
        if marginal is not None:
            # Nothing returns within the resolution: the nodes below the nominal limit carry no flux. The wind
            # nodes start at that limit: the first one takes the speeds below it, so that the weights cover
            # the incident speeds from zero.
            weights = np.array(e["w"], dtype=float)
            weights[0] += c
            return InnerLayer("nonlinear", "B", *potentials, z[-1]*length, escaping, 0., 0., float(ion_change),
                              u*v.v0, weights*v.v0, fw*(v.n0/v.v0), initial*v.v0, False,
                              z*length, phi*v.temp, field*(v.temp/length), ne*v.n0, photo*v.n0)
        returned = (e["wt"]*e["t"]) @ fb
        return InnerLayer("nonlinear", "B", *potentials, z[-1]*length, escaping, returned*v.n0*v.v0, c*v.v0,
                          float(ion_change), np.r_[e["t"], u]*v.v0, np.r_[e["wt"], e["w"]]*v.v0,
                          np.r_[fb, fw]*(v.n0/v.v0), np.r_[np.full(len(fb), np.nan), initial]*v.v0, False,
                          z*length, phi*v.temp, field*(v.temp/length), ne*v.n0, photo*v.n0)

    def _profile(self, e):
        """Integrate Poisson's first integral from the wall towards the edge.

        h is the speed gained since the edge, y = h^2/2. The edge is neutral
        and its charge has no slope in the potential, so the field vanishes there faster than y and
        the approach is algebraic: stop at 1e-3 of the wall-to-edge span, on
        a grid uniform in ln h. Nearer the edge the first integral is below
        the residual of the fit; there it is only required not to be
        significantly negative. The returned electrons are integrated on
        their own panels, graded towards zero speed as well as towards c.
        """
        v = self.valley
        a, c = e["a"], e["c"]
        x, wx = _panels(np.r_[0., 2.**-np.arange(10., 1., -1.), self.x_edges[1:]], v.order)
        t = c*x
        left = t*self._ratio(e["p"], x)
        returned = c*wx*t*v._differential(a + .5*left*left)

        def moments(h):
            nb, pb = _passing(h, t, returned)
            nw, pw = _passing(h, e["u"], e["w"]*e["u"]*e["fw"])
            no, po = _passing(h, self.q, self.wq*self.q*e["g"])
            # Emitted electrons that turn inside the layer have no pressure at the edge.
            nr, pr = v._returning(h, a)
            return nw, nb + no + nr, pb + pw + po + pr/(.5*h*h) - 1.

        end = math.sqrt(1.e-3)
        h = math.sqrt(2*a)*end**np.linspace(0., 1., 2*_INTERVALS+1)
        nw, photo, action = moments(h)
        near = h[-1]*10.**(-.125*np.arange(1., 25.))
        if not np.all(action > 0) or np.any(.5*near*near*moments(near)[2] < -1.e-9):
            raise ArithmeticError("a falling profile requires a positive Poisson first integral")
        root = np.sqrt(action)
        z = _distance(-math.log(end)*h/root)
        if not np.all(np.diff(z) > 0):
            raise ArithmeticError("unresolved falling profile")
        return z, e["edge"] + .5*(h*h)[::2], (h*root)[::2], (nw + photo)[::2], photo[::2]


def solve_steady_layer(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                       exterior: str = "nonlinear") -> InnerLayer:
    """Zero-current inner layer of the steady connected model: wall, minimum and edge potentials.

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
    perturbation, without incoming modes. solve_steady_sphere and
    solve_steady_disk build their exterior on this layer.

    Raises ValueError for inputs outside the model and ArithmeticError when
    no layer is found or the root fails a physical test. A root does not
    establish that an exterior profile exists or that the layer is stable.
    Use solve_connection when these assumptions are in question.
    """
    if exterior not in ("nonlinear", "linear"):
        raise ValueError("exterior must be 'nonlinear' or 'linear'")
    linear = exterior == "linear"
    _check_connection_wind(reservoir)
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)) or emission.flux_above(0.) <= 0:
        raise ValueError("a steady layer requires positive Maxwellian or binned emission")
    n0 = reservoir.ion_density_m3
    t0 = max(reservoir.electrons, key=lambda c: c.density_m3).temperature_ev
    field_unit = math.sqrt(t0*QE*n0/EPS0)

    def agreed(coarse, fine):
        if coarse.branch != fine.branch or coarse.z_m.shape != fine.z_m.shape:
            raise ArithmeticError("inner branch is sensitive to velocity quadrature")
        for key, atol in (("edge_potential_v", 1.e-5), ("potential_v", 1.e-5), ("z_m", 1.e-5),
                          ("electric_field_v_m", 5.e-4*field_unit), ("electron_density_m3", 5.e-4*n0),
                          ("emitted_electron_density_m3", 5.e-4*n0)):
            if not np.allclose(getattr(coarse, key), getattr(fine, key), rtol=5.e-4, atol=atol):
                raise ArithmeticError(f"steady layer {key} is sensitive to velocity quadrature")
        return replace(fine, similarity_minimum_excluded=(coarse.similarity_minimum_excluded
                                                          and fine.similarity_minimum_excluded))

    models = [_Valley(reservoir, emission, order, linear_exterior=linear) for order in (12, 16)]
    try:
        layer = agreed(*(model.solve() for model in models))
    except ArithmeticError as error:
        if linear:
            raise
        try:
            layer = agreed(*(model.marginal_layer() for model in models))
        except ArithmeticError:
            raise error from None
    # The ion fluid is tested on the accepted layer: no other root is tried in its place.
    if not math.isfinite(layer.ion_density_change):
        raise ArithmeticError("inner voltages block the assumed ion beam")
    return layer
