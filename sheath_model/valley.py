"""Large ion Mach number limit of a collisionless connection with an inner minimum.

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
    """Floating Debye layer with its minimum at the wall or in the interior.

    Voltages are relative to the unperturbed wind. The speed quadrature
    integrates the incident reduced distribution at the sheath edge,
    positive inward. A zero minimum_height_m means that the potential
    rises from the wall and the full emitted flux escapes the layer.
    The profile from the surface stops within 1e-4
    of the edge-to-minimum voltage span. The outer tail of this profile
    is asymptotic, not a distinct plane of specified height.
    """

    edge_potential_v: float
    minimum_potential_v: float
    wall_potential_v: float
    minimum_height_m: float
    escaping_flux_m2_s: float
    ion_density_change: float
    inward_speed_mps: np.ndarray
    speed_weights_mps: np.ndarray
    inward_vdf_s_m4: np.ndarray
    z_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    electron_density_m3: np.ndarray
    emitted_electron_density_m3: np.ndarray


@dataclass(frozen=True)
class HighMachValley(InnerLayer):
    """Candidate for a separated inner sheath, voltages relative to the wind.

    The three speed arrays give quadrature nodes at the edge, weights
    (in m/s), and the incident speed in the initial wind on each orbit.
    Both speeds are positive inward. inward_vdf_s_m4 is the reduced edge
    distribution per m/s. ion_density_change is the largest |n_i/n_0 - 1|
    the steady ion law would give at the three voltages. The calculation
    itself holds n_i fixed. A large change invalidates this approximation.

    The minimum is local to this layer. It can lie above the voltage
    of the undisturbed wind. The escaping flux crosses this minimum.
    z_m runs from the wall through the minimum, stopping within 1e-4
    of the edge-to-minimum voltage span. The last point is not a fitted
    edge location. E is positive outward. Densities include both signs
    of the velocity. Emitted electrons are a subset of all electrons.

    similarity_minimum_excluded tests a further hypothesis. True means
    neither an emitted nor a reflected orbit could match the wind at an
    interior global minimum of a smooth, strictly quasineutral exterior
    depending only on z/t. False is inconclusive. This numerical test
    does not apply to finite Debye length, other time dependences, or
    trajectories returning from the exterior.
    """

    wind_inward_speed_mps: np.ndarray
    similarity_minimum_excluded: bool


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
        # A narrow drifting component can make the first Newton step
        # ill-conditioned. Retry a smaller incident speed shift only
        # when the iteration failed, before testing physical admissibility.
        for shift, a, b in ((.3, .25, .4), (.1, .4, .5)):
            state = self._iterate(shift, a, b)
            if state is not None:
                return self._candidate(*state)
        if self.linear_exterior:
            state = self._iterate(.15, 0., 1.35)
            if state is None:
                state = self._iterate(.05, 0., .55)
            if state is not None:
                return self._candidate(*state)
            raise ArithmeticError("no resolved rising layer or inner valley in the linear exterior model")
        raise ArithmeticError("no resolved high Mach inner valley from the incident characteristic equations")

    def _iterate(self, shift, a, b):
        u, _ = _panels(np.r_[b * self.inner, b + self.tail], self.order)
        wall_minimum = a == 0.
        x = np.r_[shift / (u + .85), np.log([b] if wall_minimum else [a, b])]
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
        try:
            ion_change = np.max(abs(self.wind.ion_density(potentials) / self.n0 - 1.))
        except ValueError as exc:
            raise ArithmeticError("inner voltages block the assumed ion beam") from exc
        z, phi, field, ne, photo = self._profile(u, w, f, q, flux, a, b, low)
        length = math.sqrt(EPS0 * self.temp / (QE * self.n0))
        layer = (*potentials, z[_INTERVALS if a else 0]*length, escaping, float(ion_change),
                 u*self.v0, w*self.v0, f*(self.n0/self.v0),
                 z*length, phi*self.temp, field*(self.temp/length), ne*self.n0, photo*self.n0)
        if self.linear_exterior:
            return InnerLayer(*layer)
        return HighMachValley(*layer, initial*self.v0, excludes_minimum(self, u, w, initial, f, q, flux, a, b))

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


def estimate_high_mach_valley(reservoir: FixedReservoir,
                              emission: MaxwellianEmission | BinnedEmission) -> HighMachValley:
    """Estimate a separated valley under the constant-density ion approximation.

    Assumes the field is normal or negligible, a quasineutral exterior,
    no returning exterior characteristics on the incident side, and a
    locally stationary Debye layer. Integrates the Poisson first integral
    on both sides of the minimum. This does not establish existence of
    the exterior profile or its stability.
    Use solve_connection when these assumptions are in question.
    """
    return _fit_layer(reservoir, emission, linear_exterior=False)


def _fit_layer(reservoir, emission, *, linear_exterior):
    _check_connection_wind(reservoir)
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)) or emission.flux_above(0.) <= 0:
        raise ValueError("a high Mach valley requires positive Maxwellian or binned emission")
    coarse = _Valley(reservoir, emission, 12, linear_exterior=linear_exterior).solve()
    fine = _Valley(reservoir, emission, 16, linear_exterior=linear_exterior).solve()
    n0 = reservoir.ion_density_m3
    t0 = max(reservoir.electrons, key=lambda c: c.density_m3).temperature_ev
    if coarse.z_m.shape != fine.z_m.shape:
        raise ArithmeticError("inner branch is sensitive to velocity quadrature")
    field_unit = math.sqrt(t0*QE*n0/EPS0)
    for key, atol in (("edge_potential_v", 1.e-5), ("potential_v", 1.e-5), ("z_m", 1.e-5),
                      ("electric_field_v_m", 5.e-4*field_unit), ("electron_density_m3", 5.e-4*n0),
                      ("emitted_electron_density_m3", 5.e-4*n0)):
        if not np.allclose(getattr(coarse, key), getattr(fine, key), rtol=5.e-4, atol=atol):
            raise ArithmeticError(f"high Mach valley {key} is sensitive to velocity quadrature")
    if linear_exterior:
        return fine
    return replace(fine, similarity_minimum_excluded=(coarse.similarity_minimum_excluded
                                                      and fine.similarity_minimum_excluded))
