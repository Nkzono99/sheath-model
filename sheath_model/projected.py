"""A one-dimensional steady sheath with transverse transport over a finite body.

The nonlinear Debye layer is matched to a magnetized exterior: its linear
kinetic response, or the planar solution that depends on height over elapsed
time. In the reduced column, each outgoing mode is weighted
by its remaining flux across the illuminated surface lifted along the field.
For a disk this gives the projected area average. A spherical cap has a
different projected area for each propagation direction. The result there
is an effective column, not the potential along an individual field line.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from ._constants import EPS0, QE
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission
from .steady_exterior import CrossflowExterior, _exterior_of_layer
from .valley import InnerLayer, _Valley, _nodes, _panels, solve_crossflow_layer

#: Defaults of the steady geometry: the lunar radius [m], and a 468 km/s solar wind from the Sun at 45
#: degrees to the field (a typical Parker angle at 1 au). Its E cross B drift is 468 km/s sin 45 [m/s], and
#: the point whose normal is along the field sees the Sun 45 degrees from the zenith (cosine).
CROSSFLOW_DEFAULT_RADIUS_M = 1737.4e3
CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS = 468e3 * math.sqrt(.5)
CROSSFLOW_DEFAULT_SOLAR_COSINE = math.sqrt(.5)


@dataclass(frozen=True)
class CrossflowProfile:
    """Wall-based composite column on the supplied z grid.

    Electric field is positive outward. Cell averages (length len(z_m)-1)
    use the one-dimensional Gauss law between adjacent faces. They describe
    the charge required by the reduced field. Transverse derivatives in
    the original three-dimensional Poisson equation are not recovered.
    """

    z_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    cell_charge_c_m3: np.ndarray
    cell_electron_density_m3: np.ndarray


@dataclass(frozen=True)
class ExteriorPlane:
    """Reduced exterior at a distance measured from the asymptotic sheath edge.

    Values of the reduced electron VDF on each half axis use the speed
    quadratures of the layer (inward) and the exterior (outward). The
    mismatch is half the integrated absolute difference from the wind
    divided by n0. Field and potential exclude the convection field.
    """

    potential_v: float
    field_v_m: float
    inward_vdf_s_m4: np.ndarray
    outward_vdf_s_m4: np.ndarray
    mismatch_fraction: float


def _survival(reach, height):
    """Projected overlap for each front and its negative height derivative."""
    x = np.minimum(height, reach)/reach
    y = np.sqrt((1.-x)*(1.+x))
    return (2./math.pi)*(np.arctan2(y, x)-x*y), (4./math.pi)*y/reach


def _inner_correction(layer, z, density):
    """Potential relative to the overlap value, with its exact interpolant field."""
    knots = layer.z_m
    if z >= knots[-1]:
        # Continue the unresolved remainder (<1e-4 of the outer rise)
        # using its measured logarithmic derivative. No new length scale.
        drop = layer.edge_potential_v-layer.potential_v[-1]
        rate = -layer.electric_field_v_m[-1]/drop
        if z-knots[-1] >= 500./rate:
            return 0., 0.
        residual = drop*math.exp(-rate*(z-knots[-1]))
        return -residual, -rate*residual

    # Hermite interpolation matches phi, -E and e*(n_e-n_i)/eps0 at
    # either end. It also preserves the zero of the inner field.
    i = np.searchsorted(knots, z, side="right")-1
    width = knots[i+1]-knots[i]
    t = (z-knots[i])/width
    phi = layer.potential_v
    e = layer.electric_field_v_m
    n = layer.electron_density_m3
    a = -width*e[i]
    b = .5*width**2*(QE/EPS0)*(n[i]-density)
    value = phi[i+1]-phi[i]-a-b
    slope = -width*e[i+1]-a-2*b
    second = width**2*(QE/EPS0)*(n[i+1]-density)-2*b
    c = 10*value-4*slope+.5*second
    d = -15*value+7*slope-second
    f = 6*value-3*slope+.5*second
    potential = phi[i]-layer.edge_potential_v+t*(a+t*(b+t*(c+t*(d+t*f))))
    field = -(a+t*(2*b+t*(3*c+t*(4*d+5*t*f))))/width
    return potential, field


@dataclass(frozen=True)
class CrossflowSheath:
    """Steady one-dimensional reduction, with both sides of the matching exposed.

    Use profile_at for the field and potential from the material wall
    to the wind. The layer and exterior_at return the two scale limits
    separately. They overlap in the quasineutral region. The edge is not
    a material interface at the last tabulated point of the layer.

    radius_m, transverse_speed_mps and solar_cosine repeat the geometry;
    solar_cosine is None for a disk.

    Positive outward speeds are also the phase speeds in the body frame.
    mode_voltage_v includes quadrature weights and is signed. mode_reach_m
    is the largest height still accessible to each projected mode.
    potential_integral_vm is the signed integral of the exterior potential
    from the edge to infinity [V m], excluding the Debye layer.

    field_bounds_v_m encloses the exterior field at all heights of the
    velocity quadrature. There F >= distribution_fraction_lower_bound * (P F_edge + (1-P) M),
    where M is the wind and P is the remaining fraction (zero for incoming
    speeds). A nonnegative bound suffices for positivity. Neither bound
    controls discretization, linearization or stability.

    With the nonlinear exterior the modes are the fronts of the planar
    profile in similarity (height over elapsed time), kept in similarity.
    The outward arrays are then empty, distribution_fraction_lower_bound is
    NaN and exterior_at is not available. similarity is None for the linear
    exterior.
    """

    radius_m: float
    transverse_speed_mps: float
    solar_cosine: float | None
    layer: InnerLayer
    similarity: CrossflowExterior | None
    outward_speed_mps: np.ndarray
    outward_weights_mps: np.ndarray
    outward_vdf_s_m4: np.ndarray
    mode_voltage_v: np.ndarray
    mode_reach_m: np.ndarray
    potential_integral_vm: float
    field_bounds_v_m: tuple[float, float]
    distribution_fraction_lower_bound: float
    _reach_derivative_s: np.ndarray = field(repr=False)
    _wind: np.ndarray = field(repr=False)
    _gradient: np.ndarray = field(repr=False)
    _density: float = field(repr=False)
    _speed: float = field(repr=False)

    def _geometry(self, height_m):
        if not 0 <= height_m < math.inf:
            raise ValueError("require a finite, nonnegative height above the sheath edge")
        return _survival(self.mode_reach_m, height_m)

    def profile_at(self, z_m) -> CrossflowProfile:
        """Evaluate the matched profile on increasing heights above the wall [m].

        Add the two expansions and subtract their common potential once.
        The inner barrier is the leading-order value in layer. Its minimum
        shifts slightly in the composite field. Accuracy requires the
        exterior voltage change across the inner layer to be small.
        """
        z = np.array(z_m, dtype=float, ndmin=1)
        if (z.ndim != 1 or not len(z) or not np.all(np.isfinite(z)) or
                z[0] < 0 or not np.all(z[1:] > z[:-1])):
            raise ValueError("require finite nonnegative increasing wall heights")
        phi, field = np.empty_like(z), np.empty_like(z)
        for i, height in enumerate(z):
            inner, electric = _inner_correction(self.layer, height, self._density)
            p, slope = self._geometry(height)
            phi[i] = inner + p @ self.mode_voltage_v
            field[i] = electric + slope @ self.mode_voltage_v
        charge = EPS0*np.diff(field)/np.diff(z)
        density = self._density-charge/QE
        if not np.all(np.isfinite(density)) or np.any(density < 0):
            raise ArithmeticError("the projected field requires an invalid cell density")
        return CrossflowProfile(z, phi, field, charge, density)

    def exterior_voltage_at(self, height_m: float) -> float:
        """Exterior potential [V] relative to the wind, measured from the sheath edge."""
        fraction, _ = self._geometry(height_m)
        return float(fraction @ self.mode_voltage_v)

    def exterior_at(self, height_m: float) -> ExteriorPlane:
        """Field, potential and velocity distribution of the exterior scale limit (linear exterior only)."""
        if self.similarity is not None:
            raise ValueError("the exterior distribution is available for the linear exterior only")
        p, slope = self._geometry(height_m)
        u = self.layer.inward_speed_mps
        v = self.outward_speed_mps
        velocity = np.r_[-u, v]
        edge = np.r_[self.layer.inward_vdf_s_m4, self.outward_vdf_s_m4]
        if height_m == 0:
            f = edge
        elif not np.any(p):
            f = self._wind.copy()
        else:
            # Pull P(v) outside the principal value integral. At positive
            # speeds the term P(v) times the edge solution is already known.
            # The remaining divided difference has no principal value pole.
            c = np.r_[np.zeros_like(u), p]
            f = self._wind + (edge-self._wind)*c
            for start in range(0, len(f), 128):
                ix = slice(start, start+128)
                den = v-velocity[ix, None]
                same = den == 0
                den[same] = 1.
                diff = (p-c[ix, None])/den
                # dP/dv = (-dP/dh) h L'(v)/L(v) at the pole.
                local = np.nonzero(same)[1]
                diff[same] = (slope[local]*(height_m/self.mode_reach_m[local])*
                              self._reach_derivative_s[local])
                f[ix] += self._gradient[ix]*(diff @ self.mode_voltage_v)
        if not np.all(np.isfinite(f)) or np.min(f) < -1.e-11*self._density/self._speed:
            raise ArithmeticError("projected linear response gives a negative or nonfinite mean distribution")
        f = np.maximum(f, 0.)
        weights = np.r_[self.layer.speed_weights_mps, self.outward_weights_mps]
        mismatch = (weights @ abs(f-self._wind))/(2*self._density)
        return ExteriorPlane(float(p @ self.mode_voltage_v), float(slope @ self.mode_voltage_v),
                         f[:len(u)], f[len(u):], float(mismatch))


def _tail(model, a, b, order):
    """Resolve the jump from above, spectral bin edges and the outward wind."""
    upper = max(-d+10.*sigma for _, d, sigma in model.components)
    # Separate the narrow emitted population from the broader wind.
    edges = b + np.array([0., 1.e-6, 1.e-5, .0001, .001, .01, .04, .1, .2, .4, .7, 1., 1.5, 2., 3., 4.])
    if isinstance(model.source, MaxwellianEmission):
        thermal = math.sqrt(model.source.temperature_ev/model.temp)
        more = np.hypot(b, thermal*np.array([.1, .5, 1., 2., 4., 6., 9., 11.]))
    else:
        extra = np.asarray(model.source.energy_edges_ev)/model.temp-a
        more = np.sqrt(b*b+2*extra[extra > 0])
    wind = np.arange(b+5., upper+1., 1.)
    breaks = np.sort(np.r_[edges, more, wind])
    # Merge coincident endpoints without merging quadrature nodes.
    breaks = breaks[np.r_[True, np.diff(breaks) > 1.e-10*np.maximum(1., breaks[1:])]]
    x, w = _panels(breaks, order)
    energy = a+.5*(x*x-b*b)
    if isinstance(model.source, MaxwellianEmission):
        # Leave room for products in the modal integrals down to the
        # square root of the smallest positive normal number.
        count = np.searchsorted(energy, -.5*math.log(np.finfo(float).tiny)*thermal**2, side="right")
        emitted = np.zeros_like(x)
        emitted[:count] = model._differential(energy[:count])
    else:
        emitted = model._differential(energy)
    return x, w, emitted, breaks[-1]


def _panel_derivative(x, f, order):
    """Derivative at each Gauss node of its panel's interpolating polynomial."""
    t, w = _nodes(order)
    bary = (-1.)**np.arange(order)*np.sqrt(t*(1.-t)*w)
    den = t[:, None]-t
    np.fill_diagonal(den, 1.)
    mat = (bary/bary[:, None])/den
    mat[np.diag_indices(order)] -= mat.sum(axis=1)
    width = (x[order-1::order]-x[::order])/(t[-1]-t[0])
    return ((f.reshape(-1, order) @ mat.T)/width[:, None]).ravel()


def _modal_density(model, layer, order):
    """Inverse Cauchy transform on the outgoing real axis.

    In positive-inward coordinates, g = F_edge - M and
    a = (D g - M' H[g]) / (D² + pi² M'²), D = H[M'].
    H[f](u) is the principal value integral of f(t)/(t-u).
    """
    u = layer.inward_speed_mps/model.v0
    w = layer.speed_weights_mps/model.v0
    f = layer.inward_vdf_s_m4*(model.v0/model.n0)
    a = (layer.wall_potential_v-layer.minimum_potential_v)/model.temp
    b = math.sqrt(2*(layer.edge_potential_v-layer.minimum_potential_v)/model.temp)
    reflected = u < b
    low, wl, fl = u[reflected], w[reflected], f[reflected]
    high, wh, fh, last = _tail(model, a, b, order)
    v = np.r_[low, high]
    g = np.r_[fl, fh]
    if not (v[0] > 0 and np.all(np.diff(v) > 0)):
        raise ArithmeticError("unresolved velocity panels in the exterior response")
    derivative = np.r_[_panel_derivative(low, fl, model.order), _panel_derivative(high, fh, order)]
    m, dm, h, dr = model._incident(-v)
    below = np.r_[fl, np.full_like(high, fl[-1])]
    above = np.r_[np.full_like(low, model._differential(a)), fh]
    # Subtract the pole separately on each side of b. The logarithm
    # there is integrable. At zero the two mirror logarithms cancel.
    for i in range(0, len(v), 128):
        ix = slice(i, i+128)
        p = v[ix, None]
        r, s = below[ix, None], above[ix, None]
        h[ix] += (1./(p+u[~reflected])) @ (w[~reflected]*f[~reflected])
        h[ix] += ((fl-r)/(low+p)) @ wl
        for x, wt, fx, sub in ((low, wl, fl, r), (high, wh, fh, s)):
            den = x-p
            same = den == 0
            den[same] = 1.
            z = (fx-sub)/den
            z[same] = derivative[ix][np.nonzero(same)[0]]
            h[ix] -= z @ wt
    h += below*np.log((b+v)/abs(b-v)) - above*np.log((last-v)/abs(b-v))
    coeff = (-dr*(g-m)-dm*h)/(dr**2+(math.pi*dm)**2)
    return v, np.r_[wl, wh], g, coeff


def _bounds(u, v, weights, m, derivative, incident, outgoing, reach, scale):
    """All heights, for the discrete velocity representation in wind units.

    reach is the mode height divided by its asymptotic slope, in
    normalized speeds. It is positive, convex and has derivative <= 1.
    For the outgoing divided difference, multiply by reach(s)/(1-P(v)).
    This gives a product of two nondecreasing factors in [0,1]: the
    secant slope of reach, and the original disk multiplier in reach
    coordinates. The latter follows from concavity of L*(1-P(h/L)).
    The field uses the same tail sums with the multiplier sqrt(1-x²).
    """
    tail = np.cumsum((weights/reach)[::-1])
    lo, hi = min(0., float(tail.min())), max(0., float(tail.max()))
    grad = np.divide(-derivative, m, out=np.zeros_like(m), where=m > 0)
    lower = 1.+np.minimum(grad*lo, grad*hi)
    # A negative bound relative to (1-P) M may still be harmless
    # when P F_edge dominates. The maximum of (P(s)-P(v))/(s-v)
    # occurs at h = L_s L_v / hypot(L_s,L_v). Its value is bounded
    # by (4/pi)/(reach(s)+reach(v)) using the secant slope above.
    # Thus the adverse term divided by M is <= min(k*(1-P), b).
    # Relative to the full mixture its worst case is 1-P=min(1,b/k).
    for i in np.flatnonzero(lower[len(u):] <= 0.):
        j = len(u)+i
        k = 1.-lower[j]
        b = (4./math.pi)*np.sum(np.maximum(-grad[j]*weights, 0.)/(reach[i]+reach))
        if b < k:
            d = b/k
            mix = d*m[j]+(1.-d)*outgoing[i]
            if mix > 0.:
                lower[j] = 1.-b*(m[j]/mix) if mix >= m[j] else 1.-b/(mix/m[j])
    # For incident velocities P(-u)=0. The kernel is P(s)/(s+u).
    # Partial summation bounds every sum with 0<=P(s)<=1 nondecreasing.
    for j in range(0, len(u), 128):
        ix = slice(j, min(j+128, len(u)))
        tails = np.cumsum((weights/(u[ix, None]+v))[:, ::-1], axis=1)
        lower[ix] = 1.+np.minimum(0., np.minimum(grad[ix]*tails.min(axis=1), grad[ix]*tails.max(axis=1)))
    wind = m[:len(u)]
    ratio = np.divide(incident, wind, out=np.ones_like(wind), where=wind > 0)
    return (lo*scale, hi*scale), float(min(lower.min(), ratio.min()))


def _reach(speed, radius, flow, mu):
    """Maximum ray height, its speed derivative, and its asymptotic derivative."""
    k = speed/flow
    if mu is None:
        return 2.*radius*k, np.full_like(k, 2.*radius/flow), 2.*radius/flow
    # Cross-section at fixed y, a=sqrt(R^2-y^2), x along the drift.
    # Project the illuminated arc z=sqrt(a^2-x^2) onto z-k*x. Its
    # outward part runs from tangency to x=mu*a at the terminator.
    # Subtract sqrt(1-mu^2) from hypot(1,k) in rationalized form.
    t = np.hypot(1., k)
    limb = math.sqrt((1.-mu)*(1.+mu))
    span = mu*k + (k*(k/t)+mu*(mu/t))/(1.+limb/t)
    return radius*span, (radius/flow)*(mu+k/t), (radius/flow)*(1.+mu)


@dataclass(frozen=True)
class ProjectionWeights:
    """Apply the same response to any piecewise constant similarity profile.

    With n speed boundaries supply n+1 states in increasing similarity
    speed, from the sheath edge through to the undisturbed wind. The
    variable is height times transverse speed divided by distance from
    the upstream rim. It is not the velocity of an individual electron.

    mean @ values gives a projected value. field_per_m @ potential_v
    gives the outward electric field in V/m, i.e. minus the derivative
    with respect to height. A constant potential contributes no field.
    """

    mean: np.ndarray
    field_per_m: np.ndarray


def disk_projection_weights(speed_edges_mps, height_m: float, *, radius_m: float,
                            transverse_speed_mps: float) -> ProjectionWeights:
    """Disk average of a planar similarity solution, linear or nonlinear."""
    return _projection(speed_edges_mps, height_m, radius_m, transverse_speed_mps, None)


def sphere_projection_weights(speed_edges_mps, height_m: float, *, radius_m: float,
                              transverse_speed_mps: float, solar_cosine: float) -> ProjectionWeights:
    """Project similarity fronts across a sphere's illuminated cap.

    This uses the same incidence and flow geometry as solve_crossflow_sphere.
    Applying planar similarity profiles on the curved cap is an approximation.
    """
    if not 0 < solar_cosine <= 1:
        raise ValueError("require the cosine of a dayside solar zenith angle in (0, 1]")
    return _projection(speed_edges_mps, height_m, radius_m, transverse_speed_mps, solar_cosine)


def _projection(edges, height, radius, flow, mu):
    if not (0 < radius < math.inf and 0 < flow < math.inf and 0 <= height < math.inf):
        raise ValueError("require positive finite radius and transverse speed and nonnegative finite height")
    speed = np.asarray(edges, dtype=float)
    if (speed.ndim != 1 or not len(speed) or not np.all(np.isfinite(speed)) or
            speed[0] <= 0 or not np.all(speed[1:] > speed[:-1])):
        raise ValueError("require positive finite increasing interior speed boundaries")
    reach = _reach(speed, radius, flow, mu)[0]
    if not np.all(np.isfinite(reach)) or reach[0] <= 0.:
        raise ArithmeticError("unresolved characteristic heights")
    p, slope = _survival(reach, height)
    if not np.all(np.isfinite(slope)):
        raise ArithmeticError("unresolved projection field")
    # P is a CDF in similarity speed. Enforce monotonicity at roundoff
    # for nearly coincident edges; the exterior state carries 1-P_last.
    return ProjectionWeights(np.diff(np.r_[0., np.maximum.accumulate(p), 1.]),
                             np.diff(np.r_[0., slope, 0.]))


def solve_crossflow_disk(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                         radius_m: float = CROSSFLOW_DEFAULT_RADIUS_M,
                         transverse_speed_mps: float = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                         exterior: str = "linear") -> CrossflowSheath:
    """Solve the steady sheath over a uniformly illuminated disk.

    The field is normal to the disk. Electron components give the
    parallel distribution, with drift toward the surface positive.
    transverse_speed_mps is the magnitude of the common E cross B drift.
    Emission is the number flux per surface area by normal energy. Use a
    high Mach wind, a thin Debye layer and a magnetized exterior, both
    layer thickness and electron gyroradius small compared with radius_m.
    The projected exterior is the disk-area average in this limit.
    The geometry defaults to the STEADY_DEFAULT_* values.

    exterior is "linear" or "nonlinear": the edge condition of the layer
    and the exterior that goes with it. The nonlinear one requires a
    Maxwellian emission.
    """
    return _solve(reservoir, emission, radius_m, transverse_speed_mps, None, exterior)


def solve_crossflow_sphere(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                           radius_m: float = CROSSFLOW_DEFAULT_RADIUS_M,
                           transverse_speed_mps: float = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                           solar_cosine: float = CROSSFLOW_DEFAULT_SOLAR_COSINE,
                           exterior: str = "linear") -> CrossflowSheath:
    """Reduce the illuminated part of a sphere to a steady sheath column.

    Use the same parallel wind and surface emission convention as for a
    disk. The representative normal points along the field toward the
    wind. solar_cosine is its dot product with the direction to the Sun.
    The projected sunlight comes from upwind. Supply the actual local
    emission, already corrected for incidence. Keep the representative
    outgoing spectrum uniform over the field-facing illuminated cap.
    Average each outgoing characteristic by the flux across the cap
    translated along the field. This keeps curvature and the terminator,
    while neglecting variations of the local sheath and nightside sources.
    Heights are measured along the field, not along every radial normal.
    The geometry defaults to the STEADY_DEFAULT_* values (lunar radius,
    330.9 km/s, Sun 45 degrees from the zenith: one wind from the Sun at 45
    degrees to the field); exterior is as for solve_crossflow_disk. A wind
    from the Sun at speed V and angle theta to the field has the transverse
    speed V sin(theta), the normal speed V cos(theta) and solar_cosine
    cos(theta); the three inputs are not tied to each other here.
    """
    if not 0 < solar_cosine <= 1:
        raise ValueError("require the cosine of a dayside solar zenith angle in (0, 1]")
    return _solve(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine, exterior)


def _solve_similar(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine):
    """The layer of the nonlinear edge condition under the area average of its planar exterior.

    At a point of the surface the plasma has been over the lit area for the
    time the transverse flow took to bring it there, so a front of the
    planar profile with speed v has passed the height v times that time.
    Averaged over the area, the fraction it has passed is the same
    remaining fraction as for a linear mode of phase speed v.
    """
    if isinstance(emission, BinnedEmission):
        raise ValueError("the exterior profile requires a Maxwellian emission")
    layer = solve_crossflow_layer(reservoir, emission)
    model = _Valley(reservoir, emission, 16, linear_exterior=False)
    similarity = _exterior_of_layer(model, layer)
    speed, voltage = similarity._modes(4)
    length = _reach(speed, radius_m, transverse_speed_mps, solar_cosine)[0]
    if not np.all(np.isfinite(length)) or not length[0] > 0.:
        raise ArithmeticError("unresolved characteristic heights")
    integral = (4./(3.*math.pi))*float(length @ voltage)
    # The field is (4/pi) sum_j V_j y_j/L_j with 0 <= y_j <= 1 nondecreasing in j: bounded by the tail sums.
    tail = np.cumsum((voltage/length)[::-1])
    field_bounds = ((4./math.pi)*min(0., float(tail.min())), (4./math.pi)*max(0., float(tail.max())))
    empty = np.empty(0)
    return CrossflowSheath(radius_m, transverse_speed_mps, solar_cosine, layer, similarity, empty, empty, empty,
                           voltage, length, integral, field_bounds, math.nan, empty, empty, empty, model.n0, model.v0)


def _solve(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine, exterior):
    if not (0 < radius_m < math.inf and 0 < transverse_speed_mps < math.inf):
        raise ValueError("require positive finite radius and transverse speed")
    if exterior not in ("nonlinear", "linear"):
        raise ValueError("exterior must be 'nonlinear' or 'linear'")
    if exterior == "nonlinear":
        return _solve_similar(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine)
    layer = solve_crossflow_layer(reservoir, emission, exterior="linear")
    model = _Valley(reservoir, emission, 16, linear_exterior=True)
    n, v0, temp = model.n0, model.v0, model.temp
    v, w, g, coeff = _modal_density(model, layer, 12)
    weights = w*coeff
    u = layer.inward_speed_mps/v0
    m, derivative = model._incident(np.r_[u, -v])[:2]
    # A missed non-propagating part (e.g. in a multistream wind) must
    # not silently alter the edge. Invert the transform on the other
    # half axis and also check its second moment.
    incident = m[:len(u)] - derivative[:len(u)]*((1./(u[:, None]+v)) @ weights)
    if (not np.all(np.isfinite(weights)) or abs(sum(weights)-layer.edge_potential_v/temp) > 3.e-6 or
            np.max(abs(incident - layer.inward_vdf_s_m4*(v0/n))) > 3.e-5):
        raise ArithmeticError("outgoing exterior modes do not reconstruct the inner solution")
    # The normal energy flux at the edge fixes the same first spectral
    # moment independently of the shape of the recovery profile.
    moment = float(v @ weights)
    far_third = -sum(p*d*(d*d+3.*s*s) for p, d, s in model.components)
    edge_third = (w*g) @ v**3 - (layer.speed_weights_mps*layer.inward_vdf_s_m4/n) @ u**3
    flux = edge_third - far_third + 2.*model.drift*layer.edge_potential_v/temp
    if not math.isfinite(moment-flux) or abs(moment-flux) > 3.e-6*max(1., abs(flux)):
        raise ArithmeticError("exterior modes do not recover the normal energy flux")
    length, slope, limit = _reach(v*v0, radius_m, transverse_speed_mps, solar_cosine)
    if not np.all(np.isfinite(length)) or not length[0] > 0. or not 0. < limit*v0 < math.inf:
        raise ArithmeticError("unresolved characteristic heights")
    integral = (4./(3.*math.pi))*temp*float(length @ weights)
    scale = (4./math.pi)*temp/(limit*v0)
    field_bounds, lower = _bounds(u, v, weights, m, derivative, layer.inward_vdf_s_m4*(v0/n), g,
                                  length/(limit*v0), scale)
    return CrossflowSheath(radius_m, transverse_speed_mps, solar_cosine, layer, None, v*v0, w*v0, g*(n/v0),
                           weights*temp, length, integral, field_bounds, lower, slope, m*(n/v0), -derivative*(n/temp),
                           n, v0)
