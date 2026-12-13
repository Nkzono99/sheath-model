"""A necessary matching condition at an exterior similarity minimum.

Write xi=z/(v0*t), u positive inward, G(z)=integral F(u)/(u-z) du.
Both boundary values of G travel on characteristics when N=1. At a
global minimum, velocities just either side of -xi lead to the edge
and wind, respectively. A jump in F would give a logarithmic divergence
of Re G on the wind side, where it must be bounded. Thus both F and
Re G must agree at the two origins. A speed v>0 leaving the edge and
initial wind velocity w must satisfy

    G_edge(-v+i0) = G_wind(w+i0),   -v <= -xi <= w < w_in(v).

The bounds below cover intervals without solving for a crossing.
All quantities are dimensionless. This is a numerical exclusion test
for a particular inner candidate, not an existence or stability test.
"""
import math

import numpy as np
from scipy.special import dawsn

from .branch import MaxwellianEmission

# Work with the full intervals between points. Coarser subdivisions
# weaken the tests. Margins make nearly tangent cases inconclusive.
_N = 256
_PAD = 1.e-4
_SQRT2PI = math.sqrt(2*math.pi)


def _wind(components, lo, hi):
    """Enclose M, Re G and the maximum derivative M' in speed intervals."""
    fmin = fmax = h = lipschitz = slope = 0.
    for p, d, s in components:
        x, y = (lo-d)/s, (hi-d)/s
        amplitude = p/(_SQRT2PI*s)
        fmin += amplitude*np.exp(-.5*np.maximum(y, -x)**2)
        fmax += amplitude*np.exp(-.5*np.maximum(0., np.maximum(x, -y))**2)
        # Fourier integral of -sin(ku) exp(-s^2 k^2/2) gives |H'| <= 1/s^2.
        h -= p*math.sqrt(2.)/s*dawsn((x+y)/math.sqrt(8.))
        lipschitz += p/s**2
        t = np.clip(-1., x, y)
        slope += amplitude/s*np.maximum(-t*np.exp(-.5*t*t), -y*np.exp(-.5*y*y))
    width = .5*lipschitz*(hi-lo)
    return fmin, fmax, h-width, h+width, slope


def _reflection(components, b, first, last, c):
    """Exclude 0<v<b, where F_edge(-v) is the reflected incident wind."""
    # w_in(0+) lies between -b and the first node, with Re G = c.
    # w_in(v) is below the first node above b. w is below w_in(0+).
    x = np.linspace(-b, first+_PAD, _N+1)
    _, _, low, high, _ = _wind(components, x[:-1], x[1:])
    hit = np.flatnonzero((low <= c+_PAD) & (high >= c-_PAD))
    if not hit.size:
        return False
    y = np.linspace(x[hit[0]], last+_PAD, _N+1)
    # Equal densities at distinct speeds require a nondecreasing part
    # of M somewhere in between.
    grid = np.linspace(-b, y[-1], _N+1)
    possible = np.flatnonzero(_wind(components, grid[:-1], grid[1:])[4] >= -1.e-8)
    if not possible.size:
        return True
    x = np.linspace(-b, min(x[-1], grid[possible[-1]+1]), _N+1)
    a, d, h, _, _ = _wind(components, x[:-1], x[1:])
    e, g, k, _, _ = _wind(components, y[:-1], y[1:])
    # The reflected terms cancel in H_edge(-v)+H_edge(v). When the
    # cumulative test below holds the sum is <= 2c.
    overlap = (a[:, None] <= g+1.e-8) & (d[:, None] >= e-1.e-8)
    return np.all(~overlap | (h[:, None]+k > 2*c+4*_PAD))


def _spectral_limits(model, a, b):
    """Range of nonincreasing emitted VDF and envelope on each source bin."""
    src = model.source
    edges = np.asarray(src.energy_edges_ev)
    k = src._last
    h = np.diff(edges[:k+1])
    change = np.diff(np.log(src._tails[:k+1]))
    x = src._log_slopes[:k]*h
    z = src._log_slopes[1:k+1]*h
    y = 3*change-x-z
    # For the log cubic p, x,y,z are the Bernstein coefficients of
    # p' in unit coordinates. Convexity of exp(p) follows from the
    # coefficients of (p')^2+p'' being nonnegative.
    r = np.linspace(0., 1., 5)[:, None]
    coeff = np.stack([x*x, x*y, (x*z+2*y*y)/3, y*z, z*z])
    coeff += 2*((1-r)*(y-x)+r*(z-y))
    envelope = src._tails[:k]*np.maximum(-y, np.maximum(-x, -z))/h
    # The final bin interpolates flux directly. Its initial differential
    # flux can jump downwards. The right derivative of flux is zero.
    t = src._final_slopes[0]
    u = -3*src._tails[k]/(edges[k+1]-edges[k])-t
    envelope = np.r_[envelope, max(-t, -u)] * (model.temp/(model.n0*model.v0))
    convex = np.r_[np.all(coeff >= 0., axis=0), t <= u <= 0.]
    v = np.sqrt(np.maximum(0., b*b+2*(edges[:k+2]/model.temp-a)))
    bad = np.flatnonzero(~convex & (edges[1:k+2] >= a*model.temp))
    limit = v[bad[0]] if bad.size else math.inf
    return limit, v[1:], envelope


def _tail(model, a, b, first):
    """Bound the emitted VDF below every possible M(w) at high speed."""
    src = model.source
    right = max(3., 2*b)
    if isinstance(src, MaxwellianEmission):
        tau = src.temperature_ev/model.temp
        val = model._differential(a+.5*(right**2-b*b))
        for p, d, s in model.components:
            # One component suffices if its ratio to the emission grows
            # thereafter, and -v is the farther endpoint from d.
            if s*s > tau and right/tau > (right+d)/s**2 and right+d >= abs(first+_PAD-d):
                if val < .999*p/(_SQRT2PI*s)*math.exp(-.5*((right+d)/s)**2):
                    return right, math.inf
    else:
        if a*model.temp < src.energy_edges_ev[0]:
            return b, b
        limit, v, upper = _spectral_limits(model, a, b)
        right = min(right, limit-1.e-8)
        sel = v > right
        if right > b and np.all(upper[sel] < .999*_wind(model.components, -v[sel], first+_PAD)[0]):
            return right, limit
    return b, b


def _emission(model, a, b, c, first, mirror, incident, current):
    """Exclude v>=b and check the cumulative inequality for v<b."""
    right, limit = _tail(model, a, b, first)
    if not right > b:
        return False

    def density(v):
        return model._differential(a+.5*(v*v-b*b))

    def flux(v):
        src = model.source
        en = model.temp*(a+.5*(v*v-b*b))
        if isinstance(src, MaxwellianEmission):
            val = src.flux_m2_s*np.exp(-en/src.temperature_ev)
        else:
            val = src._evaluate(en)[0]
        return val/(model.n0*model.v0)

    x = np.linspace(b, right, 2*_N+1)
    lo, hi = x[:-1], x[1:]
    g, j = density(x), flux(x)
    scale = sum(p/s for p, d, s in model.components)
    peak = scale/_SQRT2PI
    # C(x)=integral_b^x (F_in-L)/t dt. C(inf)=c. Use a bound from
    # each end. If C<=0 everywhere, multiplication by the decreasing
    # weight t^2/(t^2-v^2), v<b, can only decrease its integral.
    lower = np.r_[0., np.cumsum((j[:-1]-j[1:])/hi**2)]
    bound = np.minimum(peak*np.log(hi/b)-lower[:-1], c+j[:-1]/lo**2)
    if not (g[0] >= g[1] > peak+_PAD and c+j[-1]/right**2 < -_PAD
            and np.all((g[1:] > peak+_PAD) | (bound < -_PAD))):
        return False
    # The jump at b cannot match a bounded wind transform. Beyond b,
    # test only bins where equal phase densities are possible.
    active = (g[1:] <= peak+_PAD) & (g[:-1] >= .999*_wind(model.components, -hi, first+_PAD)[0])
    if not active.any():
        return True
    left, right = lo[active], hi[active]
    if np.any(2*right-b >= limit) or np.any(2*left-b <= right):
        return False
    # PV integral of L(t)/(v-t). Pair t=v +/- y(v-b), 0<y<1.
    # The paired integrand is nonnegative and bounded below at the
    # left y endpoint using the entire speed interval [left,right].
    y = np.arange(1, _N+1)/_N
    q = y[:-1, None]
    paired = density(right-q*(right-b))-density(left+q*(left-b))
    plus = np.diff(np.log(y)) @ np.maximum(0., paired)
    # Bound the remaining negative tail from 2*left-b up by the outward
    # flux in each interval divided by the minimum of t(t-right).
    t = right+np.geomspace(1., 64., _N+1)[:, None]*(2*left-b-right)
    tail = flux(t)
    minus = np.sum((tail-np.vstack([tail[1:], np.zeros_like(right)]))/(t*(t-right)), axis=0)
    # Jensen bounds on the positive reflected and passing terms.
    edge = 2*mirror/right+incident**2/(incident*right+current)+plus-minus
    # Cauchy-Schwarz on the sine transform of each Gaussian.
    return np.all(edge > .5*math.sqrt(math.pi)*scale+_PAD)


def excludes_minimum(model, u, weight, initial, f, q, flux, a, b):
    """True only if neither a reflected nor an emitted orbit can match."""
    k = np.searchsorted(u, b)
    if k == 0 or k == len(u):
        return False
    high = weight[k:]*f[k:]
    c = high @ (1./u[k:]) - (flux/(q*q+b*b)).sum()
    if not (c < -_PAD and _reflection(model.components, b, initial[0], initial[k], c)):
        return False
    return bool(_emission(model, a, b, c, initial[0], weight[:k] @ f[:k], high.sum(), high @ u[k:]))
