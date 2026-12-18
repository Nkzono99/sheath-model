"""Independent velocity-space integration for checking the Fortran steady solutions."""

from functools import lru_cache
import math

import numpy as np
from scipy.special import dawsn, roots_legendre

from sheath_model._constants import QE
from sheath_model._fixed_native import bins

_ORDER = 12
_FINE = np.array([1.e-5, 1.e-4, 1.e-3, 1.e-2])
# Panels of a segment that ends at a boundary between electrons of different origin.
_GRADED = np.r_[0., _FINE, .1, .5, .9, 1. - _FINE[::-1], 1.]
_TINY = np.finfo(float).tiny
_EPS = np.finfo(float).eps


@lru_cache(maxsize=8)
def _nodes(order):
    x, w = roots_legendre(order)
    return .5 * (x + 1), .5 * w


class _Valley:
    def __init__(self, wind, source):
        self.source = source
        self.temp = max(wind.electrons, key=lambda c: c.density_m3).temperature_ev
        self.v0 = math.sqrt(QE * self.temp / wind.electron_mass_kg)
        self.n0 = wind.ion_density_m3
        self.drift = wind.ion_speed_mps / self.v0
        self.components = [(c.density_m3 / self.n0, c.drift_mps / self.v0, math.sqrt(c.temperature_ev / self.temp))
                           for c in wind.electrons]
        self.far_stress = sum(p * (d*d + s*s) for p, d, s in self.components)

    def _incident(self, speed):
        f, df = np.zeros((2, len(speed)))
        for p, d, sigma in self.components:
            y = (speed - d) / sigma
            g = p / (sigma * math.sqrt(2*math.pi)) * np.exp(-.5 * y*y)
            f += g
            df -= y * g / sigma
        return f, df

    def _differential(self, energy):
        return self.source.differential_flux(energy * self.temp) * (self.temp / (self.n0 * self.v0))


def _modes(exterior, order: int = 4):
    """The profile as fronts for a projection over a finite surface.

    Returns phase speeds [m/s], increasing, and signed voltages [V]. Each
    interval between knots gives order Gauss nodes that share minus its
    potential step, so that the voltages of the fronts that have passed a
    point add up to the potential there.
    """
    x, w = _nodes(order)
    start, width = exterior.speed_mps[:-1, None], np.diff(exterior.speed_mps)[:, None]
    return (start + width*x).ravel(), (-np.diff(exterior.potential_v)[:, None]*w).ravel()


def _excess(s):
    """s - log(1 + s) for s > -1."""
    s = np.asarray(s, dtype=float)
    small = abs(s) < .05
    with np.errstate(all="ignore"):
        value = s - np.log1p(s)
    if small.any():
        x = s[small]
        series, term = np.zeros_like(x), -x
        for k in range(2, 15):
            term = -term*x
            series += term/k
        value = np.array(value)
        value[small] = series
    return value


def _excess_log(l):
    """exp(l) - 1 - l."""
    l = np.asarray(l, dtype=float)
    small = abs(l) < .05
    with np.errstate(all="ignore"):
        value = np.exp(l) - 1. - l
    if small.any():
        x = l[small]
        series, term = np.zeros_like(x), x.copy()
        for k in range(2, 14):
            term = term*x/k
            series += term
        value = np.array(value)
        value[small] = series
    return value


def _rising_step(y, g, d):
    """Speed after moving by d in xi inside a cell of slope g > 0, and whether the orbit turned."""
    out = np.array(y, dtype=float)
    turned = np.zeros(y.shape, dtype=bool)
    below = y < -g
    rest = y > -g
    if below.any():
        # Below the line y = -g, with m = -(y + g)/g > 0: m + ln m changes by -d/g.
        gb = g[below]
        first = -(y[below] + gb)/gb
        kappa = -first - np.log(first) + d[below]/gb
        l = np.where(kappa > 1., -kappa, np.log(np.maximum(-kappa, 1.) + 1.))
        for _ in range(60):
            e = np.exp(l)
            step = (e + l + kappa)/(e + 1.)
            l = l - step
            if np.all(abs(step) <= 4*_EPS*np.maximum(1., abs(l))):
                break
        out[below] = -gb*np.exp(l) - gb
    if rest.any():
        gr = g[rest]
        s = y[rest]/gr
        start = _excess(s)
        k = start + d[rest]/gr
        back = k < 0.
        k = np.where(back, start, k)
        s = np.where(back, -s, s)
        r = np.sqrt(2*k)
        value = np.empty_like(s)
        up = s > 0.
        if up.any():
            # excess(s) = k on s > 0.
            ku, ru = k[up], r[up]
            x = np.where(ku < .5, ru*(1. + ru/3.), ku + np.log1p(ku) + 1.)
            live = x > 0.
            x = np.where(live, x, 1.)
            for _ in range(60):
                step = np.where(live, (_excess(x) - ku)*(1. + x)/x, 0.)
                new = x - step
                x = np.where(new <= 0., .5*x, new)
                if np.all(abs(step) <= 4*_EPS*x):
                    break
            value[up] = np.where(live, gr[up]*x, 0.)
        down = ~up
        if down.any():
            # excess(s) = k on -1 < s < 0, in l = log(1 + s).
            kd, rd = k[down], r[down]
            l = np.where(kd < .5, -rd*(1. + rd/6.), -(1. + kd))
            live = l != 0.
            l = np.where(live, l, -1.)
            for _ in range(60):
                f = _excess_log(l) - kd
                step = np.where(live, f/np.expm1(l), 0.)
                step = np.where(l - step >= 0., .5*l, step)
                l = l - step
                if np.all(abs(step) <= 4*_EPS*abs(l)):
                    break
            value[down] = np.where(live, gr[down]*np.expm1(l), -0.)
        out[rest] = value
        turned[rest] = back
    return out, turned


def _cell_step(y, g, d):
    """y after moving by d in xi along the orbit, inside a cell of slope g.

    turned marks the orbits that meet y = 0 before; out is then their other
    speed at the starting height. da and dg are the derivatives of out with
    respect to y and g, from the conserved Y - g ln|Y| with Y = y + g. Y = 0
    is itself an orbit, which its neighbours approach or leave as exp(-d/g):
    next to it the ratio of the two Y comes from the conserved quantity, as
    their difference from y is lost to rounding.
    """
    with np.errstate(all="ignore"):
        out = y + d
        turned = np.zeros(y.shape, dtype=bool)
        rising, falling = g > 0., g < 0.
        if rising.any():
            out[rising], turned[rising] = _rising_step(y[rising], g[rising], d[rising])
        if falling.any():
            value, turned[falling] = _rising_step(-y[falling], -g[falling], -d[falling])
            out[falling] = -value
        first, last = y + g, out + g
        flat = g == 0.
        slope = np.where(flat, 1., g)
        dead = (out == 0.) | ((first == 0.) & flat)
        # A turned orbit is back at its starting height.
        # In a flat cell the logarithms apart: the ratio overflows at the unresolved speeds next to rest.
        start = np.where(first == 0., 1., first)
        logarithm = np.where(first == 0., -d/slope,
                             np.where(abs(last) < 1.e-6*abs(g), (last - first - np.where(turned, 0., d))/slope,
                                      np.where(flat, np.log(abs(last)) - np.log(abs(start)),
                                               np.log(abs(last/start)))))
        ratio = np.exp(np.where(flat, 0., logarithm))
        speed = np.where(out == 0., 1., out)
        da = np.where(dead, 0., np.where(flat, 1., ratio*(y/speed)))
        dg = np.where(dead, 0., np.where(flat, logarithm, (g*(1. - ratio) + last*logarithm)/speed))
    return out, turned, da, dg


class _Similarity:
    """Grids for a solved layer: knots (xi[0] = 0 at the edge) with the lowest one at index low.

    phi falls up to the knot low and rises above it (0: the edge, for a layer
    without returned electrons).
    """

    def __init__(self, model, layer, xi, low):
        self.model = model
        self.edge = layer.edge_potential_v/model.temp
        self.a = (layer.wall_potential_v - layer.minimum_potential_v)/model.temp
        self.b = math.sqrt(max(0., 2*(layer.edge_potential_v - layer.minimum_potential_v)/model.temp))
        self.xi = np.array(xi, dtype=float)
        self.n = len(self.xi) - 1
        self.low = low
        self.binned = hasattr(model.source, "bin_flux_m2_s")
        if self.binned:
            edges = np.array(model.source.energy_edges_ev)
            scale = np.average(.5*(edges[:-1]+edges[1:]), weights=model.source.bin_flux_m2_s)
        else:
            scale = model.source.temperature_ev
        ratio = max(1., 2*math.sqrt(scale/model.temp))
        self.tail_out = np.r_[0., _FINE, .05, .12, .25, .5, .8, 1.2, 1.7, 2.3, 3., 4., 5.5, 7.5, 10.]*ratio
        if self.binned:
            # Resolve the smooth spectra tested here on an independent
            # dense grid. The production solver follows moving bin edges.
            self.tail_out = np.union1d(self.tail_out, np.arange(.025, max(self.tail_out), .025))
        # Incoming speeds up to the fastest wind electrons at the last knot, in panels no
        # wider than the narrowest wind component resolves.
        top = max(d + 8.5*sigma for _, d, sigma in model.components) + self.xi[-1]
        width = min(.75, 1.5*min(sigma for _, _, sigma in model.components))
        count = max(1, math.ceil((top - .5)/width))
        self.tail_in = np.r_[0., _FINE, .05, .12, .25, .5 + width*np.arange(count + 1)]


def _trace(sim, g, y0, lev0, tangent=False):
    """Follow electrons backwards in time from the knots lev0 with speeds y0.

    origin 1: the wind, label the inward speed there; origin 2: the edge,
    label the outward speed with which the electron left; origin 0: not
    resolved. With tangent, dy and dg are the derivatives of the label with
    respect to the starting speed and to the slopes of the cells.
    """
    n, xi = sim.n, sim.xi
    count = len(y0)
    origin = np.zeros(count, dtype=int)
    label = np.zeros(count)
    dy = np.ones(count)
    dg = np.zeros((count, n)) if tangent else None
    index = np.arange(count)
    y = np.array(y0, dtype=float)
    lev = np.array(lev0, dtype=int)
    ty = np.ones(count)
    t = np.zeros((count, n)) if tangent else None
    for _ in range(40*(n + 2)):
        if not len(index):
            break
        y[y == 0.] = _TINY
        top = (y > 0.) & (lev == n)
        bottom = (y < 0.) & (lev == 0)
        # Mirrored by the valley of the layer, or back at the edge as an emitted electron.
        mirror = bottom & (-y < sim.b)
        leave = bottom & ~mirror
        flip = mirror | leave
        if flip.any():
            y[mirror] = -y[mirror]
            ty[flip] = -ty[flip]
            if tangent:
                t[flip] = -t[flip]
        done = top | leave
        if done.any():
            origin[index[top]] = 1
            label[index[top]] = y[top] - xi[n]
            origin[index[leave]] = 2
            label[index[leave]] = -y[leave]
            dy[index[done]] = ty[done]
            if tangent:
                dg[index[done]] = t[done]
            keep = ~done
            index, y, lev, ty = index[keep], y[keep], lev[keep], ty[keep]
            if tangent:
                t = t[keep]
            if not len(index):
                break
        up = y > 0.
        cell = np.where(up, lev + 1, lev)
        after = np.where(up, lev + 1, lev - 1)
        out, turned, a, b = _cell_step(y, g[cell - 1], xi[after] - xi[lev])
        lev = np.where(turned, lev, after)
        y = out
        ty = a*ty
        if tangent:
            t *= a[:, None]
            t[np.arange(len(index)), cell - 1] += b
    return origin, label, dy, dg


def _critical(sim, g, start, stop, y0):
    """Speeds at the knots start..stop of the orbit that passes knot start with speed y0.

    Also their derivatives with respect to the slopes of the cells. Both are
    zero from the knot where the orbit turns. In a flat cell the orbit comes
    to rest without passing it, and the electrons at rest at the end of the
    cell take its place as the boundary. Given a slope g of the sense that
    the fit allows in that cell (rising above the knot low, falling up to
    it), they move at -g: this is the derivative there.
    """
    n, xi = sim.n, sim.xi
    y = np.zeros(n + 1)
    dy = np.zeros((n + 1, n))
    y[start] = y0
    now = y0
    t = np.zeros(n)
    sense = 1 if stop > start else -1
    for k in range(start + sense, stop + sense, sense):
        cell = max(k, k - sense)
        out, turned, a, b = _cell_step(np.array([now]), g[cell - 1:cell], np.array([xi[k] - xi[k - sense]]))
        if turned[0]:
            break
        if g[cell - 1] == 0. and (out[0] > 0) != (now > 0):
            out[0] = math.copysign(_TINY, now)
            a[0] = 0.
            b[0] = -1. if (sense > 0) == (cell > sim.low) else 0.
        now = out[0]
        t = a[0]*t
        t[cell - 1] += b[0]
        y[k] = now
        dy[k] = t
    return y, dy


def _launch_cuts(sim, g, speed):
    """Outgoing and (after a turn) incoming speeds of an orbit launched from the edge at speed."""
    n, xi = sim.n, sim.xi
    cuts = np.zeros((n + 1, 2))
    dcuts = np.zeros((n + 1, 2, n))
    cuts[0, 0] = speed
    y = -speed
    t = np.zeros(n)
    for k in range(1, n + 1):
        out, turned, a, b = _cell_step(np.array([y]), g[k - 1:k], np.array([xi[k] - xi[k - 1]]))
        t = a[0]*t
        t[k - 1] += b[0]
        y = out[0]
        if turned[0]:
            for i in range(k - 1, -1, -1):
                if y <= 0.:
                    return cuts, dcuts
                cuts[i, 1] = y
                dcuts[i, 1] = t
                if i == 0:
                    return cuts, dcuts
                out, turned, a, b = _cell_step(np.array([y]), g[i - 1:i], np.array([xi[i - 1] - xi[i]]))
                if turned[0]:
                    return cuts, dcuts
                t = a[0]*t
                t[i - 1] += b[0]
                y = out[0]
            return cuts, dcuts
        if y >= 0.:
            return cuts, dcuts
        cuts[k, 0] = -y
        dcuts[k, 0] = -t
    return cuts, dcuts


def _side(breaks, tail, n):
    """Panel boundaries from zero: graded segments up to each boundary, then the tail.

    breaks are ascending pairs of a boundary and its derivatives with respect
    to the slopes. Returns the boundaries and their derivatives.
    """
    edges, slopes = [np.zeros(1)], [np.zeros((1, n))]
    previous, dprevious = 0., np.zeros(n)
    for value, derivative in breaks:
        if value - previous > 1.e-11 or previous == 0.:
            # A first band too thin to resolve keeps its rate of opening only: see the nodes in _moments.
            value = value if value > 1.e-11 else _TINY
            edges.append(previous + (value - previous)*_GRADED[1:])
            slopes.append(dprevious + (derivative - dprevious)*_GRADED[1:, None])
            previous, dprevious = value, derivative
    edges.append(previous + tail[1:])
    slopes.append(np.broadcast_to(dprevious, (len(tail) - 1, n)))
    return np.concatenate(edges), np.concatenate(slopes)


def _gauss(edges, slopes, tangent):
    """Gauss nodes of the panels between edges, with the derivatives of the nodes and weights."""
    x, w = _nodes(_ORDER)
    width = np.diff(edges)[:, None]
    y, weight = (edges[:-1, None] + width*x).ravel(), (width*w).ravel()
    if not tangent:
        return y, weight, None, None
    change = np.diff(slopes, axis=0)[:, None, :]
    dy = (slopes[:-1, None, :] + change*x[:, None]).reshape(len(y), -1)
    dw = (change*w[:, None]).reshape(len(y), -1)
    return y, weight, dy, dw


def _moments(sim, phi, first=0, last=None, jacobian=False):
    """Electron density, inward flux and stress at the knots first..last for the knot potentials phi.

    They are in units of n_0, n_0 v_0 and n_0 T and zero at the other knots.
    ok is false where an orbit is not resolved. With jacobian, also the
    derivatives of density[i] and stress[i] with respect to phi[j], as
    [i, j - 1] for j = 1..n-1.
    """
    model, n, xi = sim.model, sim.n, sim.xi
    last = n if last is None else last
    phi = np.asarray(phi, dtype=float)
    width = np.diff(xi)
    g = np.diff(phi)/width
    density, flux, stress = np.zeros((3, n + 1))
    dd = np.zeros((n + 1, n - 1)) if jacobian else None
    ds = np.zeros((n + 1, n - 1)) if jacobian else None
    # Knots lo..hi of the lowest potential: more than one where steps of the fit are held at zero.
    lo = hi = sim.low
    while lo > 0 and not phi[lo - 1] > phi[lo]:
        lo -= 1
    while hi < n and not phi[hi + 1] > phi[hi]:
        hi += 1
    kink = jump = up = down = mirror = None
    if sim.low == 0:
        # Outgoing electrons: those at rest where the potential starts to rise (the edge, or the end
        # of a flat part next to it, which the slower electrons from the edge never leave) bound the
        # wind electrons turned by the exterior, and those that left the edge at b bound the wind
        # electrons mirrored by the layer.
        kink = _critical(sim, g, 0, n, -_TINY)
        if sim.b > 0:
            jump = _critical(sim, g, 0, n, -sim.b)
    else:
        # The electrons at rest at the lowest knots bound the emitted electrons returned to the
        # edge below them and the wind electrons turned above them. Above a layer with a valley,
        # those that left the edge at b bound the mirrored wind electrons on both branches.
        down = _critical(sim, g, hi, 0, _TINY)
        up = _critical(sim, g, lo, n, -_TINY)
        if sim.b > 0:
            mirror = _launch_cuts(sim, g, sim.b)

    knots = range(first, last + 1)
    ys, ws, dys, dws, levels, bounds = [], [], [], [], [], [0]
    for i in knots:
        outgoing, incoming = [], []
        if sim.low == 0:
            if -kink[0][i] > 0 and i > lo:
                outgoing.append((-kink[0][i], -kink[1][i]))
            if jump is not None and -jump[0][i] > 0:
                outgoing.append((-jump[0][i], -jump[1][i]))
        else:
            if -up[0][i] > 0 and i > lo:
                outgoing.append((-up[0][i], -up[1][i]))
            if mirror is not None and mirror[0][i, 0] > 0:
                outgoing.append((mirror[0][i, 0], mirror[1][i, 0]))
            if len(outgoing) == 2 and outgoing[0][0] > outgoing[1][0]:
                outgoing.reverse()
            if down[0][i] > 0 and i < hi:
                incoming.append((down[0][i], down[1][i]))
            if mirror is not None and mirror[0][i, 1] > 0:
                incoming.append((mirror[0][i, 1], mirror[1][i, 1]))
            if len(incoming) == 2 and incoming[0][0] > incoming[1][0]:
                incoming.reverse()
        yo, wo, dyo, dwo = _gauss(*_side(outgoing, sim.tail_out, n), jacobian)
        yi, wi, dyi, dwi = _gauss(*_side(incoming, sim.tail_in, n), jacobian)
        # The panels up to a boundary at rest in a flat cell have no width. They open with the slope of that
        # cell, and hold electrons turned in it, which come from the other side: the nodes are taken there.
        so, si = np.where(yo <= _TINY, 1., -1.), np.where(yi <= _TINY, -1., 1.)
        ys += [so*yo, si*yi]
        ws += [wo, wi]
        if jacobian:
            dys += [so[:, None]*dyo, si[:, None]*dyi]
            dws += [dwo, dwi]
        levels.append(np.full(len(yo) + len(yi), i))
        bounds.append(bounds[-1] + len(yo) + len(yi))
    y, w, level = np.concatenate(ys), np.concatenate(ws), np.concatenate(levels)
    origin, label, start, tangent = _trace(sim, g, y, level, jacobian)
    if not np.all(origin):
        return (density, flux, stress, False) + ((dd, ds) if jacobian else ())
    wind = origin == 1
    far, dfar = model._incident(label)
    energy = sim.a + .5*(label**2 - sim.b**2)
    with np.errstate(all="ignore"):
        emitted = np.where(wind, 0., model._differential(np.where(wind, 0., energy)))
    f = np.where(wind, far, emitted)
    x = y - xi[level]
    if jacobian:
        dy, dw = np.concatenate(dys), np.concatenate(dws)
        # Derivative of the logarithm of the emitted distribution with respect to the energy at the wall.
        if sim.binned:
            h = 1.e-6
            e = np.where(wind, 0., energy)
            derivative = (model._differential(e+h)-model._differential(e-h))/(2*h)
            df = np.where(wind, dfar, label*derivative)
        else:
            slope = -model.temp/model.source.temperature_ev
            df = np.where(wind, dfar, slope*label*emitted)
        dlabel = start[:, None]*dy + tangent
    for i, begin, end in zip(knots, bounds[:-1], bounds[1:]):
        part = slice(begin, end)
        wf = w[part]*f[part]
        density[i] = wf.sum()
        flux[i] = wf @ x[part]
        stress[i] = wf @ x[part]**2
        if jacobian:
            wdf = w[part]*df[part]
            dn = f[part] @ dw[part] + wdf @ dlabel[part]
            dp = ((x[part]**2*f[part]) @ dw[part] + (2*x[part]*wf) @ dy[part] +
                  (x[part]**2*wdf) @ dlabel[part])
            # From the slopes to the knot potentials: g[k] = (phi[k+1] - phi[k])/width[k].
            dd[i] = dn[:-1]/width[:-1] - dn[1:]/width[1:]
            ds[i] = dp[:-1]/width[:-1] - dp[1:]/width[1:]
    return (density, flux, stress, True) + ((dd, ds) if jacobian else ())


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


def _spectral_limits(model, a, b):
    """Range of nonincreasing emitted VDF and envelope on each source bin."""
    src = model.source
    edges = np.asarray(src.energy_edges_ev)
    tails, slopes, final, k = bins(src._edges, src._bins)
    h = np.diff(edges[:k+1])
    change = np.diff(np.log(tails[:k+1]))
    x = slopes[:k]*h
    z = slopes[1:k+1]*h
    y = 3*change-x-z
    # For the log cubic p, x,y,z are the Bernstein coefficients of
    # p' in unit coordinates. Convexity of exp(p) follows from the
    # coefficients of (p')^2+p'' being nonnegative.
    r = np.linspace(0., 1., 5)[:, None]
    coeff = np.stack([x*x, x*y, (x*z+2*y*y)/3, y*z, z*z])
    coeff += 2*((1-r)*(y-x)+r*(z-y))
    envelope = tails[:k]*np.maximum(-y, np.maximum(-x, -z))/h
    # The final bin interpolates flux directly. Its initial differential
    # flux can jump downwards. The right derivative of flux is zero.
    t = final[0]
    u = -3*tails[k]/(edges[k+1]-edges[k])-t
    envelope = np.r_[envelope, max(-t, -u)] * (model.temp/(model.n0*model.v0))
    convex = np.r_[np.all(coeff >= 0., axis=0), t <= u <= 0.]
    v = np.sqrt(np.maximum(0., b*b+2*(edges[:k+2]/model.temp-a)))
    bad = np.flatnonzero(~convex & (edges[1:k+2] >= a*model.temp))
    limit = v[bad[0]] if bad.size else math.inf
    return limit, v[1:], envelope
