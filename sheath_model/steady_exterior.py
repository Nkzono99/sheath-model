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

from dataclasses import dataclass
import math

import numpy as np

from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission
from .valley import InnerLayer, _Valley, _nodes, solve_crossflow_layer

_ORDER = 12
_FINE = np.array([1.e-5, 1.e-4, 1.e-3, 1.e-2])
# Panels of a segment that ends at a boundary between electrons of different origin.
_GRADED = np.r_[0., _FINE, .1, .5, .9, 1. - _FINE[::-1], 1.]
# Knots of height over elapsed time in units of the electron thermal speed. The second
# set resolves the fall next to the edge above a layer with returned electrons.
_RISING = np.array([0., .02, .05, .1, .15, .2, .3, .4, .5, .65, .8, 1., 1.2, 1.4, 1.6, 1.8, 2., 2.25, 2.5, 2.75,
                    3., 3.25, 3.5, 3.75, 4., 4.5, 5.5, 6.5])
_FALLING = np.array([0., .01, .02, .035, .05, .075, .1, .13, .16, .2, .25, .3, .36, .43, .5, .6, .7, .8, .9, 1.,
                     1.15, 1.3, 1.5, 1.75, 2., 2.25, 2.5, 2.75, 3., 3.25, 3.5, 4., 4.5, 5.5, 6.5])
_WEIGHT = .03
_HELD = 1.e-12
# The fit ends where the potentials move by less than _SMALL [T_e]; _TRIALS bounds the dampings of one step.
_SMALL = 1.e-7
_TRIALS = 40
_DENSITY_LIMIT = 5.e-3
_PRESSURE_LIMIT = 1.e-2
_TINY = np.finfo(float).tiny
_EPS = np.finfo(float).eps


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
    when the edge is the lowest knot).

    Above a layer without returned electrons (branches A and C, and B at the
    transition to A) the potential is fitted among the profiles that never
    fall below the edge, as that edge condition assumes; where the fit holds
    the potential at the edge value, density_error measures how far this is
    from quasineutral. Above a layer with returned electrons (B) the
    potential first falls, down to the lowest knot or all the way to the
    wind. The fit is not a proof that a similarity solution exists, and says
    nothing about its stability.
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

    def _modes(self, order: int = 4):
        """The profile as fronts for a projection over a finite surface.

        Returns phase speeds [m/s], increasing, and signed voltages [V]. Each
        interval between knots gives order Gauss nodes that share minus its
        potential step, so that the voltages of the fronts that have passed a
        point add up to the potential there.
        """
        x, w = _nodes(order)
        start, width = self.speed_mps[:-1, None], np.diff(self.speed_mps)[:, None]
        return (start + width*x).ravel(), (-np.diff(self.potential_v)[:, None]*w).ravel()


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
        ratio = max(1., 2*math.sqrt(model.source.temperature_ev/model.temp))
        self.tail_out = np.r_[0., _FINE, .05, .12, .25, .5, .8, 1.2, 1.7, 2.3, 3., 4., 5.5, 7.5, 10.]*ratio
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
    kink = jump = up = down = None
    if lo == 0:
        # Outgoing electrons: those at rest where the potential starts to rise (the edge, or the end
        # of a flat part next to it, which the slower electrons from the edge never leave) bound the
        # wind electrons turned by the exterior, and those that left the edge at b bound the wind
        # electrons mirrored by the layer.
        kink = _critical(sim, g, 0, n, -_TINY)
        if sim.b > 0:
            jump = _critical(sim, g, 0, n, -sim.b)
    else:
        # The electrons at rest at the lowest knots bound the emitted electrons returned to the
        # edge below them and the wind electrons turned above them.
        down = _critical(sim, g, hi, 0, _TINY)
        up = _critical(sim, g, lo, n, -_TINY)

    knots = range(first, last + 1)
    ys, ws, dys, dws, levels, bounds = [], [], [], [], [], [0]
    nothing = []
    for i in knots:
        outgoing, incoming = [], nothing
        if lo == 0:
            if -kink[0][i] > 0 and i > lo:
                outgoing.append((-kink[0][i], -kink[1][i]))
            if jump is not None and -jump[0][i] > 0:
                outgoing.append((-jump[0][i], -jump[1][i]))
        else:
            if -up[0][i] > 0 and i > lo:
                outgoing.append((-up[0][i], -up[1][i]))
            if down[0][i] > 0 and i < hi:
                incoming = [(down[0][i], down[1][i])]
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
    far, dfar, _, _ = model._incident(label)
    energy = sim.a + .5*(label**2 - sim.b**2)
    with np.errstate(all="ignore"):
        emitted = np.where(wind, 0., model._differential(np.where(wind, 0., energy)))
    f = np.where(wind, far, emitted)
    x = y - xi[level]
    if jacobian:
        dy, dw = np.concatenate(dys), np.concatenate(dws)
        # Derivative of the logarithm of the emitted distribution with respect to the energy at the wall.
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


def _returned_limit(sim, phi):
    """Inward speed at the edge below which the electrons there left the edge before, in units of v_0.

    Zero when the edge is the lowest knot.
    """
    lo = hi = sim.low
    while lo > 0 and not phi[lo - 1] > phi[lo]:
        lo -= 1
    while hi < sim.n and not phi[hi + 1] > phi[hi]:
        hi += 1
    if lo == 0:
        return 0.
    return float(_critical(sim, np.diff(phi)/np.diff(sim.xi), hi, 0, _TINY)[0][0])


def _fit(sim, phi, weight):
    """Fit the knot potentials by a projected Levenberg-Marquardt iteration.

    The unknowns are the sizes e[k] >= 0 of the steps of phi between
    neighbouring knots below the last one: downwards up to the lowest knot
    and upwards above it, so that phi keeps this order. The last step closes
    to phi[n] in the same sense: steps that would pass it are cut there.
    Residuals: n_e/n_0 - 1, and weight times phi - (P - P_far), at the knots
    1..n-1. A step at zero that the fit would make negative is held there.
    Returns the fitted potentials and whether the iteration ended: the
    potentials have stopped moving, the residual has stopped falling, or no
    step larger than 1e-7 lowers it. This does not show that the point is a
    minimum.
    """
    n, low = sim.n, sim.low
    nz = n - 1
    phi = np.array(phi, dtype=float)
    sense = np.where(np.arange(1, n) <= low, -1., 1.)

    def potentials(steps):
        return np.r_[np.cumsum(np.r_[phi[0], sense*steps]), phi[n]]

    def close(steps):
        # Shorten the last steps so that the closing step to phi[n] keeps the order.
        p = potentials(steps)
        if low == n:
            p[1:n] = np.maximum(p[1:n], p[n])
        else:
            start = max(low, 1)
            p[start:n] = np.minimum(p[start:n], p[n])
        return abs(np.diff(p[:n]))

    def residual(steps):
        # A larger step moves the potentials of the knots from its own on, except those held
        # at phi[n] when it moves them past it.
        p = potentials(steps)
        density, _, stress, ok, dd, ds = _moments(sim, p, 1, nz, jacobian=True)
        if not ok:
            return None, None
        res = np.r_[density[1:n] - 1., weight*(p[1:n] - (stress[1:n] - sim.model.far_stress))]
        each = np.r_[dd[1:n], -weight*ds[1:n] + weight*np.eye(nz)]
        if not (np.all(np.isfinite(res)) and np.all(np.isfinite(each))):
            return None, None
        if low == n:
            held = p[1:n] <= p[n]
        else:
            held = p[1:n] >= p[n]
            held[:max(low, 1) - 1] = False
        # Held knots follow only a step that takes them away from phi[n].
        every = np.cumsum(each[:, ::-1], axis=1)[:, ::-1]
        loose = np.cumsum(np.where(held, 0., each)[:, ::-1], axis=1)[:, ::-1]
        falls = sense < 0
        return res, sense*np.where(falls == (low == n), loose, every)

    e = close(abs(np.diff(phi[:n])))
    r, jac = residual(e)
    if r is None:
        return phi, False
    cost = r @ r
    damping = 1.e-3
    converged = False
    for _ in range(100):
        gradient = jac.T @ r
        free = np.flatnonzero((e > 0) | (gradient < 0))
        if not len(free):
            converged = True
            break
        normal = jac[:, free].T @ jac[:, free]
        accepted = stalled = False
        for trial in range(_TRIALS):
            damped = normal.copy()
            damped[np.diag_indices(len(free))] = np.diag(normal)*(1. + damping) + 1.e-300
            try:
                factor = np.linalg.cholesky(damped)
                step = np.linalg.solve(factor.T, np.linalg.solve(factor, -gradient[free]))
            except np.linalg.LinAlgError:
                step = None
            if step is not None and np.all(np.isfinite(step)):
                et = e.copy()
                et[free] = np.maximum(e[free] + step, 0.)
                et = close(et)
                rt, jt = residual(et)
                if rt is not None:
                    new = rt @ rt
                    if new < cost:
                        accepted = True
                        break
                    # Steps down to this size do not lower the residual: the fit has stopped here.
                    stalled = abs(et - e).max() < _SMALL
                    if stalled:
                        break
            damping *= 4. if trial < 8 else 16.
        if stalled:
            converged = True
            break
        if not accepted:
            # No valid trial lowered the residual.
            break
        change = abs(et - e).max()
        e, r, jac = et, rt, jt
        damping = max(damping/6, 1.e-9)
        # Done when the potentials stop moving, or the first trial of an iteration gains almost nothing.
        done = change < _SMALL or (cost - new < 1.e-5*cost and trial == 0)
        cost = new
        if done:
            converged = True
            break
    return potentials(e), converged


def _exterior_of_layer(model, layer) -> CrossflowExterior:
    """The exterior above a layer of the nonlinear edge condition solved with model."""
    if not isinstance(model.source, MaxwellianEmission):
        raise ValueError("the exterior profile requires a Maxwellian emission")
    if model.linear_exterior or layer.exterior != "nonlinear":
        raise ValueError("the exterior profile follows a layer of the nonlinear edge condition")
    failure = ArithmeticError("no similarity profile of the exterior from this layer")
    edge = layer.edge_potential_v/model.temp
    c = layer.returned_speed_mps/model.v0
    if c > 0:
        xi = _FALLING
        n = len(xi) - 1
        # Start with the lowest potential near 12 c, about 4 c^2 below the edge and below the wind.
        low = min(max(int(np.argmin(abs(xi - 12*c))), 1), n - 1)
        lowest = min(edge - 4.3*c*c, -2.e-3)
        phi = np.r_[lowest + (edge - lowest)*(1. - xi[:low + 1]/xi[low])**3,
                    lowest*np.exp(-((xi[low + 1:] - xi[low])/1.245)**1.41)]
    else:
        xi = _RISING
        n = len(xi) - 1
        low = 0
        phi = edge*np.exp(-(xi/1.245)**1.41)
    phi[n] = 0.
    tried = np.zeros(n + 1, dtype=bool)
    while True:
        sim = _Similarity(model, layer, xi, low)
        phi, converged = _fit(sim, phi, _WEIGHT)
        if not converged:
            raise failure
        if low == 0:
            break
        tried[low] = True
        # Steps held at zero below the lowest knot: the potential stops falling earlier. Above it: later.
        flat = 0
        for k in range(low, 1, -1):
            if phi[k - 1] - phi[k] > _HELD:
                break
            flat += 1
        if flat == 0:
            for k in range(low + 1, n):
                if phi[k] - phi[k - 1] > _HELD:
                    break
                flat -= 1
            # Held up to the last knot before the wind: try a potential that falls all the way to the wind.
            if low - flat == n - 1 and flat < 0 and edge > 0:
                flat -= 1
        if flat == 0 or tried[low - flat]:
            break
        low -= flat
        if low == n:
            phi = edge*(1. - xi/xi[n])**3
    density, _, stress, ok = _moments(sim, phi)
    if not ok:
        raise failure
    # The last knot too: there the potential is that of the wind, but not all its electrons need be.
    density_error = float(abs(density - 1.).max())
    pressure_error = float(abs(phi - (stress - model.far_stress)).max())
    if not (density_error <= _DENSITY_LIMIT and pressure_error <= _PRESSURE_LIMIT):
        raise failure
    # The incident electrons of the layer against those the exterior orbits bring to the edge.
    u, w, f = layer.inward_speed_mps, layer.speed_weights_mps, layer.inward_vdf_s_m4
    origin, label, _, _ = _trace(sim, np.diff(phi)/np.diff(xi), u/model.v0, np.zeros(len(u), dtype=int))
    arriving = model._incident(label)[0]
    emitted = origin == 2
    arriving[emitted] = model._differential(sim.a + .5*(label[emitted]**2 - sim.b**2))
    seen = origin != 0
    mismatch = (w[seen] @ abs(arriving[seen]*(model.n0/model.v0) - f[seen]))/(w @ f)
    if not math.isfinite(mismatch):
        raise failure
    k = int(np.argmin(phi))
    return CrossflowExterior(layer, xi*model.v0, phi*model.temp, float(phi[k]*model.temp), float(xi[k]*model.v0),
                             _returned_limit(sim, phi)*model.v0, density_error, pressure_error*model.temp,
                             float(mismatch))


def solve_crossflow_exterior(reservoir: FixedReservoir, emission: MaxwellianEmission) -> CrossflowExterior:
    """Layer of the nonlinear edge condition and the similarity profile of the exterior above it.

    The emission must be Maxwellian (ValueError otherwise). A profile is
    returned when the fit has ended, n_e/n_0 - 1 stays within 5e-3 at
    the knots and phi - (P - P_far) within 1e-2 T_e; otherwise
    ArithmeticError is raised. Errors of solve_crossflow_layer pass unchanged.
    """
    if isinstance(emission, BinnedEmission) or not isinstance(emission, MaxwellianEmission):
        raise ValueError("the exterior profile requires a Maxwellian emission")
    layer = solve_crossflow_layer(reservoir, emission)
    return _exterior_of_layer(_Valley(reservoir, emission, _ORDER, linear_exterior=False), layer)
