"""Steady linear response of the magnetized quasineutral exterior of a sphere.

This is a distinct weak-field limit, not a continuation of a nonlinear
Debye layer. A single Maxwellian streams past a convex surface in a
uniform magnetic field. At the *outer* edge of the magnetic transition
use a truncated Gaussian or the escaping part of a surface Maxwellian.
Its normalization follows from regularity of the incoming distribution.
"""

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial.legendre import legint, legval, legvander
from scipy.special import dawsn, erfcx, roots_legendre

from ._constants import ME, QE
from .geometry import MagneticConnection
from .gyro import _gyro_factor


@dataclass(frozen=True)
class SphericalResponse:
    """First-order polarization potentials, excluding the motional field.

    The edge is the present footprint, not the material wall. Multiply
    edge_outward_flux_per_density_mps by the wind density to obtain the
    outward guiding-centre number flux per unit surface area there.
    phase_speed_mps is parallel to line.outward in the *wind* frame.
    Each ray starts at one row of source_positions_m. Its signed, weighted
    contribution_v is a potential, not a number of particles. Their sum
    gives potential_v at the observer. The lower speed bound corresponds
    to tangency. The mismatch fractions at the footprint and each ray
    origin integrate |outgoing distribution - wind| over emerging speeds,
    divided by the *full* upstream density. They diagnose the imposed
    perturbation. They do not bound the error of the linearization.
    """

    edge_potential_v: float
    edge_outward_flux_per_density_mps: float
    edge_mismatch_fraction: float
    minimum_phase_speed_mps: float
    phase_speed_mps: np.ndarray
    source_positions_m: np.ndarray
    source_mismatch_fraction: np.ndarray
    contribution_v: np.ndarray

    @property
    def potential_v(self):
        return float(self.contribution_v.sum())


def _maxwell(x):
    return np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)


def _dispersion(x):
    """Upper boundary value of the Cauchy transform of M'(v)."""
    return math.sqrt(2) * x * dawsn(x / math.sqrt(2)) - 1 - 1j * math.pi * x * _maxwell(x)


def _outward_tail(offset, ratio, start=0.):
    """Integral of the truncated shape from start to infinity."""
    scale = math.sqrt(2 * ratio)
    if offset < 0:
        # This shape has been normalized at zero, outside the peak.
        value = math.exp(-.5 * start * (start - 2 * offset) / ratio) * erfcx((start - offset) / scale)
    else:
        value = math.erfc((start - offset) / scale)
    return math.sqrt(math.pi * ratio / 2) * value


def _mismatch(d, offset, ratio, amplitude):
    """Integrate the absolute difference by splitting at Gaussian crossings."""
    a = .5 * (1 - 1 / ratio)
    b = d + offset / ratio
    c = math.log(amplitude * math.sqrt(2 * math.pi)) + .5 * (d*d - max(offset, 0.)**2 / ratio)
    roots = []
    disc = b*b - 4*a*c
    if disc > 0:
        q = -.5 * (b + math.copysign(math.sqrt(disc), b))
        if a != 0:
            roots.append(q / a)
        roots.append(c / q)
    tail = 0.
    integral = 0.
    for s in sorted([0., *(x for x in roots if x > 0.)], reverse=True):
        previous = tail
        tail = (amplitude * _outward_tail(offset, ratio, s)
                - .5 * math.erfc((s + d) / math.sqrt(2)))
        integral += abs(tail - previous)
    return integral


def _sampled_mismatch(x, w, integrand):
    """Integrate the absolute difference, splitting at its sign changes.

    The escape distribution has no Gaussian antiderivative. Interpolate
    the smooth *signed* integrand on the Gauss nodes, then evaluate its
    primitive at the bracketed zeros. An unsplit sum of absolute values
    converges much more slowly.
    """
    y = 2*x - 1
    coeff = ((integrand*w) @ legvander(y, len(x)-1)) * (1 + 2*np.arange(len(x)))
    changes = np.diff(np.signbit(integrand), axis=1)
    i, j = np.nonzero(changes)
    if not len(i):
        return np.abs(coeff[:, 0])
    lo, hi = y[j], y[j+1]
    negative = np.signbit(integrand[i, j])
    terms = coeff[i].T
    for _ in range(28):
        t = .5*(lo+hi)
        left = np.signbit(legval(t, terms, tensor=False)) == negative
        lo, hi = np.where(left, t, lo), np.where(left, hi, t)
    primitive = .5 * legint(terms, lbnd=-1)
    values = legval(.5*(lo+hi), primitive, tensor=False)
    first = np.r_[True, i[1:] != i[:-1]]
    last = np.r_[i[1:] != i[:-1], True]
    parts = np.abs(values - np.where(first, 0., np.roll(values, 1)))
    result = np.bincount(i, parts, minlength=len(coeff))
    end = coeff[:, 0].copy()
    end[i[last]] -= values[last]
    return result + np.abs(end)


def _edge_modes(d, u, ratio, center, x, w, launch):
    """Half-space integral equation at the origin of each outgoing mode.

    The Maxwellian M has zero drift in wind units. At the source the
    incoming drift in the footprint frame is d, the outgoing speed is u.
    Solve D a + M' PV int a(s)/(s-u) ds = h, where D = Re Z, and h
    is the departure of the outgoing half distribution from M.
    """
    # W_d(s) = s^alpha exp(int_{-inf}^d M(y) log(d+s-y)/|Z(y)|^2 dy).
    # This form of the half-line factor has no pole in the integration
    # interval. The lower 11 thermal widths resolve the Maxwellian tail.
    limit = 11 * max(1., math.sqrt(ratio)) + max(0., center or 0.)
    # The gyro-averaged shape has a square-root cusp at zero speed.
    power = 3 if launch is None else 4
    s = limit * x**power
    ds = power * limit * x**(power-1) * w
    arg = np.column_stack((np.zeros_like(d), np.broadcast_to(s, (len(d), len(x))), u))
    y = (d[:, None] + 11) * x**3
    z = _dispersion(d[:, None] - y)
    measure = 3 * (d[:, None] + 11) * x**2 * w * _maxwell(d[:, None] - y) / abs(z)**2
    log_factor = np.einsum("ijk,ik->ij", np.log(arg[:, :, None] + y[:, None, :]), measure)
    smooth = np.exp(log_factor)
    alpha = -np.angle(_dispersion(d)) / math.pi
    # Integrate W_d(s)/s with analytic subtraction at s = 0, including
    # when the endpoint singularity is very close to a simple pole.
    quad = ds * s**(alpha[:, None] - 1)
    quad = smooth[:, :-1] * np.column_stack((limit**alpha / alpha - quad.sum(axis=1), quad))
    p = d[:, None] + arg
    m = _maxwell(p)
    dm = -p * m
    # Offset of the parent Gaussian from the speed of the local footprint.
    # Factor out the value at zero when the peak lies outside the half-line.
    offset = np.zeros_like(d) if center is None else center - d
    out = np.exp(-.5 * ((arg - np.maximum(offset[:, None], 0.))**2
                         - 2 * arg * np.minimum(offset[:, None], 0.)) / ratio)
    # Convergence in voltage alone can miss a narrow, displaced peak.
    exact = np.array([_outward_tail(o, ratio) for o in offset])
    if not np.allclose(out[:, 1:-1] @ ds, exact, atol=0., rtol=1.e-6):
        return None
    if launch is not None:
        line, normals, motion = launch
        thermal = math.sqrt(ratio)
        for j, normal in enumerate(normals):
            out[j] *= _gyro_factor(line, normal, motion/thermal, arg[j]/thermal, len(x))
    # int W h/s = 0 excludes the singular homogeneous term.
    norm = (quad * out[:, :-1]).sum(axis=1)
    if not np.all(norm > 0):
        return None
    amp = (quad * m[:, :-1]).sum(axis=1) / norm
    if not np.all(np.isfinite(amp) & (amp > 0)):
        return None
    h = amp[:, None] * out - m
    if launch is None:
        mismatch = np.array([_mismatch(v, o, ratio, a) for v, o, a in zip(d, offset, amp)])
    else:
        mismatch = _sampled_mismatch(x, w, h[:, 1:-1] * (ds/w))
    edge = quad[0, 1:] @ (h[0, 1:-1] * s)
    flux = amp[0] * (ds @ (s * out[0, 1:-1]))

    # Use int W M'/s = -1 to remove the moving principal-value pole.
    # At coincident nodes evaluate the divided difference by continuity.
    numerator = dm[:, :-1] * h[:, -1:] - dm[:, -1:] * h[:, :-1]
    delta = arg[:, :-1] - u[:, None]
    close = np.abs(delta) < 2.e-8
    derivative = -(u - offset) / ratio * out[:, -1]
    if launch is not None:
        close &= np.abs(delta) < 1.e-6 * u[:, None]
        for j in np.flatnonzero(close.any(axis=1)):
            step = 1.e-5 * min(thermal, u[j])
            t = u[j] + np.array([-step, step])
            g = _gyro_factor(line, normals[j], motion/thermal, t/thermal, len(x))
            g *= np.exp(-.5 * ((t - max(offset[j], 0.))**2 - 2*t*min(offset[j], 0.)) / ratio)
            derivative[j] = (g[1] - g[0]) / (2*step)
    slope = ((p[:, -1]**2 - 1) * m[:, -1] * h[:, -1] - dm[:, -1] * (amp * derivative - dm[:, -1]))
    kernel = np.divide(numerator, delta, out=np.broadcast_to(slope[:, None], delta.shape).copy(),
                       where=~close)
    mode = (u**(1 - alpha) / (smooth[:, -1] * abs(_dispersion(d + u))**2)
            * (quad * kernel).sum(axis=1))
    return edge, flux, mismatch, mode[1:]


def _response(line, temperature, ratio, v0, center, order, gyro_emission):
    x, w = roots_legendre(order)
    x, w = (x + 1) * .5, w * .5
    radius = np.linalg.norm(line.footpoint_m)
    height = line.distance_m / radius
    b = line.outward
    motion = line.convection_mps / v0
    speed = np.linalg.norm(motion)
    c = line.normal @ b
    a = line.normal @ motion / speed
    d0 = line.parallel_inflow_mps / v0
    # Work in the section containing the field and the convection.
    # At a fixed observer the discriminant of the sphere intersection
    # is a quadratic in the parallel phase speed p. The larger root
    # is the minimum p that has an outgoing source.
    gap = height * (2 * c + height)
    tangent = speed * math.hypot(a, c) * math.sqrt(gap)
    increment = (tangent - speed * a * height) / c**2
    pmin = d0 + increment
    # Beyond these Gaussian tails contributions are negligible. In
    # particular no relaxation length or maximum flight time is used.
    span = max(0., 11 * math.sqrt(1 + ratio) + max(0., center or 0.) - pmin)
    delta = span * x**3
    dp = 3 * span * x**2 * w
    p = pmin + delta
    q = increment + delta - speed * a / c
    root = np.sqrt(delta * (c**2 * delta + 2 * tangent))
    if height == 0:
        flight = np.zeros_like(q)
        cosine = np.full_like(q, c)
    else:
        flight = gap / (speed * a + (c + height) * q + root)
        cosine = ((c + height) * speed**2 - speed * a * q + q * root) / (speed**2 + q**2)
    source = line.normal - c * b - flight[:, None] * motion + cosine[:, None] * b
    # |v.n| equals the square root of the discriminant on the unit
    # sphere. Transform to the local moving footprint before evaluating h.
    u = root / cosine
    d = p - u
    active = (d0 < 11.) & (d < 11.) & (dp > 0.)
    if not (np.all(np.isfinite(source)) and np.all(cosine > 0)
            and np.all(d >= -1.e-12) and np.allclose(np.linalg.norm(source, axis=1), 1., rtol=0., atol=1.e-9)):
        raise ArithmeticError("Spherical ray geometry was not resolved")
    if d0 >= 11.:
        edge_v, flux, mismatch, voltage = 0., 0., np.zeros(1), np.empty(0)
    else:
        # An extra row gives the independently integrated local edge value.
        launch = (line, np.vstack((line.normal, source[active])), motion) if gyro_emission else None
        modes = _edge_modes(np.r_[d0, np.maximum(0., d[active])],
                            np.r_[1., u[active]], ratio, center, x, w, launch)
        if modes is None:
            return None
        edge, parallel_flux, mismatch, mode = modes
        edge_v = float(temperature * edge)
        flux = float(v0 * c * parallel_flux)
        voltage = temperature * dp[active] * mode
    return SphericalResponse(edge_v, flux, float(mismatch[0]), float(v0 * pmin), v0 * p[active],
                             radius * source[active], mismatch[1:], voltage)


def linear_spherical_response(line: MagneticConnection, electron_temperature_ev: float,
                              outward_temperature_ev: float, *, outward_center_mps: float | None = None,
                              gyro_emission: bool = False,
                              electron_mass_kg: float = ME) -> SphericalResponse:
    """First-order exterior potential of a convecting, connected field line.

    Use trace_magnetic_connection at a point above the inflow side.
    The perpendicular wind must be nonzero. The input temperatures
    describe a single upstream parallel Maxwellian and the *emerging*
    Maxwellian truncated to the outward half in each moving footprint
    frame. By default its center follows each footprint. To specify a
    common center in the body frame, give its signed velocity along
    line.outward (zero for a stationary source). It includes all
    returning and emitted particles. Its temperature need not equal the
    wall temperature. With gyro_emission=True, instead use the shape
    escaping from a body-fixed isotropic thermal emitter through a thin
    monotone retarding sheath, with no reflected solar wind electrons.
    Its normalization still follows from the exterior. The presence of
    such a sheath must be checked separately. Ion density is held fixed.
    Electron gyroradii must be
    small compared with the exterior variation scale, the ion Mach
    number large, and the departure from the undisturbed wind small.
    These physical orderings are not implied by numerical convergence.
    """
    if (not isinstance(line, MagneticConnection) or not math.isfinite(line.age_s)
            or not line.parallel_inflow_mps > 0):
        raise ValueError("require a convecting magnetic connection on the inflow side")
    if not all(math.isfinite(v) and v > 0 for v in
               (electron_temperature_ev, outward_temperature_ev, electron_mass_kg)):
        raise ValueError("require positive finite temperatures and electron mass")
    ratio = outward_temperature_ev / electron_temperature_ev
    v0 = math.sqrt(QE * electron_temperature_ev / electron_mass_kg)
    if not (0 < ratio < math.inf and 0 < v0 < math.inf):
        raise ValueError("thermal scales out of range")
    if gyro_emission and outward_center_mps is not None:
        raise ValueError("gyro emission fixes the surface Maxwellian to the body")
    if gyro_emission and np.linalg.norm(line.convection_mps) > 10*v0*math.sqrt(ratio):
        raise ArithmeticError("transverse drift outside resolved thermal range")
    center = None
    if gyro_emission or outward_center_mps is not None:
        speed = 0. if gyro_emission else outward_center_mps
        if not math.isfinite(speed):
            raise ValueError("require a finite outward center")
        parallel = line.footpoint_velocity_mps @ line.outward - line.parallel_inflow_mps
        center = (speed - parallel) / v0
        if abs(center) > 11.:
            raise ArithmeticError("outgoing center exceeds resolved wind speeds")
    previous = None
    for order in (48, 72, 108):
        result = _response(line, electron_temperature_ev, ratio, v0, center, order, gyro_emission)
        if result is None:
            previous = None
            continue
        current = np.array([result.potential_v / electron_temperature_ev,
                            result.edge_potential_v / electron_temperature_ev,
                            result.edge_outward_flux_per_density_mps / v0,
                            result.edge_mismatch_fraction])
        if (previous is not None and np.all(np.isfinite(current))
                and np.allclose(current, previous, rtol=2.e-6, atol=1.e-7)):
            return result
        previous = current
    raise ArithmeticError("Spherical response quadratures do not agree")
