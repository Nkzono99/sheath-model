"""Escape from a locally planar emitter through a uniform oblique magnetic field.

The footpoint frame has zero motional electric field. The wall Maxwellian
is at rest in the body frame, not in that moving frame. The outgoing
distribution weights only launches which never recross the plane.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import roots_legendre

from ._constants import ME, QE
from .branch import MaxwellianEmission
from .geometry import MagneticConnection


@dataclass(frozen=True)
class GyroEscape:
    """Emission split into three number fluxes per area of the material surface.

    outward_vdf_s_m4 is the escaping gyro-averaged density per parallel
    velocity at the requested speeds in the moving footpoint frame.
    Integrate with the projected speed u * (outward . normal) to recover
    outward_flux_m2_s. Magnetic returns have already crossed the barrier.
    """

    outward_vdf_s_m4: np.ndarray
    outward_flux_m2_s: float
    magnetic_return_flux_m2_s: float
    barrier_return_flux_m2_s: float


@lru_cache(maxsize=12)
def _rule(order):
    x, w = roots_legendre(order)
    return .5 * (1 + x), .5 * w


def _partial_turn(a, r, x, y, order):
    """Average over the escaping launch interval when 0 < a < r.

    Normal displacement divided by sin(tilt) is proportional to
    a*t + r*(sin(theta+t)-sin(theta)) in radians of electron rotation.
    Start theta at a local minimum of a*theta + r*sin(theta)
    (r*cos(theta)=-a, r*sin(theta)=-b). Stop when its next minimum
    would touch the wall. Each later minimum is higher by 2*pi*a.
    """
    b = np.sqrt((r-a)*(r+a))
    lo = np.zeros_like(r)
    hi = np.where(a < .25*r, math.tau*np.sqrt(a/r), math.tau)
    for _ in range(50):
        t = .5 * (lo + hi)
        clear = a * (math.tau - t + np.sin(t)) > 2*b * np.sin(.5*t)**2
        lo = np.where(clear, t, lo)
        hi = np.where(clear, hi, t)

    g, w = _rule(order)
    t = g * (.5 * (lo + hi))[:, None]
    cs, sn = np.cos(t), np.sin(t)
    vx = -a[:, None]*cs + b[:, None]*sn
    vy = -b[:, None]*cs - a[:, None]*sn
    # The phase Jacobian is proportional to the outward normal speed.
    # Normalize on the same nodes to retain the a -> 0 limit accurately.
    weight = a[:, None]*(1 - cs) + b[:, None]*sn
    value = np.exp(-.5*((vx + x)**2 + (vy + y)**2))
    return ((weight * value) @ w) / (weight @ w)


def _perpendicular(a, x, y, order):
    """Radial integral in thermal units. Split where a whole turn escapes."""
    g, w = _rule(order // 2)
    node, wt = _rule(order // 2 + 4)
    limit = 10 + math.hypot(x, y)
    cap = np.minimum(a, limit)
    r = cap[:, None] * node
    vx = -r[:, :, None] * np.cos(math.tau*g)
    vy = -r[:, :, None] * np.sin(math.tau*g)
    safe = np.where(a == 0., 1., a)
    weight = 1 + vx / safe[:, None, None]
    angular = (np.exp(-.5*((vx + x)**2 + (vy + y)**2)) * weight) @ w
    result = cap * ((r * angular) @ wt)

    # At zero parallel speed the surviving interval shrinks to theta=-pi/2.
    span = limit - cap
    r = cap[:, None] + span[:, None]*node**4
    angular = np.exp(-.5*(x*x + (y-r)**2))
    i, j = np.nonzero((r > a[:, None]) & (a[:, None] > 0))
    if len(i):
        angular[i, j] = _partial_turn(a[i], r[i, j], x, y, order // 2)
    return result + 4 * span * ((r * angular) @ (wt*node**3))


def _gyro_factor(line, normal, motion, u, order):
    """Factor multiplying the body-centred parallel Gaussian, in thermal units."""
    b = line.outward
    cosine = float(normal @ b)
    e1 = normal - cosine*b
    sine = np.linalg.norm(e1)
    if sine < 32*np.finfo(float).eps or np.linalg.norm(motion) == 0.:
        return np.ones_like(u)
    e1 /= sine
    e2 = line.field_polarity * np.cross(b, e1)
    x, y = motion @ e1, motion @ e2
    a = u * cosine / sine
    # Keep memory proportional to the output even for large speed arrays.
    return np.concatenate([_perpendicular(a[i:i+128], x, y, order) for i in range(0, len(u), 128)])


def maxwellian_gyro_escape(line: MagneticConnection, emission: MaxwellianEmission, parallel_speed_mps, *,
                            potential_drop_v: float = 0., electron_mass_kg: float = ME) -> GyroEscape:
    """Follow escaping electrons from a Maxwellian emitter at rest on the body.

    parallel_speed_mps is a vector of nonnegative speeds along line.outward
    relative to the moving footpoint. At zero return the limit from above.
    potential_drop_v is the nonnegative wall minus outer voltage of a thin,
    monotone, retarding sheath. Ignore gyration inside it and assume an
    absorbing return, uniform B and only the motional electric field outside.
    The gyroradius must be small compared with macroscopic variation scales.
    This local escape test does not solve for charge or floating potential.
    """
    if not isinstance(line, MagneticConnection) or not isinstance(emission, MaxwellianEmission):
        raise ValueError("require a magnetic connection and Maxwellian emission")
    speed = np.asarray(parallel_speed_mps, dtype=float)
    if speed.ndim != 1 or not speed.size or not np.all(np.isfinite(speed) & (speed >= 0.)):
        raise ValueError("require a nonempty vector of finite nonnegative parallel speeds")
    if (not math.isfinite(potential_drop_v) or potential_drop_v < 0 or
            not math.isfinite(electron_mass_kg) or electron_mass_kg <= 0):
        raise ValueError("require a nonnegative finite drop and positive finite electron mass")
    temperature = emission.temperature_ev
    sigma = math.sqrt(QE * temperature / electron_mass_kg)
    if not 0 < sigma < math.inf:
        raise ValueError("thermal speed out of range")
    motion = line.convection_mps / sigma
    cosine = float(line.normal @ line.outward)
    offset = (motion @ line.normal) / cosine
    if not math.isfinite(offset) or np.linalg.norm(motion) > 10.:
        raise ArithmeticError("transverse drift outside resolved thermal range")
    previous = None
    for order in (48, 72, 108):
        x, w = _rule(order)
        low = max(0., offset - 10)
        span = max(0., offset) + 10 - low
        u = np.r_[low + span*x**2, speed/sigma]
        shape = _gyro_factor(line, line.normal, motion, u, order) * np.exp(-.5*(u-offset)**2)
        fraction = float(cosine * (2*span*x*w) @ (u[:order]*shape[:order]))
        if np.linalg.norm(line.normal - cosine*line.outward) < 32*np.finfo(float).eps or not np.any(motion):
            fraction = min(1., cosine)
        current = np.r_[fraction, shape[order:]]
        if (previous is not None and 0. <= fraction <= 1 + 1.e-9 and np.all(np.isfinite(current))
                and np.allclose(current, previous, rtol=2.e-7, atol=1.e-9)):
            transmitted = emission.flux_above(potential_drop_v)
            returned = -emission.flux_m2_s * math.expm1(-potential_drop_v / temperature)
            fraction = min(1., fraction)
            return GyroEscape(shape[order:] * (transmitted / sigma**2), fraction * transmitted,
                              (1 - fraction) * transmitted, returned)
        previous = current
    raise ArithmeticError("gyro escape quadratures do not agree")
