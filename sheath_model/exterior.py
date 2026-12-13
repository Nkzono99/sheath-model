"""First returns from a time-dependent planar exterior in a uniform magnetic field."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ._constants import ME, QE


@dataclass(frozen=True)
class ExteriorFlight:
    """Motion from an outward crossing to the first exit or the end of the record.

    returned means an inward crossing of the launch plane. reached_top
    means an outward crossing of the upper plane, not escape to infinity.
    If neither is true the electron is still in flight. Displacement is
    relative to the launch point in the body frame. The sum of the two
    electric works is the change in *total* kinetic energy, in eV.
    """

    returned: bool
    reached_top: bool
    flight_time_s: float
    maximum_height_m: float
    displacement_m: np.ndarray
    velocity_mps: np.ndarray
    field_work_ev: float
    convection_work_ev: float


def _coefficients(x):
    """Coefficients of the two rotating components of the acceleration."""
    if abs(x) < .01:
        s = x*x
        c = .5-s*(1/24-s*(1/720-s/40320))
        d = x*(1/6-s*(1/120-s*(1/5040-s/362880)))
        return 1-x*d, c, d
    sinc = math.sin(x)/x
    return sinc, 2*(math.sin(.5*x)/x)**2, (1-sinc)/x


def _exit(omega, duration, vn, parallel, cosine, sine, lower, upper):
    """Find the first face in a constant-field arc of at most one turn.

    Normal acceleration is a constant plus a sinusoid. Its zeros bracket
    every reversal of normal velocity, which in turn brackets every face
    crossing. A fixed sampling of position would miss short excursions.
    """
    def speed(t):
        x = omega*t
        s, c, _ = _coefficients(x)
        return vn+t*(parallel+s*cosine+x*c*sine)

    def offset(t):
        _, c, d = _coefficients(omega*t)
        return t*(vn+t*(.5*parallel+c*cosine+d*sine))

    def zero(f, lo, hi):
        return brentq(f, lo, hi, xtol=1.e-300)

    acc = math.hypot(cosine, sine)
    bound = abs(parallel)+acc
    turns = []
    if abs(vn) <= duration*bound:
        extrema = []
        if omega and abs(parallel) < acc:
            phase = math.atan2(sine, cosine)
            angle = math.acos(-parallel/acc)
            for x in (phase-angle, phase+angle):
                x %= math.tau
                if 0. < x < omega*duration:
                    extrema.append(x/omega)
        start, v = 0., vn
        for end in sorted(extrema)+[duration]:
            w = speed(end)
            if (v < 0 < w) or (v > 0 > w):
                turns.append(zero(speed, start, end))
            elif w == 0 and end < duration:
                turns.append(end)
            start, v = end, w
    start, prev, high = 0., 0., 0.
    for end in turns+[duration]:
        z = offset(end)
        if not math.isfinite(z):
            raise ArithmeticError("exterior trajectory out of range")
        side = 1 if z > prev else -1
        target = upper if side == 1 else lower
        gap = side*(target-z)
        tol = 64*math.ulp(1.)*end*(abs(vn)+bound*end)
        if gap <= tol and z != prev:
            if abs(gap) <= tol and abs(speed(end)) <= 4*math.sqrt(bound*tol):
                raise ArithmeticError("unresolved grazing encounter with a height node")
            t = end if gap >= 0 else zero(lambda t: offset(t)-target, start, end)
            return t, side, max(high, target)
        start, prev, high = end, z, max(high, z)
    return duration, 0, high


class PlanarExterior:
    """A prescribed field history above a matching plane.

    height_m lists increasing heights starting at the plane. time_s gives
    the increasing edges of the time intervals. potential_v has shape
    (len(time_s)-1, len(height_m)), one perturbation potential per interval,
    linear in height. Only differences within each row enter. The total
    electric field also includes -wind_velocity_mps x magnetic_field_t.

    Each arc uses the exact nonrelativistic Lorentz solution in its slab.
    Refine the heights and times to test the supplied field representation.
    The orbit does not itself change the supplied field.
    """

    def __init__(self, normal, wind_velocity_mps, magnetic_field_t, height_m, time_s,
                 potential_v, *, electron_mass_kg: float = ME):
        n, u, b = (np.array(a, dtype=float) for a in (normal, wind_velocity_mps, magnetic_field_t))
        if (any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in (n, u, b))
                or abs(math.hypot(*n)-1.) > 1.e-12):
            raise ValueError("supply a unit normal and finite Cartesian wind and field vectors")
        if not 0 < electron_mass_kg < math.inf:
            raise ValueError("electron mass must be positive and finite")
        z, t = (np.array(a, dtype=float) for a in (height_m, time_s))
        phi = np.asarray(potential_v, dtype=float)
        if (any(a.ndim != 1 or len(a) < 2 or not np.all(np.isfinite(a))
                or np.any(a[1:] <= a[:-1]) for a in (z, t)) or z[0] < 0.
                or phi.shape != (len(t)-1, len(z)) or not np.all(np.isfinite(phi))):
            raise ValueError("require increasing nonnegative heights, increasing times and one profile per interval")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._n = n/math.hypot(*n)
            self._wind = u
            self._conv = np.cross(u, b)
            self._ratio = QE/electron_mass_kg
            strength = math.hypot(*b)
            self._omega = self._ratio*strength
            self._axis = b/strength if strength else np.zeros(3)
            self._slope = np.diff(phi, axis=1)/np.diff(z)
            self._time, self._height = t, z
            if not (0. < self._ratio < math.inf and math.isfinite(self._omega)
                    and math.isfinite(t[-1]-t[0])):
                raise ArithmeticError("exterior field or time out of range")

    def trace_electron(self, velocity_mps, launch_time_s: float, *, end_time_s: float | None = None) -> ExteriorFlight:
        """Launch outward from the lowest height, at any time inside the record."""
        v = np.asarray(velocity_mps, dtype=float)
        t, z, n, b, omega = self._time, self._height, self._n, self._axis, self._omega
        stop = t[-1] if end_time_s is None else end_time_s
        if (v.shape != (3,) or not np.all(np.isfinite(v)) or not v@n > 0.
                or not t[0] <= launch_time_s < stop <= t[-1]):
            raise ValueError("require outward velocity and an increasing time window inside the field record")

        i = 0
        h = peak = z[0]
        dr = np.zeros(3)
        work = 0.
        j = t.searchsorted(launch_time_s, side="right")-1
        now = launch_time_s
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            while now < stop:
                end = min(t[j+1], stop)
                dt = end-now
                # Use a local clock so a short crossing can be resolved even
                # when the supplied time origin is far from launch.
                elapsed = 0.
                while elapsed < dt:
                    slope = self._slope[j, i]
                    a = self._ratio*slope*n+omega*np.cross(b, v-self._wind)
                    par = (a@b)*b
                    co, si = a-par, np.cross(b, a)
                    step = dt-elapsed
                    if omega*step > math.tau:
                        step = math.tau/omega
                    step, side, rise = _exit(omega, step, v@n, par@n, co@n, si@n, z[i]-h, z[i+1]-h)
                    if not step > 0 or elapsed+step <= elapsed:
                        raise ArithmeticError("cannot resolve the next exterior crossing")
                    peak = max(peak, h+rise)
                    x = omega*step
                    s, c, d = _coefficients(x)
                    move = step*(v+step*(.5*par+c*co+d*si))
                    v = v+step*(par+s*co+x*c*si)
                    dr += move
                    new_h = h+move@n if not side else z[i+int(side > 0)]
                    work += slope*(new_h-h)
                    h = new_h
                    elapsed = dt if step == dt-elapsed else elapsed+step
                    i += side
                    if i < 0 or i == len(z)-1:
                        break
                if i < 0 or i == len(z)-1:
                    break
                now = end
                j += 1
            duration = (now-launch_time_s)+elapsed if now < stop else stop-launch_time_s
            motional = self._conv@dr
        if not np.all(np.isfinite([*v, *dr, peak, duration, work, motional])):
            raise ArithmeticError("exterior trajectory out of range")
        return ExteriorFlight(i < 0, i == len(z)-1, duration, peak, dr, v, work, motional)
