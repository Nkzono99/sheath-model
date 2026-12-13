"""Necessary tests at the upstream end or a minimum of a collisionless plane."""

from dataclasses import dataclass, replace
import math
import operator

import numpy as np
from scipy.special import betainc, erfcx

from ._constants import QE
from ._fixed_orbits import NormalizedEmission
from .branch import (
    BinnedEmission, EmissionSpectrum, FixedReservoir, KappaElectrons, KineticWind,
    MaxwellianElectrons, MaxwellianEmission,
)


def _depth(wall, minimum):
    if not (math.isfinite(wall) and math.isfinite(minimum) and minimum <= min(wall, 0.)):
        raise ValueError("require a finite global minimum including both ends")
    return -minimum


@dataclass(frozen=True)
class SteadyOutflow:
    """Outward fluxes at infinity above a threshold in far normal energy.

    The full prescribed wind requires wind_flux_m2_s. A steady collisionless
    plane supplies the sum of the reflected and emitted parts. A nonzero
    excess at *any* threshold rules out this boundary condition.
    """

    wind_flux_m2_s: float
    reflected_flux_m2_s: float
    emitted_flux_m2_s: float

    @property
    def excess_m2_s(self):
        return self.reflected_flux_m2_s + self.emitted_flux_m2_s - self.wind_flux_m2_s


def steady_outflow_above(reservoir: FixedReservoir, emission: EmissionSpectrum, *,
                         wall_potential_v: float, minimum_potential_v: float, threshold_ev: float) -> SteadyOutflow:
    """Test a proposed stationary profile against both halves of the wind.

    Include the wall and the 0 V far end in the minimum. Below the
    reflection threshold particles at infinity must have come back from
    the incoming distribution. Above it, only the wall can supply them.
    This necessary test assumes no exterior sources, lateral transport,
    collisions or time variation. It does not solve Poisson's equation.
    """
    barrier = _depth(wall_potential_v, minimum_potential_v)
    if not math.isfinite(threshold_ev) or threshold_ev < 0:
        raise ValueError("require a nonnegative energy threshold")
    outward = (replace(c, drift_mps=-c.drift_mps) if isinstance(c, MaxwellianElectrons) else c
               for c in reservoir.electrons)
    required = sum(c.inward_flux(threshold_ev, reservoir.speed_unit) for c in outward)
    reflected = (reservoir.inward_flux(threshold_ev) - reservoir.inward_flux(barrier)
                 if threshold_ev < barrier else 0.)
    emitted = emission.flux_above(wall_potential_v + max(barrier, threshold_ev))
    return SteadyOutflow(required, max(0., reflected), emitted)


@dataclass(frozen=True)
class InflowBalance:
    """Far densities for prescribed incidence only. Positive current is outward.

    inflow_slope_m3_ev is the derivative at zero of the incoming distribution
    per unit u, where u is the inward speed divided by sqrt(2 e / m_e).
    For a negative far tail with reflection, half this derivative multiplies
    |phi| log(1 V / |phi|) in n_e(phi) - n_e(0).
    """

    incoming_density_m3: float
    reflected_density_m3: float
    emitted_density_m3: float
    electron_excess_m3: float
    current_a_m2: float
    inflow_slope_m3_ev: float


def _incoming_moments(c, unit, depth):
    if isinstance(c, KappaElectrons):
        fraction = betainc(.5, c.kappa - .5, depth / (depth + c.scale))
        return .5*c.density_m3, .5*c.density_m3*float(fraction), 0.
    thermal = math.sqrt(c.temperature_ev)
    drift = c.drift_mps / unit / thermal
    stop = math.sqrt(depth) / thermal
    half = .5*c.density_m3
    # Avoid subtracting two nearly saturated values of erf in either tail.
    if stop < 1.e-5:
        x = .5*stop - drift
        integral = stop * math.exp(-x*x) / math.sqrt(math.pi) * (1 + (2*x*x-1)*stop**2/12)
    elif drift < 0:
        integral = .5*(math.erfc(-drift) - math.erfc(stop-drift))
    elif drift > stop:
        integral = .5*(math.erfc(drift-stop) - math.erfc(drift))
    else:
        integral = .5*(math.erf(stop-drift) + math.erf(drift))
    slope = 2 * drift * float(c.phase(0., unit)) / thermal
    return half*math.erfc(-drift), c.density_m3*integral, slope


def steady_inflow_balance(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                          wall_potential_v: float, minimum_potential_v: float) -> InflowBalance:
    """Compute the distant plasma for a specified incoming half of the wind.

    The wall absorbs, the ions pass without reflection, and there is no
    exterior source. Include both endpoints in the minimum. The outward
    electrons are determined by the orbits. electron_excess_m3 is n_e - n_i.
    A floating solution needs zero current and zero excess. If the inflow
    slope is positive, even a neutral end cannot approach zero potential
    monotonically from below with field tending to zero and regular ions.
    These conditions alone do not establish a global solution.
    """
    depth = _depth(wall_potential_v, minimum_potential_v)
    unit = reservoir.speed_unit
    n = reservoir.ion_density_m3
    source = NormalizedEmission(emission, n*unit)
    incoming, reflected, slope = map(math.fsum, zip(*(
        _incoming_moments(c, unit, depth) for c in reservoir.electrons
    )))
    emitted = n * float(source.density(wall_potential_v, 0., depth))
    current = QE * (reservoir.inward_flux(depth) - emission.flux_above(wall_potential_v + depth)
                    - reservoir.ion_flux_m2_s)
    return InflowBalance(incoming, reflected, emitted, math.fsum((incoming, reflected, emitted, -n)),
                         current, slope)


def steady_density_lower_bound(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                               panels: int = 512) -> float:
    """Lower bound [m^-3] on far electron density for *any* floating profile.

    Prescribe only incidence in a steady, collisionless, absorbing plane.
    Assume transmitted singly charged ions, no exterior sources, and no
    singular population at the far end. A result above the ion density
    rules out neutrality, independent of wall voltage or valley location.
    A smaller bound does not establish existence. If even unreflected
    wind cannot supply the ion current, raise ArithmeticError.

    Cover 0 <= sqrt(-minimum) <= infinity. In each interval use the
    least reflected density and least required escaping flux. For a
    binned spectrum use only the bin totals. Doubling panels tightens
    the bounds but cannot remove uncertainty within a bin. Allow for
    roundoff if comparing nearly equal densities.
    """
    speed = reservoir.ion_speed_mps
    return _density_bound(reservoir.electrons, emission, reservoir.speed_unit, reservoir.ion_density_m3,
                          speed, speed, panels)


@dataclass(frozen=True)
class IonReflectionBound:
    """Necessary bounds at infinity [m^-3] allowing singly charged ion reflection."""

    incoming_ion_m3: float
    reflected_ion_upper_m3: float
    electron_lower_m3: float

    @property
    def excess_lower_m3(self) -> float:
        """A positive lower bound on n_e - n_i rules out far neutrality."""
        return self.electron_lower_m3 - self.incoming_ion_m3 - self.reflected_ion_upper_m3


def steady_ion_reflection_bound(wind: KineticWind, emission: MaxwellianEmission | BinnedEmission, *,
                                potential_ceiling_v: float, panels: int = 512) -> IonReflectionBound:
    """Test a floating stationary collisionless plane with a voltage ceiling.

    The full Maxwellians in wind set the incident halves only. Particles
    either hit the absorbing wall or reflect electrostatically. No ion
    emission, exterior sources or singular population at infinity. Allow
    ANY profile at or below potential_ceiling_v everywhere, including the
    wall and the far end at 0 V. An ion returns only if its normal energy
    is below the global maximum. The far density then includes that
    outgoing population. Unlike the undisturbed wind it need not equal
    wind.ion_density_m3.

    Positive excess_lower_m3 excludes all such profiles. A nonpositive
    value does not prove existence. panels covers the electron reflection
    threshold as in steady_density_lower_bound. Allow for roundoff near
    equality. Insufficient electron incidence raises ArithmeticError.
    """
    if not isinstance(wind, KineticWind) or not math.isfinite(potential_ceiling_v) or potential_ceiling_v < 0:
        raise ValueError("require a kinetic wind and a finite nonnegative potential ceiling")
    n = wind.ion_density_m3
    # The same reduced Gaussian, evaluated in the ion velocity unit.
    ion = MaxwellianElectrons(n, wind.ion_temperature_ev, wind.ion_speed_mps)
    vi = math.sqrt(2*QE/wind.ion_mass_kg)
    incoming, reflected, _ = _incoming_moments(ion, vi, potential_ceiling_v)
    upper = ion.inward_flux(0., vi)/n
    lower = ion.inward_flux(potential_ceiling_v, vi)/n
    bound = _density_bound(wind.electrons, emission, math.sqrt(2*QE/wind.electron_mass_kg),
                            n, lower, upper, panels)
    return IonReflectionBound(incoming, reflected, bound)


def _density_bound(electrons, emission, unit, n, ion_min_mps, ion_max_mps, panels):
    # For b in [lo,hi], the escaping flux is between J_e(hi)-J_i,max
    # and J_e(lo)-J_i,min. Use the latter for the lower bound on A.
    # Keep going until even the minimum ion flux exceeds J_e(hi).
    panels = operator.index(panels)
    if panels < 1:
        raise ValueError("require a positive panel count")
    flux_unit = n*unit
    source = NormalizedEmission(emission, flux_unit)
    if source.edges is not None:
        tails = emission._tails / flux_unit
    core = max(electrons, key=lambda c: c.density_m3)
    scale = math.sqrt(core.core_temperature_ev if isinstance(core, KappaElectrons) else core.temperature_ev)
    min_ions, max_ions = ion_min_mps/unit, ion_max_mps/unit
    incident = sum(c.inward_flux(0., unit) for c in electrons) / flux_unit
    margin = 64 * np.finfo(float).eps * (incident + max_ions + source.total)
    if incident < min_ions - margin:
        raise ArithmeticError("inward electron flux cannot balance the ions")
    lo = 0.
    j_left = incident - min_ions
    bound = math.inf
    for k in range(1, panels + 1):
        hi = scale*k/(panels-k) if k < panels else math.inf
        tail = sum(c.inward_flux(hi*hi, unit) for c in electrons) / flux_unit if k < panels else 0.
        j_right = tail - max_ions
        if j_right <= source.total + margin:
            density = math.fsum(a+b for a, b, _ in (
                _incoming_moments(c, unit, lo*lo) for c in electrons
            ))
            escape = max(j_right - margin, 0.)
            photo = 0.
            if escape > 0:
                if source.edges is None:
                    t = source.temperature
                    photo = escape * math.sqrt(math.pi/t) * erfcx(hi/math.sqrt(t))
                else:
                    # A = W + b^2. Every edge with higher surviving flux than
                    # required at lo is below A throughout this interval.
                    j = np.searchsorted(-tails, -(j_left+margin)) - 1
                    floor = source.edges[j] if j >= 0 else 0.
                    # At least the fastest 'escape' electrons get through.
                    # Bound their far speed from above, bin by bin.
                    start = max(j, 0)
                    flux = -np.diff(np.minimum(tails[start:], escape))
                    photo = np.sum(flux / np.sqrt(source.edges[start+1:] - floor + hi*hi))
            bound = min(bound, density + n*photo)
        if tail < min_ions - margin:
            break
        lo = hi
        j_left = tail - min_ions
    return float(bound)


def _emission_envelope(source, drop):
    """Bound wall phase density and its speed integral for any loss >= drop.

    The normal energy spectrum need not decrease with energy. On each
    Hermite bin use the Bernstein coefficients of minus the derivative.
    On log bins also bound the cumulative flux by its value on the left.
    """
    if source.edges is None:
        t = source.temperature
        flux = source.flux_above(drop)
        return 2*flux/t, flux * math.sqrt(math.pi/t)
    spectrum = source.source
    k = spectrum._last
    if k < 0 or drop >= source.edges[k+1]:
        return 0., 0.
    tails = spectrum._tails[:k+1] / source.unit
    widths = np.diff(source.edges[:k+2])
    # The last bin is a polynomial in flux itself.
    left = -spectrum._final_slopes[0] / source.unit
    peak = np.empty(k+1)
    peak[k] = max(left, 3*tails[k]/widths[k] - left)
    if k:
        a = -spectrum._log_slopes
        mid = -3*np.diff(np.log(spectrum._tails[:k+1]))/widths[:k] - a[:-1] - a[1:]
        peak[:k] = tails[:-1] * np.maximum(np.maximum(a[:-1], a[1:]), mid)
    # Cover the gap below the first bin, too. A larger actual barrier
    # can place emission from any later bin at zero speed.
    envelope = 2*np.maximum.accumulate(peak[::-1])[::-1]
    u = np.sqrt(np.maximum(source.edges[1:k+2] - drop, 0.))
    cap = envelope[np.argmax(u > 0.)]
    density = envelope @ np.diff(u, prepend=0.)
    return float(cap), min(float(density), math.sqrt(2*cap*source.flux_above(drop)))


def valley_density_upper_bound(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                               minimum_drop_v: float) -> float:
    """Upper bound [m^-3] on electron density at a potential minimum.

    The minimum must be the lowest point between it and the floating
    absorbing wall. minimum_drop_v is a lower bound on wall minus minimum
    [V]. Assume a steady collisionless plane through this inner region,
    transmitted ions, and conserved reduced phase density. Incoming paths
    originate in the wind or have previously passed this same wall barrier.
    No further assumption on the exterior potential or ion density is used.

    At a smooth minimum Poisson requires n_e >= n_i. If this bound lies
    below the local ion density, the proposed drop is impossible under
    these assumptions. The converse does not establish existence.
    """
    if not math.isfinite(minimum_drop_v) or minimum_drop_v < 0:
        raise ValueError("require a finite nonnegative drop from the wall")
    n, unit = reservoir.ion_density_m3, reservoir.speed_unit
    source = NormalizedEmission(emission, n*unit)
    peak, outward = _emission_envelope(source, minimum_drop_v)
    wind_peak = math.fsum(float(c.phase(c.drift_mps/unit if isinstance(c, MaxwellianElectrons) else 0., unit))
                          for c in reservoir.electrons) / n
    # For nonnegative speeds and f <= C, filling from zero at f=C
    # minimizes flux for a given density: J >= N**2/(2*C).
    flux = reservoir.ion_speed_mps/unit + source.flux_above(minimum_drop_v)
    return n * (outward + math.sqrt(2*max(peak, wind_peak)*flux))
