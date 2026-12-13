"""Local branch criterion with a prescribed far-upstream electron reservoir."""

from dataclasses import dataclass
import math
from typing import Literal, Protocol

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import beta, erfc

from ._constants import EPS0, ME, MP, QE
from ._ions import ion_critical_potential, ion_density_ratio
from ._orbits import integrate_panels


def _positive(*values):
    return all(math.isfinite(value) and value > 0 for value in values)


@dataclass(frozen=True)
class MaxwellianElectrons:
    """One reduced upstream Maxwellian. Drift is positive toward the wall."""

    density_m3: float
    temperature_ev: float
    drift_mps: float = 0.0

    def __post_init__(self):
        if not _positive(self.density_m3, self.temperature_ev) or not math.isfinite(self.drift_mps):
            raise ValueError("invalid Maxwellian density, temperature or drift")

    def phase(self, speed, speed_unit):
        """Reduced distribution per velocity measured in sqrt(eV)."""
        return (self.density_m3 / math.sqrt(math.pi * self.temperature_ev)
                * np.exp(-(speed - self.drift_mps / speed_unit)**2 / self.temperature_ev))

    def inward_flux(self, depth, speed_unit):
        drift = self.drift_mps / speed_unit
        thermal = math.sqrt(self.temperature_ev)
        cutoff = (math.sqrt(depth) - drift) / thermal
        return (self.density_m3 * speed_unit / 2
                * (thermal / math.sqrt(math.pi) * math.exp(-cutoff**2) + drift * erfc(cutoff)))

    def passing_density(self, depth, speed_unit):
        thermal = math.sqrt(self.temperature_ev)
        drift = self.drift_mps / speed_unit
        if drift == 0:
            return 0.5 * self.density_m3 * math.exp(-depth / self.temperature_ev)
        speeds = np.maximum(0.0, drift + thermal * np.arange(-12, 13, 2))
        cuts = np.sqrt(np.maximum(speeds**2 - depth, 0.0))
        if cuts[-1] == 0:
            return 0.0
        return float(integrate_panels(
            lambda v: self.phase(np.sqrt(v*v + depth), speed_unit), cuts
        ))


@dataclass(frozen=True)
class KappaElectrons:
    """Centered reduced kappa distribution with the specified core width."""

    density_m3: float
    core_temperature_ev: float
    kappa: float

    def __post_init__(self):
        if not _positive(self.density_m3, self.core_temperature_ev, self.kappa) or self.kappa <= 1:
            raise ValueError("a kappa population requires positive density and core temperature, and kappa > 1")

    @property
    def scale(self):
        return self.kappa * self.core_temperature_ev

    def phase(self, speed, speed_unit):
        return (self.density_m3 / (math.sqrt(self.scale) * beta(0.5, self.kappa - 0.5))
                * np.exp(-self.kappa * np.log1p(speed**2 / self.scale)))

    def inward_flux(self, depth, speed_unit):
        return self.phase(0.0, speed_unit) * speed_unit * self.scale / (2 * (self.kappa - 1)) * math.exp(
            (1 - self.kappa) * math.log1p(depth / self.scale)
        )

    def passing_density(self, depth, speed_unit):
        return 0.5 * self.density_m3 * math.exp((0.5 - self.kappa) * math.log1p(depth / self.scale))


@dataclass(frozen=True)
class FixedReservoir:
    """Far-wind input at 0 V. Electron component densities are full-space densities."""

    electrons: tuple[MaxwellianElectrons | KappaElectrons, ...]
    ion_density_m3: float
    ion_speed_mps: float
    ion_temperature_ev: float = 0.0
    ion_pressure_factor: float = 1.0
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME

    def __post_init__(self):
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not _positive(
            self.ion_density_m3, self.ion_speed_mps, self.ion_pressure_factor, self.ion_mass_kg, self.electron_mass_kg
        ):
            raise ValueError("the reservoir requires electrons and positive ion inputs and masses")
        ion_critical_potential(self.ion_energy_ev, self.ion_pressure_ev)

    @property
    def speed_unit(self):
        return math.sqrt(2 * QE / self.electron_mass_kg)

    @property
    def ion_energy_ev(self):
        return self.ion_mass_kg * self.ion_speed_mps**2 / (2 * QE)

    @property
    def ion_pressure_ev(self):
        return self.ion_pressure_factor * self.ion_temperature_ev

    @property
    def ion_flux_m2_s(self):
        return self.ion_density_m3 * self.ion_speed_mps

    def ion_density(self, potential_v):
        return self.ion_density_m3 * ion_density_ratio(potential_v, self.ion_energy_ev, self.ion_pressure_ev)

    def phase(self, speed):
        speed = np.asarray(speed, dtype=float)
        return sum(component.phase(speed, self.speed_unit) for component in self.electrons)

    def inward_flux(self, depth):
        return sum(component.inward_flux(depth, self.speed_unit) for component in self.electrons)

    def passing_density(self, depth):
        return sum(component.passing_density(depth, self.speed_unit) for component in self.electrons)


@dataclass(frozen=True)
class KineticWind:
    """Maxwellian electron mixture and a single Maxwellian of singly charged ions.

    Ion density and mean inward velocity follow from neutrality and zero
    current. Both signs of ion velocity are resolved. No sonic constraint
    applies, including at zero mean drift. Temperatures are normal ones.
    """

    electrons: tuple[MaxwellianElectrons, ...]
    ion_temperature_ev: float
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME

    def __post_init__(self):
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not all(isinstance(c, MaxwellianElectrons) for c in self.electrons):
            raise ValueError("kinetic wind requires Maxwellian electron components")
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.ion_temperature_ev, self.ion_mass_kg, self.electron_mass_kg)):
            raise ValueError("kinetic ions require positive finite temperature and masses")

    @property
    def ion_density_m3(self):
        return sum(c.density_m3 for c in self.electrons)

    @property
    def ion_speed_mps(self):
        """Signed mean inward speed in the initial undisturbed plasma."""
        return sum(c.density_m3 * c.drift_mps for c in self.electrons) / self.ion_density_m3


def _check_connection_wind(wind: FixedReservoir):
    """The undisturbed initial plasma must satisfy both Maxwell constraints."""
    if not all(isinstance(c, MaxwellianElectrons) for c in wind.electrons):
        raise ValueError("connection requires Maxwellian wind components")
    density = sum(c.density_m3 for c in wind.electrons)
    inward = sum(c.density_m3 * c.drift_mps for c in wind.electrons)
    if (abs(density - wind.ion_density_m3) > 1.e-12 * wind.ion_density_m3
            or abs(inward - wind.ion_flux_m2_s) > 1.e-12 * wind.ion_flux_m2_s):
        raise ValueError("the initial wind must be neutral and current free")


class EmissionSpectrum(Protocol):
    """Outward number flux as a function of normal energy K, in eV."""

    def flux_above(self, barrier_ev: float) -> float:
        """Integral above the barrier [m^-2 s^-1]."""

    def differential_flux(self, energy_ev: float) -> float:
        """Number flux density [m^-2 s^-1 eV^-1], for scalar or array energy."""


@dataclass(frozen=True)
class MaxwellianEmission:
    """Outgoing half Maxwellian specified by total number flux and temperature."""

    flux_m2_s: float
    temperature_ev: float

    def __post_init__(self):
        if not math.isfinite(self.flux_m2_s) or self.flux_m2_s < 0 or not _positive(self.temperature_ev):
            raise ValueError("invalid Maxwellian emission flux or temperature")

    def flux_above(self, barrier_ev):
        return self.flux_m2_s * math.exp(-barrier_ev / self.temperature_ev)

    def differential_flux(self, energy_ev):
        return self.flux_m2_s / self.temperature_ev * np.exp(-energy_ev / self.temperature_ev)


_GAUSS8 = tuple(map(np.asarray, ((np.polynomial.legendre.leggauss(8)[0] + 1) / 2,
                                  np.polynomial.legendre.leggauss(8)[1] / 2)))


def monotone_slopes(x, y, lower_free):
    """Node slopes of the monotone (Fritsch-Carlson) cubic through nonincreasing y.

    Interior slopes are weighted harmonic means of the adjacent secants (zero beside a
    flat interval). The upper end uses the limited three-point estimate; the lower end
    too when lower_free, and is zero otherwise.
    """
    x = np.asarray(x, dtype=float)
    widths = np.diff(x)
    delta = np.diff(np.asarray(y, dtype=float)) / widths
    slopes = np.zeros(len(x))
    for k in range(1, len(delta)):
        if delta[k - 1] < 0 and delta[k] < 0:
            w1 = 2 * widths[k] + widths[k - 1]
            w2 = widths[k] + 2 * widths[k - 1]
            slopes[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def end(h0, h1, d0, d1):
        if h1 is None:
            return d0
        value = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(value) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(value) > 3 * abs(d0):
            return 3 * d0
        return value

    two = len(delta) > 1
    if lower_free:
        slopes[0] = end(widths[0], widths[1] if two else None, delta[0], delta[1] if two else None)
    slopes[-1] = end(widths[-1], widths[-2] if two else None, delta[-1], delta[-2] if two else None)
    return slopes


def _check_spectrum(edges, flux):
    if (np.ndim(edges) != 1 or np.ndim(flux) != 1 or len(edges) != len(flux) + 1 or not len(flux)
            or not np.all(np.isfinite(edges)) or edges[0] < 0 or np.any(np.diff(edges) <= 0)
            or not np.all(np.isfinite(flux)) or min(flux) < 0 or not np.isfinite(np.sum(flux))):
        raise ValueError("invalid emission energy edges or bin fluxes")


@dataclass(frozen=True)
class BinnedEmission:
    """Number flux per normal energy bin, reconstructed as a continuous spectrum.

    The logarithm of the outward flux above K is the monotone cubic Hermite interpolant
    of the cumulative bin fluxes at the edges, so every bin keeps its flux and dGamma/dK is
    nonnegative and continuous below the last nonzero bin. In the last nonzero bin the flux
    itself is cubic and falls to zero with zero slope; dGamma/dK jumps at its lower edge
    where that cubic needs a gentler slope to stay monotone. An exponential spectrum whose
    cumulative fluxes lie on the edges from K = 0 is reproduced exactly below that bin.
    """

    energy_edges_ev: tuple[float, ...]
    bin_flux_m2_s: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "energy_edges_ev", tuple(self.energy_edges_ev))
        object.__setattr__(self, "bin_flux_m2_s", tuple(self.bin_flux_m2_s))
        _check_spectrum(self.energy_edges_ev, self.bin_flux_m2_s)
        edges = np.asarray(self.energy_edges_ev)
        bins = np.asarray(self.bin_flux_m2_s)
        tails = np.r_[np.cumsum(bins[::-1])[::-1], 0.0]
        positive = np.flatnonzero(tails > 0)
        last = int(positive[-1]) if positive.size else -1
        log_slopes = np.zeros(max(last + 1, 1))
        if last >= 1:
            log_slopes = monotone_slopes(edges[:last + 1], np.log(tails[:last + 1]), edges[0] == 0)
        # The final nonzero bin is cubic in the flux and ends with zero slope.
        if last >= 0:
            delta = -tails[last] / (edges[last + 1] - edges[last])
            if last >= 1:
                slope = tails[last] * log_slopes[last]
            else:
                slope = delta if edges[0] == 0 else 0.0
            final = (min(max(slope, 3 * delta), 0.0), 0.0)
        else:
            final = (0.0, 0.0)
        object.__setattr__(self, "_tails", tails)
        object.__setattr__(self, "_last", last)
        object.__setattr__(self, "_log_slopes", log_slopes)
        object.__setattr__(self, "_final_slopes", final)

    def _evaluate(self, energy):
        """Outward flux above the energies and its derivative (arrays)."""
        energy = np.asarray(energy, dtype=float)
        edges = np.asarray(self.energy_edges_ev)
        tails, last = self._tails, self._last
        value = np.where(energy < edges[0], tails[0], 0.0)
        slope = np.zeros(energy.shape)
        if last < 0:
            return value, slope
        inside = (energy >= edges[0]) & (energy < edges[last + 1])
        k = np.clip(np.searchsorted(edges, energy, side="right") - 1, 0, last)
        h = edges[k + 1] - edges[k]
        t = (energy - edges[k]) / h
        h00, h10, h01, h11 = 2*t**3 - 3*t**2 + 1, t**3 - 2*t**2 + t, -2*t**3 + 3*t**2, t**3 - t**2
        d00, d10, d01, d11 = (6*t**2 - 6*t)/h, 3*t**2 - 4*t + 1, (-6*t**2 + 6*t)/h, 3*t**2 - 2*t
        logs = np.log(np.maximum(tails[:last + 1], np.finfo(float).tiny))
        slopes = np.r_[self._log_slopes, 0.0]
        a = logs[k]
        b = logs[np.minimum(k + 1, last)]
        ma, mb = slopes[k], slopes[np.minimum(k + 1, last)]
        exponent = h00*a + h10*h*ma + h01*b + h11*h*mb
        smooth = np.exp(np.where(k < last, exponent, 0.0))
        smooth_slope = smooth * (d00*a + d10*ma + d01*b + d11*mb)
        fa, fb = self._final_slopes
        final = h00*tails[last] + h10*h*fa + h11*h*fb
        final_slope = d00*tails[last] + d10*fa + d11*fb
        value = np.where(inside, np.where(k < last, smooth, final), value)
        slope = np.where(inside, np.where(k < last, smooth_slope, final_slope), 0.0)
        return value, slope

    def flux_above(self, barrier_ev):
        return float(self._evaluate(barrier_ev)[0])

    def differential_flux(self, energy_ev):
        return np.maximum(-self._evaluate(energy_ev)[1], 0.0)

    def barrier(self, flux):
        """Smallest normal energy above which the outward flux is at most flux > 0."""
        if flux >= self._tails[0]:
            return 0.0
        k = int(np.flatnonzero(self._tails[1:] <= flux)[0])
        edges = self.energy_edges_ev
        if self._tails[k] <= flux:
            return float(edges[k])
        return brentq(lambda e: self.flux_above(e) - flux, edges[k], edges[k + 1], xtol=1e-15)

    def speed_integral(self, shift, low, high):
        """Integral of dGamma/dK(w*w + shift) over w in [low, high].

        Each bin is split into subpanels of at most two e-folds of the outward flux, with
        eight-point Gauss-Legendre in w on each. Bins carrying less than 1e-15 of the
        total flux are skipped.
        """
        shift, low, high = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (shift, low, high)))
        edges = np.asarray(self.energy_edges_ev)
        total = np.zeros(shift.shape)
        x, w = _GAUSS8
        # Only bins between the end energies contribute; above the last nonnegligible bin the tail is skipped.
        high_energy = np.max(np.where(high > low, high*high + shift, -np.inf), initial=-np.inf)
        low_energy = np.min(np.where(high > low, low*low + shift, np.inf), initial=np.inf)
        first = max(int(np.searchsorted(edges, low_energy, side="right")) - 1, 0) if np.isfinite(low_energy) else 0
        lows, highs = [], []
        for k in range(first, self._last + 1):
            if edges[k] >= high_energy or self._tails[k] <= 1e-15 * self._tails[0]:
                break
            if self._tails[k] - self._tails[k + 1] <= 1e-15 * self._tails[0]:
                continue
            drop = math.log(self._tails[k] / self._tails[k + 1]) if k < self._last else 1.0
            count = min(max(int(math.ceil(drop / 2)), 1), 64)
            marks = edges[k] + (edges[k + 1] - edges[k]) * np.arange(count + 1) / count
            lows.append(marks[:-1])
            highs.append(marks[1:])
        if not lows:
            return total
        lows, highs = np.concatenate(lows), np.concatenate(highs)
        a = np.maximum(low[..., None], np.sqrt(np.maximum(lows - shift[..., None], 0)))
        b = np.maximum(np.minimum(high[..., None], np.sqrt(np.maximum(highs - shift[..., None], 0))), a)
        speed = a[..., None] + (b - a)[..., None] * x
        values = self.differential_flux(speed**2 + shift[..., None, None])
        total += np.sum((b - a) * (values @ w), axis=-1)
        return total


def lambertian_emission(total_energy_edges_ev, bin_flux_m2_s) -> BinnedEmission:
    """Project an emitted kinetic energy spectrum onto the surface normal.

    Supply ascending total energy edges [eV] and bin-integrated outward
    number fluxes [m^-2 s^-1] over the whole hemisphere. Assume constant
    phase-space density within each energy shell, so dGamma/dE is
    proportional to E there and the angular flux obeys the cosine law.
    The output has the same edges, with 0 prepended if needed. The
    projection is exact at those edges. Use fine bins to resolve the shape
    between them after the usual BinnedEmission reconstruction.
    """
    edges = np.asarray(total_energy_edges_ev, dtype=float)
    flux = np.asarray(bin_flux_m2_s, dtype=float)
    _check_spectrum(edges, flux)
    if edges[0] > 0:
        edges, flux = np.r_[0., edges], np.r_[0., flux]
    # K = E cos²(theta) is uniform in [0, E] at fixed E. The projected
    # dGamma/dK is piecewise linear and its edge values are 2 * tail.
    q = flux / (edges[1:] + edges[:-1])
    tail = np.r_[np.cumsum(q[::-1])[::-1], 0.]
    return BinnedEmission(edges, np.diff(edges) * (tail[:-1] + tail[1:]))


@dataclass(frozen=True)
class BranchCriterion:
    """The local sign test at a hypothetical neutral, zero-current minimum."""

    outcome: Literal["A", "B", "marginal", "no_current", "no_minimum", "unresolved"]
    neutral_depth_v: float | None = None
    emission_barrier_ev: float | None = None
    ratio: float | None = None
    effective_emission_temperature_ev: float | None = None


def _emission_at_minimum(emission, flux, total_flux, speed_unit):
    if isinstance(emission, MaxwellianEmission):
        temperature = emission.temperature_ev
        barrier = temperature * math.log(total_flux / flux)
        return barrier, flux / speed_unit * math.sqrt(math.pi / temperature), flux / temperature
    if isinstance(emission, BinnedEmission):
        barrier = emission.barrier(flux)
        density = 2 / speed_unit * float(emission.speed_integral(barrier, 0.0, math.inf))
        return barrier, density, float(emission.differential_flux(barrier))
    high = 1.0
    while emission.flux_above(high) > flux and high < 1e12:
        high *= 2
    barrier = brentq(lambda v: emission.flux_above(v) / total_flux - flux / total_flux, 0, high)
    density = (2 * total_flux / speed_unit
               * quad(lambda x: emission.differential_flux(barrier + x*x) / total_flux, 0, np.inf)[0])
    return barrier, density, emission.differential_flux(barrier)


def classify_branch(reservoir: FixedReservoir, emission: EmissionSpectrum, *,
                    ratio_tolerance: float = 1e-7, scan_points: int = 96) -> BranchCriterion:
    """Evaluate D_m=0 and R near the A/B boundary using fixed far-upstream inputs.

    A and B refer to the side of the quasi-neutral region on which the well
    lies. A finite depth scan can miss roots. The test alone gives neither
    a global profile nor a stability or uniqueness result.
    """
    if not _positive(ratio_tolerance) or scan_points < 8:
        raise ValueError("use a positive ratio tolerance and at least eight scan points")
    total = emission.flux_above(0.0)
    if total == 0.0:
        return BranchCriterion("no_current")
    if not _positive(total):
        raise ValueError("emission flux must be finite and nonnegative")

    def balance(depth):
        return reservoir.inward_flux(depth) - reservoir.ion_flux_m2_s

    if balance(0.0) <= 0:
        return BranchCriterion("no_current")
    high = 1.0
    while balance(high) > 0 and high < 1e12:
        high *= 2
    if balance(high) > 0:
        return BranchCriterion("unresolved")
    hi = brentq(balance, 0, high)
    lo = brentq(lambda d: balance(d) - total, 0, hi) if balance(0.0) > total else 0.0

    def evaluate(depth):
        flux = balance(depth)
        wind_excess = reservoir.passing_density(depth) - reservoir.ion_density(-depth)
        if flux <= 0:
            return wind_excess, None, None, None
        barrier, density, differential = _emission_at_minimum(emission, min(flux, total), total, reservoir.speed_unit)
        return wind_excess + density, barrier, differential, flux

    # Exclude the current endpoints, and sample closely against both edges.
    f = np.unique(np.r_[np.linspace(0, 1, scan_points), np.geomspace(1e-10, 0.1, 25),
                        1 - np.geomspace(1e-10, 0.1, 25)])
    depths = lo + (hi - lo) * np.clip(f, 1e-12, 1 - 1e-12)
    values = np.array([evaluate(depth)[0] for depth in depths])
    nonzero = np.flatnonzero(values)
    changes = nonzero[:-1][np.diff(np.sign(values[nonzero])) != 0]
    if changes.size != 1:
        return BranchCriterion("no_minimum" if np.all(values < 0) else "unresolved")
    index = int(changes[0])
    if values[index] < 0:
        return BranchCriterion("unresolved")
    right = nonzero[np.searchsorted(nonzero, index) + 1]
    depth = brentq(lambda d: evaluate(d)[0], depths[index], depths[right], xtol=1e-14)
    _, barrier, differential, flux = evaluate(depth)
    wind_edge = float(reservoir.phase(math.sqrt(depth)))
    photo_edge = 2 * differential / reservoir.speed_unit
    ratio = photo_edge / wind_edge if wind_edge else math.inf
    temperature = flux / differential if differential else math.inf
    outcome = "marginal" if abs(ratio - 1) <= ratio_tolerance else "A" if ratio > 1 else "B"
    return BranchCriterion(outcome, depth, barrier, ratio, temperature)


def turning_field_difference(reservoir: FixedReservoir, emission: EmissionSpectrum,
                             depth_v: float, barrier_ev: float, offset_v: float) -> float:
    """Return E_surface² - E_upstream² [V²/m²] at equal offsets above a single valley.

    Both sides must attain the requested offset. The depth is measured from
    the far reservoir and the barrier from the emitting surface to the valley.
    """
    if not all(math.isfinite(v) for v in (offset_v, barrier_ev, depth_v)) or not 0 <= offset_v <= min(barrier_ev, depth_v):
        raise ValueError("offset must be within both surface and reservoir barriers")
    if offset_v == 0:
        return 0.0
    extra = ()
    if isinstance(emission, BinnedEmission):
        extra = tuple(math.sqrt(edge - (barrier_ev - offset_v)) for edge in emission.energy_edges_ev
                      if barrier_ev - offset_v < edge < barrier_ev)
    edges = np.r_[0, extra, math.sqrt(offset_v)]

    def integrand(x):
        energy_deficit = np.maximum(offset_v - x*x, 0.0)
        photo = 2 * emission.differential_flux(barrier_ev - energy_deficit) / reservoir.speed_unit
        wind = reservoir.phase(np.sqrt(depth_v - energy_deficit))
        return 2 * x*x * (photo - wind)

    return float(4 * QE / EPS0 * integrate_panels(integrand, edges, order=64))
