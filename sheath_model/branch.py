"""Local branch criterion with a prescribed far-upstream electron reservoir."""

from dataclasses import dataclass
import math
from typing import Literal, Protocol

import numpy as np

from . import _fixed_native as _native
from ._constants import ME, MP, QE
from ._ions import ion_critical_potential, ion_density_ratio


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

    def _component(self):
        return self.density_m3, self.temperature_ev, self.drift_mps, 0.

    def phase(self, speed, speed_unit):
        """Reduced distribution per velocity measured in sqrt(eV)."""
        return _native.electrons(self._component(), speed_unit, b"P", speed)

    def inward_flux(self, depth, speed_unit):
        return _native.electrons(self._component(), speed_unit, b"F", depth)

    def passing_density(self, depth, speed_unit):
        return _native.electrons(self._component(), speed_unit, b"D", depth)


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

    def _component(self):
        return self.density_m3, self.core_temperature_ev, 0., self.kappa

    def phase(self, speed, speed_unit):
        """Reduced distribution per velocity measured in sqrt(eV)."""
        return _native.electrons(self._component(), speed_unit, b"P", speed)

    def inward_flux(self, depth, speed_unit):
        return _native.electrons(self._component(), speed_unit, b"F", depth)

    def passing_density(self, depth, speed_unit):
        return _native.electrons(self._component(), speed_unit, b"D", depth)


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
        return float(_native.emission(self, b"F", barrier_ev))

    def differential_flux(self, energy_ev):
        return _native.emission(self, b"D", energy_ev)


def monotone_slopes(x, y, lower_free):
    """Node slopes of the monotone (Fritsch-Carlson) cubic through nonincreasing y.

    Interior slopes are weighted harmonic means of the adjacent secants (zero beside a
    flat interval). The upper end uses the limited three-point estimate; the lower end
    too when lower_free, and is zero otherwise.
    """
    return _native.slopes(x, y, lower_free)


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
        edges = np.asarray(self.energy_edges_ev, dtype=float)
        bins = np.asarray(self.bin_flux_m2_s, dtype=float)
        tails, slopes, final, last = _native.bins(edges, bins)
        object.__setattr__(self, "_edges", edges)
        object.__setattr__(self, "_bins", bins)
        object.__setattr__(self, "_tails", tails)
        object.__setattr__(self, "_last", last)
        object.__setattr__(self, "_log_slopes", slopes)
        object.__setattr__(self, "_final_slopes", final)

    def flux_above(self, barrier_ev):
        return float(_native.emission(self, b"F", barrier_ev))

    def differential_flux(self, energy_ev):
        return _native.emission(self, b"D", energy_ev)

    def barrier(self, flux):
        """Smallest normal energy above which the outward flux is at most flux > 0."""
        return _native.barrier(self, flux)

    def speed_integral(self, shift, low, high):
        """Integral of dGamma/dK(w*w + shift) over w in [low, high].

        Each bin is split into subpanels of at most two e-folds of the outward flux, with
        eight-point Gauss-Legendre in w on each. Bins carrying less than 1e-15 of the
        total flux are skipped.
        """
        return _native.integral(self, shift, low, high)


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
    return BinnedEmission(*_native.lambertian(edges, flux))


@dataclass(frozen=True)
class BranchCriterion:
    """The local sign test at a hypothetical neutral, zero-current minimum."""

    outcome: Literal["A", "B", "marginal", "no_current", "no_minimum", "unresolved"]
    neutral_depth_v: float | None = None
    emission_barrier_ev: float | None = None
    ratio: float | None = None
    effective_emission_temperature_ev: float | None = None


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
    if not math.isfinite(total) or total < 0.0:
        raise ValueError("emission flux must be finite and nonnegative")

    return _native.classify(reservoir, emission, ratio_tolerance, scan_points)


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
    return _native.field(reservoir, emission, depth_v, barrier_ev, offset_v)
