"""Necessary tests at the upstream end or a minimum of a collisionless plane."""

import ctypes as ct
from dataclasses import dataclass
import operator

import numpy as np

from . import _native
from .branch import BinnedEmission, EmissionSpectrum, FixedReservoir, KineticWind, MaxwellianEmission


def _panels(count):
    count = operator.index(count)
    if not 1 <= count < np.iinfo(np.int32).max:
        raise ValueError("require a positive panel count within the Fortran integer range")
    return count


def _diagnostic(name, count, wind, emission, types, *args):
    fn = _native.bind(name, _native.error_ptr, *_native.wind_args, *types, _native.vec)
    values = np.empty(count)
    error = _native._Error()
    fn(ct.byref(error), *_native.reservoir(wind, emission), *args, values)
    error.check()
    return values.tolist()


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
    # For custom spectra the protocol supplies the one required cumulative flux.
    custom = not isinstance(emission, (MaxwellianEmission, BinnedEmission))
    source = MaxwellianEmission(0., 1.) if custom else emission
    values = _diagnostic("sm_outflow", 3, reservoir, source, (ct.c_double,) * 3,
                         wall_potential_v, minimum_potential_v, threshold_ev)
    if custom:
        values[2] = emission.flux_above(wall_potential_v + max(-minimum_potential_v, threshold_ev))
    return SteadyOutflow(*values)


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
    return InflowBalance(*_diagnostic("sm_inflow", 6, reservoir, emission, (ct.c_double,) * 2,
                                      wall_potential_v, minimum_potential_v))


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
    return _diagnostic("sm_density_lower", 1, reservoir, emission, (ct.c_int,), _panels(panels))[0]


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
    if not isinstance(wind, KineticWind):
        raise ValueError("require a kinetic wind")
    return IonReflectionBound(*_diagnostic("sm_ion_reflection", 3, wind, emission, (ct.c_double, ct.c_int),
                                           potential_ceiling_v, _panels(panels)))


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
    return _diagnostic("sm_valley_upper", 1, reservoir, emission, (ct.c_double,), minimum_drop_v)[0]
