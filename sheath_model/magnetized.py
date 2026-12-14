"""Floating, plane-parallel sheath with an oblique field and three velocities.

A local high-Mach-number limit: ions stream at fixed density and velocity.
The normal field follows charge, the imposed fields are B and -U x B.
No outer electron source, returning probability or replacement is specified.
"""

from dataclasses import dataclass, field
import math
from numbers import Integral

import numpy as np

from . import _transient_native
from .branch import MaxwellianEmission, _check_spectrum


def _vector(a):
    v = np.asarray(a, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("expected a finite Cartesian vector")
    return v


def _unit(v):
    v = _vector(v)
    size = math.hypot(*v)
    if not 0 < size < math.inf:
        raise ValueError("a nonzero direction is required")
    return v/size


@dataclass(frozen=True)
class GyrotropicElectrons:
    """Drifting bi-Maxwellian. Positive drifts follow the axis in the wind frame."""

    density_m3: float
    parallel_temperature_ev: float
    perpendicular_temperature_ev: float
    parallel_drift_mps: float = 0.

    def __post_init__(self):
        if not (0 < self.density_m3 < math.inf and 0 < self.parallel_temperature_ev < math.inf
                and 0 < self.perpendicular_temperature_ev < math.inf and math.isfinite(self.parallel_drift_mps)):
            raise ValueError("require positive densities and temperatures and finite drifts")


@dataclass(frozen=True)
class GyrotropicWind:
    """Neutral, current-free plasma. Velocity is in the body frame.

    Electrons and singly charged ions have the same total density and
    bulk velocity. The axis also specifies the symmetry of the initial
    electron distribution in the control calculation with zero field.
    """

    velocity_mps: tuple[float, float, float]
    axis: tuple[float, float, float]
    electrons: tuple[GyrotropicElectrons, ...]

    def __post_init__(self):
        object.__setattr__(self, "axis", tuple(_unit(self.axis)))
        object.__setattr__(self, "velocity_mps", tuple(_vector(self.velocity_mps)))
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not all(isinstance(e, GyrotropicElectrons) for e in self.electrons):
            raise ValueError("require at least one gyrotropic component")
        flux = [e.density_m3*e.parallel_drift_mps for e in self.electrons]
        if not all(map(math.isfinite, flux)) or abs(sum(flux)) > 1.e-10*max(1., sum(map(abs, flux))):
            raise ValueError("the density-weighted mean drift relative to the wind must vanish")


@dataclass(frozen=True)
class LambertianSpectrum:
    """Outward hemispheric number flux in *total* energy bins.

    Constant phase-space density in each shell. Use lambertian_emission
    for a projection on normal kinetic energy in a one-velocity model.
    """

    total_energy_edges_ev: tuple[float, ...]
    bin_flux_m2_s: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "total_energy_edges_ev", tuple(self.total_energy_edges_ev))
        object.__setattr__(self, "bin_flux_m2_s", tuple(self.bin_flux_m2_s))
        _check_spectrum(self.total_energy_edges_ev, self.bin_flux_m2_s)


@dataclass(frozen=True)
class MagnetizedOptions:
    """Quadrature and propagation controls in local plasma units.

    Spatial unit v0/omega_pe with v0 = sqrt(e T_parallel,core / m_e)
    using the densest component. The voltage reference averages the
    outer fifth of the reported interval. Increase reference_speed
    (units of v0) and guard_sigma (thermal widths) independently to
    check contamination by escaping electrons and the incoming cutoff.
    """

    cells_per_debye: int = 8
    samples_per_cell: int = 64
    max_step_omega_pe_t: float = 0.0625
    average_fraction: float = 0.4
    reference_speed: float = 5.
    guard_sigma: float = 5.5
    sequence: int = 1

    def __post_init__(self):
        for value in (self.cells_per_debye, self.samples_per_cell, self.sequence):
            if not isinstance(value, Integral) or not 1 <= value <= 2147483647:
                raise ValueError("resolution and sequence must be positive integers")
        if not (0 < self.max_step_omega_pe_t <= 1 and 0 <= self.average_fraction <= 1
                and 0 < self.reference_speed < math.inf and 0 < self.guard_sigma < math.inf):
            raise ValueError("invalid magnetized integration controls")


@dataclass(frozen=True)
class ReturnResponse:
    """First return of electrons emitted at the wall and crossing the monitor outward.

    Fluences are numbers per unit area. The kernel is normalized to all
    first departures in the selected interval. Mean delay and RMS lateral
    distance refer only to observed returns and are zero for an empty
    return group. Lost fluence counts trajectories cut off before a first
    return during follow-up. It is not identified with escape to infinity.
    """

    outgoing_m2: float
    returned_m2: float
    reabsorbed_m2: float
    lost_m2: float
    kernel: complex
    mean_delay_s: float
    rms_displacement_m: float


@dataclass(frozen=True)
class MagnetizedSolution:
    """Finite-age 1D3V result. E and potential exclude the uniform convection field.

    potential_v integrates the face field given by Gauss's law.
    force_potential_v integrates the linear field used to accelerate
    the characteristics. Both use the same convention at the far end.
    Their difference diagnoses the spatial discretization near steep
    charge layers. Voltage, field and densities are time averaged. Charge and the
    integrated wall fluxes extend to the final instant. The reference
    spread is the RMS voltage variation within the outer reference band,
    not an error bound. The high-Mach approximation neglects ion slowing,
    transverse electromagnetic perturbations and lateral gradients.
    """

    end_time_s: float
    mean_time_s: float
    plasma_frequency_rad_s: float
    reference_length_m: float
    monitor_height_m: float
    height_m: np.ndarray
    potential_v: np.ndarray
    force_potential_v: np.ndarray
    field_v_m: np.ndarray
    wind_density_m3: np.ndarray
    emitted_density_m3: np.ndarray
    surface_charge_c_m2: float
    ion_inflow_m2: float
    emitted_m2: float
    wind_absorbed_m2: float
    reabsorbed_m2: float
    reference_rms_v: float
    reference_emitted_fraction: float
    _passages: _transient_native.Passages = field(repr=False)

    def return_response(self, start_s, stop_s, delay_s, *, wavevector_rad_m=(0., 0., 0.),
                        angular_frequency_rad_s=0.) -> ReturnResponse:
        """First outward passages in [start, stop), each followed for delay_s.

        Each return contributes exp(i omega delay - i k · displacement).
        k is tangential. This diagnoses transport through the computed
        planar field, without feedback from a transverse perturbation.
        """
        k = _vector(wavevector_rad_m)
        return ReturnResponse(*self._passages.response(start_s, stop_s, delay_s, k, angular_frequency_rad_s))


def solve_magnetized_connection(wind: GyrotropicWind, emission: MaxwellianEmission | LambertianSpectrum,
                                normal, axial_field_t: float, *, end_omega_pe_t: float, monitor_height_m: float,
                                options: MagnetizedOptions = MagnetizedOptions()) -> MagnetizedSolution:
    """Evolve a neutral wind after contact with a floating, emitting plane.

    B = axial_field_t * unit(wind.axis). Reversing the sign reverses
    the field but keeps the supplied distribution fixed. normal points
    away from the wall. The constant ion flux is -n0 U · normal.
    end_omega_pe_t is the elapsed time in inverse electron plasma frequencies.
    monitor_height_m records the first outward and return crossings of
    *wall-origin* electrons. It imposes no boundary condition.

    This is a finite quadrature, with both discrete noise and a finite
    spatial cutoff. Check the reference band, increase the quadrature
    order and vary the digital shift before interpreting small voltages.
    """
    if not isinstance(wind, GyrotropicWind) or not isinstance(options, MagnetizedOptions):
        raise ValueError("require a GyrotropicWind and MagnetizedOptions")
    if not (math.isfinite(axial_field_t) and 0 < end_omega_pe_t < math.inf and 0 < monitor_height_m < math.inf):
        raise ValueError("require a finite field and positive finite age and monitor height")
    data, passages = _transient_native.magnetized(
        wind, emission, _unit(normal), axial_field_t, end_omega_pe_t, monitor_height_m, options)
    charge, ions, emitted, absorbed, returned, rms, fraction = data.pop("totals").tolist()
    return MagnetizedSolution(
        *data.pop("scales").tolist(), surface_charge_c_m2=charge, ion_inflow_m2=ions,
        emitted_m2=emitted, wind_absorbed_m2=absorbed, reabsorbed_m2=returned,
        reference_rms_v=rms, reference_emitted_fraction=fraction, _passages=passages, **data)
