"""Independent floating sheaths through a local solar day, with optional radial profiles."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._constants import ME, MP
from ._native import _collect, _Sink, bind, crossflow_secondary_params, error_ptr, vec
from .valley import CrossflowSecondaries
from .rarefaction import RarefactionProfile, RarefactionSecondaries


@dataclass(frozen=True)
class DiurnalWind:
    """Wind aligned with the light. Temperatures are kinetic [eV], flux is at normal incidence.

    By default only rarefaction uses the optional kappa tail, while cross-flow uses a drifting
    Maxwellian with frozen sheath ions. Enable crossflow_kappa to represent the drifting kappa
    distribution on the cross-flow side by a scale mixture of Maxwellians, and crossflow_mobile_ions
    to include cold-ion acceleration in the cross-flow Debye layer. Specify secondaries on each side
    separately. Set mach_half_width to zero to compute just the preferred model.
    """

    density_m3: float
    electron_temperature_ev: float
    speed_mps: float
    zenith_photo_flux_m2_s: float
    photo_temperature_ev: float = 2.2
    ion_temperature_ev: float = 0.
    ion_pressure_factor: float = 1.
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME
    rarefaction_kappa: float = 0.
    rarefaction_secondaries: RarefactionSecondaries | None = None
    mach_half_width: float = 0.25
    crossflow_secondaries: CrossflowSecondaries | None = None
    crossflow_kappa: bool = False
    crossflow_mobile_ions: bool = False


@dataclass(frozen=True)
class DiurnalBoundary:
    """Wall and edge relative to undisturbed wind. Escaping flux excludes exterior returns."""

    wall_potential_v: float
    edge_potential_v: float
    minimum_potential_v: float
    wall_field_v_m: float
    ion_flux_m2_s: float
    electron_flux_m2_s: float
    emitted_flux_m2_s: float
    escaping_flux_m2_s: float
    net_current_a_m2: float


@dataclass(frozen=True)
class DiurnalExterior:
    """Quasineutral knots at height / elapsed time, from the edge to the undisturbed wind.

    Empty arrays indicate an unperturbed exterior without a rarefaction wave.
    """

    speed_mps: np.ndarray
    potential_v: np.ndarray
    density_m3: np.ndarray


@dataclass(frozen=True)
class DiurnalSheath:
    """Selected floating solution and its optional overlap diagnostics.

    nominal_mach uses sqrt(e (Te + gamma Ti) / mi) throughout. Model statuses are -1 if
    skipped, 0 on success and positive on failure. A single successful model in the overlap
    supplies both selected and estimate. Otherwise estimate smoothly weights the two sets of
    scalar diagnostics and is not a Poisson solution. Only selected has a profile, with
    heights measured from the wall even when a potential minimum returns emitted electrons.
    With a profile requested, if the nonlinear cross-flow exterior fails, both layer and
    exterior of the cross-flow candidate are recomputed with the linear model
    (linear_exterior=True), including in the overlap. If both fits
    fail the nonlinear inner solution is retained and exterior is None.
    """

    solar_elevation_deg: float
    ion_speed_mps: float
    photo_flux_m2_s: float
    nominal_mach: float
    crossflow_weight: float
    model: str
    branch: str
    rarefaction_status: int
    crossflow_status: int
    exterior_status: int
    linear_exterior: bool
    rarefaction: DiurnalBoundary | None
    crossflow: DiurnalBoundary | None
    estimate: DiurnalBoundary
    profile: RarefactionProfile | None
    exterior: DiurnalExterior | None

    @property
    def selected(self) -> DiurnalBoundary:
        return self.crossflow if self.model == "crossflow" else self.rarefaction


def _point(data):
    point = data["point"].tolist()
    profile = exterior = None
    if "height_m" in data:
        profile = RarefactionProfile(data["height_m"], data["potential_v"], data["electric_field_v_m"],
                                     data["electron_density_m3"], data["ion_density_m3"])
    if "speed_mps" in data:
        exterior = DiurnalExterior(data["speed_mps"], data["exterior_v"], data["density_m3"])
    return DiurnalSheath(*point[:5], "crossflow" if point[5] else "rarefaction", chr(int(point[6])),
                         *map(int, point[7:10]), bool(point[10]),
                         DiurnalBoundary(*data["rarefaction"].tolist()) if "rarefaction" in data else None,
                         DiurnalBoundary(*data["crossflow"].tolist()) if "crossflow" in data else None,
                         DiurnalBoundary(*data["estimate"].tolist()), profile, exterior)


def _solve(wind, values, hours, latitude, declination, profile):
    s = wind.rarefaction_secondaries
    if s is None:
        s = RarefactionSecondaries(0.)
    params = np.array([wind.density_m3, wind.electron_temperature_ev, wind.speed_mps, wind.zenith_photo_flux_m2_s,
                       wind.photo_temperature_ev, wind.ion_temperature_ev, wind.ion_pressure_factor,
                       wind.ion_mass_kg, wind.electron_mass_kg, wind.rarefaction_kappa,
                       s.peak_yield, s.peak_energy_ev, s.temperature_ev, wind.mach_half_width,
                       *crossflow_secondary_params(wind.crossflow_secondaries),
                       float(bool(wind.crossflow_kappa)), float(bool(wind.crossflow_mobile_ions))], dtype=float)
    values = np.asarray(values, dtype=float, order="C")
    if values.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence")
    fn = bind("sm_diurnal", error_ptr, vec, ct.c_int, vec, ct.c_bool, ct.c_double, ct.c_double, ct.c_bool, _Sink)
    data = _collect(fn, params, len(values), values, hours, latitude, declination, profile)
    return tuple(_point(d) for d in data["cases"])


def solve_diurnal_sheath(wind: DiurnalWind, solar_elevation_deg: float, *, with_profile=False) -> DiurnalSheath:
    """Select rarefaction in darkness or below Mach one, cross-flow otherwise."""
    return _solve(wind, [solar_elevation_deg], False, 0., 0., with_profile)[0]


def solve_diurnal_cycle(wind: DiurnalWind, local_hours, *, latitude_deg=0., declination_deg=0.,
                        with_profile=False) -> tuple[DiurnalSheath, ...]:
    """Solve at local solar hours in [0, 24], noon at 12. No time history is carried."""
    return _solve(wind, local_hours, True, latitude_deg, declination_deg, with_profile)
