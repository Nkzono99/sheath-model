"""A field line convected across a circle, with the magnetic field normal to the wind."""

import ctypes as ct
from dataclasses import dataclass, field
import operator
import weakref

import numpy as np

from ._constants import ME, MP
from ._native import _Sink, _collect, bind, error_ptr, vec


@dataclass(frozen=True)
class FieldLineWind:
    """Cold ions, drifting Maxwellian electrons, parallel photoemission. SI except eV."""

    radius_m: float
    density_m3: float
    electron_temperature_ev: float
    speed_mps: float
    zenith_photo_flux_m2_s: float = 0.
    photo_temperature_ev: float = 2.2
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME


@dataclass(frozen=True)
class FieldLineFan:
    """Finite-Debye background from the entrance to the fan head, without advected modes."""

    iterations: int
    gauss_error: float
    height_m: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    ion_density_m3: np.ndarray
    electron_density_m3: np.ndarray
    ion_velocity_mps: np.ndarray
    tangent_log_density: np.ndarray


@dataclass(frozen=True)
class FieldLineProfile:
    """Inner layer along B from the wall. The optional fan uses its own height origin."""

    height_m: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    ion_density_m3: np.ndarray
    electron_density_m3: np.ndarray
    photo_density_m3: np.ndarray
    fan: FieldLineFan | None


@dataclass(frozen=True)
class FieldLineContact:
    """Fluxes per material area, potentials relative to the wind. Check resolved before use."""

    transition: str
    status: int
    branch: str
    thin: bool
    x_r: float
    y_r: float
    background_v: float
    density_m3: float
    relative_speed_mps: float
    debye_to_gradient: float
    edge_field_v_m: float
    curvature: float
    layer_height_m: float
    layer_to_curvature: float
    wall_v: float
    minimum_v: float
    edge_v: float
    parallel_field_v_m: float
    ion_density_change: float
    ion_flux_m2_s: float
    source_flux_m2_s: float
    escaping_flux_m2_s: float
    electron_flux_m2_s: float
    profile: FieldLineProfile | None

    @property
    def resolved(self) -> bool:
        return self.status == 0


@dataclass(frozen=True)
class FieldLineSlice:
    """Cell centres on the upper half line. The transported photo tracer carries no extra charge."""

    x_r: float
    time_s: float
    y0_r: float
    dy_r: float
    missed_day: int
    missed_night: int
    launched_column_m2: float
    missing_source_bound_m2: float
    y_r: np.ndarray
    ion_density_m3: np.ndarray
    opposite_density_m3: np.ndarray
    electron_density_m3: np.ndarray
    background_v: np.ndarray
    mode_v: np.ndarray
    photo_density_m3: np.ndarray
    parallel_flux_m2_s: np.ndarray


class _Spectrum:
    """Own the Fortran launch history. Copies share the same immutable history."""

    def __init__(self):
        self.ptr = ct.c_void_p()
        weakref.finalize(self, bind("sm_release_field_line", ct.c_void_p), self.ptr)

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class FieldLineHistory:
    """Launches in increasing X. Use prepare_field_line to build and sample repeatedly."""

    contacts: tuple[FieldLineContact, ...]
    missed_day: int
    missed_night: int
    launched_column_m2: float
    missing_source_bound_m2: float
    _spectrum: _Spectrum = field(repr=False, compare=False)

    def sample(self, x_r: float, *, dy_r: float, cells: int, wall_coupled: bool = False) -> FieldLineSlice:
        """Evaluate one outer slice at X >= -1. Extend the grid beyond the fan head."""
        fn = bind("sm_sample_field_line", error_ptr, ct.c_void_p, ct.c_double, ct.c_double, ct.c_int, ct.c_bool, _Sink)
        data = _collect(fn, self._spectrum.ptr, x_r, dy_r, _count(cells), bool(wall_coupled))
        x, t, y0, dy, day, night, launched, bound = data.pop("slice").tolist()
        return FieldLineSlice(x, t, y0, dy, int(day), int(night), launched, bound, **data)


def _count(n):
    n = operator.index(n)
    if not 0 < n <= np.iinfo(np.int32).max:
        raise ValueError("Expected a positive 32-bit count")
    return n


def _mode(transition):
    try:
        return ("curvature", "fan", "frozen", "poisson").index(transition) + 1
    except ValueError:
        raise ValueError("Expected 'curvature', 'fan', 'frozen' or 'poisson'") from None


def _params(wind):
    return np.array([wind.radius_m, wind.density_m3, wind.electron_temperature_ev, wind.speed_mps,
                     wind.zenith_photo_flux_m2_s, wind.photo_temperature_ev,
                     wind.ion_mass_kg, wind.electron_mass_kg], dtype=float)


def _contact(transition, data):
    code, branch, thin, *point = data.pop("point").tolist()
    profile = fan = None
    if "fan" in data:
        iterations, error = data.pop("fan").tolist()
        arrays = {k[4:]: data.pop(k) for k in tuple(data) if k.startswith("fan_")}
        fan = FieldLineFan(int(iterations), error, **arrays)
    if "height_m" in data:
        profile = FieldLineProfile(fan=fan, **data)
    return FieldLineContact(transition, int(code), chr(int(branch)).strip(), bool(thin), *point, profile)


def _contacts(wind, x_r, bins, transition, with_profile, single):
    x = np.asarray(x_r, dtype=float, order="C")
    if x.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of field-line positions")
    fn = bind("sm_field_line_contacts", error_ptr, vec, ct.c_int, vec, ct.c_int, ct.c_int,
              ct.c_bool, ct.c_bool, _Sink)
    data = _collect(fn, _params(wind), _count(x.size), x, _count(bins), _mode(transition), with_profile, single)
    return tuple(_contact(transition, d) for d in data["cases"])


def solve_field_line_contact(wind: FieldLineWind, x_r: float, *, bins: int = 32,
                             transition: str = "curvature", with_profile: bool = False) -> FieldLineContact:
    """One local floating layer for -1 < X < 1. An unresolved contact raises ArithmeticError."""
    return _contacts(wind, [x_r], bins, transition, with_profile, True)[0]


def solve_field_line_contacts(wind: FieldLineWind, x_r, *, bins: int = 32,
                              transition: str = "curvature", with_profile: bool = False) -> tuple[FieldLineContact, ...]:
    """Independent positions in input order. Inspect each status, including partial failures."""
    return _contacts(wind, x_r, bins, transition, with_profile, False)


def prepare_field_line(wind: FieldLineWind, panels_per_quadrant: int, *, bins: int = 32,
                       transition: str = "curvature", allow_partial: bool = False) -> FieldLineHistory:
    """Prepare the advected spectrum. Explicitly enable partial histories to omit unresolved panels."""
    fn = bind("sm_prepare_field_line", error_ptr, vec, ct.c_int, ct.c_int, ct.c_int, ct.c_bool,
              _Sink, ct.POINTER(ct.c_void_p))
    spectrum = _Spectrum()
    data = _collect(fn, _params(wind), _count(panels_per_quadrant), _count(bins), _mode(transition),
                    allow_partial, owner=spectrum.ptr)
    day, night, launched, bound = data["history"].tolist()
    contacts = tuple(_contact(transition, d) for d in data["cases"])
    return FieldLineHistory(contacts, int(day), int(night), launched, bound, spectrum)
