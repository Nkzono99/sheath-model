"""A field line convected across a circle at arbitrary IMF cone angle theta_B in [5, 90] deg."""

import ctypes as ct
from dataclasses import dataclass, field
import math
import operator
import weakref

import numpy as np

from ._constants import ME, MP
from ._native import _Sink, _collect, bind, crossflow_secondary_params, error_ptr, vec
from .valley import CrossflowSecondaries, WallReflection


@dataclass(frozen=True)
class SurfaceShadow:
    """Fraction of a rough surface that the sun does not reach, tabulated against the solar zenith angle.

    The fraction is linear between the entries and keeps the end values outside them. The unlit part emits no
    photoelectrons and floats on its own field line; the lit part emits all of them, so the emission of the
    surface as a whole does not change. Both parts launch their modes with their share of the surface. This
    is the limit of unlit patches wider than the layer above them.
    """

    zenith_deg: tuple[float, ...]
    fraction: tuple[float, ...]

    def __post_init__(self):
        zenith = np.array(self.zenith_deg, dtype=float, ndmin=1)
        fraction = np.array(self.fraction, dtype=float, ndmin=1)
        if (zenith.ndim != 1 or zenith.shape != fraction.shape or not zenith.size
                or not (np.isfinite(zenith).all() and np.isfinite(fraction).all())
                or zenith[0] < 0 or zenith[-1] > 90 or (np.diff(zenith) <= 0).any()
                or fraction.min() < 0 or fraction.max() >= 1):
            raise ValueError("a shadow table requires increasing zenith angles within 0 to 90 degrees "
                             "and matching fractions in [0, 1)")
        object.__setattr__(self, "zenith_deg", tuple(zenith.tolist()))
        object.__setattr__(self, "fraction", tuple(fraction.tolist()))

    @classmethod
    def smith(cls, rms_slope_deg, zenith_deg=None):
        """Shadowed fraction of a Gaussian rough surface seen from the sun (Smith 1967, equations 21 and 24)."""
        if not 0 < rms_slope_deg < 90:
            raise ValueError("expected an rms slope between 0 and 90 degrees")
        zenith = np.linspace(0., 89.5, 180) if zenith_deg is None else np.array(zenith_deg, dtype=float, ndmin=1)
        w = math.tan(math.radians(rms_slope_deg))
        share = []
        for angle in zenith:
            mu = 1/math.tan(math.radians(min(max(angle, 1.), 89.5)))
            half = 0.5*math.erfc(mu/(math.sqrt(2)*w))
            lam = 0.5*math.sqrt(2/math.pi)*w/mu*math.exp(-mu**2/(2*w**2)) - half
            share.append(1 - (1 - half)/(1 + lam))
        return cls(zenith, share)


@dataclass(frozen=True)
class MagneticMirror:
    """Field lines that narrow between the plasma above a contact and its layer, as over a magnetised crust.

    ratio is the field at the surface over the field above, one entry for each field line. The lines have equal
    shares of the area above the mirror and the potential in common. An electron stays on its line and keeps its
    magnetic moment and, in the frame of the contact, its energy: the wind electrons with enough energy across the
    field turn back above the surface, and of the photoelectrons those come up that leave it close enough to the
    field. The mirror is far longer than the layer and far shorter than the exterior. The potential along it is
    neglected, which holds for ratios up to two or three.
    """

    ratio: tuple[float, ...]

    def __post_init__(self):
        ratio = np.array(self.ratio, dtype=float, ndmin=1)
        if ratio.ndim != 1 or not ratio.size or not np.isfinite(ratio).all() or ratio.min() < 1:
            raise ValueError("a mirror requires finite field ratios of one or more")
        object.__setattr__(self, "ratio", tuple(ratio.tolist()))


@dataclass(frozen=True)
class FieldLineWind:
    """Cold or polytropic ions (p_i ~ n_i**gamma), drifting Maxwellian electrons, parallel photoemission. SI except eV."""

    radius_m: float
    density_m3: float
    electron_temperature_ev: float
    speed_mps: float
    zenith_photo_flux_m2_s: float = 0.
    photo_temperature_ev: float = 2.2
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME
    ion_temperature_ev: float = 0.0
    ion_polytropic_index: float = 1.0
    # Fraction of the electrons striking the surface, wherever they come from, that it sends back along the field with
    # their energy, against that energy. The energies are those in the frame of the surface: in the frame of a contact
    # that moves away from it, the electrons leave the surface slower than they struck it. None is an absorbing surface.
    reflection: WallReflection | None = None
    # Kappa of the photoelectron speeds normal to the surface, (1 + v**2/(2 kappa sigma**2))**(-kappa) with
    # sigma**2 = e photo_temperature_ev/m. Zero is a Maxwellian at photo_temperature_ev.
    photo_kappa: float = 0.0
    # Unlit fraction of a rough surface against the solar zenith angle. None is a smooth surface.
    shadow: SurfaceShadow | None = None
    # Secondary electrons per absorbed wind electron, lit or not. Impact energy and emission are those in the
    # frame of the surface: only the secondaries that outrun the contact enter the layer. None is no emission.
    secondaries: CrossflowSecondaries | None = None
    # Exterior of the sunlit contacts: "linear", its linear response, or "nonlinear", a potential that depends on
    # height over elapsed time, with every electron followed along its orbit. The nonlinear one also has layers
    # that fall from the wall to the edge, where the exterior returns slow electrons. It excludes secondaries and
    # takes minutes per contact with a reflecting surface or a mirror.
    exterior: str = "linear"
    # Field lines that narrow towards the surface under the sunlit contacts. It requires the nonlinear exterior, and a
    # reflection that does not depend on the energy. None is a uniform field.
    mirror: MagneticMirror | None = None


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
    """Inner layer along outward B from the wall. The optional fan uses its own height origin."""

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
    cone_angle_deg: float = 90.0
    side: int = 1
    solar_elevation_deg: float = 0.0
    magnetic_tilt_rad: float = 0.0
    ion_temperature_ev: float = 0.0
    # With a shadow table: wall, minimum and branch are those of the lit part, the fluxes and the edge are
    # means over the surface, and these are the unlit share with its own edge and wall.
    shadow_fraction: float = 0.0
    shadow_edge_v: float = 0.0
    shadow_wall_v: float = 0.0
    # Secondary flux able to overtake the contact, before the potential barrier.
    secondary_flux_m2_s: float = 0.0

    @property
    def resolved(self) -> bool:
        return self.status == 0


@dataclass(frozen=True)
class FieldLineSlice:
    """Cell centres on a half-line (side = +/-1) or full asymmetric open wake (side = 0)."""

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
    cone_angle_deg: float = 90.0
    side: int = 1


@dataclass(frozen=True)
class FieldLineIonStream:
    """One cold or polytropic ion inflow component exported for simulator boundary coupling."""

    density_m3: float
    parallel_speed_mps: float
    normal_speed_mps: float
    tangential_speed_mps: float
    entry_potential_v: float
    flux_m2_s: float
    temperature_ev: float = 0.0


@dataclass(frozen=True)
class FieldLineBoundaryConditions:
    """Simulator-agnostic boundary conditions exported from an oblique field-line contact or wake cell."""

    transition: str
    branch: str
    cone_angle_deg: float
    side: int
    x_r: float
    y_r: float
    solar_elevation_deg: float
    magnetic_tilt_rad: float
    magnetic_tilt_deg: float
    magnetic_normal_cosine: float
    phi_wall_v: float
    phi_min_v: float
    phi_edge_v: float
    background_v: float
    plane_field_v_m: float
    electron_inward_energy_edges_ev: np.ndarray
    electron_inward_flux_m2_s: np.ndarray
    electron_inward_flux_total_m2_s: float
    electron_edge_flux_total_m2_s: float
    n_ion_streams: int
    ion_streams: tuple[FieldLineIonStream, ...]
    zenith_photo_flux_m2_s: float
    local_photo_flux_m2_s: float
    source_flux_m2_s: float
    escaping_flux_m2_s: float
    gyro_escape_resolved: bool
    geometric_escape_fraction: float
    gyro_escape_fraction: float
    net_current_a_m2: float


class _Spectrum:
    """Own the Fortran launch history. Copies share the same immutable history."""

    def __init__(self):
        self.ptr = ct.c_void_p()
        weakref.finalize(self, bind("sm_release_field_line", ct.c_void_p), self.ptr)

    def __deepcopy__(self, memo):
        return self


@dataclass(frozen=True)
class FieldLineHistory:
    """Launches in increasing X_perp on both sides. Use prepare_field_line to build and sample repeatedly."""

    contacts: tuple[FieldLineContact, ...]
    missed_day: int
    missed_night: int
    launched_column_m2: float
    missing_source_bound_m2: float
    _spectrum: _Spectrum = field(repr=False, compare=False)
    cone_angle_deg: float = 90.0
    minus_contacts: tuple[FieldLineContact, ...] = ()
    minus_missed_day: int = 0
    minus_missed_night: int = 0
    minus_launched_column_m2: float = 0.0
    minus_missing_source_bound_m2: float = 0.0

    def sample(self, x_r: float, *, dy_r: float, cells: int, wall_coupled: bool = False,
               side: int = 1, y_min_r: float | None = None) -> FieldLineSlice:
        """Evaluate one outer slice at X_perp >= -1. Extend the grid beyond the rarefaction head(s)."""
        fn = bind("sm_sample_field_line", error_ptr, ct.c_void_p, ct.c_double, ct.c_double, ct.c_int,
                  ct.c_bool, ct.c_int, ct.c_bool, ct.c_double, _Sink)
        has_y_min = y_min_r is not None
        y_min_val = 0.0 if y_min_r is None else float(y_min_r)
        data = _collect(fn, self._spectrum.ptr, x_r, dy_r, _count(cells), bool(wall_coupled),
                        operator.index(side), has_y_min, y_min_val)
        x, t, y0, dy, day, night, launched, bound, cone, sl_side = data.pop("slice").tolist()
        return FieldLineSlice(x, t, y0, dy, int(day), int(night), launched, bound,
                              cone_angle_deg=cone, side=int(sl_side), **data)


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
                     wind.ion_mass_kg, wind.electron_mass_kg,
                     wind.ion_temperature_ev, wind.ion_polytropic_index, getattr(wind, "photo_kappa", 0.),
                     *crossflow_secondary_params(getattr(wind, "secondaries", None)),
                     *_reflection(getattr(wind, "reflection", None)),
                     *_shadow(getattr(wind, "shadow", None)),
                     _exterior(getattr(wind, "exterior", "linear")),
                     *_mirror(getattr(wind, "mirror", None))], dtype=float)


def _exterior(name):
    try:
        return float(("linear", "nonlinear").index(name))
    except ValueError:
        raise ValueError("exterior must be 'linear' or 'nonlinear'") from None


def _reflection(law):
    if law is None:
        return (0.,)
    if not isinstance(law, WallReflection):
        raise ValueError("expected WallReflection or None")
    return (float(len(law.fraction)), *law.energy_ev, *law.fraction)


def _shadow(table):
    if table is None:
        return (0.,)
    if not isinstance(table, SurfaceShadow):
        raise ValueError("expected SurfaceShadow or None")
    return (float(len(table.fraction)), *table.zenith_deg, *table.fraction)


def _mirror(field):
    if field is None:
        return (0.,)
    if not isinstance(field, MagneticMirror):
        raise ValueError("expected MagneticMirror or None")
    return (float(len(field.ratio)), *field.ratio)


def _contact(transition, data):
    raw = data.pop("point").tolist()
    code, branch, thin = raw[:3]
    point = raw[3:22]
    cone, side, elev, tilt, ion_temp, shadow, shadow_edge, shadow_wall, secondary = raw[22:31]
    profile = fan = None
    if "fan" in data:
        iterations, error = data.pop("fan").tolist()
        arrays = {k[4:]: data.pop(k) for k in tuple(data) if k.startswith("fan_")}
        fan = FieldLineFan(int(iterations), error, **arrays)
    if "height_m" in data:
        profile = FieldLineProfile(fan=fan, **data)
    return FieldLineContact(transition, int(code), chr(int(branch)).strip(), bool(thin), *point, profile,
                            cone_angle_deg=cone, side=int(side), solar_elevation_deg=elev,
                            magnetic_tilt_rad=tilt, ion_temperature_ev=ion_temp, shadow_fraction=shadow,
                            shadow_edge_v=shadow_edge, shadow_wall_v=shadow_wall, secondary_flux_m2_s=secondary)


def _boundary(transition, data):
    vals = data.pop("boundary").tolist()
    branch = chr(int(vals[0])).strip()
    gyro_resolved = bool(vals[1])
    cone, side, x_r, y_r, elev = vals[2:7]
    tilt_rad, tilt_deg, cos_psi = vals[7:10]
    phi_wall, phi_min, phi_edge, bg_v, plane_field = vals[10:15]
    e_in_total, e_edge_total, n_streams = vals[15:18]
    zenith_ph, local_ph, src_ph, esc_ph, geom_frac, gyro_frac, net_j = vals[18:25]
    streams = []
    for k in range(1, int(n_streams) + 1):
        s_vals = data.pop(f"ion_stream_{k}").tolist()
        streams.append(FieldLineIonStream(*s_vals))
    return FieldLineBoundaryConditions(
        transition=transition,
        branch=branch,
        cone_angle_deg=cone,
        side=int(side),
        x_r=x_r,
        y_r=y_r,
        solar_elevation_deg=elev,
        magnetic_tilt_rad=tilt_rad,
        magnetic_tilt_deg=tilt_deg,
        magnetic_normal_cosine=cos_psi,
        phi_wall_v=phi_wall,
        phi_min_v=phi_min,
        phi_edge_v=phi_edge,
        background_v=bg_v,
        plane_field_v_m=plane_field,
        electron_inward_energy_edges_ev=data.pop("electron_inward_energy_edges_ev"),
        electron_inward_flux_m2_s=data.pop("electron_inward_flux_m2_s"),
        electron_inward_flux_total_m2_s=e_in_total,
        electron_edge_flux_total_m2_s=e_edge_total,
        n_ion_streams=int(n_streams),
        ion_streams=tuple(streams),
        zenith_photo_flux_m2_s=zenith_ph,
        local_photo_flux_m2_s=local_ph,
        source_flux_m2_s=src_ph,
        escaping_flux_m2_s=esc_ph,
        gyro_escape_resolved=gyro_resolved,
        geometric_escape_fraction=geom_frac,
        gyro_escape_fraction=gyro_frac,
        net_current_a_m2=net_j,
    )


def _contacts(wind, x_r, bins, transition, with_profile, single, cone_angle_deg, side):
    x = np.asarray(x_r, dtype=float, order="C")
    if x.ndim != 1:
        raise ValueError("Expected a one-dimensional sequence of field-line positions")
    fn = bind("sm_field_line_contacts", error_ptr, vec, ct.c_int, vec, ct.c_int, ct.c_int,
              ct.c_bool, ct.c_bool, ct.c_double, ct.c_int, _Sink)
    data = _collect(fn, _params(wind), _count(x.size), x, _count(bins), _mode(transition),
                    with_profile, single, float(cone_angle_deg), operator.index(side))
    return tuple(_contact(transition, d) for d in data["cases"])


def solve_field_line_contact(wind: FieldLineWind, x_r: float, *, bins: int = 32,
                             transition: str = "curvature", with_profile: bool = False,
                             cone_angle_deg: float = 90.0, side: int = 1) -> FieldLineContact:
    """One local floating layer for -1 < X_perp < 1. An unresolved contact raises ArithmeticError."""
    return _contacts(wind, [x_r], bins, transition, with_profile, True, cone_angle_deg, side)[0]


def solve_field_line_contacts(wind: FieldLineWind, x_r, *, bins: int = 32,
                              transition: str = "curvature", with_profile: bool = False,
                              cone_angle_deg: float = 90.0, side: int = 1) -> tuple[FieldLineContact, ...]:
    """Independent positions in input order. Inspect each status, including partial failures."""
    return _contacts(wind, x_r, bins, transition, with_profile, False, cone_angle_deg, side)


def prepare_field_line(wind: FieldLineWind, panels_per_quadrant: int, *, bins: int = 32,
                       transition: str = "curvature", allow_partial: bool = False,
                       cone_angle_deg: float = 90.0) -> FieldLineHistory:
    """Prepare the advected spectrum on both sides (+1 and -1). Enable allow_partial to omit unresolved panels."""
    fn = bind("sm_prepare_field_line", error_ptr, vec, ct.c_int, ct.c_int, ct.c_int, ct.c_bool,
              ct.c_double, _Sink, ct.POINTER(ct.c_void_p))
    spectrum = _Spectrum()
    data = _collect(fn, _params(wind), _count(panels_per_quadrant), _count(bins), _mode(transition),
                    allow_partial, float(cone_angle_deg), owner=spectrum.ptr)
    day, night, launched, bound, cone, m_day, m_night, m_launched, m_bound = data["history"].tolist()
    all_contacts = tuple(_contact(transition, d) for d in data["cases"])
    half = len(all_contacts) // 2
    return FieldLineHistory(
        all_contacts[:half], int(day), int(night), launched, bound, spectrum,
        cone_angle_deg=cone,
        minus_contacts=all_contacts[half:],
        minus_missed_day=int(m_day),
        minus_missed_night=int(m_night),
        minus_launched_column_m2=m_launched,
        minus_missing_source_bound_m2=m_bound,
    )


def evaluate_field_line_boundary(wind: FieldLineWind, x_r: float, *, bins: int = 32,
                                 transition: str = "curvature", cone_angle_deg: float = 90.0,
                                 side: int = 1, with_gyro: bool = True) -> FieldLineBoundaryConditions:
    """Export simulator-agnostic boundary conditions for a surface contact (-1 < X_perp < 1)."""
    fn = bind("sm_field_line_boundary", error_ptr, vec, ct.c_double, ct.c_int, ct.c_int,
              ct.c_double, ct.c_int, ct.c_bool, _Sink)
    data = _collect(fn, _params(wind), float(x_r), _count(bins), _mode(transition),
                    float(cone_angle_deg), operator.index(side), bool(with_gyro))
    return _boundary(transition, data)


def evaluate_field_line_wake_boundary(wind: FieldLineWind, slice_: FieldLineSlice, cell_index: int, *,
                                      bins: int = 32) -> FieldLineBoundaryConditions:
    """Export two-stream wake boundary conditions at 0-based cell_index of an open-wake FieldLineSlice."""
    idx = operator.index(cell_index)
    y = np.require(slice_.y_r, dtype=np.float64, requirements=["C", "A"])
    bg = np.require(slice_.background_v, dtype=np.float64, requirements=["C", "A"])
    mv = np.require(slice_.mode_v, dtype=np.float64, requirements=["C", "A"])
    ne = np.require(slice_.electron_density_m3, dtype=np.float64, requirements=["C", "A"])
    if not (0 <= idx < y.size):
        raise ValueError(f"cell_index {idx} out of range for slice of length {y.size}")
    fn = bind("sm_field_line_wake_boundary", error_ptr, vec, ct.c_double, ct.c_int, ct.c_double,
              ct.c_int, vec, vec, vec, vec, ct.c_int, ct.c_int, _Sink)
    data = _collect(fn, _params(wind), float(slice_.cone_angle_deg), operator.index(slice_.side),
                    float(slice_.x_r), _count(y.size), y, bg, mv, ne, idx + 1, _count(bins))
    return _boundary("wake", data)
