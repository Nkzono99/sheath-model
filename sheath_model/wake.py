"""Experimental field-aligned wake models. Distances in radii, energies in eV."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._native import _Sink, _collect, bind, error_ptr, vec
from .field_line import FieldLineWind, _count, _params


@dataclass(frozen=True)
class WakeResponse:
    """Cell-centred fields for prescribed ions, relative to the upstream reservoir."""

    potential_v: np.ndarray
    electron_density_m3: np.ndarray


def solve_wake_response(wind: FieldLineWind, faces_r, ion_density_m3, *, symmetric=True,
                        electron_kappa=0., cutoff_ev=0.) -> WakeResponse:
    """Solve Poisson on a half-line (zero axial field) or across both sides.

    Select one stationary population. The default is Boltzmann. Kappa > 1.5
    uses the parallel marginal. A positive cutoff selects a lowered Maxwellian
    with the specified upstream parallel energy limit and core temperature.
    Both signs of velocity are populated at a given energy. No drift, emission
    or separate trapped component is included.
    """
    faces = np.asarray(faces_r, float, order="C")
    ions = np.asarray(ion_density_m3, float, order="C")
    if ions.ndim != 1 or faces.shape != (ions.size + 1,):
        raise ValueError("Expected one density per interval between consecutive faces")
    fn = bind("sm_wake_response", error_ptr, vec, ct.c_int, vec, vec, ct.c_bool, ct.c_double, ct.c_double, _Sink)
    return WakeResponse(**_collect(fn, _params(wind), _count(ions.size), faces, ions, symmetric,
                                   electron_kappa, cutoff_ev))


def wake_ion_fans(wind: FieldLineWind, x_r: float, y_r, *, tilt_rad=0.):
    """Independent cold ion densities (m^-3) from +B and -B, for X > 1.

    X is along the perpendicular flow. Tilt is signed from perpendicular
    towards +B. These are supplies before beam interaction.
    """
    y = np.asarray(y_r, float, order="C")
    if y.ndim != 1:
        raise ValueError("Expected one-dimensional field-aligned positions")
    fn = bind("sm_wake_ion_fans", error_ptr, vec, ct.c_double, ct.c_int, vec, ct.c_double, _Sink)
    data = _collect(fn, _params(wind), x_r, _count(y.size), y, tilt_rad)
    return data["plus"], data["minus"]


@dataclass(frozen=True)
class KineticLine:
    """Profiles indexed by X, then Y, then velocity. Bins contain densities.

    y_r, potential_v, field_v_m are face values. Temperatures are central
    second moments (NaN in empty cells). Trapping counts bins below both
    instantaneous escape barriers on an open symmetric line (NaN before
    opening). It does not establish trapping over time or a shock.
    corrected_column and crossing_column sum internal face transfers over
    all steps, in n0 R units. Their ratio measures numerical intervention.
    """

    x_r: np.ndarray
    time_s: np.ndarray
    y_r: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    ion_density_m3: np.ndarray
    electron_density_m3: np.ndarray
    photo_density_m3: np.ndarray
    opposite_density_m3: np.ndarray
    ion_flux_m2_s: np.ndarray
    opposite_flux_m2_s: np.ndarray
    electron_temperature_ev: np.ndarray
    ion_temperature_ev: np.ndarray
    trapped_electron_m3: np.ndarray
    electron_velocity_mps: np.ndarray
    ion_velocity_mps: np.ndarray
    wind_bins_m3: np.ndarray
    photo_bins_m3: np.ndarray
    ion_bins_m3: np.ndarray
    present: np.ndarray
    resolved: np.ndarray
    surface_wall_potential_v: np.ndarray
    surface_debye_to_gradient: np.ndarray
    surface_ion_flux_m2_s: np.ndarray
    surface_electron_flux_m2_s: np.ndarray
    surface_escaping_flux_m2_s: np.ndarray
    surface_sonic_fraction: np.ndarray
    max_inventory_error: float
    max_gauss_error: float
    max_current_error: float
    max_outer_field: float
    electron_overflow: float
    ion_overflow: float
    corrected_column: float
    crossing_column: float


def solve_kinetic_line(wind: FieldLineWind, x_r, *, half_bins=64, first_height_r=.002,
                       max_height_step_r=.25, growth=1.07, extent_r=65., courant=.8,
                       electron_limit_thermal=7., ion_limit_cs=24., ion_temperature_ev=0.,
                       electron_kappa=0., correction_scale=1., sonic_estimate=True,
                       surface_frame_emission=True) -> KineticLine:
    """Convect from X=-1 past the moving absorbing circle in perpendicular wind.

    Request sparse increasing positions. Each stores all three spectra.
    Use sonic_estimate=False for warm ions or kappa electrons. Check initial
    temperatures at -1 for finite-grid and tail errors. The monotone wall
    filter is not a solution of an emitting sheath with a potential valley.
    Only use wall values where resolved. The implicit correction weight is
    1/(1 + correction_scale * cell_area / local_screening_length**2)
    for the ballistic contribution to the current.
    """
    x = np.array(x_r, float, order="C", copy=True)
    if x.ndim != 1:
        raise ValueError("Expected one-dimensional positions")
    opts = np.array([first_height_r, max_height_step_r, growth, extent_r, courant, electron_limit_thermal,
                     ion_limit_cs, ion_temperature_ev, electron_kappa, correction_scale], dtype=float)
    fn = bind("sm_kinetic_line", error_ptr, vec, ct.c_int, vec, ct.c_int, vec, ct.c_bool, ct.c_bool, _Sink)
    data = _collect(fn, _params(wind), _count(x.size), x, _count(half_bins), opts,
                    sonic_estimate, surface_frame_emission)
    diagnostics = data.pop("diagnostics").tolist()
    for key in ("present", "resolved"):
        data[key] = data[key].astype(bool)
    for key, arr in data.items():
        if key.endswith("_bins_m3"):
            data[key] = arr.reshape(x.size, -1, 2 * half_bins + 1)
        elif not key.endswith("_velocity_mps") and arr.size != x.size:
            data[key] = arr.reshape(x.size, -1)
    return KineticLine(x, **data, **dict(zip(
        ("max_inventory_error", "max_gauss_error", "max_current_error", "max_outer_field",
         "electron_overflow", "ion_overflow", "corrected_column", "crossing_column"), diagnostics, strict=True)))
