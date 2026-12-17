"""Experimental field-aligned wake models. Distances in radii, energies in eV."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from ._native import _Sink, _collect, bind, error_ptr, vec, vector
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


@dataclass(frozen=True)
class WakeIonFans:
    """Cold ion supply by reservoir. Both fluxes are signed along +B.

    The plus side is the reservoir at positive Y, even for ions moving
    towards negative Y. Flux divided by nonzero density is the corresponding
    mean parallel velocity in the body frame.
    """

    plus_density_m3: np.ndarray
    minus_density_m3: np.ndarray
    plus_flux_m2_s: np.ndarray
    minus_flux_m2_s: np.ndarray


def wake_ion_fans(wind: FieldLineWind, x_r: float, y_r, *, tilt_rad=0.) -> WakeIonFans:
    """Independent cold ion densities and particle fluxes from +B and -B, for X > 1.

    X is along the perpendicular flow. Tilt is signed from perpendicular
    towards +B. Each fan satisfies continuity with the upstream perpendicular
    speed. The streams are superposed without a common momentum update.
    """
    y = np.asarray(y_r, float, order="C")
    if y.ndim != 1:
        raise ValueError("Expected one-dimensional field-aligned positions")
    fn = bind("sm_wake_ion_fans", error_ptr, vec, ct.c_double, ct.c_int, vec, ct.c_double, _Sink)
    return WakeIonFans(**_collect(fn, _params(wind), x_r, _count(y.size), y, tilt_rad))


def wake_continuity_flux(speed_mps: float, x_r, faces_r, density_m3) -> np.ndarray:
    """Face flux (m^-2 s^-1) required by successive densities on open lines.

    Assume a constant convection speed perpendicular to B, X >= 1, no
    sources and zero flux on the axis. Specify cell averages in m^-3,
    indexed by X then cell, on a common positive-side grid. The result
    is signed along +B, indexed by X interval then face. It is an interval
    average inferred from continuity, independent of the velocity moments.
    """
    x, faces = vector(x_r), vector(faces_r)
    density = np.require(density_m3, dtype=float, requirements=["C", "A"])
    nx, nf = _count(x.size), _count(faces.size)
    if nx < 2 or nf < 2 or density.shape != (nx, nf-1):
        raise ValueError("Expected a row of cell averages for each of at least two snapshots")
    _count((nx-1)*nf)
    fn = bind("sm_wake_continuity", error_ptr, ct.c_double, ct.c_int, ct.c_int, vec, vec, vec, _Sink)
    data = _collect(fn, speed_mps, nx, nf, x, faces, density.ravel())
    return data["flux"].reshape(nx-1, nf)


@dataclass(frozen=True)
class ArrivalWake:
    """Cell-centred estimates for the +B half of an open field line.

    Inward counts all electrons with v_parallel < 0, including any reflected
    ones still moving towards the axis. Reflected counts the return branch
    from the +B reservoir. Opposite counts electrons from the -B reservoir.
    Flux is the signed velocity moment along +B. Compare it separately
    with wake_continuity_flux. Temperature is the central parallel second
    moment (NaN where empty). Bins are interval densities, indexed by cell
    then velocity interval. The last dimension is zero if not requested.
    gauss_error is the largest Poisson residual in upstream density units.
    """

    potential_v: np.ndarray
    ion_density_m3: np.ndarray
    electron_density_m3: np.ndarray
    inward_electron_m3: np.ndarray
    reflected_electron_m3: np.ndarray
    opposite_electron_m3: np.ndarray
    electron_flux_m2_s: np.ndarray
    electron_temperature_ev: np.ndarray
    electron_bins_m3: np.ndarray
    iterations: int
    gauss_error: float


def solve_arrival_wake(wind: FieldLineWind, x_r: float, faces_r, *, ion_density_m3=None,
                       velocity_edges_mps=None, quadrature_order=40, potential_weighted=False) -> ArrivalWake:
    """Estimate a perpendicular, Maxwellian wake for X >= 1 on Y >= 0.

    The default ion supply superposes two independent cold fans. Provide
    one ion density per cell to compare electron closures at fixed ions.
    The first face is the symmetry plane. The last face is held at 0 V.

    Straight tangents constrain the arrival speeds. By default each ramp
    moves at the local tangent speed towards the axis. With potential_weighted,
    average the front speed over the retarding potential drop up to the
    sample (near side) or axis (far side). Apply the turning threshold in
    each ramp frame. This uses the instantaneous profile, not particle paths.
    The first cell sets the reflection barrier. A positive potential uses
    a Boltzmann continuation from zero.
    No photoelectron history, ion feedback, trapping or flux conservation
    in X is imposed. Use this experimental estimate for comparison only.
    """
    faces = vector(faces_r)
    n = _count(faces.size - 1)
    supplied = ion_density_m3 is not None
    ions = vector(ion_density_m3) if supplied else np.empty(0)
    if supplied and ions.size != n:
        raise ValueError("Expected one ion density per cell")
    edges = vector(velocity_edges_mps) if velocity_edges_mps is not None else np.empty(0)
    nv = _count(edges.size - 1) if velocity_edges_mps is not None else 0
    if nv:
        _count(n * nv)
    fn = bind("sm_arrival_wake", error_ptr, vec, ct.c_double, ct.c_int, vec, ct.c_bool, vec,
              ct.c_int, vec, ct.c_int, ct.c_bool, _Sink)
    data = _collect(fn, _params(wind), x_r, n, faces, supplied, ions, nv, edges,
                    _count(quadrature_order), potential_weighted)
    iterations, error = data.pop("diagnostics")
    data["electron_bins_m3"] = data.get("electron_bins_m3", np.empty(0)).reshape(n, nv)
    return ArrivalWake(**data, iterations=int(iterations), gauss_error=float(error))


@dataclass(frozen=True)
class ArrivalEvolution:
    """One field for the two cold streams and the instantaneous electron response.

    Arrays have shape (X, cell) except the fields (X, face), the optional
    front trajectory and the column outside the mesh, both (X,).
    The source for Poisson, ion_source_m3, averages the sum of the two
    cell densities to faces by volume and back for the requested number
    of passes. field_v_m is the Poisson field. ion_field_v_m uses
    the same averaging on the potential before differentiation and vanishes
    at both the symmetry plane and the fixed outer marker. Reservoir tags
    and signed particle fluxes use the WakeIonFans convention. max_mass_error
    is relative to the initial half-column, including escaped ions in the
    balance. min_stretch is the smallest signed ratio of current to initial
    marker separation. first_fold_x_r records the first step where that
    ratio is nonpositive (None if absent). max_inverted_fraction counts
    the peak fraction of the initial column in reversed strips. This is
    only one orientation of the sheet, not all the mass in multiple flows.
    The electron flux is the velocity moment of the closure.
    """

    potential_v: np.ndarray
    field_v_m: np.ndarray
    ion_source_m3: np.ndarray
    ion_field_v_m: np.ndarray
    plus_density_m3: np.ndarray
    minus_density_m3: np.ndarray
    plus_flux_m2_s: np.ndarray
    minus_flux_m2_s: np.ndarray
    electron_density_m3: np.ndarray
    inward_electron_m3: np.ndarray
    electron_flux_m2_s: np.ndarray
    escaped_column_m2: np.ndarray
    steps: int
    min_stretch: float
    max_gauss_error: float
    max_mass_error: float
    first_fold_x_r: float | None
    max_inverted_fraction: float
    front_y_r: np.ndarray | None
    front_velocity_mps: np.ndarray | None


def evolve_arrival_wake(wind: FieldLineWind, x_r, faces_r, *, max_step_r=.005, subdivisions=4,
                        quadrature_order=40, potential_weighted=False, front_debye_ratio=None,
                        opening_density_m3=None, opening_velocity_mps=None,
                        allow_folds=False, transfer_passes=1) -> ArrivalEvolution:
    """Advance cold ions from both sides in one field, starting at X=1.

    Provide increasing output X from 1 and a fixed positive half-grid from
    zero to the unperturbed reservoir beyond the final fan head. Assume
    perpendicular flow. Split each initial cell into subdivisions strips.
    The step in X is capped at half an acoustic cell crossing and aligned
    to each output. Ordering loss within one stream stops the integration
    by default. With allow_folds=True each folded segment keeps its mass,
    orientation and velocities. Segments cross without collisions. Check
    the sensitivity to marker count and field resolution near any fold.

    transfer_passes is the positive number of volume-weighted averages
    applied to the ion density before solving for the potential, and to
    that potential before computing the ion force. On a uniform grid of
    spacing h, each has interior RMS width h*sqrt(transfer_passes/2).
    Quadruple this count when halving h to compare at fixed smoothing
    length. This is a numerical diagnostic, not a plasma length scale.

    The default extrapolates the simple wave to the axis. With a positive
    front_debye_ratio, remove the initial tail where lambda_D / L_n exceeds
    that number, using the quasi-neutral simple wave to estimate both scales.
    A value of 1 equates them. The optional front_y_r and front_velocity_mps
    arrays follow the +Y leading marker at each X, even after crossing zero.
    This is an estimate of the initial support, not a moving cutoff.

    To transfer an opening state instead, provide opening_density_m3 and
    opening_velocity_mps together, without front_debye_ratio. Give the
    upper stream's nonnegative density and signed speed at every face
    (including the axis), with positive density and zero speed at the far
    edge. Both are interpolated linearly, then mirrored to the other side.
    Use an ordered velocity profile even in empty regions. Projecting a
    velocity distribution onto one cold stream discards its spread.

    solve_arrival_wake supplies the potential at every step. Its electron
    moment still need not obey particle continuity. This experimental
    approximation omits temperature of each ion beam, electron history,
    electron trapping and shock physics. Check space and step sensitivity.
    """
    x, faces = vector(x_r), vector(faces_r)
    nx, n, sub = _count(x.size), _count(faces.size - 1), _count(subdivisions)
    _count(nx * (n + 1))
    _count(sub * n + 1)
    supplied = opening_density_m3 is not None
    if supplied != (opening_velocity_mps is not None):
        raise ValueError("Supply both density and velocity at opening")
    if supplied:
        density, velocity = vector(opening_density_m3), vector(opening_velocity_mps)
        if density.size != faces.size or velocity.size != faces.size:
            raise ValueError("Opening ion arrays must match the grid faces")
    else:
        density = velocity = np.empty(0)
    fn = bind("sm_evolve_arrival", error_ptr, vec, ct.c_int, vec, ct.c_int, vec, ct.c_double,
              ct.c_int, ct.c_int, ct.c_bool, ct.c_bool, ct.c_double, ct.c_bool, vec, vec, ct.c_bool, ct.c_int, _Sink)
    data = _collect(fn, _params(wind), nx, x, n, faces, max_step_r, sub, _count(quadrature_order),
                    potential_weighted, front_debye_ratio is not None,
                    0. if front_debye_ratio is None else front_debye_ratio, supplied, density, velocity, allow_folds,
                    _count(transfer_passes))
    steps, stretch, gauss, mass, fold, inverted = data.pop("diagnostics")
    for name in data:
        if name not in ("escaped_column_m2", "front_y_r", "front_velocity_mps"):
            data[name] = data[name].reshape(nx, n + int(name in ("field_v_m", "ion_field_v_m")))
    if front_debye_ratio is None:
        data.update(front_y_r=None, front_velocity_mps=None)
    return ArrivalEvolution(**data, steps=int(steps), min_stretch=stretch, max_gauss_error=gauss,
                            max_mass_error=mass, first_fold_x_r=float(fold) if fold else None,
                            max_inverted_fraction=float(inverted))


@dataclass(frozen=True)
class WakeTrace:
    """Wind characteristics at the last snapshot, indexed by position then velocity.

    origin is +1 or -1 for the upstream side, or zero if the orbit hit the
    circle. Both velocity and phase density are set to zero on blocked rays.
    Integrate phase_density_s_m4 over velocity (m/s) to obtain density (m^-3).
    These samples are point values, not bin integrals.
    """

    origin: np.ndarray
    upstream_velocity_mps: np.ndarray
    phase_density_s_m4: np.ndarray


def trace_wake_electrons(wind: FieldLineWind, x_r, y_r, field_v_m, sample_y_r, velocity_mps, *,
                         max_step_r=.002) -> WakeTrace:
    """Trace backwards in a prescribed perpendicular field-line history.

    Supply X from -1 to a final X >= 1. Each row of y_r and field_v_m starts
    at the moving intersection or the open axis and ends in the undisturbed
    wind, as in KineticLine. The signed parallel field is interpolated in Y
    on each row then in X, mirrored oddly and zero outside the rows. Place
    the requested signed Y and velocity samples on the final line.

    This diagnostic assumes Maxwellian upstream electrons, an absorbing
    circle, no sheath reflection and no photoelectron source. It does not
    update the field. max_step_r bounds time in R/vte and unaccelerated
    travel in R. Each ray is limited to one million steps.
    """
    x, y, v = map(vector, (x_r, sample_y_r, velocity_mps))
    grid = np.require(y_r, dtype=float, requirements=["C", "A"])
    field = np.require(field_v_m, dtype=float, requirements=["C", "A"])
    if grid.ndim != 2 or grid.shape[0] != x.size or field.shape != grid.shape:
        raise ValueError("Expected one positive-side grid and field profile per X")
    nx, ny, ns, nv = map(_count, (x.size, grid.shape[1], y.size, v.size))
    _count(ns * nv)
    fn = bind("sm_trace_wake", error_ptr, vec, ct.c_int, ct.c_int, vec, vec, vec, ct.c_int, ct.c_int,
              vec, vec, ct.c_double, _Sink)
    data = _collect(fn, _params(wind), nx, ny, x, grid.ravel(), field.ravel(), ns, nv, y, v, max_step_r)
    data["origin"] = data["origin"].astype(np.int8)
    return WakeTrace(**{key: value.reshape(ns, nv) for key, value in data.items()})


@dataclass(frozen=True)
class WakeBeamModes:
    """Positive-frequency slow beam branch for each requested k lambda_D.

    With exp(i k y - i omega t), a positive growth rate denotes temporal
    growth. residual is abs((k lambda_D)**2 * epsilon_L) / (1+(k lambda_D)**2).
    """

    wavelength_m: np.ndarray
    frequency_rad_s: np.ndarray
    growth_rate_per_s: np.ndarray
    residual: np.ndarray


def solve_wake_beam_modes(wind: FieldLineWind, local_density_m3: float, beam_speed_mps: float,
                          ion_temperature_ev: float, k_lambda) -> WakeBeamModes:
    """Continue the slow electrostatic mode of two equal supersonic beams.

    The electrons are locally Maxwellian at wind.electron_temperature_ev.
    Each ion beam has half the local density, parallel drift +/-beam_speed_mps
    and the given parallel temperature. Zero selects cold ions. k_lambda is
    a vector of positive parallel wavenumbers times the local electron Debye
    length. The model is homogeneous and collisionless. It follows just one
    branch, starting from the cold-ion Boltzmann-electron root. Its growth
    does not establish shock formation, and its damping does not establish
    stability against other modes.
    """
    k = vector(k_lambda)
    fn = bind("sm_wake_beam_modes", error_ptr, vec, ct.c_double, ct.c_double, ct.c_double,
              ct.c_int, vec, _Sink)
    return WakeBeamModes(**_collect(fn, _params(wind), local_density_m3, beam_speed_mps,
                                    ion_temperature_ev, _count(k.size), k))


@dataclass(frozen=True)
class WakeBeamVlasov:
    """Periodic 1D Vlasov-Poisson zoom-in history and final ion phase space."""

    wavelength_m: float
    box_length_m: float
    fitted_growth_rate_per_s: float
    fitted_frequency_rad_s: float
    max_potential_span_v: float
    mass_error: float
    time_s: np.ndarray
    mode_amplitude_v: np.ndarray
    mode_phase_rad: np.ndarray
    potential_span_v: np.ndarray
    field_energy_j_m3: np.ndarray
    y_m: np.ndarray
    velocity_mps: np.ndarray
    final_potential_v: np.ndarray
    final_ion_density_m3: np.ndarray
    final_electron_density_m3: np.ndarray
    final_ion_vdf_s_m4: np.ndarray


def solve_wake_beam_vlasov(wind: FieldLineWind, local_density_m3: float, beam_speed_mps: float,
                           ion_temperature_ev: float, k_lambda: float, end_time_s: float, *,
                           seed_amplitude: float = 1.e-4, cells: int = 64, velocity_nodes: int = 256,
                           wavelengths: int = 1, snapshots: int = 161,
                           kinetic_electrons: bool = True) -> WakeBeamVlasov:
    """Evolve two equal counterstreaming warm ion beams on a periodic Debye-resolving domain."""
    ny, nv, nw, ns = map(_count, (cells, velocity_nodes, wavelengths, snapshots))
    fn = bind("sm_wake_beam_vlasov", error_ptr, vec, ct.c_double, ct.c_double, ct.c_double,
              ct.c_double, ct.c_double, ct.c_double, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_bool, _Sink)
    data = _collect(fn, _params(wind), float(local_density_m3), float(beam_speed_mps),
                    float(ion_temperature_ev), float(k_lambda), float(end_time_s), float(seed_amplitude),
                    ny, nv, nw, ns, bool(kinetic_electrons))
    wl, box_l, gamma, omega, max_span, mass_err = data.pop("scalars").tolist()
    # Fortran column-major (ny, nv) arrives in order="F"; reshape carefully.
    data["final_ion_vdf_s_m4"] = data["final_ion_vdf_s_m4"].reshape((ny, data["velocity_mps"].size), order="F")
    return WakeBeamVlasov(wl, box_l, gamma, omega, max_span, mass_err, **data)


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
