"""ctypes interface to bindings/zhao.f90. All dimensional fields are SI except eV and degrees."""

import ctypes as ct
from dataclasses import fields

import numpy as np

from ._native import _collect, _Error, _Sink, bind, error_ptr, vec, vector
from .params import FixedEntryParams, ZhaoParams
from .results import CandidateSet, DensityResult, EquilibriumResult, SheathProfile
from .search import SearchDiagnostics, SearchFailure


def _index(value, names, label):
    if value not in names:
        raise ValueError(f"{label} must be one of {names}")
    return names.index(value) + 1


def _integer(value):
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= np.iinfo(np.int32).max:
        raise ValueError("expected a nonnegative 32-bit integer")
    return value


def _params(p):
    if not isinstance(p, (ZhaoParams, FixedEntryParams)):
        raise TypeError("inputs must be FixedEntryParams or ZhaoParams")
    solar = isinstance(p, ZhaoParams)
    common = [solar, p.ion_density_m3, p.electron_temperature_ev, p.ion_temperature_ev, p.ion_pressure_factor,
              p.ion_mass_kg, p.electron_mass_kg, p.emission_temperature_ev]
    if solar:
        return vector([*common, p.photoelectron_reference_density_m3, p.solar_wind_speed_mps, p.sun_elevation_deg,
                       _index(p.electron_drift_mode, ("normal", "full", "zero"), "electron_drift_mode"),
                       _index(p.ion_drift_mode, ("normal", "full"), "ion_drift_mode"),
                       _index(p.electron_distribution, ("orbit", "separable"), "electron_distribution") - 1])
    return vector([*common, p.emission_density_m3, p.ion_entry_speed_mps, p.electron_drift_mps, 0, 0, 0])


def _controls(solver):
    s, c = solver.search, solver.continuation
    return vector([_index(s.method, ("auto", "newton", "lm", "bracket"), "method"), s.residual_tolerance,
                   _integer(s.max_iterations), _integer(s.max_backtracks), _integer(s.max_starts),
                   s.use_default_guesses, _integer(s.bracket_points), s.potential_extent, s.upstream_band_tolerance,
                   s.upstream_field_floor_v_m, c.method == "arclength", c.initial_step, c.min_step, c.max_step,
                   _integer(c.max_steps), c.max_root_distance])


def _root(root):
    if root is None:
        return np.zeros(4)
    return vector([ord(root.branch), root.surface_potential_v, root.minimum_potential_v, root.ambient_electron_density_m3])


def _atlas(atlas):
    if atlas is None:
        return np.zeros(4), 0, np.empty(0), np.empty(0)
    options, points = atlas.options, atlas.points
    config = vector([_integer(options.neighbors), options.max_distance, options.interpolate, options.component_distance])
    rows = np.empty((len(points), 12))
    spectrum = []
    for row, point in zip(rows, points):
        row[:] = (ord(point.branch), _integer(point.component), len(point.spectrum_shape), *point.key, *point.coordinates)
        spectrum.extend(point.spectrum_shape)
    return config, _integer(len(points)), rows.ravel(), vector(spectrum)


def _diagnostics(data):
    counters = data.reshape(-1, 3)
    residuals = counters[-1]
    residuals[residuals == np.finfo(float).max] = np.inf
    return SearchDiagnostics(*counters[:2].astype(bool).tolist(), *counters[2:-1].astype(int).tolist(), residuals.tolist())


def solve(solver, inputs, branch, guess=None, *, max_roots=None, deflation=True):
    if branch not in ("auto", "A", "B", "C"):
        raise ValueError("branch must be A, B, C, or auto")
    if max_roots is not None and _integer(max_roots) < 1:
        raise ValueError("max_roots must be a positive integer")
    if not isinstance(deflation, bool):
        raise ValueError("deflation must be a bool")
    fn = bind("sm_zhao_solve", error_ptr, vec, ct.c_char, vec, vec, ct.c_int, vec, vec, vec, ct.c_int, ct.c_bool,
              _Sink, error_ptr)
    outcome = _Error()
    data = _collect(fn, _params(inputs), b"*" if branch == "auto" else branch.encode(), _controls(solver),
                    *_atlas(solver.equilibrium_atlas), _root(guess), max_roots or 0, deflation, owner=outcome)
    diagnostics = _diagnostics(data["diagnostics"])
    roots = [EquilibriumResult(inputs, chr(int(code)), surface, minimum, ambient, residual, diagnostics, band, deficit)
             for code, surface, minimum, ambient, residual, band, deficit in data.get("states", ())]
    if max_roots is not None:
        if branch == "auto" and isinstance(inputs, ZhaoParams) and inputs.sun_elevation_deg < 20:
            roots.sort(key=lambda root: "CAB".index(root.branch))
        return CandidateSet(tuple(roots), diagnostics)
    if outcome.status:
        raise SearchFailure("finite search found no admissible root: " + outcome.message.decode("ascii"), diagnostics)
    return roots[0]


def atlas_query(solver, inputs, branch, *, add=None, component=None):
    if branch not in ("*", "A", "B", "C"):
        raise ValueError("branch must be A, B, or C")
    if component is not None and _integer(component) < 1:
        raise ValueError("invalid atlas branch/component")
    fn = bind("sm_zhao_atlas", error_ptr, vec, ct.c_char, vec, vec, ct.c_int, vec, vec, vec, ct.c_int, _Sink)
    try:
        return _collect(fn, _params(inputs), branch.encode(), _controls(solver), *_atlas(solver.equilibrium_atlas),
                        _root(add), component or 0)
    except ArithmeticError as exc:
        raise RuntimeError(str(exc)) from exc


def params_from_key(key, reference):
    key = vector(key)
    if len(key) != 6:
        raise ValueError("expected six dimensionless plasma coordinates")
    error = _Error()
    values = np.empty(10)
    fn = bind("sm_zhao_from_key", error_ptr, vec, vec, vec)
    fn(ct.byref(error), _params(reference), key, values)
    error.check()
    return FixedEntryParams(*values.tolist())


def density(root, potential_v, side):
    if root.branch == "A" and side not in ("lower", "upper"):
        raise ValueError("A requires side=lower or upper")
    potential = np.asarray(potential_v, dtype=float)
    values = np.empty((5, potential.size))
    error = _Error()
    fn = bind("sm_zhao_density", error_ptr, vec, vec, ct.c_bool, ct.c_int, vec, vec)
    fn(ct.byref(error), _params(root.inputs), _root(root), side == "lower", potential.size,
       vector(potential.ravel()), values.ravel())
    error.check()
    return DensityResult(*(v.reshape(potential.shape) if potential.ndim else v[0] for v in values))


def build_profile(solver, root):
    options = solver.profile
    n = max(2000, options.n_type_a_grid) if root.branch == "A" else max(600, options.n_profile_grid)
    if _integer(n) > np.iinfo(np.int32).max // 2:
        raise ValueError("profile exceeds 32-bit array size")
    grid = vector([n, options.zmax_hat, options.profile_phi_tol_hat, options.upstream_band_margin,
                   options.type_a_phi_m_eps_hat])
    fn = bind("sm_zhao_profile", error_ptr, vec, vec, vec, vec, _Sink)
    try:
        data = _collect(fn, _params(root.inputs), _root(root), _controls(solver), grid)
    except ArithmeticError as exc:
        raise RuntimeError(str(exc)) from exc
    densities = DensityResult(*(data[f.name] for f in fields(DensityResult)))
    return SheathProfile(root, data["z_m"], data["potential_v"], data["electric_field_v_m"], float(data["turn"][0]),
                         densities)


def local(root, potential, lower, mode, n_v=0, n_sigma=0., ion_sigma_frac=0.):
    fn = bind("sm_zhao_local", error_ptr, vec, vec, ct.c_bool, ct.c_double, ct.c_char, ct.c_int, ct.c_double,
              ct.c_double, _Sink)
    return _collect(fn, _params(root.inputs), _root(root), lower, potential, mode, _integer(n_v), n_sigma, ion_sigma_frac)
