"""Private ctypes bridge to the fixed-reservoir solvers and spectrum operations."""

import ctypes as ct

import numpy as np

from ._native import _Error, _Sink, _collect, bind, error_ptr, reservoir, vec, vector, wind_args

_i, _d = ct.c_int, ct.c_double
_out = ct.POINTER(_d)
_bins = (_i, vec, vec)
_Spectrum = ct.CFUNCTYPE(_d, _d, ct.c_bool)


def _count(n):
    if not 0 <= n <= np.iinfo(np.int32).max:
        raise ValueError("expected a nonnegative 32-bit count")
    return n


def _limit(x):
    return float("inf") if x == np.finfo(float).max else x


def column(wind, emission, height, branch, points, order):
    from .finite_column import FiniteColumnSolution
    fn = bind("sm_fixed_column", error_ptr, *wind_args, _d, ct.c_char_p, _i, _i, _Sink)
    result = _collect(fn, *reservoir(wind, emission), height, (branch or "auto").ljust(4).encode("ascii"),
                      _count(points), _count(order))
    name, flux, minimum, limit = result.pop("column").tolist()
    return FiniteColumnSolution(chr(int(name)), **result, escaping_flux_m2_s=flux, minimum_height_m=minimum,
                                monotone_max_height_m=_limit(limit))


def presheath(wind, emission, branch, seed, nodes, order, extent, replacement):
    from .presheath import OuterWellSeed, PresheathSolution
    fn = bind("sm_fixed_outer", error_ptr, *wind_args, ct.c_char_p, _i, _i, _d, ct.c_char_p, _i, vec, _Sink)
    data = np.empty(0)
    if seed is not None:
        data = vector(np.r_[seed.minimum_depth_v, seed.band_above_minimum_v, seed.minimum_tau,
                            seed.escaping_flux_m2_s, np.ravel(seed.turning_path)])
    result = _collect(fn, *reservoir(wind, emission), (branch or "auto").ljust(5).encode("ascii"),
                      _count(nodes), _count(order), extent, replacement.ljust(10).encode("ascii"), len(data), data)
    name = next(key for key in ("A", "B_out", "B_nw", "C") if key in result)
    wall, band, has_minimum, minimum, share, current, residual = result.pop(name).tolist()
    solved = None
    if "seed" in result:
        path = tuple(zip(result.pop("path").tolist(), result.pop("tau").tolist()))
        solved = OuterWellSeed(*result.pop("seed").tolist(), path)
    return PresheathSolution(name, replacement, wall, band, minimum if has_minimum else None,
                             time_share_coefficient=share if replacement == "conserving" else None,
                             current_residual_a_m2=current, outer_neutrality_residual_m3=residual,
                             outer_well_seed=solved, **result)


def _with_spectrum(wind, emission, call):
    """Use native source data directly, or adapt a user-defined EmissionSpectrum."""
    from .branch import BinnedEmission, MaxwellianEmission
    if isinstance(emission, (MaxwellianEmission, BinnedEmission)):
        return call(*reservoir(wind, emission), _Spectrum())
    failure = None

    @_Spectrum
    def sample(k, differential):
        nonlocal failure
        if failure is None:
            try:
                return float(emission.differential_flux(k) if differential else emission.flux_above(k))
            except BaseException as exc:
                failure = exc
        return 0.0

    # A callback supplies all emission data. The shared wind packer also takes
    # a source, so use the empty Maxwellian for its unused native source slot.
    try:
        return call(*reservoir(wind, MaxwellianEmission(0., 1.)), sample)
    finally:
        # The callback must return normally to Fortran even when sampling failed.
        if failure is not None:
            raise failure from None


def classify(wind, emission, tolerance, points):
    from .branch import BranchCriterion
    fn = bind("sm_fixed_branch", error_ptr, *wind_args, _Spectrum, _d, _i, _Sink)
    result = _with_spectrum(wind, emission, lambda *args: _collect(fn, *args, tolerance, _count(points)))
    (outcome, values), = result.items()
    if outcome in ("A", "B", "marginal"):
        return BranchCriterion(outcome, *map(_limit, values.tolist()))
    return BranchCriterion(outcome)


def field(wind, emission, depth, barrier, offset):
    fn = bind("sm_fixed_field", *wind_args, _Spectrum, _d, _d, _d, _out)
    value = _d()
    _with_spectrum(wind, emission, lambda *args: fn(*args, depth, barrier, offset, ct.byref(value)))
    return value.value


def _evaluate(fn, args, kind, values):
    array = np.asarray(values, dtype=float)
    x = vector(array.ravel())
    y = np.empty_like(x)
    fn(*args, kind, len(x), x, y)
    return y.reshape(array.shape)[()]


def electrons(component, speed, kind, values):
    fn = bind("sm_fixed_electrons", vec, _d, ct.c_char, _i, vec, vec)
    return _evaluate(fn, (np.asarray(component, dtype=float), speed), kind, values)


def targets(wind, values):
    from .branch import MaxwellianEmission
    fn = bind("sm_fixed_targets", *wind_args, _i, vec, vec, vec)
    energy = np.asarray(values, dtype=float)
    x = vector(energy.ravel())
    outward, inward = np.empty_like(x), np.empty_like(x)
    fn(*reservoir(wind, MaxwellianEmission(0., 1.)), len(x), x, outward, inward)
    return outward.reshape(energy.shape)[()], inward.reshape(energy.shape)[()]


def emission(source, kind, values):
    fn = bind("sm_fixed_source", *_bins, ct.c_char, _i, vec, vec)
    if hasattr(source, "bin_flux_m2_s"):
        args = _binned(source)
    else:
        args = 0, np.array([source.temperature_ev], dtype=float), np.array([source.flux_m2_s], dtype=float)
    return _evaluate(fn, args, kind, values)


def _binned(source):
    return len(source._bins), source._edges, source._bins


def bins(edges, flux):
    fn = bind("sm_fixed_bins", *_bins, vec, vec, vec, ct.POINTER(_i))
    tails, slopes, final, last = np.empty_like(edges), np.empty_like(flux), np.empty(2), _i()
    fn(len(flux), edges, flux, tails, slopes, final, ct.byref(last))
    return tails, slopes[:max(1, last.value)], tuple(final), last.value - 1


def barrier(source, flux):
    fn = bind("sm_fixed_barrier", error_ptr, *_bins, _d, _out)
    error, result = _Error(), _d()
    fn(ct.byref(error), *_binned(source), flux, ct.byref(result))
    error.check()
    return result.value


def integral(source, shift, low, high):
    fn = bind("sm_fixed_integral", *_bins, _i, vec, vec, vec, vec)
    arrays = np.broadcast_arrays(shift, low, high)
    result = np.empty(_count(arrays[0].size))
    fn(*_binned(source), len(result), *(vector(x.ravel()) for x in arrays), result)
    return result.reshape(arrays[0].shape)


def slopes(x, y, lower_free):
    x, y = vector(x), vector(y)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("provide at least two matching nodes and values")
    fn = bind("sm_fixed_slopes", _i, vec, vec, ct.c_bool, vec)
    result = np.empty_like(x)
    fn(len(x), x, y, lower_free, result)
    return result


def lambertian(edges, flux):
    fn = bind("sm_fixed_lambert", *_bins, ct.POINTER(_i), vec, vec)
    edges, flux = vector(edges), vector(flux)
    n, projected, bins = _i(), np.empty(len(edges) + 1), np.empty(len(edges))
    fn(len(flux), edges, flux, ct.byref(n), projected, bins)
    return projected[:n.value + 1], bins[:n.value]
