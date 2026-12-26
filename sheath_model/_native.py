"""Shared ctypes support and cross-flow bindings. All units match the public API."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sysconfig
import weakref

import numpy as np


class _Error(ct.Structure):
    _fields_ = [("status", ct.c_int), ("message", ct.c_char * 256)]

    def check(self):
        if self.status:
            exception = ValueError if self.status == 1 else ArithmeticError
            raise exception(self.message.decode("ascii"))


_Sink = ct.CFUNCTYPE(None, ct.c_char_p, ct.c_int, ct.POINTER(ct.c_double))
vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
error_ptr = ct.POINTER(_Error)
wind_args = (vec, ct.c_int, vec, ct.c_int, vec, vec)


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_name("_models" + sysconfig.get_config_var("EXT_SUFFIX"))
    try:
        lib = ct.CDLL(str(path))
    except OSError as exc:
        raise ImportError(f"Cannot load {path.name}. Build the Fortran library with "
                          f"'python -m pip install -e .' in a source checkout. {exc}") from exc
    i, d, ptr = ct.c_int, ct.c_double, ct.c_void_p
    error, wind = error_ptr, wind_args
    edge = [i, vec, vec, vec, d]
    signatures = {
        "sm_solve": [error, *wind, ct.c_char, ct.c_bool, d, d, d, vec, i, vec, vec, _Sink, ct.POINTER(ptr)],
        "sm_reproject": [error, ptr, d, d, d, _Sink, ct.POINTER(ptr)],
        "sm_release": [ptr],
        "sm_profile": [error, ptr, i, vec, vec, vec, vec, vec],
        "sm_voltage": [error, ptr, d, ct.POINTER(d)],
        "sm_plane": [error, ptr, d, _Sink],
        "sm_weights": [error, i, vec, d, d, d, d, vec, vec],
        "sm_drop": [error, i, vec, vec, d, d, ct.POINTER(d)],
        "sm_table": [*edge, d, ct.POINTER(i), vec, vec],
        "sm_wall": [error, *wind, *edge, d, _Sink],
    }
    for name, args in signatures.items():
        func = getattr(lib, name)
        func.argtypes = args
        func.restype = None
    return lib


@lru_cache(maxsize=None)
def bind(name, *types):
    """Bind a Fortran subroutine lazily, keeping imports independent of the build."""
    lib = _library()
    try:
        fn = getattr(lib, name)
    except AttributeError as exc:
        raise ImportError(f"The Fortran library lacks {name}. Rebuild with "
                          "'python -m pip install -e .' and restart Python.") from exc
    fn.argtypes = types
    fn.restype = None
    return fn


def _wind(wind, source, secondary_yield=0.):
    from .branch import BinnedEmission, MaxwellianEmission, _check_connection_wind
    _check_connection_wind(wind)
    if not isinstance(source, (MaxwellianEmission, BinnedEmission)) or (secondary_yield <= 0 and source.flux_above(0.) <= 0):
        raise ValueError("a steady layer requires positive Maxwellian or binned emission")
    return reservoir(wind, source)


def reservoir(wind, source):
    """Pack a FixedReservoir or KineticWind for wind/kinetic_wind in steady_bindings."""
    from .branch import BinnedEmission, MaxwellianEmission, KappaElectrons
    params = np.array([wind.ion_density_m3, wind.ion_speed_mps, wind.ion_temperature_ev,
                       getattr(wind, "ion_pressure_factor", 1.), wind.ion_mass_kg, wind.electron_mass_kg], dtype=float)
    electrons = np.array([(c.density_m3, c.core_temperature_ev, 0., c.kappa) if isinstance(c, KappaElectrons)
                          else (c.density_m3, c.temperature_ev, c.drift_mps, 0.) for c in wind.electrons], dtype=float)
    if isinstance(source, MaxwellianEmission):
        n, energy, flux = 0, np.array([source.temperature_ev], dtype=float), np.array([source.flux_m2_s], dtype=float)
    elif isinstance(source, BinnedEmission):
        n, energy, flux = len(source.bin_flux_m2_s), source._edges, source._bins
    else:
        raise ValueError("expected Maxwellian or binned emission")
    return params, len(electrons), electrons.ravel(), n, energy, flux


def vector(values):
    values = np.require(values, dtype=np.float64, requirements=["C", "A"])
    if values.ndim != 1 or len(values) > np.iinfo(np.int32).max:
        raise ValueError("expected a one-dimensional array with a 32-bit length")
    return values


def _edge(layer):
    u, w, f = map(vector, (layer.inward_speed_mps, layer.speed_weights_mps, layer.inward_vdf_s_m4))
    if not len(u) or len(u) != len(w) or len(u) != len(f):
        raise ValueError("the edge requires matching speeds, weights and distribution")
    return len(u), u, w, f, layer.edge_potential_v


def _collect(func, *args, owner=None):
    """Copy variable-length results synchronously, before Fortran frees its temporaries."""
    result = {}
    current = result
    error = _Error()
    failure = None

    @_Sink
    def receive(key, n, data):
        nonlocal failure, current
        try:
            value = np.ctypeslib.as_array(data, shape=(n,)).copy() if n else np.empty(0)
            if key == b"case":
                current = {}
                result.setdefault("cases", []).append(current)
            elif key == b"state":
                current.setdefault("states", []).append(value.tolist())
            else:
                current[key.decode("ascii")] = value
        except BaseException as exc:
            # Exceptions must not unwind across the C callback.
            failure = exc

    tail = () if owner is None else (ct.byref(owner),)
    func(ct.byref(error), *args, receive, *tail)
    error.check()
    if failure is not None:
        raise failure
    return result


class Projected:
    """Own one Fortran crossflow_sheath, including the private linear response arrays."""

    def __init__(self):
        self._ptr = ct.c_void_p()
        weakref.finalize(self, _library().sm_release, self._ptr)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self  # all operations on a solved sheath are read-only

    def reproject(self, radius, flow, mu):
        result = Projected()
        data = _collect(_library().sm_reproject, self._ptr, radius, flow, 0. if mu is None else mu,
                        owner=result._ptr)
        return data, result

    def profile(self, z):
        potential, field = np.empty_like(z), np.empty_like(z)
        charge, density = np.empty(len(z) - 1), np.empty(len(z) - 1)
        error = _Error()
        _library().sm_profile(ct.byref(error), self._ptr, len(z), z, potential, field, charge, density)
        error.check()
        return z, potential, field, charge, density

    def voltage(self, height):
        error, value = _Error(), ct.c_double()
        _library().sm_voltage(ct.byref(error), self._ptr, height, ct.byref(value))
        error.check()
        return value.value

    def plane(self, height):
        data = _collect(_library().sm_plane, self._ptr, height)
        voltage, field, mismatch = data["plane"].tolist()
        return voltage, field, data["inward"], data["outward"], mismatch


def crossflow_secondary_params(law):
    from .valley import CrossflowSecondaries
    if law is None:
        law = CrossflowSecondaries(0.)
    if not isinstance(law, CrossflowSecondaries):
        raise ValueError("expected CrossflowSecondaries or None")
    return vector([law.peak_yield, law.peak_energy_ev, law.temperature_ev, law.perpendicular_temperature_ev])


def wall_reflection_params(law):
    """Entry count, energies and fractions of a WallReflection, or of an absorbing wall for None."""
    from .valley import WallReflection
    if law is None:
        return 0, np.zeros(1), np.zeros(1)
    if not isinstance(law, WallReflection):
        raise ValueError("expected WallReflection or None")
    return len(law.fraction), vector(law.energy_ev), vector(law.fraction)


def solve(wind, source, kind, exterior, radius=0., flow=0., mu=None, secondaries=None, reflection=None):
    if exterior not in ("nonlinear", "linear"):
        raise ValueError("exterior must be 'nonlinear' or 'linear'")
    projected = Projected() if kind in (b"D", b"S") else None
    owner = projected._ptr if projected is not None else ct.c_void_p()
    sec = crossflow_secondary_params(secondaries)
    data = _collect(_library().sm_solve, *_wind(wind, source, sec[0]), kind, exterior == "linear",
                    radius, flow, 0. if mu is None else mu, sec, *wall_reflection_params(reflection), owner=owner)
    return data, projected


def crossflow_exteriors(cases, secondaries=None):
    from .branch import FixedReservoir
    sec = crossflow_secondary_params(secondaries)
    params, components, energies, fluxes = [], [], [], []
    for i, case in enumerate(cases):
        try:
            wind, source = case
            if not isinstance(wind, FixedReservoir):
                raise ValueError("expected a FixedReservoir")
            scalars, count, electrons, nb, energy, flux = _wind(wind, source, sec[0])
            params.append((*scalars, count, nb))
            components.append(electrons)
            energies.append(energy)
            fluxes.append(flux)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"cases[{i}]: {exc}") from exc
    if not params:
        return ()
    fn = bind("sm_crossflow_exteriors_packed", error_ptr, ct.c_int, vec, vec, vec, vec, vec, _Sink)
    return _collect(fn, len(params), vector(np.ravel(params)), vector(np.concatenate(components)),
                    vector(np.concatenate(energies)), vector(np.concatenate(fluxes)), sec)["cases"]


def weights(speed, height, radius, flow, mu):
    speed = vector(speed)
    mean, field = np.empty(len(speed) + 1), np.empty(len(speed) + 1)
    error = _Error()
    _library().sm_weights(ct.byref(error), len(speed), speed, height, radius, flow, 0. if mu is None else mu, mean, field)
    error.check()
    return mean, field


def drop(u, w, uncertainty, mass):
    u, w = vector(u), vector(w)
    if len(u) != len(w):
        raise ValueError("supply pairs of edge and wind speeds")
    error, value = _Error(), ct.c_double()
    _library().sm_drop(ct.byref(error), len(u), u, w, uncertainty, mass, ct.byref(value))
    error.check()
    return value.value


def table(layer, mass):
    edge = _edge(layer)
    count, edges, flux = ct.c_int(), np.empty(edge[0] + 1), np.empty(edge[0])
    _library().sm_table(*edge, mass, ct.byref(count), edges, flux)
    return edges[:count.value + 1], flux[:count.value]


def wall(wind, source, layer, voltage):
    if layer.branch not in ("A", "C"):
        raise ValueError("the frozen exterior needs a zero-current layer of branch A or C")
    if layer.reflected_flux_m2_s > 0 or layer.secondary_flux_m2_s > 0:
        raise ValueError("the frozen exterior needs a layer without wall reflection and secondaries")
    result = _collect(_library().sm_wall, *_wind(wind, source), *_edge(layer), voltage)
    return result.get("states", ())
