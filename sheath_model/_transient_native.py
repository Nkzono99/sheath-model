"""ctypes interface to the time-dependent models. All arrays use SI or eV."""

import ctypes as ct
import weakref

import numpy as np

from ._native import _Error, _Sink, _collect, bind, error_ptr, reservoir, vec, vector, wind_args

_i, _d, _ptr = ct.c_int, ct.c_double, ct.c_void_p


def connection(wind, source, kinetic, age, options):
    if options.velocity_cells > np.iinfo(np.int32).max:
        raise ValueError("the requested resolution exceeds the grid index range")
    controls = vector([options.wall_step_debye, options.outer_step_debye, options.grid_growth,
                       options.max_step_omega_pe_t, options.average_fraction])
    solve = bind("sm_connection", error_ptr, *wind_args, ct.c_bool, _d, _i, vec, ct.c_bool, _Sink)
    data = _collect(solve, *reservoir(wind, source), kinetic, age, int(options.velocity_cells),
                    controls, bool(options.track_emission))
    # Fortran (velocity, cell) is contiguous in precisely the order needed by
    # NumPy (cell, velocity). The fluid and untracked variants omit arrays.
    cells = len(data["z_m"]) - 1
    for key in ("electron_vdf_s_m4", "ion_vdf_s_m4", "emitted_electron_vdf_s_m4"):
        data[key] = data[key].reshape(cells, -1) if key in data else None
    data.setdefault("ion_velocity_mps", None)
    data.setdefault("emitted_electron_flux_m2_s", None)
    return data


def barriers(z, potential, height, charge):
    z, potential = vector(z), vector(potential)
    if not len(z) or len(z) != len(potential):
        raise ValueError("require a potential at each height")
    error, values = _Error(), np.empty(6)
    evaluate = bind("sm_barriers", error_ptr, _i, vec, vec, _d, _i, vec)
    # A Python integer can exceed the Fortran charge range. Thresholds scale
    # exactly with |q| at a fixed sign, while the two voltages are unchanged.
    evaluate(ct.byref(error), len(z), z, potential, height, 1 if charge > 0 else -1, values)
    error.check()
    values[2:] *= abs(float(charge))
    return values.tolist()


class _History:
    """Shared read-only Fortran storage for subsequent queries on a solution."""

    def __init__(self, release):
        self._ptr = _ptr()
        weakref.finalize(self, bind(release, _ptr), self._ptr)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class Passages(_History):
    def __init__(self):
        super().__init__("sm_magnetized_release")

    def response(self, start, stop, delay, wavevector, omega):
        if not self._ptr:
            raise ValueError("a solved magnetized column is required")
        query = bind("sm_response", error_ptr, _ptr, _d, _d, _d, vec, _d, vec)
        error, values = _Error(), np.empty(8)
        query(ct.byref(error), self._ptr, start, stop, delay, vector(wavevector), omega, values)
        error.check()
        outgoing, returned, reabsorbed, lost, real, imag, mean, rms = values.tolist()
        return outgoing, returned, reabsorbed, lost, complex(real, imag), mean, rms


def magnetized(wind, source, normal, axial_field, age, height, options):
    from .branch import MaxwellianEmission
    from .magnetized import LambertianSpectrum

    if isinstance(source, MaxwellianEmission):
        nb, energy, flux = 0, [source.temperature_ev], [source.flux_m2_s]
    elif isinstance(source, LambertianSpectrum):
        nb, energy, flux = len(source.bin_flux_m2_s), source.total_energy_edges_ev, source.bin_flux_m2_s
    else:
        raise ValueError("specify a half Maxwellian or a Lambertian total energy spectrum")

    components = np.array([(e.density_m3, e.parallel_temperature_ev, e.perpendicular_temperature_ev,
                            e.parallel_drift_mps) for e in wind.electrons], dtype=float)
    controls = vector([options.max_step_omega_pe_t, options.average_fraction,
                       options.reference_speed, options.guard_sigma])
    solve = bind("sm_magnetized", error_ptr, vec, vec, _i, vec, _i, vec, vec, vec, _d, _d, _d,
                 _i, _i, vec, _i, _Sink, ct.POINTER(_ptr))
    passages = Passages()
    data = _collect(solve, vector(wind.velocity_mps), vector(wind.axis), len(components), components.ravel(),
                    nb, vector(energy), vector(flux), vector(normal), axial_field, age, height,
                    int(options.cells_per_debye), int(options.samples_per_cell), controls, int(options.sequence),
                    owner=passages._ptr)
    return data, passages


class Exterior(_History):
    def __init__(self, normal, wind, magnetic, height, time, potential, mass):
        super().__init__("sm_exterior_release")
        init = bind("sm_exterior", error_ptr, vec, vec, vec, _i, vec, _i, vec, vec, _d, ct.POINTER(_ptr))
        error = _Error()
        # A row in Python is a height-contiguous interval in Fortran.
        init(ct.byref(error), vector(normal), vector(wind), vector(magnetic), len(height), vector(height),
             len(time), vector(time), vector(potential.ravel()), mass, ct.byref(self._ptr))
        error.check()
        self._end_time = float(time[-1])

    def flight(self, velocity, launch, stop):
        if stop is None:
            stop = self._end_time
        trace = bind("sm_flight", error_ptr, _ptr, vec, _d, _d, vec)
        error, values = _Error(), np.empty(12)
        trace(ct.byref(error), self._ptr, vector(velocity), launch, stop, values)
        error.check()
        return (bool(values[0]), bool(values[1]), *values[2:4].tolist(), values[4:7], values[7:10],
                *values[10:].tolist())
