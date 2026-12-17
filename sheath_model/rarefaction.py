"""Negative wall in a wind whose normal speed is below the ion sound speed.

A wall that absorbs both species meets a uniform plasma at t = 0. Where the
ions approach slower than sound, or recede, the wall launches a quasineutral
rarefaction wave into the plasma. The wave depends on height / elapsed time
alone and ends at the sheath edge, where the ions reach the local sound
speed. The Debye sheath below it carries the ion flux to the wall, and the
wall floats where the electron flux equals the ion flux plus the emitted
flux.

Electrons are at rest along the normal: each Maxwellian or kappa component
of the wind enters the wave from above, is reflected by the falling
potential or absorbed by the wall. A kappa component keeps only its tail as
the potential falls, so its temperature rises down the wave. The wall emits
the given emission and secondary electrons in proportion to the electrons
it absorbs. Where the potential rises monotonically from the wall every
emitted electron leaves through the sheath and the wave. Where the wall
emits more than such a sheath can carry, a potential minimum with zero
field forms in front of the wall and returns the slower emitted electrons
(the space-charge-limited state). The wind densities are scaled by one
factor so that the plasma above the wave is neutral at 0 V with the
escaping electrons in it. Ions are the fluid of the other models, with the
pressure coefficient pressure_factor * T_i held constant.
"""

import ctypes as ct
from dataclasses import dataclass
import math

import numpy as np

from ._constants import ME, MP
from ._native import _Error, bind, error_ptr, vec
from .branch import BinnedEmission, KappaElectrons, MaxwellianElectrons, MaxwellianEmission

_WAVE_POINTS = 257
_INPUT = (vec, ct.c_int, vec, ct.c_int, vec, vec)


@dataclass(frozen=True)
class RarefactionWind:
    """Plasma above an absorbing wall. The ion density is the sum of the electron densities.

    ion_speed_mps is the normal speed of the unperturbed ions, positive toward
    the wall and negative where the wall faces away from the flow. The electron
    components are Maxwellians without drift or kappa distributions with kappa
    above 1.5: their thermal speed is taken to be large compared with the
    normal flow speed.
    """

    electrons: tuple[MaxwellianElectrons | KappaElectrons, ...]
    ion_speed_mps: float
    ion_temperature_ev: float = 0.0
    ion_pressure_factor: float = 1.0
    ion_mass_kg: float = MP
    electron_mass_kg: float = ME

    def __post_init__(self):
        object.__setattr__(self, "electrons", tuple(self.electrons))
        if not self.electrons or not all(
                (isinstance(c, MaxwellianElectrons) and c.drift_mps == 0)
                or (isinstance(c, KappaElectrons) and c.kappa > 1.5) for c in self.electrons):
            raise ValueError("the rarefaction wind requires electron components without drift: "
                             "Maxwellians or kappa distributions with kappa above 1.5")
        values = (self.ion_speed_mps, self.ion_temperature_ev, self.ion_pressure_factor,
                  self.ion_mass_kg, self.electron_mass_kg)
        if (not all(map(math.isfinite, values)) or self.ion_temperature_ev < 0
                or min(self.ion_pressure_factor, self.ion_mass_kg, self.electron_mass_kg) <= 0):
            raise ValueError("require a finite ion speed, a nonnegative ion temperature and positive factor and masses")

    @property
    def ion_density_m3(self):
        return sum(c.density_m3 for c in self.electrons)


@dataclass(frozen=True)
class RarefactionSecondaries:
    """Secondary electrons per absorbed electron of energy E at the wall, the Sternglass form.

    The yield is 7.4 peak_yield (E / peak_energy_ev) exp(-2 sqrt(E / peak_energy_ev)),
    which reaches peak_yield at peak_energy_ev. peak_yield is the value for the
    incident angles of the wind (for isotropic incidence about twice the yield
    at normal incidence). The secondaries leave the wall as a half Maxwellian
    of temperature_ev.
    """

    peak_yield: float
    peak_energy_ev: float = 350.0
    temperature_ev: float = 3.0

    def __post_init__(self):
        values = (self.peak_yield, self.peak_energy_ev, self.temperature_ev)
        if not all(map(math.isfinite, values)) or self.peak_yield < 0 or min(values[1:]) <= 0:
            raise ValueError("secondaries require a nonnegative peak yield and positive peak energy and temperature")


@dataclass(frozen=True)
class RarefactionProfile:
    """Debye sheath between the lowest potential and the sheath edge. E is positive outward."""

    height_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    electron_density_m3: np.ndarray
    ion_density_m3: np.ndarray


@dataclass(frozen=True)
class RarefactionSheath:
    """Negative wall, its sheath edge and the wave above. Voltages are relative to the unperturbed plasma.

    normal_mach is the unperturbed normal ion speed over the sound speed
    there. Below one the wave exists: the four wave arrays run from the sheath
    edge (similarity speed zero) to the head of the wave. A state of the wave
    sits at the height similarity speed * elapsed time, and the unperturbed
    plasma lies above the last one. At or above one the arrays are empty and
    the sheath edge is the unperturbed plasma. Ion speeds are positive toward
    the wall. edge_speed_mps is the sound speed at the edge when the wave
    exists.

    electron_normalization multiplies the electron densities of the input so
    that the plasma above the wave is neutral without the absorbed electrons
    and with the escaping ones. electron_flux_m2_s is the wind electron flux
    absorbed by the wall, emitted_flux_m2_s the flux leaving the wall (the
    emission and the secondaries) and escaping_flux_m2_s the part of it that
    reaches the plasma. minimum_potential_v is the lowest potential: the wall
    itself where the potential is monotone, and then every emitted electron
    escapes; in the space-charge-limited state it lies below the wall, in
    front of it. secondary_yield is the number of secondaries per absorbed
    electron. net_current_a_m2 is the conventional current away from the
    wall, zero for a floating wall. wall_field_v_m is positive outward.
    ion_wall_energy_ev is the kinetic energy of the ion fluid at the wall.
    edge_debye_length_m uses the electron screening at the edge: the wave is
    quasineutral once its width, the head speed times the elapsed time,
    exceeds this length many times.
    """

    wind: RarefactionWind
    emission: MaxwellianEmission | BinnedEmission | None
    secondaries: RarefactionSecondaries | None
    normal_mach: float
    wall_potential_v: float
    edge_potential_v: float
    edge_density_m3: float
    edge_speed_mps: float
    ion_flux_m2_s: float
    electron_flux_m2_s: float
    emitted_flux_m2_s: float
    net_current_a_m2: float
    electron_normalization: float
    wall_field_v_m: float
    ion_wall_energy_ev: float
    edge_debye_length_m: float
    minimum_potential_v: float
    escaping_flux_m2_s: float
    secondary_yield: float
    wave_speed_mps: np.ndarray
    wave_potential_v: np.ndarray
    wave_density_m3: np.ndarray
    wave_ion_speed_mps: np.ndarray

    def profile(self, points: int = 200, closest: float = 1.e-3, wall_points: int = 0) -> RarefactionProfile:
        """Sheath from the lowest potential (or the wall) to within closest of the voltage span up to the edge.

        The lowest potential is the wall, except in the space-charge-limited
        state. With wall_points == 0 (default), heights are measured from the
        potential minimum and the thin layer between the wall and the minimum
        is not returned. With wall_points > 0, that many points in the return
        layer before the potential minimum are prepended and heights are
        measured from the wall. The approach to a sonic edge is algebraic, so
        the edge has no finite height and the last point is not a fitted edge
        location.
        """
        if (not isinstance(points, int) or points < 2 or not 0 < closest < 1
                or not isinstance(wall_points, int) or wall_points < 0):
            raise ValueError("require at least two points, 0 < closest < 1 and wall_points >= 0")
        state = np.array([self.wall_potential_v, self.minimum_potential_v, self.edge_potential_v,
                          self.edge_density_m3, self.edge_speed_mps])
        total = points + wall_points if (wall_points > 0 and self.minimum_potential_v < self.wall_potential_v) else points
        columns = [np.empty(total) for _ in range(5)]
        error = _Error()
        fn = bind("sm_rarefaction_profile", error_ptr, *_INPUT, vec, ct.c_int, ct.c_double, ct.c_int, *[vec] * 5)
        fn(ct.byref(error), *_pack(self.wind, self.emission, self.secondaries), state, points, closest,
           wall_points, *columns)
        error.check()
        return RarefactionProfile(*columns)


def _pack(wind, emission, secondaries):
    yields = (0., 350., 3.) if secondaries is None else (
        secondaries.peak_yield, secondaries.peak_energy_ev, secondaries.temperature_ev)
    params = np.array([wind.ion_speed_mps, wind.ion_temperature_ev, wind.ion_pressure_factor,
                       wind.ion_mass_kg, wind.electron_mass_kg, *yields])
    electrons = np.array([(c.density_m3, c.core_temperature_ev, c.kappa) if isinstance(c, KappaElectrons)
                          else (c.density_m3, c.temperature_ev, 0.) for c in wind.electrons], dtype=float).ravel()
    if emission is None:
        count, energy, flux = -1, np.zeros(1), np.zeros(1)
    elif isinstance(emission, MaxwellianEmission):
        count, energy, flux = 0, np.array([emission.temperature_ev]), np.array([emission.flux_m2_s])
    else:
        count, energy, flux = len(emission.bin_flux_m2_s), emission._edges, emission._bins
    return params, len(wind.electrons), electrons, count, energy, flux


def _solve(wind, emission, secondaries, held, wall, monotone=False):
    if not isinstance(wind, RarefactionWind):
        raise ValueError("the rarefaction sheath requires a RarefactionWind")
    if secondaries is not None and not isinstance(secondaries, RarefactionSecondaries):
        raise ValueError("the secondaries of the rarefaction sheath are RarefactionSecondaries, or none")
    if secondaries is not None and secondaries.peak_yield == 0:
        secondaries = None
    if emission is not None and not isinstance(emission, (MaxwellianEmission, BinnedEmission)):
        raise ValueError("the rarefaction sheath takes Maxwellian or binned emission, or none")
    if emission is not None and not emission.flux_above(0.) > 0:
        emission = None
    scalars = np.empty(16)
    wave = np.empty((4, _WAVE_POINTS))
    count = ct.c_int()
    error = _Error()
    fn = bind("sm_rarefaction", error_ptr, *_INPUT, ct.c_bool, ct.c_double, ct.c_bool, vec, ct.c_int,
              ct.POINTER(ct.c_int),
              np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED")))
    fn(ct.byref(error), *_pack(wind, emission, secondaries), held, wall, bool(monotone), scalars, _WAVE_POINTS,
       ct.byref(count), wave)
    error.check()
    return RarefactionSheath(wind, emission, secondaries, *map(float, scalars),
                             *(row[:count.value].copy() for row in wave))


def solve_rarefaction_sheath(wind: RarefactionWind,
                             emission: MaxwellianEmission | BinnedEmission | None = None,
                             secondaries: RarefactionSecondaries | None = None,
                             monotone: bool = False) -> RarefactionSheath:
    """Floating potential of an absorbing wall and the ion rarefaction wave that feeds its sheath.

    Assumes a planar wall, collisionless unmagnetized ions as a fluid,
    electrons without normal drift that follow the potential at once and a
    quasineutral wave that depends on height / elapsed time only. A binned
    emission is taken with a uniform flux per energy inside each bin. With a
    normal Mach number of one or more no wave forms and the unperturbed ions
    enter the sheath directly.

    The state in which the potential rises monotonically from the wall is
    taken when it exists. Otherwise, with positive emission or secondaries,
    the space-charge-limited state is returned: the potential minimum in front
    of the wall has zero field and the wall sits above it by the barrier that
    returns the excess emitted electrons. That state assumes that nothing
    fills the minimum with cold ions. With monotone it is not looked for.

    Raises ValueError for inputs outside the model and ArithmeticError when
    neither state exists: the wall would not be below the plasma, the ions do
    not reach the sound speed above the wall, the wave steepens (electron
    components of very different temperatures), the emitted electrons outweigh
    the wind, or the field between the wall and the minimum is not real.
    A solution does not establish that the wave is stable, and
    other floating potentials can exist above the one returned.
    """
    return _solve(wind, emission, secondaries, False, 0., monotone)


def solve_rarefaction_at_wall(wind: RarefactionWind, wall_potential_v: float,
                              emission: MaxwellianEmission | BinnedEmission | None = None,
                              secondaries: RarefactionSecondaries | None = None) -> RarefactionSheath:
    """The same sheath and wave for a wall held at wall_potential_v, with the wall current left free.

    net_current_a_m2 of the result is the current the wall draws. Raises as
    solve_rarefaction_sheath; the wall must lie below the plasma and the
    sheath edge, and only the state in which the wall is the lowest potential
    is solved.
    """
    return _solve(wind, emission, secondaries, True, float(wall_potential_v))
