"""Collisionless electron transport after first connection to a floating plane.

The plasma initially fills z > 0. It is neutral, current free and uniform.
The wall absorbs both inflows and supplies a prescribed outgoing electron
spectrum from t = 0. Nothing relaxes either half of the outer distribution.
Only the still unperturbed plasma sets the voltage reference.
"""

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from ._constants import EPS0, QE
from ._transport import Streaming, accelerate, ion_stream
from .branch import BinnedEmission, FixedReservoir, KineticWind, MaxwellianEmission, _check_connection_wind


@dataclass(frozen=True)
class ConnectionOptions:
    """Resolution in units of 1/omega_pe and v_ref/omega_pe.

    v_ref = sqrt(e T_ref/m_e), with T_ref in eV from the densest
    Maxwellian. The first four lengths use uniform spacing. The cell
    widths then grow by grid_growth up to outer_step_debye.
    velocity_cells is the number of bins on each kinetic velocity grid.
    The average uses a Hann window on the final fraction of the run.
    A fraction of zero returns the midpoint of the last step.
    track_emission follows the wall contribution through the same remaps.
    """

    velocity_cells: int = 384
    wall_step_debye: float = 0.06
    outer_step_debye: float = 2.0
    grid_growth: float = 1.04
    max_step_omega_pe_t: float = 0.05
    average_fraction: float = 0.4
    track_emission: bool = False

    def __post_init__(self):
        if not isinstance(self.track_emission, (bool, np.bool_)):
            raise ValueError("track_emission must be boolean")
        if not isinstance(self.velocity_cells, Integral) or self.velocity_cells < 2 or self.velocity_cells % 2:
            raise ValueError("velocity_cells must be a positive even integer")
        if not all(map(math.isfinite, (self.wall_step_debye, self.outer_step_debye,
                                       self.grid_growth, self.max_step_omega_pe_t, self.average_fraction))):
            raise ValueError("connection options must be finite")
        if not 0 < self.wall_step_debye <= min(1., self.outer_step_debye) or self.grid_growth < 1:
            raise ValueError("require 0 < wall step <= 1, outer step >= wall step, growth >= 1")
        if not 0 < self.max_step_omega_pe_t <= 1 or not 0 <= self.average_fraction <= 1:
            raise ValueError("require 0 < max time step <= 1 and 0 <= average fraction <= 1")


@dataclass(frozen=True)
class EnergyBarriers:
    """Normal kinetic energy thresholds on the frozen mean profile.

    height_potential_v is relative to the far wind. wall_relative_v is
    the wall minus the local voltage. Each threshold includes only the
    extrema between the indicated endpoints. These are electrostatic
    diagnostics. Energy need not be conserved in a time-varying sheath.
    """

    height_potential_v: float
    wall_relative_v: float
    wall_to_height_ev: float
    height_to_wall_ev: float
    height_to_wind_ev: float
    wind_to_height_ev: float


@dataclass(frozen=True)
class KineticEnergyBudget:
    """Normal kinetic energy per unit area, integrated from t=0 to end_time_s.

    Net inflow counts entry minus exit at both boundaries. Positive work
    accelerates this population. A positive residual is numerical heating.
    """

    change_j_m2: float
    net_inflow_j_m2: float
    electric_work_j_m2: float

    @property
    def residual_j_m2(self):
        return self.change_j_m2 - self.net_inflow_j_m2 - self.electric_work_j_m2


@dataclass(frozen=True)
class ConnectionSolution:
    """Finite-time averages. Positive velocities, fluxes and currents point out.

    z_m gives faces including the wall and the distant 0 V reference.
    Potential, field, number fluxes and currents live on faces. The two
    temporal standard deviations refer to the local potential relative
    to the wind and to the wall minus the local potential, respectively.
    Densities and reduced distributions live in cells. electron_vdf_s_m4[i, j]
    is per m/s at electron_velocity_mps[j] in cell i. Kinetic ions have
    their own grid. The two ion velocity arrays are None for fluid ions.
    The net electron flux at the wall includes the prescribed emission.
    With track_emission the two emitted_electron arrays isolate the part
    originating at the wall, including particles on their way back. Subtract
    from the corresponding totals to obtain the wind contribution. The
    flux is signed, using the same face transfers as charge continuity.
    Without that option both arrays are None.
    The surface charge per area is EPS0 * electric_field_v_m[0].
    The energy diagnostics cover the full time interval regardless of
    averaging. field_energy_j_m2 is the final electrostatic energy.
    emission_energy_j_m2 counts all injection before any returns and is
    already included in electron_energy.net_inflow_j_m2. The isothermal
    fluid has no kinetic distribution and gives ion_energy=None.
    """

    plasma_frequency_rad_s: float
    thermal_speed_mps: float
    debye_length_m: float
    mean_time_s: float
    end_time_s: float
    z_m: np.ndarray
    potential_v: np.ndarray
    potential_std_v: np.ndarray
    wall_relative_std_v: np.ndarray
    electric_field_v_m: np.ndarray
    electron_flux_m2_s: np.ndarray
    ion_flux_m2_s: np.ndarray
    current_a_m2: np.ndarray
    displacement_current_a_m2: np.ndarray
    electron_velocity_mps: np.ndarray
    electron_vdf_s_m4: np.ndarray
    ion_velocity_mps: np.ndarray | None
    ion_vdf_s_m4: np.ndarray | None
    electron_density_m3: np.ndarray
    ion_density_m3: np.ndarray
    emitted_electron_vdf_s_m4: np.ndarray | None
    emitted_electron_flux_m2_s: np.ndarray | None
    electron_energy: KineticEnergyBudget
    ion_energy: KineticEnergyBudget | None
    field_energy_j_m2: float
    emission_energy_j_m2: float

    @property
    def wall_potential_v(self):
        return float(self.potential_v[0])

    @property
    def minimum_potential_v(self):
        """Minimum of the mean profile, including both endpoints."""
        return float(self.potential_v.min())

    @property
    def minimum_height_m(self):
        return float(self.z_m[self.potential_v.argmin()])

    def barriers_at(self, height_m: float, charge_number: int) -> EnergyBarriers:
        """Normal thresholds in eV for charge q/e (electron -1, proton +1).

        Interpolate potential linearly between faces. Use the maximum
        potential energy along each path, including its endpoints.
        """
        if not 0 <= height_m <= self.z_m[-1]:
            raise ValueError("height_m must be in the solved column")
        if not isinstance(charge_number, Integral) or isinstance(charge_number, bool) or charge_number == 0:
            raise ValueError("charge_number must be a nonzero signed integer")
        charge = float(charge_number)
        local = float(np.interp(height_m, self.z_m, self.potential_v))
        k = int(np.searchsorted(self.z_m, height_m))
        extreme = np.max if charge > 0 else np.min
        here = charge * local
        inner = charge * float(extreme(self.potential_v[:k], initial=local))
        outer = charge * float(extreme(self.potential_v[k:], initial=local))
        return EnergyBarriers(
            height_potential_v=local, wall_relative_v=self.wall_potential_v - local,
            wall_to_height_ev=inner - charge*self.wall_potential_v, height_to_wall_ev=inner - here,
            height_to_wind_ev=outer - here, wind_to_height_ev=outer,
        )


def _work(dx, mid, transfer):
    """Integrate the product of two linear interpolants between faces."""
    return dx @ ((2*mid[:-1] + mid[1:])*transfer[:-1] + (mid[:-1] + 2*mid[1:])*transfer[1:]) / 6


def _budget(stream, f, velocity, mass, half_kick, work, unit):
    # Velocity lags the final charge by half a step. Apply the exact
    # translation to the second moment without remapping the distribution.
    v2 = velocity**2
    delta = ((f - stream.wind) @ v2 + 2*half_kick*(f @ velocity)
             + half_kick**2*f.sum(axis=1))
    scale = .5 * mass * unit
    return KineticEnergyBudget(float(scale * (stream.dx[:, 0] @ delta)),
                               float(scale * (v2 @ stream.net_inflow)), float(unit * work))


def _maxwellian(velocity, u, sigma):
    """Unit density, correcting the quadrature error in the first moment."""
    w = np.exp(-0.5 * ((velocity - u) / sigma)**2)
    w /= w.sum()
    mean = w @ velocity
    variance = w @ (velocity - mean)**2
    return w * (1 + (u - mean) * (velocity - mean) / variance)


def _velocity_grid(reservoir, emission, nv, temperature, v0):
    """Discretize the physical distributions with their zeroth/first moments."""
    n0 = reservoir.ion_density_m3
    components = [(c.density_m3 / n0, -c.drift_mps / v0, math.sqrt(c.temperature_ev / temperature))
                  for c in reservoir.electrons]
    vmax = max(abs(u) + 8.5 * sigma for _, u, sigma in components)
    narrowest = min(sigma for _, _, sigma in components)
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)):
        raise ValueError("connection requires Maxwellian or binned emission")
    flux = emission.flux_above(0.) / (n0 * v0)
    if flux > 0:
        if isinstance(emission, MaxwellianEmission):
            sigma = math.sqrt(emission.temperature_ev / temperature)
            vmax = max(vmax, 8.5 * sigma)
            narrowest = min(narrowest, sigma)
        else:
            last = max(i for i, value in enumerate(emission.bin_flux_m2_s) if value > 0)
            vmax = max(vmax, math.sqrt(2 * emission.energy_edges_ev[last + 1] / temperature + 16))
    dv = 2 * vmax / nv
    if dv > narrowest / 3:
        raise ValueError("increase velocity_cells to resolve the coldest Maxwellian")
    velocity = (np.arange(nv) - (nv - 1) / 2) * dv
    wind = np.zeros(nv)
    for fraction, u, sigma in components:
        wind += fraction * _maxwellian(velocity, u, sigma)

    emitted = np.zeros(nv)
    if flux > 0:
        energies = 0.5 * temperature * (np.arange(nv // 2 + 1) * dv)**2
        tails = np.array([emission.flux_above(e) / (n0 * v0) for e in energies])
        emitted[nv // 2:] = np.maximum(-np.diff(tails), 0) / velocity[nv // 2:]
        emitted *= flux / (velocity @ emitted)
    return velocity, dv, vmax, wind, emitted


def _faces(options, extent):
    h = options.wall_step_debye
    n = math.ceil(4 / h)
    max_faces = np.iinfo(np.int32).max // options.velocity_cells
    if n + 1 + (extent - n * h) / options.outer_step_debye >= max_faces:
        raise ValueError("the requested age or resolution exceeds the grid index range")
    faces = list(h * np.arange(n + 1))
    while faces[-1] < extent:
        if len(faces) + 1 >= max_faces:
            raise ValueError("the requested age or resolution exceeds the grid index range")
        h = min(options.outer_step_debye, h * options.grid_growth)
        faces.append(faces[-1] + h)
    return np.array(faces)


def solve_connection(reservoir: FixedReservoir | KineticWind, emission: MaxwellianEmission | BinnedEmission, *,
                     end_omega_pe_t: float, options: ConnectionOptions = ConnectionOptions()) -> ConnectionSolution:
    """Evolve 1D Vlasov electrons and either kinetic or fluid ions.

    end_omega_pe_t is the time since the onset of absorption and emission
    in inverse electron plasma frequencies. KineticWind evolves both
    distributions. FixedReservoir uses a supersonic isothermal ion fluid
    and must already be neutral and current free. A solution makes no
    assertion of stationarity, stability, or a particular number of extrema.
    """
    if not math.isfinite(end_omega_pe_t) or end_omega_pe_t <= 0:
        raise ValueError("end_omega_pe_t must be finite and positive")
    kinetic = isinstance(reservoir, KineticWind)
    if not kinetic:
        _check_connection_wind(reservoir)
    temperature = max(reservoir.electrons, key=lambda c: c.density_m3).temperature_ev
    n0, me = reservoir.ion_density_m3, reservoir.electron_mass_kg
    omega = math.sqrt(n0 * QE**2 / (EPS0 * me))
    v0 = math.sqrt(QE * temperature / me)
    length = v0 / omega
    mu = reservoir.ion_mass_kg / me
    inlet = reservoir.ion_speed_mps / v0
    limit = options.max_step_omega_pe_t
    if not kinetic:
        sound2 = reservoir.ion_pressure_ev / (temperature * mu)
        # At the shortest wavelength the second-order upwind stencil has
        # eigenvalue -4*speed/dx. RK2 requires a Courant number below 1/2.
        limit = min(limit, 0.45 * options.wall_step_debye / (inlet + math.sqrt(sound2)))
    if (end_omega_pe_t / limit >= np.iinfo(np.int32).max
            or 4 / options.wall_step_debye + 1 >= np.iinfo(np.int32).max // options.velocity_cells):
        raise ValueError("the requested age or resolution exceeds the grid index range")
    v, dv, vmax, wind, emitted = _velocity_grid(reservoir, emission, options.velocity_cells, temperature, v0)
    if kinetic:
        sigma = math.sqrt(reservoir.ion_temperature_ev / (temperature * mu))
        # Keep 8.5 thermal widths and allow acceleration through at least
        # 8 T_ref beyond the 6-sigma tail even for a cold incident beam.
        imax = max(abs(inlet) + 8.5 * sigma, math.sqrt((abs(inlet) + 6 * sigma)**2 + 16 / mu))
        vmax = max(vmax, imax)
        di = 2 * imax / options.velocity_cells
        if di > sigma / 3:
            raise ValueError("increase velocity_cells to resolve the ion Maxwellian")
        vi = (np.arange(v.size) - (v.size - 1) / 2) * di
        ion_wind = _maxwellian(vi, -inlet, sigma)
    steps = math.ceil(end_omega_pe_t / limit)
    window = max(1, math.ceil(steps * options.average_fraction))
    dt = end_omega_pe_t / steps
    z = _faces(options, 4 + end_omega_pe_t * vmax)
    dx = np.diff(z)
    stream = Streaming(z, v, dt, wind, emitted)
    f = np.broadcast_to(wind, (len(dx), len(v))).copy()
    wall = None
    if options.track_emission:
        wall = np.zeros_like(f)
        wall_vdf = np.zeros_like(f)
        wall_flux = np.zeros_like(z)
        inventory = 0.
    ni = np.ones_like(dx)
    if kinetic:
        ion_transport = Streaming(z, vi, dt, ion_wind, np.zeros_like(ion_wind))
        fi = np.broadcast_to(ion_wind, f.shape).copy()
        ion_vdf = np.zeros_like(fi)
        ion_overflow = 0.
    else:
        momentum = -inlet * ni
    field = np.zeros_like(z)

    # Leapfrog. Charge and field at integer times, velocity at half times.
    # The initial half kick vanishes since E(t=0) = 0.
    phi, phi2, relative2, electric, electron, ion, displacement = np.zeros((7, len(z)))
    vdf, ions = np.zeros_like(f), np.zeros_like(ni)
    norm = overflow = electron_work = ion_work = 0.
    for step in range(steps):
        center = 0.5 * (field[:-1] + field[1:])
        overflow += accelerate(f, -dt * center / dv, wall)
        if overflow > 1.e-7:
            raise ArithmeticError("Electron transport reached the velocity cutoff")
        if wall is None:
            moved, transfer = stream.advance(f)
        else:
            moved, transfer, wall1, net = stream.advance(f, wall)
            inventory += net[0] - net[-1]
        if kinetic:
            ion_overflow += accelerate(fi, dt * center / (mu * di))
            if ion_overflow > 1.e-7:
                raise ArithmeticError("Ion transport reached the velocity cutoff")
            fi1, ion_transfer = ion_transport.advance(fi)
            ni1, ji = fi1.sum(axis=1), ion_transfer / dt
        else:
            momentum += dt * ni * center / mu
            ni1, momentum, ji = ion_stream(ni, momentum, dx, dt, inlet, sound2)
        # Ampere's law with zero external current, also at the floating
        # surface. Use the same transfers as in the two continuity laws.
        field1 = field + (transfer - dt * ji)
        mid = 0.5 * (field + field1)
        electron_work -= _work(dx, mid, transfer)
        if kinetic:
            ion_work += _work(dx, mid, ion_transfer)
        if step >= steps - window:
            w = math.sin(math.pi * (step + 0.5 - steps + window) / window)**2
            drop = 0.5 * dx * (mid[1:] + mid[:-1])
            # Weighted running variance. Keep the covariance of the local
            # voltage with the wall when they oscillate together.
            delta = np.r_[np.cumsum(drop[::-1])[::-1], 0.] - phi
            factor = norm * w / (norm + w)
            phi2 += factor * delta**2
            relative2 += factor * (delta[0] - delta)**2
            norm += w
            phi += (w / norm) * delta
            electric += w * mid
            electron += w * transfer / dt
            ion += w * ji
            displacement += w * (field1 - field) / dt
            ions += 0.5 * w * (ni + ni1)
            vdf += 0.5 * w * (f + moved)
            if wall is not None:
                wall_vdf += 0.5 * w * (wall + wall1)
                wall_flux += w * net / dt
            if kinetic:
                ion_vdf += 0.5 * w * (fi + fi1)
        if kinetic:
            fi = fi1
        if wall is not None:
            wall = wall1
        field, ni, f = field1, ni1, moved

    vdf /= norm
    ions /= norm
    electric /= norm
    ne = vdf.sum(axis=1)
    gauss = np.diff(electric) / dx - (ions - ne)
    if not (np.max(np.abs(gauss)) < 1.e-7 and abs(field[-1]) < 1.e-7 and np.all(ni >= 0)):
        raise ArithmeticError("Charge balance or unperturbed far boundary lost")
    if wall is not None:
        if not abs(dx @ wall.sum(axis=1) - inventory) < 1.e-7 * max(1., abs(inventory)):
            raise ArithmeticError("Emitted electron balance lost")
        wall_vdf /= norm
    flux_unit = n0 * v0
    energy_unit = n0 * QE * temperature * length
    half = .25 * dt * (field[:-1] + field[1:])
    field_energy = dx @ (field[:-1]**2 + field[:-1]*field[1:] + field[1:]**2) / 6
    return ConnectionSolution(
        plasma_frequency_rad_s=omega, thermal_speed_mps=v0, debye_length_m=length,
        mean_time_s=dt * (steps - 0.5 * window) / omega, end_time_s=end_omega_pe_t / omega,
        z_m=z * length, potential_v=temperature * phi,
        potential_std_v=temperature * np.sqrt(phi2 / norm),
        wall_relative_std_v=temperature * np.sqrt(relative2 / norm),
        electric_field_v_m=electric * (temperature / length),
        electron_flux_m2_s=electron * (flux_unit / norm), ion_flux_m2_s=ion * (flux_unit / norm),
        current_a_m2=(ion - electron) * (QE * flux_unit / norm),
        displacement_current_a_m2=displacement * (QE * flux_unit / norm),
        electron_velocity_mps=v * v0, electron_vdf_s_m4=vdf * (n0 / (dv * v0)),
        ion_velocity_mps=vi * v0 if kinetic else None,
        ion_vdf_s_m4=ion_vdf * (n0 / (norm * di * v0)) if kinetic else None,
        electron_density_m3=ne * n0, ion_density_m3=ions * n0,
        emitted_electron_vdf_s_m4=wall_vdf * (n0 / (dv * v0)) if wall is not None else None,
        emitted_electron_flux_m2_s=wall_flux * (flux_unit / norm) if wall is not None else None,
        electron_energy=_budget(stream, f, v, 1., -half, electron_work, energy_unit),
        ion_energy=(_budget(ion_transport, fi, vi, mu, half / mu, ion_work, energy_unit)
                    if kinetic else None),
        field_energy_j_m2=float(energy_unit * field_energy),
        emission_energy_j_m2=float(.5 * energy_unit * end_omega_pe_t * (v**3 @ emitted)),
    )
