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

from . import _transient_native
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
        return EnergyBarriers(*_transient_native.barriers(self.z_m, self.potential_v, height_m, charge_number))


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
    if not isinstance(emission, (MaxwellianEmission, BinnedEmission)):
        raise ValueError("connection requires Maxwellian or binned emission")
    data = _transient_native.connection(reservoir, emission, kinetic, end_omega_pe_t, options)
    data["electron_energy"] = KineticEnergyBudget(*data["electron_energy"].tolist())
    data["ion_energy"] = KineticEnergyBudget(*data["ion_energy"].tolist()) if kinetic else None
    field, injected = data.pop("energies").tolist()
    return ConnectionSolution(*data.pop("scales").tolist(), field_energy_j_m2=field,
                              emission_energy_j_m2=injected, **data)
