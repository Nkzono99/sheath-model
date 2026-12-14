"""Sheath models above an electron-emitting surface in a flowing plasma.

Three model families share the input types:

* the steady connected model (default): a steady sheath over a sunlit sphere or disk,
  connected to the solar wind through a magnetized exterior with transverse flow;
* the fixed-reservoir model: the far electron distribution is held fixed, closed by a
  finite column or a quasineutral outer region with electron replacement;
* the Zhao model: the background normalization is solved for a semi-infinite sheath.

The remaining tools check the steady assumptions (necessary conditions, a time-dependent
plane) and handle oblique fields and three-dimensional geometry.
"""

# Inputs shared by the fixed-reservoir and steady connected models.
from .branch import (
    BinnedEmission, EmissionSpectrum, FixedReservoir, KappaElectrons, KineticWind, MaxwellianElectrons,
    MaxwellianEmission, lambertian_emission,
)

# Steady connected model (default).
from .projected import (
    STEADY_DEFAULT_RADIUS_M, STEADY_DEFAULT_SOLAR_COSINE, STEADY_DEFAULT_TRANSVERSE_SPEED_MPS,
    ExteriorPlane, ProjectionWeights, SteadyProfile, SteadySheath,
    disk_projection_weights, solve_steady_disk, solve_steady_sphere, sphere_projection_weights,
)
from .valley import InnerLayer, similarity_drop_lower_bound, solve_steady_layer
from .steady_exterior import SteadyExterior, solve_steady_exterior
from .frozen import SteadyWallState, edge_inward_table, solve_steady_at_wall

# Fixed-reservoir model.
from .branch import BranchCriterion, classify_branch, turning_field_difference
from .finite_column import FiniteColumnSolution, solve_finite_column
from .presheath import OuterWellSeed, PresheathSolution, replacement_targets, solve_presheath

# Zhao model.
from .params import FixedEntryParams, ZhaoParams
from .solver import SheathSolver
from .results import EquilibriumResult, CandidateSet, ProfileOptions, SheathProfile, DensityResult
from .search import SearchOptions, SearchDiagnostics, SearchFailure
from .atlas import EquilibriumAtlas, AtlasOptions, AtlasPoint
from .continuation import ContinuationOptions

# Checks of the steady assumptions: necessary conditions of a steady plane and a time-dependent plane.
from .steady import (
    InflowBalance, IonReflectionBound, SteadyOutflow, steady_density_lower_bound, steady_inflow_balance,
    steady_ion_reflection_bound, steady_outflow_above, valley_density_upper_bound,
)
from .connection import ConnectionOptions, ConnectionSolution, EnergyBarriers, KineticEnergyBudget, solve_connection

# Oblique fields and three-dimensional geometry.
from .magnetized import (
    GyrotropicElectrons, GyrotropicWind, LambertianSpectrum, MagnetizedOptions, MagnetizedSolution,
    ReturnResponse, solve_magnetized_connection,
)
from .momentum import ColumnVoltage, reconstruct_column_voltage
from .geometry import (
    BallisticSource, ElectronCrossing, ElectronProjection, MagneticConnection, SheathTransit,
    trace_electron_orbit, trace_magnetic_connection,
)
from .gyro import GyroEscape, maxwellian_gyro_escape
from .exterior import ExteriorFlight, PlanarExterior
from .spherical import SphericalResponse, linear_spherical_response
from .modes import ModeField, planar_charge_mode, spherical_charge_mode

# Shared helpers.
from ._ions import ion_density_ratio, ion_critical_potential

__all__ = [
    # Inputs
    "FixedReservoir", "MaxwellianElectrons", "KappaElectrons", "KineticWind",
    "EmissionSpectrum", "MaxwellianEmission", "BinnedEmission", "lambertian_emission",
    # Steady connected model
    "STEADY_DEFAULT_RADIUS_M", "STEADY_DEFAULT_TRANSVERSE_SPEED_MPS", "STEADY_DEFAULT_SOLAR_COSINE",
    "solve_steady_layer", "InnerLayer",
    "solve_steady_sphere", "solve_steady_disk", "SteadySheath", "SteadyProfile", "ExteriorPlane",
    "solve_steady_exterior", "SteadyExterior",
    "ProjectionWeights", "disk_projection_weights", "sphere_projection_weights",
    "solve_steady_at_wall", "SteadyWallState", "edge_inward_table",
    "similarity_drop_lower_bound",
    # Fixed-reservoir model
    "BranchCriterion", "classify_branch", "turning_field_difference",
    "FiniteColumnSolution", "solve_finite_column",
    "OuterWellSeed", "PresheathSolution", "replacement_targets", "solve_presheath",
    # Zhao model
    "FixedEntryParams", "ZhaoParams", "SheathSolver", "EquilibriumResult", "CandidateSet",
    "ProfileOptions", "SheathProfile", "DensityResult",
    "SearchOptions", "SearchDiagnostics", "SearchFailure",
    "EquilibriumAtlas", "AtlasOptions", "AtlasPoint", "ContinuationOptions",
    # Checks of the steady assumptions
    "SteadyOutflow", "steady_outflow_above", "InflowBalance", "steady_inflow_balance",
    "steady_density_lower_bound", "IonReflectionBound", "steady_ion_reflection_bound",
    "valley_density_upper_bound",
    "ConnectionOptions", "ConnectionSolution", "EnergyBarriers", "KineticEnergyBudget", "solve_connection",
    # Oblique fields and three-dimensional geometry
    "GyrotropicElectrons", "GyrotropicWind", "LambertianSpectrum",
    "MagnetizedOptions", "MagnetizedSolution", "ReturnResponse", "solve_magnetized_connection",
    "ColumnVoltage", "reconstruct_column_voltage",
    "BallisticSource", "ElectronCrossing", "ElectronProjection", "MagneticConnection", "SheathTransit",
    "trace_electron_orbit", "trace_magnetic_connection",
    "GyroEscape", "maxwellian_gyro_escape",
    "ExteriorFlight", "PlanarExterior",
    "SphericalResponse", "linear_spherical_response",
    "ModeField", "planar_charge_mode", "spherical_charge_mode",
    # Shared helpers
    "ion_density_ratio", "ion_critical_potential",
]
