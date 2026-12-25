"""Sheath models above an electron-emitting surface in a flowing plasma.

Four model families share the input types:

* the cross-flow model (default): a steady sheath over a sunlit sphere or disk, connected to
  the solar wind through a magnetized exterior whose flow across the field carries the
  disturbance off the sunlit face;
* the rarefaction model: a negative wall that the ions approach slower than sound or recede
  from (low sun, night side), fed through an ion rarefaction wave;
* the fixed-reservoir model: the far electron distribution is held fixed, closed by a
  finite column or a quasineutral outer region with electron replacement;
* the Zhao model: the background normalization is solved for a semi-infinite sheath.

An optional field-line model follows one transverse field line past a circle and
into the wake. It has its own input and reports unresolved surface contacts.
Other tools check steady assumptions (necessary conditions, a time-dependent
plane) and handle oblique fields and three-dimensional geometry.

The names of the cross-flow model up to version 0.6 (``solve_steady_sphere``,
``SteadySheath``, ``STEADY_DEFAULT_RADIUS_M`` and so on) still resolve to the current
objects with a ``DeprecationWarning`` and will be removed in a later release.
"""

# Inputs shared by the fixed-reservoir and cross-flow models.
from .branch import (
    BinnedEmission, EmissionSpectrum, FixedReservoir, KappaElectrons, KineticWind, MaxwellianElectrons,
    MaxwellianEmission, lambertian_emission,
)

# Cross-flow model (default).
from .projected import (
    CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_SOLAR_COSINE, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
    ExteriorPlane, ProjectionWeights, CrossflowProfile, CrossflowSheath,
    disk_projection_weights, solve_crossflow_disk, solve_crossflow_sphere, sphere_projection_weights,
)
from .valley import CrossflowSecondaries, InnerLayer, WallReflection, similarity_drop_lower_bound, solve_crossflow_layer
from .steady_exterior import CrossflowExterior, solve_crossflow_exterior, solve_crossflow_exteriors
from .frozen import CrossflowWallState, edge_inward_table, solve_crossflow_at_wall

# Negative wall fed by an ion rarefaction wave (low sun and the night side).
from .rarefaction import (
    RarefactionProfile, RarefactionSecondaries, RarefactionSheath, RarefactionWind, solve_rarefaction_at_wall,
    solve_rarefaction_sheath,
)

from .wake import (
    ArrivalEvolution, evolve_arrival_wake,
    ArrivalWake, KineticLine, WakeBeamModes, WakeBeamVlasov, WakeIonFans, WakeResponse, WakeTrace,
    solve_arrival_wake, solve_kinetic_line, solve_wake_beam_modes, solve_wake_beam_vlasov,
    solve_wake_response, trace_wake_electrons, wake_continuity_flux, wake_ion_fans,
)
from .field_line import (
    FieldLineBoundaryConditions, FieldLineContact, FieldLineFan, FieldLineHistory, FieldLineIonStream,
    FieldLineProfile, FieldLineSlice, FieldLineWind, MagneticMirror, SurfaceShadow, evaluate_field_line_boundary,
    evaluate_field_line_wake_boundary, prepare_field_line, solve_field_line_contact, solve_field_line_contacts,
)
from .diurnal import (
    DiurnalBoundary, DiurnalExterior, DiurnalSheath, DiurnalWind, solve_diurnal_cycle, solve_diurnal_sheath,
)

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
    # Cross-flow model
    "CROSSFLOW_DEFAULT_RADIUS_M", "CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS", "CROSSFLOW_DEFAULT_SOLAR_COSINE",
    "solve_crossflow_layer", "InnerLayer", "CrossflowSecondaries", "WallReflection",
    "solve_crossflow_sphere", "solve_crossflow_disk", "CrossflowSheath", "CrossflowProfile", "ExteriorPlane",
    "solve_crossflow_exterior", "solve_crossflow_exteriors", "CrossflowExterior",
    "ProjectionWeights", "disk_projection_weights", "sphere_projection_weights",
    "solve_crossflow_at_wall", "CrossflowWallState", "edge_inward_table",
    "similarity_drop_lower_bound",
    # Negative wall fed by an ion rarefaction wave
    "RarefactionWind", "RarefactionSecondaries", "solve_rarefaction_sheath", "solve_rarefaction_at_wall",
    "RarefactionSheath",
    "RarefactionProfile",
    "WakeBeamModes", "WakeBeamVlasov", "solve_wake_beam_modes", "solve_wake_beam_vlasov", "wake_continuity_flux",
    "ArrivalEvolution", "evolve_arrival_wake",
    "ArrivalWake", "solve_arrival_wake", "WakeTrace", "trace_wake_electrons",
    "KineticLine", "WakeResponse", "WakeIonFans", "solve_kinetic_line", "solve_wake_response", "wake_ion_fans",
    "FieldLineBoundaryConditions", "FieldLineContact", "FieldLineFan", "FieldLineHistory", "FieldLineIonStream",
    "FieldLineProfile", "FieldLineSlice", "FieldLineWind", "MagneticMirror", "SurfaceShadow",
    "evaluate_field_line_boundary", "evaluate_field_line_wake_boundary",
    "prepare_field_line", "solve_field_line_contact", "solve_field_line_contacts",
    "DiurnalBoundary", "DiurnalExterior", "DiurnalSheath", "DiurnalWind", "solve_diurnal_cycle", "solve_diurnal_sheath",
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

# Names of the cross-flow model up to version 0.6, kept with a warning until a later release.
_DEPRECATED = {
    "solve_steady_layer": "solve_crossflow_layer",
    "solve_steady_sphere": "solve_crossflow_sphere",
    "solve_steady_disk": "solve_crossflow_disk",
    "solve_steady_exterior": "solve_crossflow_exterior",
    "solve_steady_at_wall": "solve_crossflow_at_wall",
    "SteadySheath": "CrossflowSheath",
    "SteadyProfile": "CrossflowProfile",
    "SteadyExterior": "CrossflowExterior",
    "SteadyWallState": "CrossflowWallState",
    "STEADY_DEFAULT_RADIUS_M": "CROSSFLOW_DEFAULT_RADIUS_M",
    "STEADY_DEFAULT_TRANSVERSE_SPEED_MPS": "CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS",
    "STEADY_DEFAULT_SOLAR_COSINE": "CROSSFLOW_DEFAULT_SOLAR_COSINE",
}


def __getattr__(name):
    current = _DEPRECATED.get(name)
    if current is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import warnings
    warnings.warn(f"sheath_model.{name} is deprecated; use sheath_model.{current}", DeprecationWarning, stacklevel=2)
    return globals()[current]
