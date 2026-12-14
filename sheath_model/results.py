"""Physical solutions retain their immutable physical conditions."""
from dataclasses import dataclass, field
import math
import numpy as np
from ._constants import QE
from .params import FixedEntryParams, ZhaoParams
from .search import SearchDiagnostics


@dataclass(frozen=True)
class ProfileOptions:
    """Dimensionless sampling controls, using inputs.length_scale_m."""
    zmax_hat: float = 80.
    n_profile_grid: int = 600
    n_type_a_grid: int = 8000
    profile_phi_tol_hat: float = 1e-3
    type_a_phi_m_eps_hat: float = 1e-5
    upstream_band_margin: float = .05

    def __post_init__(self):
        if not math.isfinite(self.upstream_band_margin) or not 0 < self.upstream_band_margin < 1:
            raise ValueError('upstream_band_margin must be finite and in (0, 1)')
        for name in ('zmax_hat', 'profile_phi_tol_hat', 'type_a_phi_m_eps_hat'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('n_profile_grid', 'n_type_a_grid'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 32:
                raise ValueError(f'{name} must be an integer >= 32')


@dataclass(frozen=True)
class DensityResult:
    ion_m3: object
    electron_free_m3: object
    electron_reflected_m3: object
    emitted_free_m3: object
    emitted_captured_m3: object

    @property
    def charge_c_m3(self):
        return QE*(self.ion_m3-self.electron_free_m3-self.electron_reflected_m3
                   -self.emitted_free_m3-self.emitted_captured_m3)


@dataclass(frozen=True)
class EquilibriumResult:
    """Admissible J=0 root; electron density is Maxwellian normalization.

    Diagnostics describe a finite search, not stability or completeness.
    """
    inputs: FixedEntryParams | ZhaoParams
    branch: str
    surface_potential_v: float
    minimum_potential_v: float
    ambient_electron_density_m3: float
    residual_norm: float
    diagnostics: SearchDiagnostics = field(compare=False)
    # Potential width next to upstream where E^2<0 [V]; nonzero only for drifting A/C roots accepted by
    # upstream_band_tolerance or upstream_field_floor_v_m.
    upstream_negative_band_v: float = 0.
    # Field deficit sqrt(-min E^2) inside that band [V/m]; the external field the upstream plasma must supply.
    upstream_field_deficit_v_m: float = 0.

    def __post_init__(self):
        if self.branch not in {'A', 'B', 'C'}:
            raise ValueError('branch must be A, B, or C')
        if not isinstance(self.inputs, (FixedEntryParams, ZhaoParams)):
            raise TypeError('inputs must be FixedEntryParams or ZhaoParams')
        if not all(math.isfinite(value) for value in
                   (self.surface_potential_v, self.minimum_potential_v,
                    self.ambient_electron_density_m3, self.residual_norm)):
            raise ValueError('solution quantities must be finite')
        if self.ambient_electron_density_m3 <= 0 or self.residual_norm < 0:
            raise ValueError('density must be positive and residual nonnegative')
        if not math.isfinite(self.upstream_negative_band_v) or self.upstream_negative_band_v < 0:
            raise ValueError('upstream negative band must be finite and nonnegative')
        if not math.isfinite(self.upstream_field_deficit_v_m) or self.upstream_field_deficit_v_m < 0:
            raise ValueError('upstream field deficit must be finite and nonnegative')
        if (self.branch == 'A' and self.minimum_potential_v >= min(self.surface_potential_v, 0.)) or (
                self.branch == 'B' and (self.surface_potential_v <= 0 or self.minimum_potential_v != 0.)) or (
                self.branch == 'C' and (self.surface_potential_v >= 0 or self.minimum_potential_v != self.surface_potential_v)):
            raise ValueError('potentials are inconsistent with the branch')

    def density(self, potential_v, *, side='upper'):
        """Local densities [m^-3]; side selects lower/upper for A."""
        from ._zhao_native import density
        return density(self, potential_v, side)


@dataclass(frozen=True)
class CandidateSet:
    candidates: tuple[EquilibriumResult, ...]
    diagnostics: SearchDiagnostics


@dataclass(frozen=True)
class SheathProfile:
    """Profile arrays and local orbit diagnostics; positions default to metres."""
    equilibrium: EquilibriumResult
    z_m: np.ndarray = field(repr=False, compare=False)
    potential_v: np.ndarray = field(repr=False, compare=False)
    electric_field_v_m: np.ndarray = field(repr=False, compare=False)
    turning_height_m: float
    density: DensityResult = field(repr=False, compare=False)
    z_hat: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, 'z_hat', self.z_m/self.equilibrium.inputs.length_scale_m)
        for value in (self.z_m, self.z_hat, self.potential_v, self.electric_field_v_m, *vars(self.density).values()):
            value.flags.writeable = False

    def sample(self, z, *, unit='m'):
        from ._profile import sample
        return sample(self, z, unit)

    def fluxes(self, z, *, unit='m'):
        from ._profile import sample
        return sample(self, z, unit, fluxes=True)

    def vdf(self, z, *, species='all', unit='m', n_v=4001, n_sigma=6., ion_sigma_frac=.03):
        if species not in {'swi', 'swe', 'phe', 'all'}:
            raise ValueError('species must be swi, swe, phe, or all')
        if not isinstance(n_v, int) or isinstance(n_v, bool) or n_v < 201:
            raise ValueError('n_v must be an integer >= 201')
        if not math.isfinite(n_sigma) or n_sigma <= 0:
            raise ValueError('n_sigma must be finite and positive')
        from ._profile import vdf
        return vdf(self, z, unit, species, n_v, n_sigma, ion_sigma_frac)
