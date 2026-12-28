"""A one-dimensional steady sheath with transverse transport over a finite body.

The nonlinear Debye layer is matched to a magnetized exterior: its linear
kinetic response, or the planar solution that depends on height over elapsed
time. In the reduced column, each outgoing mode is weighted
by its remaining flux across the illuminated surface lifted along the field.
For a disk this gives the projected area average. A spherical cap has a
different projected area for each propagation direction. The result there
is an effective column, not the potential along an individual field line.
"""

from dataclasses import dataclass, field
import math

import numpy as np

from . import _native
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission
from .steady_exterior import CrossflowExterior, _exterior
from .valley import CrossflowSecondaries, InnerLayer, WallReflection, _layer

#: Defaults of the steady geometry: the lunar radius [m], and a 468 km/s solar wind from the Sun at 45
#: degrees to the field (a typical Parker angle at 1 au). Its E cross B drift is 468 km/s sin 45 [m/s], and
#: the point whose normal is along the field sees the Sun 45 degrees from the zenith (cosine).
CROSSFLOW_DEFAULT_RADIUS_M = 1737.4e3
CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS = 468e3 * math.sqrt(.5)
CROSSFLOW_DEFAULT_SOLAR_COSINE = math.sqrt(.5)


@dataclass(frozen=True)
class CrossflowProfile:
    """Wall-based composite column on the supplied z grid.

    Electric field is positive outward. Cell averages (length len(z_m)-1)
    use the one-dimensional Gauss law between adjacent faces. They describe
    the charge required by the reduced field. Transverse derivatives in
    the original three-dimensional Poisson equation are not recovered.
    """

    z_m: np.ndarray
    potential_v: np.ndarray
    electric_field_v_m: np.ndarray
    cell_charge_c_m3: np.ndarray
    cell_electron_density_m3: np.ndarray


@dataclass(frozen=True)
class ExteriorPlane:
    """Reduced exterior at a distance measured from the asymptotic sheath edge.

    Values of the reduced electron VDF on each half axis use the speed
    quadratures of the layer (inward) and the exterior (outward). The
    mismatch is half the integrated absolute difference from the wind
    divided by n0. Field and potential exclude the convection field.
    """

    potential_v: float
    field_v_m: float
    inward_vdf_s_m4: np.ndarray
    outward_vdf_s_m4: np.ndarray
    mismatch_fraction: float


@dataclass(frozen=True)
class CrossflowSheath:
    """Steady one-dimensional reduction, with both sides of the matching exposed.

    Use profile_at for the field and potential from the material wall
    to the wind. The layer and exterior_at return the two scale limits
    separately. They overlap in the quasineutral region. The edge is not
    a material interface at the last tabulated point of the layer.

    radius_m, transverse_speed_mps and solar_cosine repeat the geometry;
    solar_cosine is None for a disk.

    Positive outward speeds are also the phase speeds in the body frame.
    mode_voltage_v includes quadrature weights and is signed. mode_reach_m
    is the largest height still accessible to each projected mode.
    potential_integral_vm is the signed integral of the exterior potential
    from the edge to infinity [V m], excluding the Debye layer.

    field_bounds_v_m encloses the exterior field at all heights of the
    velocity quadrature. There F >= distribution_fraction_lower_bound * (P F_edge + (1-P) M),
    where M is the wind and P is the remaining fraction (zero for incoming
    speeds). A nonnegative bound suffices for positivity. Neither bound
    controls discretization, linearization or stability.

    With the nonlinear exterior the modes are the fronts of the planar
    profile in similarity (height over elapsed time), kept in similarity.
    The outward arrays are then empty, distribution_fraction_lower_bound is
    NaN and exterior_at is not available. similarity is None for the linear
    exterior.
    """

    radius_m: float
    transverse_speed_mps: float
    solar_cosine: float | None
    layer: InnerLayer
    similarity: CrossflowExterior | None
    outward_speed_mps: np.ndarray
    outward_weights_mps: np.ndarray
    outward_vdf_s_m4: np.ndarray
    mode_voltage_v: np.ndarray
    mode_reach_m: np.ndarray
    potential_integral_vm: float
    field_bounds_v_m: tuple[float, float]
    distribution_fraction_lower_bound: float
    _solution: _native.Projected = field(repr=False)

    def reproject(self, *, radius_m: float, transverse_speed_mps: float,
                  solar_cosine: float | None = None) -> "CrossflowSheath":
        """Project this nonlinear solution onto another disk or spherical cap.

        Omit solar_cosine for a disk or give its value in (0, 1] for a sphere.
        Returns an independent solution. The parallel wind and emission,
        including any correction for incidence, stay fixed. Solve again if
        changing the geometry also changes either of those inputs.
        """
        if solar_cosine is not None and not 0 < float(solar_cosine) <= 1:
            raise ValueError("require the cosine of a dayside solar zenith angle in (0, 1]")
        data, solution = self._solution.reproject(radius_m, transverse_speed_mps, solar_cosine)
        return _sheath(data, solution, radius_m, transverse_speed_mps, solar_cosine, "nonlinear")

    def profile_at(self, z_m) -> CrossflowProfile:
        """Evaluate the matched profile on increasing heights above the wall [m].

        Add the two expansions and subtract their common potential once.
        The inner barrier is the leading-order value in layer. Its minimum
        shifts slightly in the composite field. Accuracy requires the
        exterior voltage change across the inner layer to be small.
        """
        z = _native.vector(np.array(z_m, dtype=float, ndmin=1))
        if not len(z):
            raise ValueError("require at least one height")
        return CrossflowProfile(*self._solution.profile(z))

    def exterior_voltage_at(self, height_m: float) -> float:
        """Exterior potential [V] relative to the wind, measured from the sheath edge."""
        return self._solution.voltage(height_m)

    def exterior_at(self, height_m: float) -> ExteriorPlane:
        """Field, potential and velocity distribution of the exterior scale limit (linear exterior only)."""
        return ExteriorPlane(*self._solution.plane(height_m))


@dataclass(frozen=True)
class ProjectionWeights:
    """Apply the same response to any piecewise constant similarity profile.

    With n speed boundaries supply n+1 states in increasing similarity
    speed, from the sheath edge through to the undisturbed wind. The
    variable is height times transverse speed divided by distance from
    the upstream rim. It is not the velocity of an individual electron.

    mean @ values gives a projected value. field_per_m @ potential_v
    gives the outward electric field in V/m, i.e. minus the derivative
    with respect to height. A constant potential contributes no field.
    """

    mean: np.ndarray
    field_per_m: np.ndarray


def disk_projection_weights(speed_edges_mps, height_m: float, *, radius_m: float,
                            transverse_speed_mps: float) -> ProjectionWeights:
    """Disk average of a planar similarity solution, linear or nonlinear."""
    return ProjectionWeights(*_native.weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, None))


def sphere_projection_weights(speed_edges_mps, height_m: float, *, radius_m: float,
                              transverse_speed_mps: float, solar_cosine: float) -> ProjectionWeights:
    """Project similarity fronts across a sphere's illuminated cap.

    This uses the same incidence and flow geometry as solve_crossflow_sphere.
    Applying planar similarity profiles on the curved cap is an approximation.
    """
    if not 0 < solar_cosine <= 1:
        raise ValueError("require the cosine of a dayside solar zenith angle in (0, 1]")
    return ProjectionWeights(*_native.weights(speed_edges_mps, height_m, radius_m, transverse_speed_mps, solar_cosine))


def solve_crossflow_disk(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                         radius_m: float = CROSSFLOW_DEFAULT_RADIUS_M,
                         transverse_speed_mps: float = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                         exterior: str = "linear",
                         secondaries: CrossflowSecondaries | None = None,
                         reflection: WallReflection | None = None) -> CrossflowSheath:
    """Solve the steady sheath over a uniformly illuminated disk.

    The field is normal to the disk. Electron components give the
    parallel distribution, with drift toward the surface positive.
    transverse_speed_mps is the magnitude of the common E cross B drift.
    Emission is the number flux per surface area by normal energy. Use a
    high Mach wind, a thin Debye layer and a magnetized exterior, both
    layer thickness and electron gyroradius small compared with radius_m.
    The projected exterior is the disk-area average in this limit.
    The geometry defaults to the CROSSFLOW_DEFAULT_* values.

    exterior is "linear" or "nonlinear": the edge condition of the layer
    and the exterior that goes with it. Both take Maxwellian or binned
    emission. reflection (WallReflection) is the fraction of the wind
    electrons the wall sends back; the outgoing modes then carry them with
    the emission. It requires the linear exterior.
    """
    return _solve(reservoir, emission, radius_m, transverse_speed_mps, None, exterior, secondaries, reflection)


def solve_crossflow_sphere(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, *,
                           radius_m: float = CROSSFLOW_DEFAULT_RADIUS_M,
                           transverse_speed_mps: float = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                           solar_cosine: float = CROSSFLOW_DEFAULT_SOLAR_COSINE,
                           exterior: str = "linear",
                           secondaries: CrossflowSecondaries | None = None,
                           reflection: WallReflection | None = None) -> CrossflowSheath:
    """Reduce the illuminated part of a sphere to a steady sheath column.

    Use the same parallel wind and surface emission convention as for a
    disk. The representative normal points along the field toward the
    wind. solar_cosine is its dot product with the direction to the Sun.
    The projected sunlight comes from upwind. Supply the actual local
    emission, already corrected for incidence. Keep the representative
    outgoing spectrum uniform over the field-facing illuminated cap.
    Average each outgoing characteristic by the flux across the cap
    translated along the field. This keeps curvature and the terminator,
    while neglecting variations of the local sheath and nightside sources.
    Heights are measured along the field, not along every radial normal.
    The geometry defaults to the CROSSFLOW_DEFAULT_* values (lunar radius,
    330.9 km/s, Sun 45 degrees from the zenith: one wind from the Sun at 45
    degrees to the field); exterior is as for solve_crossflow_disk. A wind
    from the Sun at speed V and angle theta to the field has the transverse
    speed V sin(theta), the normal speed V cos(theta) and solar_cosine
    cos(theta); the three inputs are not tied to each other here.
    reflection is as for solve_crossflow_disk.
    """
    if not 0 < solar_cosine <= 1:
        raise ValueError("require the cosine of a dayside solar zenith angle in (0, 1]")
    return _solve(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine, exterior, secondaries, reflection)


def _solve(reservoir, emission, radius_m, transverse_speed_mps, solar_cosine, exterior, secondaries, reflection=None):
    kind = b"D" if solar_cosine is None else b"S"
    data, solution = _native.solve(reservoir, emission, kind, exterior, radius_m, transverse_speed_mps, solar_cosine,
                                   secondaries, reflection)
    return _sheath(data, solution, radius_m, transverse_speed_mps, solar_cosine, exterior)


def _sheath(data, solution, radius_m, transverse_speed_mps, solar_cosine, exterior):
    layer = _layer(data, exterior)
    similarity = _exterior(data, layer) if exterior == "nonlinear" else None
    integral, low, high, bound = data["projection"].tolist()
    return CrossflowSheath(radius_m, transverse_speed_mps, solar_cosine, layer, similarity, data["outward_speed_mps"],
                           data["outward_weights_mps"], data["outward_vdf_s_m4"], data["mode_voltage_v"],
                           data["mode_reach_m"], integral, (low, high), bound, solution)
