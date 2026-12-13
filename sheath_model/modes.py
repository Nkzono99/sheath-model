"""Electrostatic boundary data for a dielectric plane or sphere.

The sources are free charges. No screening length is imposed. Supply the
perturbed plasma charge as well as the surface charge. Each real harmonic
coefficient can be treated separately. Fields outside the last source
decay into vacuum, with zero perturbation potential at infinity.
"""
from dataclasses import dataclass
from itertools import chain
import math
import operator

import numpy as np

from ._constants import EPS0


@dataclass(frozen=True)
class ModeField:
    """One mode at each input height, with the field just above the sheet.

    exterior_charge_c_m2 counts only strictly higher sheets, weighted by
    the decaying vacuum solution. At any height, eps0*(kappa*Phi - E_n)
    equals this quantity. kappa is k on a plane or (degree+1)/r on a sphere.
    """

    potential_v: np.ndarray
    normal_field_v_m: np.ndarray
    exterior_charge_c_m2: np.ndarray


def _sheets(height_m, charge_c_m2, relative_permittivity):
    if np.iscomplexobj(height_m) or np.iscomplexobj(charge_c_m2):
        raise ValueError("use separate real harmonic coefficients")
    z, q = np.asarray(height_m, float), np.asarray(charge_c_m2, float)
    if (z.ndim != 1 or z.size == 0 or z.shape != q.shape or z[0] != 0 or not np.all(np.isfinite(z))
            or np.any(np.diff(z) <= 0) or not np.all(np.isfinite(q))):
        raise ValueError("supply real finite charges at strictly increasing finite heights starting at zero")
    if not math.isfinite(relative_permittivity) or relative_permittivity <= 0:
        raise ValueError("relative permittivity must be positive and finite")
    return z, q


def _wall_numerator(q, exponent):
    # For nearly coincident sheets separate the constant term before
    # summation. For distant sheets avoid cancellation against that term.
    near = exponent < .5
    return math.fsum(chain(q[near], q[near] * np.expm1(-exponent[near]), q[~near] * np.exp(-exponent[~near])))


def _propagate(q, decay, transfer, wall, kappa, area_ratio):
    # Downward sweep of the exterior load, then upward propagation of
    # potential. Neither pass evaluates a growing exponential.
    outer = np.zeros_like(q)
    for i in range(len(q) - 2, -1, -1):
        outer[i] = decay[i] * (outer[i+1] + q[i+1])
    phi = np.empty_like(q)
    phi[0] = wall
    for i in range(1, len(q)):
        phi[i] = decay[i-1] * phi[i-1] + transfer[i-1] * ((outer[i] + q[i]) / EPS0)
    outer *= area_ratio
    return _field(phi, kappa, outer)


def _field(phi, kappa, outer):
    field = kappa * phi - outer / EPS0
    if not all(np.all(np.isfinite(x)) for x in (phi, field, outer)):
        raise FloatingPointError("nonfinite electrostatic mode")
    return ModeField(phi, field, outer)


def planar_charge_mode(wavenumber_rad_m: float, relative_permittivity: float, height_m, charge_c_m2) -> ModeField:
    """One transverse Fourier mode of a planar dielectric half-space.

    Use the magnitude k of the transverse wavevector in rad/m and the
    relative permittivity of the solid. Supply a real cosine or sine
    coefficient of sheet charge [C/m^2] at each strictly increasing
    height [m], starting with the free surface charge at zero. Include
    zero-charge sheets for extra output heights. The k=0 component must
    have zero total charge for a bounded exterior with no applied field.
    """
    z, q = _sheets(height_m, charge_c_m2, relative_permittivity)
    k = wavenumber_rad_m
    if not math.isfinite(k) or k < 0:
        raise ValueError("wavenumber must be nonnegative and finite")
    step = np.diff(z)
    if k == 0:
        if abs(math.fsum(q)) > 64 * np.finfo(float).eps * math.fsum(abs(q)):
            raise ValueError("a planar mean mode with nonzero total charge has no bounded exterior")
        outer = np.zeros_like(q)
        outer[:-1] = np.cumsum(q[:0:-1])[::-1]
        phi = np.zeros_like(q)
        phi[:-1] = np.cumsum((-step * (outer[:-1] / EPS0))[::-1])[::-1]
        return _field(phi, k, outer)
    wall = _wall_numerator(q, k*z) / (1 + relative_permittivity) / k / EPS0
    transfer = -.5 * np.expm1(-2*k*step) / k
    return _propagate(q, np.exp(-k*step), transfer, wall, k, 1.)


def spherical_charge_mode(radius_m: float, degree: int, relative_permittivity: float, height_m, charge_c_m2) -> ModeField:
    """One real spherical harmonic of a homogeneous dielectric sphere.

    radius_m = R is the surface radius. Use the same angular normalization
    for input and output. Supply free sheet charges per unit area *at R*
    [C/m^2] at strictly increasing heights [m] starting with the surface
    at zero. A volume element at r contributes rho(r)*(r/R)^2 dr. Include
    zero-charge sheets for extra output heights. The degree-zero mode can
    carry net charge. Its surface response in vacuum is R*sigma/eps0.
    """
    z, q = _sheets(height_m, charge_c_m2, relative_permittivity)
    radius = radius_m
    ell = operator.index(degree)
    if not math.isfinite(radius) or radius <= 0 or ell < 0:
        raise ValueError("supply a positive finite radius and a nonnegative degree")
    r = radius + z
    if not np.all(np.isfinite(r)):
        raise ValueError("radial coordinates must be finite")
    log_step = np.log1p(np.diff(z) / r[:-1])
    load = _wall_numerator(q, (ell+1) * np.log1p(z / radius))
    wall = load * radius / (1 + ell*(1 + relative_permittivity)) / EPS0
    decay = np.exp(-(ell+1)*log_step)
    transfer = (radius/r[1:]) * radius * (-np.expm1(-(2*ell+1)*log_step) / (2*ell+1))
    return _propagate(q, decay, transfer, wall, (ell+1)/r, (radius/r)**2)
