"""Electrostatic boundary data for a dielectric plane or sphere.

The sources are free charges. No screening length is imposed. Supply the
perturbed plasma charge as well as the surface charge. Each real harmonic
coefficient can be treated separately. Fields outside the last source
decay into vacuum, with zero perturbation potential at infinity.
"""
import ctypes as ct
from dataclasses import dataclass
import math
import operator

import numpy as np

from ._native import _Error, bind, error_ptr, vec, vector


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
    z, q = vector(height_m), vector(charge_c_m2)
    if (z.size == 0 or z.shape != q.shape or z[0] != 0 or not np.all(np.isfinite(z))
            or np.any(np.diff(z) <= 0) or not np.all(np.isfinite(q))):
        raise ValueError("supply real finite charges at strictly increasing finite heights starting at zero")
    if not math.isfinite(relative_permittivity) or relative_permittivity <= 0:
        raise ValueError("relative permittivity must be positive and finite")
    return z, q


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
    n = len(z)
    phi = np.empty(n, dtype=np.float64)
    field = np.empty(n, dtype=np.float64)
    outer = np.empty(n, dtype=np.float64)
    error = _Error()
    fn = bind("sm_planar_charge_mode", error_ptr, ct.c_double, ct.c_double, ct.c_int, vec, vec, vec, vec, vec)
    fn(ct.byref(error), float(k), float(relative_permittivity), n, z, q, phi, field, outer)
    if error.status == 2:
        raise ValueError(error.message.decode("ascii"))
    error.check()
    return ModeField(phi, field, outer)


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
    if not math.isfinite(radius) or radius <= 0 or ell < 0 or ell > np.iinfo(np.int32).max:
        raise ValueError("supply a positive finite radius and a nonnegative degree")
    n = len(z)
    phi = np.empty(n, dtype=np.float64)
    field = np.empty(n, dtype=np.float64)
    outer = np.empty(n, dtype=np.float64)
    error = _Error()
    fn = bind("sm_spherical_charge_mode", error_ptr, ct.c_double, ct.c_int, ct.c_double, ct.c_int, vec, vec, vec, vec, vec)
    fn(ct.byref(error), float(radius), ell, float(relative_permittivity), n, z, q, phi, field, outer)
    error.check()
    return ModeField(phi, field, outer)
