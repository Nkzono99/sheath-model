"""Electrostatic boundary data for a dielectric plane or sphere.

The sources are free charges. No screening length is imposed. Supply the
perturbed plasma charge as well as the surface charge. Each real harmonic
coefficient can be treated separately. Fields outside the last source
decay into vacuum, with zero perturbation potential at infinity.
"""
import ctypes as ct
from dataclasses import dataclass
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


def _solve(name, types, params, height_m, charge_c_m2):
    if np.iscomplexobj(height_m) or np.iscomplexobj(charge_c_m2):
        raise ValueError("use separate real harmonic coefficients")
    z, q = vector(height_m), vector(charge_c_m2)
    if not z.size or z.size != q.size:
        raise ValueError("supply one real charge for each height, starting at zero")
    result = ModeField(np.empty_like(z), np.empty_like(z), np.empty_like(z))
    error = _Error()
    fn = bind(name, error_ptr, *types, ct.c_int, vec, vec, vec, vec, vec)
    fn(ct.byref(error), *params, z.size, z, q, result.potential_v, result.normal_field_v_m,
       result.exterior_charge_c_m2)
    if error.status == 2:  # An unbalanced planar mean has no bounded solution.
        raise ValueError(error.message.decode("ascii"))
    error.check()
    return result


def planar_charge_mode(wavenumber_rad_m: float, relative_permittivity: float, height_m, charge_c_m2) -> ModeField:
    """One transverse Fourier mode of a planar dielectric half-space.

    Use the magnitude k of the transverse wavevector in rad/m and the
    relative permittivity of the solid. Supply a real cosine or sine
    coefficient of sheet charge [C/m^2] at each strictly increasing
    height [m], starting with the free surface charge at zero. Include
    zero-charge sheets for extra output heights. The k=0 component must
    have zero total charge for a bounded exterior with no applied field.
    """
    return _solve("sm_planar_charge_mode", (ct.c_double, ct.c_double),
                  (wavenumber_rad_m, relative_permittivity), height_m, charge_c_m2)


def spherical_charge_mode(radius_m: float, degree: int, relative_permittivity: float, height_m, charge_c_m2) -> ModeField:
    """One real spherical harmonic of a homogeneous dielectric sphere.

    radius_m = R is the surface radius. Use the same angular normalization
    for input and output. Supply free sheet charges per unit area *at R*
    [C/m^2] at strictly increasing heights [m] starting with the surface
    at zero. A volume element at r contributes rho(r)*(r/R)^2 dr. Include
    zero-charge sheets for extra output heights. The degree-zero mode can
    carry net charge. Its surface response in vacuum is R*sigma/eps0.
    """
    ell = operator.index(degree)
    if not 0 <= ell <= np.iinfo(np.int32).max:
        raise ValueError("require a nonnegative 32-bit degree")
    return _solve("sm_spherical_charge_mode", (ct.c_double, ct.c_int, ct.c_double),
                  (radius_m, ell, relative_permittivity), height_m, charge_c_m2)
