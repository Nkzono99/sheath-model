"""Sample native profile arrays and present local Fortran diagnostics in public units."""

import math
import numpy as np

from ._zhao_native import local


def _sample(profile, z, unit, mode, *grid):
    root = profile.equilibrium
    p = root.inputs
    if unit not in ("hat", "m"):
        raise ValueError(f"unknown z unit: {unit}")
    z_m = float(z)*p.length_scale_m if unit == "hat" else float(z)
    heights = profile.z_m
    # A conversion to/from normalized units can move an endpoint by an ulp.
    allowance = 4*np.spacing(max(p.length_scale_m, heights[-1]))
    if not math.isfinite(z_m) or z_m < heights[0]-allowance or z_m > heights[-1]+allowance:
        raise ValueError(f"requested z={z_m:.6g} m is outside the solved interval")
    potential = float(np.interp(z_m, heights, profile.potential_v))
    field = float(np.interp(z_m, heights, profile.electric_field_v_m))
    if root.branch == "A":
        turn = profile.turning_height_m
        side = "lower" if z_m <= turn else "upper"
    else:
        turn = heights[-1] if root.branch == "B" else heights[0]
        side = "monotonic"
    data = local(root, potential, side == "lower", mode, *grid)
    a_swe, a_phe, vcut_swe, vcut_phe, speed, reflected, captured = data["local"].tolist()
    scale = p.emission_temperature_ev
    state = dict(branch=root.branch, side=side, z_hat=z_m/p.length_scale_m, z_m=z_m,
                 phi_hat=potential/scale, phi_V=potential, phi0_hat=root.surface_potential_v/scale,
                 phi0_V=root.surface_potential_v, phi_m_hat=root.minimum_potential_v/scale, phi_m_V=root.minimum_potential_v,
                 z_m_hat=float(turn)/p.length_scale_m, dphi_dzhat=-field*p.length_scale_m/scale, E_Vpm=field,
                 n_swe_inf_hat=root.ambient_electron_density_m3/p.density_scale_m3, n_swe_inf_m3=root.ambient_electron_density_m3,
                 a_swe=a_swe, a_phe=a_phe, vcut_swe_mps=vcut_swe, vcut_phe_mps=vcut_phe, v_i_mps=speed,
                 swe_reflected_active=bool(reflected), phe_captured_active=bool(captured))
    names = ("n_swi", "n_swe_f", "n_swe_r", "n_phe_f", "n_phe_c", "n_total", "rho")
    for name, value in zip(names, data["density"].tolist(), strict=True):
        state[name + "_m3"] = value
        state[name + "_hat"] = value/p.density_scale_m3
    return state, data


def sample(profile, z, unit, *, fluxes=False):
    state, data = _sample(profile, z, unit, b"f" if fluxes else b"s")
    if fluxes:
        names = ("swi_signed", "swe_signed", "phe_signed", "swe_free_incoming", "swe_reflected_incoming",
                 "swe_reflected_outgoing", "phe_free_outgoing", "phe_captured_outgoing", "phe_captured_returning", "net")
        for name, flux, current in zip(names, data["flux"], data["current"], strict=True):
            state[f"Gamma_{name}_m2s"] = float(flux)
            state[f"J_{name}_Apm2"] = float(current)
        for name, speed in zip(("swi", "swe", "phe"), data["mean"], strict=True):
            state[f"mean_v_{name}_mps"] = float(speed)
    return state


def vdf(profile, z, unit, species, n_v, n_sigma, ion_sigma_frac):
    mode = {"swe": b"e", "phe": b"p", "swi": b"i", "all": b"*"}[species]
    state, data = _sample(profile, z, unit, mode, n_v | 1, n_sigma, ion_sigma_frac)
    result = {"species": species, "state": state}
    if "swe_velocity" in data:
        v = data["swe_velocity"]
        result["swe"] = dict(vz_mps=v, g_free_incoming=data["swe_g"], g_reflected_incoming=data["swe_secondary_1"],
                             g_reflected_outgoing=data["swe_secondary_2"], g_total=data["swe_total"],
                             a_swe=np.full_like(v, state["a_swe"]), support_cutoff_mps=np.full_like(v, state["vcut_swe_mps"]))
    if "phe_velocity" in data:
        v = data["phe_velocity"]
        result["phe"] = dict(vz_mps=v, g_free_outgoing=data["phe_g"], g_captured_outgoing=data["phe_secondary_1"],
                             g_captured_returning=data["phe_secondary_2"], g_total=data["phe_total"],
                             support_cutoff_mps=np.full_like(v, state["vcut_phe_mps"]))
    if "swi_velocity" in data:
        result["swi"] = dict(vz_mps=data["swi_velocity"], g_total=data["swi_g"], v_peak_mps=-state["v_i_mps"],
                             sigma_mps=float(data["sigma"][0]), distribution_kind="cold-delta-regularized")
    return result
