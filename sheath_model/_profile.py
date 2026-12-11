"""Local density, flux and velocity diagnostics on a Zhao sheath profile."""

from __future__ import annotations

import math
from typing import Dict, Literal

import numpy as np

from ._constants import QE
from ._physics import SheathPhysics
from ._profile_grid import reconstruct_profile

Species = Literal["swi", "swe", "phe", "all"]
ZUnit = Literal["hat", "m"]


class ProfilePhysics(SheathPhysics):
    """Profile reconstruction and local orbit diagnostics, independent of search."""
    def __init__(self, params, options):
        super().__init__(params)
        self.options = options

    def build_profile(self, root):
        return reconstruct_profile(self, root, self.options)

    def _to_z_hat(self, z: float, unit: ZUnit) -> float:
        if unit == "hat":
            return float(z)
        if unit == "m":
            return float(z) / self.p.length_scale_m
        raise ValueError(f"unknown z unit: {unit}")


    @staticmethod
    def _interp_on_profile(profile: Dict[str, np.ndarray | float | str], key: str, z_hat: float) -> float:
        z_arr = np.asarray(profile["z_hat"], dtype=float)
        y_arr = np.asarray(profile[key], dtype=float)
        # SI -> normalized round trips can put an endpoint one ulp outside.
        allowance = 4*np.spacing(max(1., abs(z_arr[0]), abs(z_arr[-1])))
        if not math.isfinite(z_hat) or z_hat < float(z_arr[0])-allowance or z_hat > float(z_arr[-1])+allowance:
            raise ValueError(
                f"requested z_hat={z_hat:.6g} is outside the solved interval "
                f"[{float(z_arr[0]):.6g}, {float(z_arr[-1]):.6g}]"
            )
        return float(np.interp(z_hat, z_arr, y_arr))


    def sample_at_z(
        self,
        profile: Dict[str, np.ndarray | float | str],
        z: float,
        unit: ZUnit = "hat",
    ) -> Dict[str, float | str]:
        """Return a branch-consistent local state at a single position.

        Densities are recomputed from the local potential and branch formulas,
        rather than directly interpolated from the stored profile arrays, so that
        they stay exactly consistent with the local VDF and flux reconstruction.
        """
        p = self.p
        z_hat = self._to_z_hat(z, unit)
        branch = str(profile["branch"])
        if branch not in {"A", "B", "C"}:
            raise ValueError("profile does not contain a valid branch label")

        phi_hat = self._interp_on_profile(profile, "phi_hat", z_hat)
        dphi_dzhat = self._interp_on_profile(profile, "dphi_dzhat", z_hat)
        E_Vpm = self._interp_on_profile(profile, "E_Vpm", z_hat)
        phi0_hat = float(profile["phi0_hat"])
        phi_m_hat = float(profile["phi_m_hat"])
        n_swe_inf_hat = float(profile["n_swe_inf_hat"])
        z_m_hat = float(profile["z_m_hat"])

        if branch == "A":
            side: str = "lower" if z_hat <= z_m_hat else "upper"
            dens_hat = self._densities_hat_type_a_side(
                np.array([phi_hat], dtype=float),
                phi0_hat,
                n_swe_inf_hat,
                phi_m_hat,
                side=side,  # type: ignore[arg-type]
            )
        else:
            side = "monotonic"
            dens_hat = self._densities_hat(
                branch,  # type: ignore[arg-type]
                np.array([phi_hat], dtype=float),
                phi0_hat,
                n_swe_inf_hat,
                phi_m_hat,
            )

        dens_hat_scalar = {k: float(v[0]) for k, v in dens_hat.items()}
        dens_m3 = {k.replace("_hat", "_m3"): v * p.density_scale_m3 for k, v in dens_hat_scalar.items()}
        n_total_hat = (
            dens_hat_scalar["n_swe_f_hat"]
            + dens_hat_scalar["n_swe_r_hat"]
            + dens_hat_scalar["n_phe_f_hat"]
            + dens_hat_scalar["n_phe_c_hat"]
        )
        rho_hat = dens_hat_scalar["n_swi_hat"] - n_total_hat

        v_i_local = p.ion_entry_speed_mps*p.ion_density_m3/dens_m3["n_swi_m3"]

        if branch == "B":
            a_swe = math.sqrt(max(0.0, phi_hat / p.tau))
            a_phe = math.sqrt(max(0.0, phi_hat))
            swe_reflected_active = False
            phe_captured_active = True
        elif branch == "C":
            a_swe = math.sqrt(max(0.0, (phi_hat - phi0_hat) / p.tau))
            a_phe = math.sqrt(max(0.0, phi_hat - phi0_hat))
            swe_reflected_active = True
            phe_captured_active = False
        else:  # branch == "A"
            a_swe = math.sqrt(max(0.0, (phi_hat - phi_m_hat) / p.tau))
            a_phe = math.sqrt(max(0.0, phi_hat - phi_m_hat))
            swe_reflected_active = side == "upper"
            phe_captured_active = side == "lower"

        return {
            "branch": branch,
            "side": side,
            "z_hat": z_hat,
            "z_m": z_hat * p.length_scale_m,
            "phi_hat": phi_hat,
            "phi_V": phi_hat * p.emission_temperature_ev,
            "phi0_hat": phi0_hat,
            "phi0_V": phi0_hat * p.emission_temperature_ev,
            "phi_m_hat": phi_m_hat,
            "phi_m_V": phi_m_hat * p.emission_temperature_ev if math.isfinite(phi_m_hat) else math.nan,
            "z_m_hat": z_m_hat,
            "dphi_dzhat": dphi_dzhat,
            "E_Vpm": E_Vpm,
            "n_swe_inf_hat": n_swe_inf_hat,
            "n_swe_inf_m3": n_swe_inf_hat * p.density_scale_m3,
            "a_swe": a_swe,
            "a_phe": a_phe,
            "vcut_swe_mps": a_swe * p.v_swe_th_mps,
            "vcut_phe_mps": a_phe * p.v_emission_th_mps,
            "v_i_mps": v_i_local,
            "swe_reflected_active": swe_reflected_active,
            "phe_captured_active": phe_captured_active,
            "n_swi_hat": dens_hat_scalar["n_swi_hat"],
            "n_swe_f_hat": dens_hat_scalar["n_swe_f_hat"],
            "n_swe_r_hat": dens_hat_scalar["n_swe_r_hat"],
            "n_phe_f_hat": dens_hat_scalar["n_phe_f_hat"],
            "n_phe_c_hat": dens_hat_scalar["n_phe_c_hat"],
            "n_total_hat": n_total_hat,
            "rho_hat": rho_hat,
            **dens_m3,
            "n_total_m3": n_total_hat * p.density_scale_m3,
            "rho_m3": rho_hat * p.density_scale_m3,
        }


    def _velocity_grid_for_species(
        self,
        state: Dict[str, float | str],
        species: Species,
        n_v: int,
        n_sigma: float,
    ) -> np.ndarray:
        p = self.p
        if n_v < 201:
            raise ValueError("n_v must be >= 201")
        if n_v % 2 == 0:
            n_v += 1

        if species == "swe":
            vmax = max(
                state["vcut_swe_mps"],
                p.v_swe_th_mps * math.sqrt(max(0.0, (abs(p.u) + n_sigma)**2 + float(state["phi_hat"])/p.tau)),
            )
            vmax = float(vmax)
            return np.linspace(-vmax, vmax, n_v)
        if species == "phe":
            vmax = max(
                state["vcut_phe_mps"],
                p.v_emission_th_mps * math.sqrt(n_sigma**2 + max(0.0, float(state["phi_hat"])-float(state["phi0_hat"]))),
            )
            vmax = float(vmax)
            return np.linspace(-vmax, vmax, n_v)
        if species == "swi":
            v_i = abs(float(state["v_i_mps"]))
            vmax = max(v_i * 1.4, v_i + 6.0 * self.p.cs_mps, 2.0 * self.p.cs_mps)
            return np.linspace(-vmax, vmax, n_v)
        raise ValueError(f"unknown species for grid construction: {species}")


    def _swe_vdf_components(self, state: Dict[str, float | str], vz_mps: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.p
        vz = np.asarray(vz_mps, dtype=float)
        amp = float(state["n_swe_inf_m3"]) / (math.sqrt(math.pi) * p.v_swe_th_mps)
        a = float(state["a_swe"])
        vcut = float(state["vcut_swe_mps"])
        w = vz / p.v_swe_th_mps
        psi = float(state["phi_hat"]) / p.tau
        upstream_squared = w**2 - psi
        if self.separable_electrons:
            # Zhao et al. (2021) Eq. (5); the speed cutoffs below keep it inside the accessible region.
            orbit = amp * np.exp(psi - (np.abs(w) - p.u)**2)
        else:
            orbit = amp * np.exp(-(np.sqrt(np.maximum(upstream_squared, 0.0)) - p.u)**2)
            orbit = np.where(upstream_squared >= 0.0, orbit, 0.0)
        free_in = orbit * (vz <= -vcut)
        if bool(state["swe_reflected_active"]):
            reflected_in = orbit * ((vz > -vcut) & (vz <= 0.0))
            reflected_out = orbit * ((vz > 0.0) & (vz < vcut))
        else:
            reflected_in = np.zeros_like(vz)
            reflected_out = np.zeros_like(vz)

        total = free_in + reflected_in + reflected_out
        return {
            "vz_mps": vz,
            "g_free_incoming": free_in,
            "g_reflected_incoming": reflected_in,
            "g_reflected_outgoing": reflected_out,
            "g_total": total,
            "support_cutoff_mps": np.full_like(vz, vcut, dtype=float),
            "a_swe": np.full_like(vz, a, dtype=float),
        }


    def _phe_vdf_components(self, state: Dict[str, float | str], vz_mps: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.p
        vz = np.asarray(vz_mps, dtype=float)
        amp = p.emission_density_m3 * math.exp(float(state["phi_hat"]) - float(state["phi0_hat"])) / (
            math.sqrt(math.pi) * p.v_emission_th_mps
        )
        vcut = float(state["vcut_phe_mps"])
        w = vz / p.v_emission_th_mps
        free_out = amp * np.exp(-(w**2)) * (vz >= vcut)

        if bool(state["phe_captured_active"]):
            captured_out = amp * np.exp(-(w**2)) * ((vz >= 0.0) & (vz < vcut))
            captured_ret = amp * np.exp(-(w**2)) * ((vz > -vcut) & (vz < 0.0))
        else:
            captured_out = np.zeros_like(vz)
            captured_ret = np.zeros_like(vz)

        total = free_out + captured_out + captured_ret
        return {
            "vz_mps": vz,
            "g_free_outgoing": free_out,
            "g_captured_outgoing": captured_out,
            "g_captured_returning": captured_ret,
            "g_total": total,
            "support_cutoff_mps": np.full_like(vz, vcut, dtype=float),
        }


    def _swi_vdf_components(
        self,
        state: Dict[str, float | str],
        vz_mps: np.ndarray,
        ion_sigma_frac: float,
    ) -> Dict[str, np.ndarray | float | str]:
        p = self.p
        if p.ion_temperature_ev > 0:
            raise ValueError("warm-ion fluid pressure does not define an ion VDF; request electron species")
        vz = np.asarray(vz_mps, dtype=float)
        n_i = float(state["n_swi_m3"])
        v_peak = -float(state["v_i_mps"])
        sigma = max(ion_sigma_frac * abs(v_peak), 0.02 * p.cs_mps, 1.0)
        g_total = n_i * np.exp(-0.5 * ((vz - v_peak) / sigma) ** 2) / (
            math.sqrt(2.0 * math.pi) * sigma
        )
        return {
            "vz_mps": vz,
            "g_total": g_total,
            "distribution_kind": "cold-delta-regularized",
            "v_peak_mps": v_peak,
            "sigma_mps": sigma,
        }


    def vdf_1d_at_z(
        self,
        profile: Dict[str, np.ndarray | float | str],
        z: float,
        species: Species = "all",
        unit: ZUnit = "hat",
        n_v: int = 4001,
        n_sigma: float = 6.0,
        ion_sigma_frac: float = 0.03,
    ) -> Dict[str, object]:
        """Return reduced 1D velocity distributions at one location.

        The returned arrays satisfy approximately
            ∫ g(v_z) dv_z = n(z)
        with the exact branch-wise accessibility rules used in the solver.
        """
        state = self.sample_at_z(profile, z, unit=unit)
        out: Dict[str, object] = {"state": state, "species": species}

        if species in {"swe", "all"}:
            vz_swe = self._velocity_grid_for_species(state, "swe", n_v, n_sigma)
            out["swe"] = self._swe_vdf_components(state, vz_swe)
        if species in {"phe", "all"}:
            vz_phe = self._velocity_grid_for_species(state, "phe", n_v, n_sigma)
            out["phe"] = self._phe_vdf_components(state, vz_phe)
        if species in {"swi", "all"}:
            vz_swi = self._velocity_grid_for_species(state, "swi", n_v, n_sigma)
            out["swi"] = self._swi_vdf_components(state, vz_swi, ion_sigma_frac=ion_sigma_frac)
        return out


    def fluxes_at_z(
        self,
        profile: Dict[str, np.ndarray | float | str],
        z: float,
        unit: ZUnit = "hat",
    ) -> Dict[str, float | str]:
        """Fluxes of the model distributions at z, independent of plotting resolution."""
        state = self.sample_at_z(profile, z, unit=unit)
        p = self.p
        psi = float(state["phi_hat"]) / p.tau
        barrier = (0.0 if state["branch"] == "B" else float(state["phi_m_hat"]) / p.tau)
        coefficient = p.v_emission_th_mps / (2 * math.sqrt(math.pi))
        density = float(state["n_swe_inf_m3"])
        if self.separable_electrons:
            # Local drifting Maxwellian times exp(psi) beyond the local barrier speed; this flux varies with psi.
            scale = coefficient * math.exp(psi)
            free_e = scale * self._swe_free_current_term(density, math.sqrt(max(0., psi - barrier)) - p.u)
            accessible = scale * self._swe_free_current_term(density, -p.u)
        else:
            # Energy conservation keeps the free flux at its upstream value.
            free_e = coefficient * self._swe_free_current_term(density, math.sqrt(max(0.0, -barrier)) - p.u)
            accessible = coefficient * self._swe_free_current_term(density, math.sqrt(max(0., -psi)) - p.u)
        reflected_e = max(0., accessible - free_e) if state["swe_reflected_active"] else 0.0
        free_pe = coefficient*p.emission_density_m3*math.exp(barrier*p.tau - float(state["phi0_hat"]))
        captured_pe = 0.0
        if state["phe_captured_active"]:
            captured_pe = max(0., coefficient*p.emission_density_m3*math.exp(float(state["phi_hat"])-float(state["phi0_hat"]))-free_pe)
        ion_flux = p.ion_density_m3*p.ion_entry_speed_mps

        def moment(density, plus, minus, charge):
            signed = plus - minus
            return dict(Gamma_signed_m2s=signed, J_signed_Apm2=charge*signed,
                        mean_v_mps=signed/density if density > 0 else math.nan)
        swe_free = moment(float(state['n_swe_f_m3']), 0., free_e, -QE)
        swe_ref_in = moment(float(state['n_swe_r_m3'])/2, 0., reflected_e, -QE)
        swe_ref_out = moment(float(state['n_swe_r_m3'])/2, reflected_e, 0., -QE)
        swe_total = moment(float(state['n_swe_f_m3'])+float(state['n_swe_r_m3']), reflected_e, free_e+reflected_e, -QE)
        phe_free = moment(float(state['n_phe_f_m3']), free_pe, 0., -QE)
        phe_cap_out = moment(float(state['n_phe_c_m3'])/2, captured_pe, 0., -QE)
        phe_cap_ret = moment(float(state['n_phe_c_m3'])/2, 0., captured_pe, -QE)
        phe_total = moment(float(state['n_phe_f_m3'])+float(state['n_phe_c_m3']), free_pe+captured_pe, captured_pe, -QE)
        swi_total = moment(float(state['n_swi_m3']), 0., ion_flux, QE)

        net_gamma = (
            swe_total["Gamma_signed_m2s"]
            + phe_total["Gamma_signed_m2s"]
            + swi_total["Gamma_signed_m2s"]
        )
        net_current = (
            swe_total["J_signed_Apm2"]
            + phe_total["J_signed_Apm2"]
            + swi_total["J_signed_Apm2"]
        )

        out: Dict[str, float | str] = {
            **state,
            "Gamma_net_m2s": float(net_gamma),
            "J_net_Apm2": float(net_current),
            "Gamma_swi_signed_m2s": float(swi_total["Gamma_signed_m2s"]),
            "J_swi_signed_Apm2": float(swi_total["J_signed_Apm2"]),
            "mean_v_swi_mps": float(swi_total["mean_v_mps"]),
            "Gamma_swe_signed_m2s": float(swe_total["Gamma_signed_m2s"]),
            "J_swe_signed_Apm2": float(swe_total["J_signed_Apm2"]),
            "mean_v_swe_mps": float(swe_total["mean_v_mps"]),
            "Gamma_phe_signed_m2s": float(phe_total["Gamma_signed_m2s"]),
            "J_phe_signed_Apm2": float(phe_total["J_signed_Apm2"]),
            "mean_v_phe_mps": float(phe_total["mean_v_mps"]),
            "Gamma_swe_free_incoming_m2s": float(swe_free["Gamma_signed_m2s"]),
            "Gamma_swe_reflected_incoming_m2s": float(swe_ref_in["Gamma_signed_m2s"]),
            "Gamma_swe_reflected_outgoing_m2s": float(swe_ref_out["Gamma_signed_m2s"]),
            "Gamma_phe_free_outgoing_m2s": float(phe_free["Gamma_signed_m2s"]),
            "Gamma_phe_captured_outgoing_m2s": float(phe_cap_out["Gamma_signed_m2s"]),
            "Gamma_phe_captured_returning_m2s": float(phe_cap_ret["Gamma_signed_m2s"]),
            "J_swe_free_incoming_Apm2": float(swe_free["J_signed_Apm2"]),
            "J_swe_reflected_incoming_Apm2": float(swe_ref_in["J_signed_Apm2"]),
            "J_swe_reflected_outgoing_Apm2": float(swe_ref_out["J_signed_Apm2"]),
            "J_phe_free_outgoing_Apm2": float(phe_free["J_signed_Apm2"]),
            "J_phe_captured_outgoing_Apm2": float(phe_cap_out["J_signed_Apm2"]),
            "J_phe_captured_returning_Apm2": float(phe_cap_ret["J_signed_Apm2"]),
        }
        return out
