"""Independent quadrature for synthetic states and tests of the native connection condition."""

from __future__ import annotations

import math
from typing import Dict, Literal

import numpy as np
from scipy.special import erf, erfc
from tests._orbit_moments import electron_density, separable_electron_density
from sheath_model._ions import ion_density_ratio

from sheath_model.params import FixedEntryParams, ZhaoParams
from sheath_model._constants import QE, EPS0

_x, _w = np.polynomial.legendre.leggauss(16)
POTENTIAL_NODES = ((np.arange(4)[:, None] + (_x + 1) / 2) / 4).ravel()
POTENTIAL_WEIGHTS = np.tile(_w / 8, 4)

Branch = Literal["A", "B", "C"]
TypeASide = Literal["lower", "upper"]


class SheathPhysics:
    def __init__(self, params: FixedEntryParams | ZhaoParams):
        self.p = params

    @property
    def separable_electrons(self) -> bool:
        return getattr(self.p, "electron_distribution", "orbit") == "separable"

    def _electron_density(self, psi, barrier):
        if self.separable_electrons:
            return separable_electron_density(psi, barrier, self.p.u)
        return electron_density(psi, barrier, self.p.u)

    def _ion_density_hat(self, phi_hat):
        p = self.p
        return (p.ion_density_m3/p.density_scale_m3)*ion_density_ratio(
            np.asarray(phi_hat)*p.emission_temperature_ev, 0.5*p.electron_temperature_ev*p.mach**2,
            p.ion_pressure_factor*p.ion_temperature_ev)


    def _type_a_upper_e2(self, phi0, phim, density):
        """Normalized E² at upstream, integrated from the Type A minimum."""
        return -2*self._integrate_rho("A", "upper", phim, 0., phi0, phim, density)

    def _integrate_rho(self, branch, side, lo, hi, phi0, phim, density):
        t = POTENTIAL_NODES
        phi = lo + (hi - lo) * np.sin(0.5 * np.pi * t)**2
        if branch == "A":
            dens = self._densities_hat_type_a_side(phi, phi0, density, phim, side)
        else:
            dens = self._densities_hat(branch, phi, phi0, density, phim)
        return float(np.sum(POTENTIAL_WEIGHTS * self._rho_hat_from_densities(dens) *
                            (hi - lo) * 0.5 * np.pi * np.sin(np.pi * t)))

    def _type_a_connection_residual(self, phi0, phim, density):
        if phim >= 0:
            return math.nan
        p = self.p
        depth = -phim
        energy = .5*p.electron_temperature_ev*p.mach**2
        pressure = p.ion_pressure_factor*p.ion_temperature_ev
        sound = 2*energy-pressure
        if p.u == 0 and depth*p.emission_temperature_ev < 1e-8*min(
                p.electron_temperature_ev, p.emission_temperature_ev, sound*(sound/(6*energy+pressure))):
            # Integrate density differences from neutral infinity. Factoring
            # sqrt(depth) retains the residual when individual densities round
            # to their upstream values.
            f = np.cos(.5*np.pi*POTENTIAL_NODES)**2
            root_depth = math.sqrt(depth)
            phi = -depth*f*p.emission_temperature_ev
            if pressure == 0:
                ratio = np.sqrt(1-phi/energy)
                ions = -root_depth*f*p.emission_temperature_ev/(energy*ratio*(1+ratio))
            else:
                ions = -root_depth*f*p.emission_temperature_ev*(1/sound+(6*energy-pressure)*phi/(2*sound**3))
            ions *= p.ion_density_m3/p.density_scale_m3

            def scaled_delta(temperature_ratio, sign):
                psi = -depth*f/temperature_ratio
                s0 = math.sqrt(depth/temperature_ratio)
                s = s0*np.sqrt(1-f)
                polynomial = 1-(s*s+s*s0+s0*s0)/3+(s**4+s**3*s0+s*s*s0*s0+s*s0**3+s0**4)/10
                delta_erf = -2*f*polynomial/(np.sqrt(np.pi*temperature_ratio)*(1+np.sqrt(1-f)))
                delta_exp = -root_depth*f/temperature_ratio*(1+psi*(.5+psi*(1/6+psi/24)))
                return delta_exp*(1+sign*erf(s0))+sign*np.exp(psi)*delta_erf

            electrons = .5*density*scaled_delta(p.tau, 1)
            photos = .5*p.emission_density_m3/p.density_scale_m3*math.exp(-phi0)*scaled_delta(1., -1)
            coefficient = .5*(1+erf(math.sqrt(depth/p.tau)))
            pe0 = .5*p.emission_density_m3*math.exp(-phi0)*erfc(math.sqrt(depth))
            neutral = (p.ion_density_m3-pe0)/coefficient/p.density_scale_m3
            rho0 = (neutral-density)*coefficient/root_depth
            integral = float(np.sum(POTENTIAL_WEIGHTS*(ions-electrons-photos)*.5*np.pi*np.sin(np.pi*POTENTIAL_NODES)))
            return -2*(integral+rho0)*p.density_scale_m3/p.ion_density_m3
        return (self._type_a_upper_e2(phi0, phim, density)/depth)*\
               (p.density_scale_m3/p.ion_density_m3)/math.sqrt(depth)


    def _validate_profile_root(self, branch, phi0, phim, density, tolerance=0., field_floor_v_m=0.):
        """Raise unless the root has a real connecting profile; return (band, field deficit).

        With inward electron drift, A/C have E^2<0 in a band next to upstream and are accepted only when every
        enabled criterion holds: tolerance>0 bounds the band width by tolerance*|phi_m| (A) or tolerance*|phi_0| (C);
        field_floor_v_m>0 bounds the field deficit sqrt(-min E^2) inside the band by that external field level. Neither
        accepts a C band that reaches the boundary (E^2<0 there). The band is returned in units of the emission
        temperature and the deficit in V/m; both are 0 otherwise.
        """
        if branch == "B" and phi0 > 0:
            ambient_edge = (
                density * self.p.density_scale_m3 * math.exp(-self.p.u**2)
                / math.sqrt(math.pi * self.p.electron_temperature_ev)
            )
            photo_edge = self.p.emission_density_m3 * math.exp(-phi0) / math.sqrt(math.pi * self.p.emission_temperature_ev)
            if ambient_edge - photo_edge > 128 * np.finfo(float).eps * max(abs(ambient_edge), abs(photo_edge)):
                raise RuntimeError("Type B has negative field squared arbitrarily near upstream infinity")
        # The orbit map has a u*h*log(1/h) density term next to upstream; the separable form is analytic there.
        drifting = branch in ("A", "C") and self.p.u > 0 and not self.separable_electrons
        if drifting and tolerance <= 0 and field_floor_v_m <= 0:
            raise RuntimeError("algebraic root has no semi-infinite profile: inward drift with reflected slow "
                               "electrons makes E^2 negative near neutral infinity; specify zero electron drift "
                               "for the nondrifting model, a positive upstream_band_tolerance, or a positive "
                               "upstream_field_floor_v_m")
        try:
            self._ion_density_hat(max(phi0, 0))
        except ValueError as exc:
            raise RuntimeError("algebraic root blocks the upstream-connected ion flow") from exc
        if branch == "A":
            connection = self._type_a_connection_residual(phi0, phim, density)
            if not math.isfinite(connection):
                raise FloatingPointError("upper connection residual is non-finite")
            if abs(connection) > 1e-7:
                raise RuntimeError("internal minimum does not connect to zero field at infinity")
        def field_squared(side, phi):
            return (-2*self._integrate_rho(branch, side, phim, phi, phi0, phim, density) if branch == "A" else
                    2*self._integrate_rho(branch, side, phi, 0., phi0, phim, density))

        segments = [("monotonic", phi0, 0.)] if branch != "A" else [("lower", phim, phi0), ("upper", phim, 0.)]
        values, lower, upstream = [], [], []
        for side, lo, hi in segments:
            for phi in np.linspace(lo, hi, 129):
                e2 = field_squared(side, phi)
                values.append(e2)
                (lower if side == "lower" else upstream).append((-phi, e2))
        if not np.all(np.isfinite(values)):
            raise FloatingPointError("profile field integration is non-finite")
        threshold = -1e-8*max(1., max(values))
        if not drifting:
            if min(values) < threshold:
                raise RuntimeError("algebraic root has no real connecting field profile")
            return 0., 0.
        if lower and min(e2 for _, e2 in lower) < threshold:
            raise RuntimeError("algebraic root has no real connecting field profile")
        # The band is a tolerance next to upstream. A C root with E^2<0 at the boundary has no real field there (the
        # shallow J=0 root near the B/C junction is one), however small the deficit.
        if branch == "C" and values[0] < 0:
            raise RuntimeError("negative E^2 next to upstream reaches the boundary")
        # The log term makes E^2<0 touch upstream; measure the band by sign (it can be below the threshold for C).
        side = "upper" if branch == "A" else "monotonic"
        reference = -phim if branch == "A" else -phi0
        for j in range(1, 49):
            depth = reference*.5**j
            upstream.append((depth, field_squared(side, -depth)))
        if not all(math.isfinite(e2) for _, e2 in upstream):
            raise FloatingPointError("profile field integration is non-finite")
        band = max((depth for depth, e2 in upstream if e2 < 0), default=0.)
        if band > 0:
            outside = min((depth for depth, _ in upstream if depth > band), default=reference)
            for _ in range(40):
                mid = .5*(band+outside)
                if field_squared(side, -mid) < 0:
                    band = mid
                else:
                    outside = mid
        # Outside the band E^2>=0, so the sampled upstream minimum is the deficit inside the band.
        e2_scale = QE*self.p.density_scale_m3*self.p.emission_temperature_ev/EPS0
        deficit = math.sqrt(max(0., -min(e2 for _, e2 in upstream))*e2_scale)
        if tolerance > 0 and band > tolerance*reference:
            raise RuntimeError("negative E^2 next to upstream is wider than upstream_band_tolerance allows")
        if field_floor_v_m > 0 and deficit > field_floor_v_m:
            raise RuntimeError("the field deficit inside the upstream band exceeds upstream_field_floor_v_m")
        return float(band), float(deficit)


    def _densities_hat_type_a_side(
        self,
        phi_hat: np.ndarray,
        phi0_hat: float,
        n_swe_inf_hat: float,
        phi_m_hat: float,
        side: TypeASide,
    ) -> Dict[str, np.ndarray]:
        p = self.p
        phi_hat = np.asarray(phi_hat, dtype=float)
        tau = p.tau
        source_density_hat = p.emission_density_m3 / p.density_scale_m3

        n_swi_hat = self._ion_density_hat(phi_hat)

        free, reflected = self._electron_density(phi_hat / tau, phi_m_hat / tau)
        n_swe_f_hat = n_swe_inf_hat * free
        s_phe = np.sqrt(np.maximum(0.0, phi_hat - phi_m_hat))
        n_phe_f_hat = 0.5 * source_density_hat * np.exp(phi_hat - phi0_hat) * (1.0 - erf(s_phe))

        if side == "lower":
            n_swe_r_hat = np.zeros_like(phi_hat)
            n_phe_c_hat = source_density_hat * np.exp(phi_hat - phi0_hat) * erf(s_phe)
        elif side == "upper":
            n_swe_r_hat = n_swe_inf_hat * reflected
            n_phe_c_hat = np.zeros_like(phi_hat)
        else:
            raise ValueError(f"unknown Type-A side: {side}")

        return {
            "n_swi_hat": n_swi_hat,
            "n_swe_f_hat": n_swe_f_hat,
            "n_swe_r_hat": n_swe_r_hat,
            "n_phe_f_hat": n_phe_f_hat,
            "n_phe_c_hat": n_phe_c_hat,
        }


    def _densities_hat(
        self,
        branch: Branch,
        phi_hat: np.ndarray,
        phi0_hat: float,
        n_swe_inf_hat: float,
        phi_m_hat: float | None = None,
    ) -> Dict[str, np.ndarray]:
        p = self.p
        phi_hat = np.asarray(phi_hat, dtype=float)
        tau = p.tau
        source_density_hat = p.emission_density_m3 / p.density_scale_m3
        n_swi_hat = self._ion_density_hat(phi_hat)

        if branch == "A":
            raise ValueError(
                "Type A requires side-resolved densities; use _densities_hat_type_a_side()."
            )
        elif branch == "B":
            s_phe = np.sqrt(np.maximum(0.0, phi_hat))
            free, _ = self._electron_density(phi_hat / tau, 0.0)
            n_swe_f_hat = n_swe_inf_hat * free
            n_swe_r_hat = np.zeros_like(phi_hat)
            n_phe_f_hat = (
                0.5 * source_density_hat * np.exp(phi_hat - phi0_hat) * (1.0 - erf(s_phe))
            )
            n_phe_c_hat = source_density_hat * np.exp(phi_hat - phi0_hat) * erf(s_phe)
        elif branch == "C":
            free, reflected = self._electron_density(phi_hat / tau, phi0_hat / tau)
            s_phe = np.sqrt(np.maximum(0.0, phi_hat - phi0_hat))
            n_swe_f_hat = n_swe_inf_hat * free
            n_swe_r_hat = n_swe_inf_hat * reflected
            n_phe_f_hat = 0.5 * source_density_hat * np.exp(phi_hat - phi0_hat) * erfc(s_phe)
            n_phe_c_hat = np.zeros_like(phi_hat)
        else:
            raise ValueError(f"unknown branch: {branch}")

        return {
            "n_swi_hat": n_swi_hat,
            "n_swe_f_hat": n_swe_f_hat,
            "n_swe_r_hat": n_swe_r_hat,
            "n_phe_f_hat": n_phe_f_hat,
            "n_phe_c_hat": n_phe_c_hat,
        }


    @staticmethod
    def _rho_hat_from_densities(dens: Dict[str, np.ndarray]) -> np.ndarray:
        return (
            dens["n_swi_hat"]
            - dens["n_swe_f_hat"]
            - dens["n_swe_r_hat"]
            - dens["n_phe_f_hat"]
            - dens["n_phe_c_hat"]
        )
