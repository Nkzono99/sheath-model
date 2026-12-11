"""Zhao et al. (2021) Eq. (5) background electrons (electron_distribution="separable")."""
from __future__ import annotations

import math
import unittest

import numpy as np

from sheath_model import EquilibriumAtlas, SearchFailure, SheathSolver, ZhaoParams
from sheath_model._orbits import electron_density, separable_electron_density


class SeparableElectronTests(unittest.TestCase):
    solver = SheathSolver()

    def test_maps_agree_without_drift_and_at_upstream(self) -> None:
        psi = np.linspace(-3.0, 1.5, 31)
        orbit_free, orbit_reflected = electron_density(psi, -3.2, 0.0)
        free, reflected = separable_electron_density(psi, -3.2, 0.0)
        np.testing.assert_allclose(free, orbit_free, rtol=1e-14, atol=0)
        # Reflected electrons exist only at or below upstream potential.
        np.testing.assert_allclose(reflected[psi <= 0], orbit_reflected[psi <= 0], rtol=1e-14, atol=0)
        for drift in (0.2, 1.3):
            np.testing.assert_allclose(separable_electron_density(0.0, -0.7, drift),
                                       electron_density(0.0, -0.7, drift), rtol=1e-10)

    def test_zhao_reference_roots(self) -> None:
        # Solved independently from Zhao's neutrality, zero current and E^2=0 at infinity; 60 deg is Zhao Fig. 5a.
        for elevation, surface, minimum in ((60.0, 2.9712, -0.8169), (90.0, 3.5541, -0.6915), (20.0, -0.3552, -1.5648)):
            with self.subTest(elevation=elevation):
                root = self.solver.solve_equilibrium(
                    ZhaoParams(sun_elevation_deg=elevation, electron_distribution="separable"), branch="A")
                self.assertAlmostEqual(root.surface_potential_v, surface, delta=1e-3)
                self.assertAlmostEqual(root.minimum_potential_v, minimum, delta=1e-3)
                self.assertEqual(root.upstream_negative_band_v, 0.0)
        with self.assertRaises(SearchFailure):
            self.solver.solve_equilibrium(ZhaoParams(sun_elevation_deg=60.0), branch="A")

    def test_vdf_moments_match_densities_and_fluxes(self) -> None:
        profile = self.solver.solve_profile(ZhaoParams(electron_distribution="separable"), branch="A")
        turning = profile.turning_height_m
        fluxes = []
        for z in (0.3*turning, 2.0*turning, 0.0):
            with self.subTest(z=z):
                state = profile.sample(z)
                vdf = profile.vdf(z, species="swe", n_v=40001)["swe"]
                v, g = vdf["vz_mps"], vdf["g_total"]
                density = float(state["n_swe_f_m3"]) + float(state["n_swe_r_m3"])
                self.assertAlmostEqual(np.trapezoid(g, v)/density, 1.0, delta=2e-4)
                flux = profile.fluxes(z)
                self.assertAlmostEqual(np.trapezoid(v*g, v)/flux["Gamma_swe_signed_m2s"], 1.0, delta=2e-4)
                fluxes.append(flux["Gamma_swe_free_incoming_m2s"])
        # Eq. (5) is not a Vlasov solution: the free electron flux reaching the surface differs from above the minimum.
        self.assertGreater(abs(fluxes[2]/fluxes[1] - 1), 0.05)

    def test_atlas_refuses_separable_electrons(self) -> None:
        with self.assertRaises(ValueError):
            SheathSolver(equilibrium_atlas=EquilibriumAtlas()).solve_equilibrium(
                ZhaoParams(electron_distribution="separable"), branch="A")
        with self.assertRaises(ValueError):
            self.solver.solve_equilibrium(ZhaoParams(electron_distribution="exact"))


if __name__ == "__main__":
    unittest.main()
