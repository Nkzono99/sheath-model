from __future__ import annotations
from sheath_model import SheathSolver

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import erfc

from sheath_model import ZhaoParams, EquilibriumResult, SearchDiagnostics
from sheath_model._zhao_native import local


class ZhaoSolverTests(unittest.TestCase):
    def test_defaults_use_surface_normal_drift(self) -> None:
        params = ZhaoParams(sun_elevation_deg=10.0)

        expected = params.solar_wind_speed_mps * math.sin(math.radians(10.0))
        self.assertEqual(params.electron_drift_mode, "normal")
        self.assertEqual(params.ion_drift_mode, "normal")
        self.assertAlmostEqual(params.electron_drift_mps, expected)
        self.assertAlmostEqual(params.ion_entry_speed_mps, expected)

    def test_swe_current_term_matches_direct_integral(self) -> None:
        params = ZhaoParams(sun_elevation_deg=60.0)

        n_swe_inf_m3 = 7.5e6
        a_swe = 0.35

        integral, _ = quad(
            lambda x: (params.v_swe_th_mps * x + params.electron_drift_mps) * math.exp(-(x ** 2)) / math.sqrt(math.pi),
            a_swe,
            math.inf,
        )
        direct = n_swe_inf_m3 * integral / (params.v_emission_th_mps / (2.0 * math.sqrt(math.pi)))

        # Set a trial C barrier that selects this exact cutoff at upstream.
        surface = -(a_swe + params.u)**2 * params.electron_temperature_ev
        root = EquilibriumResult(params, "C", surface, surface, n_swe_inf_m3, 0., SearchDiagnostics())
        flux = local(root, 0., False, b"f")["flux"][3]
        self.assertAlmostEqual(-flux / (params.v_emission_th_mps / (2.0 * math.sqrt(math.pi))), direct, places=7)

    def test_type_c_emitted_density_keeps_erfc_cutoff(self) -> None:
        params = ZhaoParams(sun_elevation_deg=10.0)

        phi0_hat = -2.2
        phi_hat = np.array([phi0_hat, phi0_hat + 0.5, phi0_hat + 2.0])
        surface = phi0_hat*params.emission_temperature_ev
        root = EquilibriumResult(params, "C", surface, surface, 0.1*params.density_scale_m3, 0., SearchDiagnostics())
        dens = root.density(phi_hat*params.emission_temperature_ev)

        expected = 0.5 * math.sin(params.alpha_rad) * np.exp(phi_hat - phi0_hat) * erfc(np.sqrt(phi_hat - phi0_hat))
        np.testing.assert_allclose(dens.emitted_free_m3/params.density_scale_m3, expected, rtol=1e-12, atol=0.0)

    def test_nondrifting_type_c_reference_cases(self) -> None:
        out_5 = SheathSolver().solve_equilibrium(ZhaoParams(sun_elevation_deg=5.0, electron_drift_mode='zero'), branch='C')
        out_10 = SheathSolver().solve_equilibrium(ZhaoParams(sun_elevation_deg=10.0, electron_drift_mode='zero'), branch='C')

        self.assertLess(out_5.surface_potential_v / out_5.inputs.emission_temperature_ev, -5.0)
        self.assertGreater(out_5.surface_potential_v / out_5.inputs.emission_temperature_ev, -7.0)
        self.assertLess(out_10.surface_potential_v / out_10.inputs.emission_temperature_ev, -1.5)
        self.assertGreater(out_10.surface_potential_v / out_10.inputs.emission_temperature_ev, -3.0)
        self.assertGreater(out_10.ambient_electron_density_m3, 0.0)

    def test_zero_sun_elevation_normal_drift_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "degenerate"):
            SheathSolver().solve_equilibrium(ZhaoParams(sun_elevation_deg=0.0))


if __name__ == "__main__":
    unittest.main()
