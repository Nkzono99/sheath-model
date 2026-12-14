"""Check the native Zhao interface against integral identities and caller-owned arrays."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.integrate import trapezoid

from sheath_model import EquilibriumAtlas, ProfileOptions, SheathSolver, ZhaoParams
from sheath_model.atlas import parameter_key, params_from_key


class ZhaoBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = ZhaoParams(electron_drift_mode="zero")
        cls.profile = SheathSolver().solve_profile(cls.params, branch="A")

    def test_all_species_moments_and_directional_support(self):
        for fraction in (0.3, 1.8):
            z = self.profile.turning_height_m*fraction
            data = self.profile.vdf(z, n_v=40000)
            moments = self.profile.fluxes(z)
            self.assertEqual(moments["swe_reflected_active"], fraction > 1.)
            self.assertEqual(moments["phe_captured_active"], fraction < 1.)
            densities = dict(swe=moments["n_swe_f_m3"] + moments["n_swe_r_m3"],
                             phe=moments["n_phe_f_m3"] + moments["n_phe_c_m3"], swi=moments["n_swi_m3"])
            for name, density in densities.items():
                with self.subTest(species=name, z=z):
                    v, g = data[name]["vz_mps"], data[name]["g_total"]
                    self.assertEqual(len(v), 40001)
                    self.assertAlmostEqual(trapezoid(g, v)/density, 1., delta=3e-4)
                    self.assertAlmostEqual(trapezoid(v*g, v)/moments[f"Gamma_{name}_signed_m2s"], 1., delta=3e-4)
                    if name != "swi":
                        parts = [part for key, part in data[name].items() if key.startswith("g_") and key != "g_total"]
                        np.testing.assert_array_equal(sum(parts), g)
            self.assertEqual(moments["Gamma_swe_reflected_incoming_m2s"], -moments["Gamma_swe_reflected_outgoing_m2s"])
            self.assertEqual(moments["Gamma_phe_captured_returning_m2s"], -moments["Gamma_phe_captured_outgoing_m2s"])
            self.assertLess(abs(moments["J_net_Apm2"]), 1.e-14)
        self.assertEqual(set(self.profile.vdf(0., species="phe")), {"state", "species", "phe"})
        with self.assertRaises(ValueError):
            self.profile.vdf(0., n_v=200)

    def test_density_shapes_and_segment_checks(self):
        root = self.profile.equilibrium
        potential = np.linspace(root.minimum_potential_v, root.surface_potential_v, 6).reshape(2, 3)[:, ::-1]
        values = root.density(potential, side="lower")
        self.assertEqual(values.ion_m3.shape, (2, 3))
        self.assertEqual(root.density([]).ion_m3.shape, (0,))
        self.assertEqual(float(root.density(root.minimum_potential_v).ion_m3), values.ion_m3[0, -1])
        self.assertEqual(values.ion_m3[1, 0], self.profile.density.ion_m3[0])
        np.testing.assert_array_equal(values.electron_reflected_m3, 0.)
        with self.assertRaises(ValueError):
            root.density(potential, side="upper")
        with self.assertRaises(ValueError):
            root.density(np.nan)
        with self.assertRaises(ValueError):
            self.profile.density.ion_m3[0] = 1.

    def test_offset_does_not_disturb_the_turning_point(self):
        root = self.profile.equilibrium
        opts = ProfileOptions(type_a_phi_m_eps_hat=1.e-3)
        profile = SheathSolver(profile=opts).build_profile(root)
        self.assertLess(len(profile.z_m), len(self.profile.z_m))
        self.assertEqual(profile.turning_height_m, self.profile.turning_height_m)
        self.assertEqual(profile.sample(profile.turning_height_m)["phi_V"], root.minimum_potential_v)
        self.assertEqual(profile.sample(profile.turning_height_m)["E_Vpm"], 0.)
        self.assertEqual(profile.potential_v[-1], self.profile.potential_v[-1])

    def test_atlas_component_and_spectrum_filter(self):
        key = parameter_key(self.params)
        fixed = params_from_key(key, self.params)
        np.testing.assert_allclose(parameter_key(fixed), key, atol=1e-14)
        atlas = EquilibriumAtlas()
        atlas.add(self.profile.equilibrium, component=9)
        point, = atlas.points
        self.assertEqual(point.component, 9)
        tagged = replace(point, spectrum_shape=(0., 1., 1.))
        atlas = EquilibriumAtlas([tagged, point])
        self.assertEqual(atlas.neighbors(self.params, "A"), [point])
        predicted, = atlas.predictions(self.params, "A")
        np.testing.assert_allclose(predicted, point.coordinates, atol=1e-13)
        atlas.add(self.profile.equilibrium)
        self.assertEqual(atlas.points, (tagged, point))
        found = SheathSolver(equilibrium_atlas=atlas).solve_equilibrium(self.params)
        self.assertEqual(found.diagnostics.atlas_hits[0], 1)

    def test_candidate_exclusion_and_bounds(self):
        candidates = SheathSolver().solve_equilibrium_candidates(ZhaoParams(), branch="A")
        self.assertFalse(candidates.candidates)
        self.assertTrue(candidates.diagnostics.excluded[0])
        for invalid in (0, False, None, 2**32):
            with self.assertRaises(ValueError):
                SheathSolver().solve_equilibrium_candidates(self.params, max_roots=invalid)
