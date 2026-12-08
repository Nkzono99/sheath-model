"""Drifting reflected electrons: A/C are rejected by default and accepted with a measured upstream band."""
from __future__ import annotations

import math
import unittest

from sheath_model import FixedEntryParams, ProfileOptions, SearchFailure, SearchOptions, SheathSolver
from sheath_model._physics import SheathPhysics

QE, ME = 1.602176634e-19, 9.1093837139e-31
# Regolith test conditions: n=5 cm^-3, Te=10 eV, 400 km/s normal wind, 4.5 uA/m^2 photoelectrons at 2.2 eV.
SOURCE_DENSITY = 2.0 * math.sqrt(math.pi) * (4.5e-6 / QE) / math.sqrt(2.0 * QE * 2.2 / ME)


def params(drift: float, photoelectrons: bool = True) -> FixedEntryParams:
    return FixedEntryParams(ion_density_m3=5.0e6, electron_temperature_ev=10.0, electron_drift_mps=drift,
                            ion_entry_speed_mps=4.0e5,
                            emission_density_m3=SOURCE_DENSITY if photoelectrons else 0.0)


class UpstreamBandTests(unittest.TestCase):
    strict = SheathSolver()
    tolerant = SheathSolver(search=SearchOptions(upstream_band_tolerance=0.15))
    # Upstream boundary where the sheath field has fallen to an external level (motional field ~2 mV/m).
    floor = SheathSolver(search=SearchOptions(upstream_field_floor_v_m=1.0e-3))
    tight = SheathSolver(search=SearchOptions(upstream_field_floor_v_m=1.0e-4))

    def test_drifting_type_a_needs_tolerance(self) -> None:
        with self.assertRaises(SearchFailure):
            self.strict.solve_equilibrium(params(4.0e5), branch="A")
        with self.assertRaises(SearchFailure):
            SheathSolver(search=SearchOptions(upstream_band_tolerance=0.02)).solve_equilibrium(params(4.0e5), branch="A")

        root = self.tolerant.solve_equilibrium(params(4.0e5), branch="A")
        # Algebraic root solved without the semi-infinite upstream check (independent of this acceptance path).
        self.assertAlmostEqual(root.surface_potential_v, 6.0383, delta=1e-3)
        self.assertAlmostEqual(root.minimum_potential_v, -0.7862, delta=1e-3)
        self.assertGreater(root.upstream_negative_band_v, 0.040)
        self.assertLess(root.upstream_negative_band_v, 0.065)
        self.assertEqual(self.tolerant.solve_equilibrium(params(4.0e5)).branch, "A")

        profile = self.tolerant.build_profile(root)
        self.assertLess(float(profile.potential_v[-1]), -root.upstream_negative_band_v)
        # A smaller margin follows the upstream branch closer to the band edge.
        closer = SheathSolver(search=SearchOptions(upstream_band_tolerance=0.15),
                              profile=ProfileOptions(zmax_hat=600., upstream_band_margin=0.005)).build_profile(root)
        self.assertGreater(float(closer.potential_v[-1]), float(profile.potential_v[-1]))
        self.assertLess(float(closer.potential_v[-1]), -root.upstream_negative_band_v)
        self.assertGreater(float(closer.z_m[-1]), float(profile.z_m[-1]))
        with self.assertRaises(ValueError):
            ProfileOptions(upstream_band_margin=1.0)

    def test_field_floor_accepts_small_deficit(self) -> None:
        root = self.floor.solve_equilibrium(params(4.0e5), branch="A")
        self.assertAlmostEqual(root.surface_potential_v, 6.0383, delta=1e-3)
        # The field deficit inside the A band is about 0.67 mV/m, below the motional field.
        self.assertGreater(root.upstream_field_deficit_v_m, 5.0e-4)
        self.assertLess(root.upstream_field_deficit_v_m, 9.0e-4)
        self.assertGreater(root.upstream_negative_band_v, 0.040)
        with self.assertRaises(SearchFailure):
            self.tight.solve_equilibrium(params(4.0e5), branch="A")
        shallow = self.tight.solve_equilibrium(params(4.0e5, photoelectrons=False), branch="C")
        self.assertGreater(shallow.upstream_field_deficit_v_m, 2.0e-5)
        self.assertLess(shallow.upstream_field_deficit_v_m, 6.0e-5)
        with self.assertRaises(ValueError):
            SearchOptions(upstream_field_floor_v_m=-1.0)

    def test_drifting_type_c_band_is_shallow(self) -> None:
        with self.assertRaises(SearchFailure):
            self.strict.solve_equilibrium(params(4.0e5, photoelectrons=False), branch="C")
        root = self.tolerant.solve_equilibrium(params(4.0e5, photoelectrons=False), branch="C")
        self.assertAlmostEqual(root.surface_potential_v, -7.3403, delta=1e-3)
        self.assertGreater(root.upstream_negative_band_v, 0.0)
        self.assertLess(root.upstream_negative_band_v, 0.005)

    def test_field_floor_rejects_c_band_reaching_the_boundary(self) -> None:
        # This emission density makes phi0 = -1 mV solve neutrality and J=0 next to the B/C junction. Its negative-E^2
        # band spans the whole profile, so there is no boundary field, although the deficit is below the floor.
        p = FixedEntryParams(ion_density_m3=5.0e6, electron_temperature_ev=10.0, electron_drift_mps=4.0e5,
                             ion_entry_speed_mps=4.0e5, emission_density_m3=4.817562868255486e6)
        physics = SheathPhysics(p)
        shallow = -1.0e-3/p.emission_temperature_ev
        with self.assertRaisesRegex(RuntimeError, "reaches the boundary"):
            physics._validate_profile_root("C", shallow, shallow, 4.244218506176301e6/physics.p.density_scale_m3,
                                           field_floor_v_m=2.0e-3)
        # The search skips it for the C root, whose band stays next to upstream.
        root = SheathSolver(search=SearchOptions(upstream_field_floor_v_m=2.0e-3)).solve_equilibrium(p, branch="C")
        self.assertAlmostEqual(root.surface_potential_v, -1.2236, delta=1e-3)
        self.assertGreater(root.upstream_negative_band_v, 0.0)
        self.assertLess(root.upstream_negative_band_v, 0.02)

    def test_tolerance_does_not_change_zero_drift_roots(self) -> None:
        reference = self.strict.solve_equilibrium(params(0.0), branch="A")
        root = self.tolerant.solve_equilibrium(params(0.0), branch="A")
        self.assertEqual(root.surface_potential_v, reference.surface_potential_v)
        self.assertEqual(root.upstream_negative_band_v, 0.0)
        self.assertEqual(self.floor.solve_equilibrium(params(0.0), branch="A").upstream_field_deficit_v_m, 0.0)
        with self.assertRaises(ValueError):
            SearchOptions(upstream_band_tolerance=1.0)


if __name__ == "__main__":
    unittest.main()
