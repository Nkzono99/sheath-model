"""Geometry changes at fixed parallel wind and incidence-corrected emission."""

import unittest

import numpy as np

from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_disk,
    solve_crossflow_sphere,
)
from sheath_model._constants import QE


class ReprojectionTests(unittest.TestCase):
    def test_disk_to_sphere_and_back(self):
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 3.5, 400.e3),), 20.e6, 400.e3, 10.)
        source = MaxwellianEmission(36.e-6/QE, 2.2)
        disk = solve_crossflow_disk(wind, source, exterior="nonlinear")
        args = dict(radius_m=1.e6, transverse_speed_mps=2.7e5, solar_cosine=.35)
        sphere = disk.reproject(**args)
        direct = solve_crossflow_sphere(wind, source, exterior="nonlinear", **args)
        back = sphere.reproject(radius_m=disk.radius_m, transverse_speed_mps=disk.transverse_speed_mps)
        z = [0., 5., 80., 5.e5, 2.e6]
        for actual, expected in ((sphere, direct), (back, disk)):
            self.assertEqual(actual.layer.branch, "B")
            self.assertIs(actual.similarity.layer, actual.layer)
            self.assertEqual(actual.solar_cosine, expected.solar_cosine)
            self.assertEqual(actual.radius_m, expected.radius_m)
            self.assertEqual(actual.transverse_speed_mps, expected.transverse_speed_mps)
            self.assertEqual(actual.field_bounds_v_m, expected.field_bounds_v_m)
            self.assertEqual(actual.potential_integral_vm, expected.potential_integral_vm)
            self.assertEqual(actual.exterior_voltage_at(7.e5), expected.exterior_voltage_at(7.e5))
            np.testing.assert_array_equal(actual.mode_voltage_v, expected.mode_voltage_v)
            np.testing.assert_array_equal(actual.mode_reach_m, expected.mode_reach_m)
            a, b = actual.profile_at(z), expected.profile_at(z)
            for key in ("potential_v", "electric_field_v_m", "cell_charge_c_m3", "cell_electron_density_m3"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

        # Each result owns independent copies of both the arrays and native state.
        self.assertFalse(np.shares_memory(disk.similarity.potential_v, sphere.similarity.potential_v))
        self.assertFalse(np.shares_memory(disk.layer.potential_v, sphere.layer.potential_v))
        self.assertIsNot(disk._solution, sphere._solution)
        self.assertIsNone(disk.solar_cosine)
        for key, value in (("radius_m", 0.), ("transverse_speed_mps", np.inf), ("solar_cosine", 0.),
                           ("solar_cosine", np.nan), ("solar_cosine", 1.1)):
            with self.assertRaises(ValueError):
                disk.reproject(**{**args, key: value})
        self.assertEqual(disk.exterior_voltage_at(8.e5), back.exterior_voltage_at(8.e5))

    def test_linear_exterior_rejected(self):
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 12., 400.e3),), 20.e6, 400.e3, 10.)
        disk = solve_crossflow_disk(wind, MaxwellianEmission(36.e-6/QE, 2.2))
        with self.assertRaisesRegex(ValueError, "nonlinear"):
            disk.reproject(radius_m=1.e6, transverse_speed_mps=2.7e5)
