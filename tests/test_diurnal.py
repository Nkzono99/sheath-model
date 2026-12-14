from dataclasses import replace
import math
import unittest

import numpy as np

from sheath_model import (
    DiurnalWind, FixedReservoir, KappaElectrons, MaxwellianElectrons, MaxwellianEmission,
    RarefactionSecondaries, RarefactionWind, solve_crossflow_layer, solve_diurnal_cycle,
    solve_diurnal_sheath, solve_rarefaction_sheath,
)
from sheath_model._constants import ME, MP, QE

FLUX = 64e6 * math.sqrt(QE * 2.2 / (2 * math.pi * ME))
WIND = DiurnalWind(8.7e6, 12., 468e3, FLUX, rarefaction_kappa=4.5,
                   rarefaction_secondaries=RarefactionSecondaries(1.2))


class DiurnalTest(unittest.TestCase):
    def test_local_time(self):
        points = solve_diurnal_cycle(WIND, [0, 6, 12, 18, 24])
        self.assertEqual([p.solar_elevation_deg for p in points], [-90., 0., 90., 0., -90.])
        self.assertEqual(points[0], points[-1])
        self.assertEqual(points[1], points[3])
        self.assertEqual(points[1].photo_flux_m2_s, 0.)
        self.assertEqual(points[0].ion_speed_mps, -468e3)
        self.assertEqual(points[2].photo_flux_m2_s, FLUX)
        self.assertIsNone(points[0].profile)
        self.assertEqual(points[0].crossflow_status, -1)
        self.assertEqual(points[2].rarefaction_status, -1)
        for s in points:
            self.assertLess(abs(s.selected.net_current_a_m2), 1.e-7 * QE * s.selected.electron_flux_m2_s)
            self.assertEqual(s.selected, s.estimate)

    def test_night_profile(self):
        direct = solve_rarefaction_sheath(RarefactionWind((KappaElectrons(8.7e6, 8., 4.5),), -468e3),
                                          secondaries=WIND.rarefaction_secondaries)
        s = solve_diurnal_sheath(WIND, -90., with_profile=True)
        self.assertEqual((s.model, s.branch), ("rarefaction", "A"))
        self.assertAlmostEqual(s.selected.wall_potential_v, direct.wall_potential_v, places=7)
        self.assertAlmostEqual(s.profile.potential_v[0], s.selected.wall_potential_v)
        self.assertLess(s.profile.potential_v.min(), s.profile.potential_v[0])
        self.assertTrue(np.all(np.diff(s.profile.height_m) > 0))
        np.testing.assert_allclose(s.exterior.density_m3, direct.wave_density_m3, rtol=1.e-9)
        np.testing.assert_allclose(s.exterior.potential_v, direct.wave_potential_v, atol=1.e-7)

    def test_day_profile(self):
        s = solve_diurnal_sheath(WIND, 90., with_profile=True)
        layer = solve_crossflow_layer(FixedReservoir((MaxwellianElectrons(8.7e6, 12., 468e3),), 8.7e6, 468e3, 0.),
                                     MaxwellianEmission(FLUX, 2.2))
        self.assertEqual(s.model, "crossflow")
        self.assertAlmostEqual(s.selected.wall_potential_v, layer.wall_potential_v)
        self.assertAlmostEqual(s.selected.wall_field_v_m, layer.electric_field_v_m[0])
        np.testing.assert_allclose(s.profile.electron_density_m3, layer.electron_density_m3)
        np.testing.assert_allclose(s.profile.ion_density_m3, WIND.density_m3)
        self.assertEqual(s.exterior_status, 0)
        self.assertAlmostEqual(s.exterior.potential_v[0], s.selected.edge_potential_v)
        self.assertAlmostEqual(s.exterior.potential_v[-1], 0.)

    def test_linear_fallback(self):
        s = solve_diurnal_sheath(WIND, 7.75, with_profile=True)
        self.assertEqual(s.model, "crossflow")
        self.assertEqual(s.exterior_status, 0)
        self.assertTrue(s.linear_exterior)
        self.assertAlmostEqual(s.profile.potential_v[0], s.selected.wall_potential_v)
        self.assertAlmostEqual(s.exterior.potential_v[0], s.selected.edge_potential_v)
        self.assertEqual(s.exterior.potential_v[-1], 0.)
        self.assertTrue(np.all(np.diff(s.exterior.speed_mps) > 0))

    def test_overlap(self):
        angle = math.degrees(math.asin(math.sqrt(QE * 12. / MP) / WIND.speed_mps))
        left, right = [solve_diurnal_sheath(WIND, angle + delta) for delta in (-1.e-6, 1.e-6)]
        self.assertEqual((left.model, right.model), ("rarefaction", "crossflow"))
        self.assertGreater(abs(left.selected.wall_potential_v - right.selected.wall_potential_v), 5.)
        self.assertLess(abs(left.estimate.wall_potential_v - right.estimate.wall_potential_v), 1.e-4)
        for s in (left, right):
            self.assertAlmostEqual(s.crossflow_weight, .5, places=5)
            self.assertIsNotNone(s.rarefaction)
            self.assertIsNotNone(s.crossflow)
            self.assertLess(abs(s.estimate.net_current_a_m2), 1.e-7 * QE * s.estimate.electron_flux_m2_s)
        hard = solve_diurnal_sheath(replace(WIND, mach_half_width=0.), angle - 1.e-6)
        self.assertIsNone(hard.crossflow)
        self.assertEqual(hard.selected, left.selected)
        a, b = [solve_diurnal_sheath(WIND, angle + d, with_profile=True) for d in (-1.e-6, 1.e-6)]
        self.assertLess(abs(a.estimate.wall_potential_v - b.estimate.wall_potential_v), 1.e-4)

    def test_geometry_and_no_photoemission(self):
        p, q = solve_diurnal_cycle(WIND, [2., 22.], latitude_deg=90., declination_deg=-20., with_profile=True)
        self.assertAlmostEqual(p.solar_elevation_deg, -20.)
        np.testing.assert_allclose(p.profile.potential_v, q.profile.potential_v)
        bare = solve_diurnal_sheath(DiurnalWind(8.7e6, 12., 468e3, 0.), 30., with_profile=True)
        self.assertEqual(bare.model, "rarefaction")
        self.assertEqual(bare.exterior.speed_mps.size, 0)
        self.assertEqual(bare.selected.escaping_flux_m2_s, 0.)

    def test_unsorted_cycle_with_repeated_elevations(self):
        hours = [2., 9., 22., 0., 15., 2., 24., 8.]
        seq = solve_diurnal_cycle(WIND, hours)
        self.assertEqual(seq[0], seq[2])
        self.assertEqual(seq[0], seq[5])
        self.assertEqual(seq[1], seq[4])
        self.assertEqual(seq[3], seq[6])
        for h, s in zip(hours, seq):
            self.assertAlmostEqual(s.solar_elevation_deg, 90. - 15. * abs(h - 12.))
        self.assertNotEqual(seq[-1].selected.wall_potential_v, seq[1].selected.wall_potential_v)

    def test_validation(self):
        for hours in ([], [24.01], [-1.], [math.nan], [[1.]]):
            with self.assertRaises(ValueError):
                solve_diurnal_cycle(WIND, hours)
        for field, value in (("speed_mps", 0.), ("rarefaction_kappa", 1.5), ("mach_half_width", 1.),
                             ("zenith_photo_flux_m2_s", -1.), ("electron_temperature_ev", math.inf)):
            with self.assertRaises(ValueError):
                solve_diurnal_sheath(replace(WIND, **{field: value}), 90.)
        with self.assertRaises(ValueError):
            solve_diurnal_sheath(WIND, 91.)
        with self.assertRaises(ValueError):
            solve_diurnal_cycle(WIND, [12.], latitude_deg=-91.)
