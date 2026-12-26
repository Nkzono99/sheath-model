import math
import unittest
from dataclasses import replace

import numpy as np

from sheath_model import SurfaceShadow, WallReflection, solve_kinetic_line
from sheath_model.field_line import (FieldLineWind, evaluate_field_line_boundary, prepare_field_line,
                                     solve_field_line_contact)

WIND = FieldLineWind(1737.4e3, 8.7e6, 12., 468e3, 1.58822518786716e13)
X = -0.5


def balance(contact):
    return (contact.electron_flux_m2_s - contact.escaping_flux_m2_s) / contact.ion_flux_m2_s


class RoughSurfaceTest(unittest.TestCase):
    def test_smith_table(self):
        table = SurfaceShadow.smith(20., [5., 30., 50., 65., 80.])
        w = math.tan(math.radians(20.))
        for angle, share in zip(table.zenith_deg, table.fraction):
            # Smith (1967): 1 - (1 - erfc(a)/2)/(1 + L), L = (exp(-a**2)/(a sqrt(pi)) - erfc(a))/2, a = cot/(sqrt(2) w)
            a = 1 / (math.tan(math.radians(angle)) * math.sqrt(2) * w)
            lam = (math.exp(-a * a) / (a * math.sqrt(math.pi)) - math.erfc(a)) / 2
            self.assertAlmostEqual(share, 1 - (1 - math.erfc(a) / 2) / (1 + lam), places=14)
        self.assertLess(table.fraction[1], 1e-3)
        self.assertAlmostEqual(table.fraction[2], 0.012, delta=1e-3)
        self.assertAlmostEqual(table.fraction[3], 0.132, delta=1e-3)
        self.assertAlmostEqual(table.fraction[4], 0.516, delta=1e-3)
        full = SurfaceShadow.smith(20.)
        self.assertTrue((np.diff(full.fraction) >= 0).all())
        self.assertLess(max(full.fraction), 1.)

    def test_invalid_tables(self):
        for zenith, share in (([10., 5.], [0.1, 0.2]), ([10.], [1.]), ([10.], [-0.1]), ([95.], [0.1]), ([10., 20.], [0.1])):
            with self.assertRaises(ValueError):
                SurfaceShadow(zenith, share)
        with self.assertRaises(ValueError):
            SurfaceShadow.smith(0.)
        with self.assertRaises(ValueError):
            solve_field_line_contact(replace(WIND, shadow=WallReflection(0., 0.2)), X)
        with self.assertRaises(ValueError):
            solve_field_line_contact(replace(WIND, photo_kappa=1.5), X)

    def test_power_law_tail(self):
        cold = replace(WIND, photo_temperature_ev=0.75)
        maxwell = solve_field_line_contact(cold, X)
        tailed = solve_field_line_contact(replace(cold, photo_kappa=3.3), X)
        self.assertGreater(tailed.source_flux_m2_s, maxwell.source_flux_m2_s)
        self.assertGreater(tailed.edge_v, maxwell.edge_v)
        self.assertAlmostEqual(balance(tailed), 1., delta=1e-5)
        # The emission bins resolve the tail: twice as many leave the edge where it was.
        fine = solve_field_line_contact(replace(cold, photo_kappa=3.3), X, bins=64)
        self.assertAlmostEqual(fine.edge_v, tailed.edge_v, delta=5e-3)
        # Next to the tangent the contact outruns all but the far tail, and the valley is shallower than a rounding
        # error of the potentials.
        first = solve_field_line_contact(replace(cold, photo_kappa=3.3), -0.9999247, transition="poisson",
                                         cone_angle_deg=45., side=-1)
        self.assertAlmostEqual(balance(first), 1., delta=1e-5)
        self.assertLess(abs(first.edge_v), 0.1)
        # A large kappa is the Maxwellian.
        near = solve_field_line_contact(replace(cold, photo_kappa=2000.), X)
        self.assertAlmostEqual(near.edge_v, maxwell.edge_v, delta=0.03)
        self.assertAlmostEqual(near.source_flux_m2_s / maxwell.source_flux_m2_s, 1., delta=5e-3)

    def test_rough_contact(self):
        share = 0.3
        mixed = solve_field_line_contact(replace(WIND, shadow=SurfaceShadow(0., share)), X)
        lit = solve_field_line_contact(replace(WIND, zenith_photo_flux_m2_s=WIND.zenith_photo_flux_m2_s / (1 - share)), X)
        unlit = solve_field_line_contact(replace(WIND, zenith_photo_flux_m2_s=0.), X)
        smooth = solve_field_line_contact(WIND, X)
        self.assertEqual(smooth.shadow_fraction, 0.)
        self.assertEqual(mixed.shadow_fraction, share)
        self.assertAlmostEqual(mixed.shadow_edge_v, unlit.edge_v, places=12)
        self.assertAlmostEqual(mixed.shadow_wall_v, unlit.wall_v, places=12)
        self.assertAlmostEqual(mixed.edge_v, (1 - share) * lit.edge_v + share * unlit.edge_v, places=12)
        self.assertAlmostEqual(mixed.wall_v, lit.wall_v, places=12)
        self.assertAlmostEqual(mixed.source_flux_m2_s, smooth.source_flux_m2_s, delta=1e-12 * smooth.source_flux_m2_s)
        for part in (lit, unlit, mixed):
            self.assertAlmostEqual(balance(part), 1., delta=1e-5)
        self.assertLess(unlit.wall_v, lit.wall_v - 1.)
        self.assertGreater(unlit.edge_v, lit.edge_v)

    def test_rough_history(self):
        share = 0.3
        winds = (replace(WIND, shadow=SurfaceShadow(0., share)),
                 replace(WIND, zenith_photo_flux_m2_s=WIND.zenith_photo_flux_m2_s / (1 - share)),
                 replace(WIND, zenith_photo_flux_m2_s=0.))
        mixed, lit, unlit = (prepare_field_line(w, 8, bins=16, transition="poisson", cone_angle_deg=45.) for w in winds)
        self.assertEqual(mixed.missed_day + lit.missed_day + unlit.missed_day, 0)
        for side in (1, -1):
            a, b, c = (h.sample(-0.2, dy_r=0.05, cells=80, wall_coupled=True, side=side) for h in (mixed, lit, unlit))
            self.assertGreater(np.abs(b.mode_v - c.mode_v).max(), 0.1)
            np.testing.assert_allclose(a.mode_v, (1 - share) * b.mode_v + share * c.mode_v, atol=1e-9)
            np.testing.assert_allclose(a.background_v, b.background_v, atol=1e-12)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            evaluate_field_line_boundary(replace(WIND, shadow=SurfaceShadow(0., 0.3)), X)
        for wind in (replace(WIND, shadow=SurfaceShadow(0., 0.3)), replace(WIND, photo_kappa=3.3),
                     replace(WIND, reflection=WallReflection(0., 0.2))):
            with self.assertRaises(ValueError):
                solve_kinetic_line(wind, [-0.9, -0.5])


if __name__ == "__main__":
    unittest.main()
