import math
import unittest

import numpy as np

from sheath_model import (
    KappaElectrons, MaxwellianElectrons, MaxwellianEmission, RarefactionSecondaries, RarefactionWind,
    solve_rarefaction_at_wall, solve_rarefaction_sheath,
)

DENSITY, SPEED = 8.7e6, 468e3


def night(past, kappa=4.5, temperature=12.0):
    """Wind on the night side, past degrees beyond the terminator; temperature is the kinetic one."""
    electrons = KappaElectrons(DENSITY, temperature * (kappa - 1.5) / kappa, kappa)
    return RarefactionWind((electrons,), ion_speed_mps=-SPEED * math.sin(math.radians(past)))


class RarefactionNightTest(unittest.TestCase):
    def test_kappa_tail_deepens_the_wall(self):
        """Values of an independent quadrature of the same model."""
        for past, wall, edge in ((0, -73.075802, -10.953569), (30, -398.556857, -151.062531),
                                 (90, -940.513454, -384.357141)):
            sheath = solve_rarefaction_sheath(night(past))
            self.assertAlmostEqual(sheath.wall_potential_v, wall, delta=2e-4)
            self.assertAlmostEqual(sheath.edge_potential_v, edge, delta=2e-4)
            self.assertEqual(sheath.minimum_potential_v, sheath.wall_potential_v)
            self.assertEqual(sheath.secondary_yield, 0)
        maxwellian = solve_rarefaction_sheath(
            RarefactionWind((MaxwellianElectrons(DENSITY, 12.0),), ion_speed_mps=-SPEED))
        self.assertLess(sheath.wall_potential_v, maxwellian.wall_potential_v)

    def test_secondaries_below_the_limit(self):
        wind, secondaries = night(30), RarefactionSecondaries(1.0)
        sheath = solve_rarefaction_sheath(wind, secondaries=secondaries)
        self.assertAlmostEqual(sheath.wall_potential_v, -250.035777, delta=1e-4)
        self.assertAlmostEqual(sheath.secondary_yield, 0.767901, delta=2e-6)
        self.assertEqual(sheath.minimum_potential_v, sheath.wall_potential_v)
        self.assertEqual(sheath.escaping_flux_m2_s, sheath.emitted_flux_m2_s)
        self.assertAlmostEqual(sheath.electron_flux_m2_s / (sheath.ion_flux_m2_s + sheath.emitted_flux_m2_s), 1, delta=1e-10)
        self.assertGreater(sheath.wall_potential_v, solve_rarefaction_sheath(wind).wall_potential_v)
        held = solve_rarefaction_at_wall(wind, sheath.wall_potential_v, secondaries=secondaries)
        self.assertAlmostEqual(held.net_current_a_m2 / (1.602e-19 * held.ion_flux_m2_s), 0, delta=1e-9)
        self.assertIs(solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(0.0)).secondaries, None)

    def test_space_charge_limit_at_midnight(self):
        wind = night(90)
        sheath = solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(1.2))
        barrier = sheath.wall_potential_v - sheath.minimum_potential_v
        self.assertAlmostEqual(sheath.minimum_potential_v, -488.81285, delta=2e-3)
        self.assertAlmostEqual(sheath.escaping_flux_m2_s / sheath.electron_flux_m2_s, 0.88402326, delta=2e-6)
        self.assertGreater(barrier, 0)
        self.assertLess(sheath.wall_potential_v, sheath.edge_potential_v)
        self.assertGreater(sheath.wall_field_v_m, 0)
        self.assertAlmostEqual(sheath.escaping_flux_m2_s / (sheath.emitted_flux_m2_s * math.exp(-barrier / 3.0)), 1, delta=1e-10)
        # A larger yield raises the barrier only: the plasma above the minimum is the same.
        larger = solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(3.0))
        self.assertAlmostEqual(larger.minimum_potential_v, sheath.minimum_potential_v, delta=1e-6)
        self.assertAlmostEqual(larger.edge_potential_v, sheath.edge_potential_v, delta=1e-6)
        self.assertGreater(larger.wall_potential_v, sheath.wall_potential_v)
        profile = sheath.profile(points=400, closest=1e-2)
        self.assertEqual(profile.potential_v[0], sheath.minimum_potential_v)
        self.assertTrue(np.all(np.diff(profile.height_m) > 0))
        self.assertLess(abs(profile.electric_field_v_m[0]), 1e-3 * abs(profile.electric_field_v_m[100]))
        with self.assertRaisesRegex(ArithmeticError, "potential minimum"):
            solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(1.2), monotone=True)

    def test_photoemission_limit(self):
        wind = RarefactionWind((MaxwellianElectrons(DENSITY, 12.0),), ion_speed_mps=1.6e5)
        emission = MaxwellianEmission(5.4e12, 2.2)
        sheath = solve_rarefaction_sheath(wind, emission)
        barrier = sheath.wall_potential_v - sheath.minimum_potential_v
        self.assertGreater(barrier, 0)
        self.assertAlmostEqual(sheath.emitted_flux_m2_s / 5.4e12, 1, delta=1e-12)
        self.assertAlmostEqual(sheath.escaping_flux_m2_s / (5.4e12 * math.exp(-barrier / 2.2)), 1, delta=1e-10)
        with self.assertRaises(ArithmeticError):
            solve_rarefaction_sheath(wind, emission, monotone=True)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            RarefactionWind((KappaElectrons(DENSITY, 8.0, 1.4),), 0.0)
        with self.assertRaises(ValueError):
            RarefactionSecondaries(-1.0)
        with self.assertRaises(ValueError):
            RarefactionSecondaries(1.0, temperature_ev=0.0)
        with self.assertRaises(ValueError):
            solve_rarefaction_sheath(night(30), secondaries=1.0)


if __name__ == "__main__":
    unittest.main()
