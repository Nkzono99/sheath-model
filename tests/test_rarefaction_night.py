import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import betainc

from sheath_model import (
    BinnedEmission, FixedEntryParams, KappaElectrons, MaxwellianElectrons, MaxwellianEmission, RarefactionSecondaries,
    RarefactionWind, SheathSolver, solve_rarefaction_at_wall, solve_rarefaction_sheath,
)
from sheath_model._constants import ME, QE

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

    def test_kappa_reflected_fraction(self):
        # Compare the short beta recurrence and its general fallback over a whole profile.
        for kappa in (1.55, 2., 2.5, 3., 3.25, 4.5, 6., 8., 8.5, 9.):
            with self.subTest(kappa=kappa):
                wind = RarefactionWind((KappaElectrons(DENSITY, 8., kappa),), ion_speed_mps=1.6e5)
                s = solve_rarefaction_at_wall(wind, -70.)
                profile = s.profile(points=90, closest=1.e-3)
                phi = profile.potential_v
                scale = 8. * kappa
                inward = 0.5 * s.electron_normalization * DENSITY * (1 - phi / scale)**(0.5 - kappa)
                reflected = betainc(0.5, kappa - 0.5, np.maximum(0., (phi + 70.) / (scale + 70.)))
                np.testing.assert_allclose(profile.electron_density_m3, inward * (1 + reflected), rtol=2.e-12)

    def test_kappa_limit_transition(self):
        # Independent simultaneous solutions of the sonic, current and (at the limit) zero-field conditions.
        for past, wall, limited in ((47.67, -535.29323646, True), (47.68, -536.12940424, False),
                                    (90., -1781.08817846, False)):
            with self.subTest(past=past):
                s = solve_rarefaction_sheath(night(past, kappa=3.), secondaries=RarefactionSecondaries(1.2))
                self.assertEqual(s.minimum_potential_v < s.wall_potential_v, limited)
                self.assertAlmostEqual(s.wall_potential_v, wall, delta=5.e-6)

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

    def test_mixed_electron_flux_and_yield(self):
        # Integrate the upstream velocity distributions over the incoming hemisphere at the minimum.
        # The core and halo contribute their incident fluxes, and only the barrier adds impact energy.
        core = MaxwellianElectrons(0.95 * DENSITY, 10.0)
        halo = KappaElectrons(0.05 * DENSITY, 40.0, 4.0)
        scale = halo.kappa * halo.core_temperature_ev
        factor = math.gamma(halo.kappa + 1) / math.gamma(halo.kappa - 0.5)
        for past in (0, 30, 90):
            wind = RarefactionWind((core, halo), -SPEED * math.sin(math.radians(past)))
            s = solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(1.2))
            barrier = s.wall_potential_v - s.minimum_potential_v
            self.assertEqual(barrier > 0, past > 0)

            def flux(energy):
                upstream = energy - s.minimum_potential_v
                cold = core.density_m3 * math.exp(-upstream / core.temperature_ev) / core.temperature_ev**1.5
                hot = halo.density_m3 * factor * (1 + upstream / scale)**(-halo.kappa - 1) / scale**1.5
                return math.sqrt(QE / (2 * math.pi * ME)) * energy * (cold + hot)

            def emitted(energy):
                ratio = (energy + barrier) / 350.0
                return flux(energy) * 7.4 * 1.2 * ratio * math.exp(-2 * math.sqrt(ratio))

            incoming = quad(flux, 0, math.inf, epsrel=1.e-11)[0]
            outgoing = quad(emitted, 0, math.inf, epsrel=1.e-11)[0]
            self.assertAlmostEqual(s.electron_flux_m2_s / (s.electron_normalization * incoming), 1, delta=1.e-11)
            self.assertAlmostEqual(s.secondary_yield, outgoing / incoming, delta=1.e-9)

    def test_binned_emission_with_secondaries(self):
        wind = RarefactionWind((KappaElectrons(DENSITY, 8.0, 4.5),), ion_speed_mps=1.6e5)
        edges = np.r_[0., np.geomspace(1.e-3, 1.e3, 145)]
        bins = BinnedEmission(edges, -2.e11 * np.diff(np.exp(-edges / 2.2)))
        smooth = MaxwellianEmission(2.e11, 2.2)
        weak = RarefactionSecondaries(1.2)
        s = solve_rarefaction_sheath(wind, bins, weak)
        reference = solve_rarefaction_sheath(wind, smooth, weak)
        self.assertAlmostEqual(s.wall_potential_v, reference.wall_potential_v, delta=2.e-4)
        self.assertEqual(s.escaping_flux_m2_s, s.emitted_flux_m2_s)
        self.assertAlmostEqual((s.emitted_flux_m2_s - s.secondary_yield * s.electron_flux_m2_s) / 2.e11, 1, delta=1.e-11)
        self.assertAlmostEqual((s.ion_flux_m2_s + s.escaping_flux_m2_s) / s.electron_flux_m2_s, 1, delta=1.e-11)

        # Binned emission also supports the space-charge-limited state when a barrier forms.
        strong = RarefactionSecondaries(3.0)
        with self.assertRaisesRegex(ArithmeticError, "potential minimum"):
            solve_rarefaction_sheath(wind, bins, strong, monotone=True)
        s_bins = solve_rarefaction_sheath(wind, bins, strong)
        s = solve_rarefaction_sheath(wind, smooth, strong)
        barrier = s.wall_potential_v - s.minimum_potential_v
        self.assertGreater(barrier, 0)
        self.assertAlmostEqual(s_bins.minimum_potential_v, s.minimum_potential_v, delta=5.e-4)
        self.assertAlmostEqual(s_bins.wall_potential_v, s.wall_potential_v, delta=1.e-3)
        self.assertAlmostEqual(s_bins.escaping_flux_m2_s / s.escaping_flux_m2_s, 1, delta=5.e-4)
        self.assertAlmostEqual(s_bins.wall_field_v_m / s.wall_field_v_m, 1, delta=2.e-3)
        self.assertAlmostEqual((s_bins.ion_flux_m2_s + s_bins.escaping_flux_m2_s) / s_bins.electron_flux_m2_s, 1,
                               delta=1.e-10)
        escaped = 2.e11 * math.exp(-barrier / 2.2) + s.secondary_yield * s.electron_flux_m2_s * math.exp(-barrier / 3.0)
        self.assertAlmostEqual(s.escaping_flux_m2_s / escaped, 1, delta=1.e-11)

    def test_binned_photoemission_space_charge_limit(self):
        def uniform_bin_flux_above(source, barrier):
            lo, hi = source._edges[:-1], source._edges[1:]
            return float(np.sum(source._bins * np.clip((hi - barrier) / (hi - lo), 0.0, 1.0)))

        edges = np.r_[0., np.geomspace(1.e-3, 2.e2, 145)]
        for speed, flux in ((400.e3 * math.sin(math.radians(2.5)), 4.5e-6 / QE * math.sin(math.radians(2.5))),
                            (1.6e5, 5.4e12)):
            with self.subTest(speed=speed):
                wind = RarefactionWind((MaxwellianElectrons(5.e6, 10.0),), ion_speed_mps=speed, ion_temperature_ev=10.0)
                smooth = MaxwellianEmission(flux, 2.2)
                bins = BinnedEmission(edges, -flux * np.diff(np.exp(-edges / 2.2)))
                ref = solve_rarefaction_sheath(wind, smooth)
                got = solve_rarefaction_sheath(wind, bins)
                barrier = got.wall_potential_v - got.minimum_potential_v
                self.assertGreater(barrier, 0)
                self.assertAlmostEqual(got.minimum_potential_v, ref.minimum_potential_v, delta=3.e-3)
                self.assertAlmostEqual(got.wall_potential_v, ref.wall_potential_v, delta=4.e-3)
                self.assertAlmostEqual(got.wall_field_v_m / ref.wall_field_v_m, 1, delta=3.e-3)
                self.assertAlmostEqual(got.escaping_flux_m2_s / uniform_bin_flux_above(bins, barrier),
                                       1, delta=1.e-11)
                p_ref = ref.profile(points=120, closest=1.e-2, wall_points=60)
                p_got = got.profile(points=120, closest=1.e-2, wall_points=60)
                self.assertEqual(len(p_got.height_m), 180)
                self.assertEqual(p_got.height_m[0], 0.0)
                self.assertAlmostEqual(p_got.potential_v[0], got.wall_potential_v, delta=1.e-12)
                self.assertAlmostEqual(p_got.potential_v[60], got.minimum_potential_v, delta=1.e-12)
                np.testing.assert_allclose(p_got.potential_v, p_ref.potential_v, atol=4.e-3)
                with self.assertRaises(ArithmeticError):
                    solve_rarefaction_sheath(wind, bins, monotone=True)

        # Two-component binned spectrum with an interior empty bin and a sharp boxcar spectrum.
        twilight = RarefactionWind((MaxwellianElectrons(5.e6, 10.0),),
                                   ion_speed_mps=400.e3 * math.sin(math.radians(2.5)), ion_temperature_ev=10.0)
        bi_flux = -1.5e12 * np.diff(0.8 * np.exp(-edges / 1.5) + 0.2 * np.exp(-edges / 6.0))
        bi_flux[40] = 0.0
        bi = BinnedEmission(edges, bi_flux)
        s_bi = solve_rarefaction_sheath(twilight, bi)
        barrier_bi = s_bi.wall_potential_v - s_bi.minimum_potential_v
        self.assertGreater(barrier_bi, 0)
        self.assertAlmostEqual(s_bi.escaping_flux_m2_s / uniform_bin_flux_above(bi, barrier_bi), 1, delta=1.e-11)
        self.assertAlmostEqual((s_bi.ion_flux_m2_s + s_bi.escaping_flux_m2_s) / s_bi.electron_flux_m2_s, 1, delta=1.e-10)

        box = BinnedEmission(np.array([0.0, 0.8, 3.5]), np.array([1.2e12, 5.e11]))
        s_box = solve_rarefaction_sheath(twilight, box)
        barrier_box = s_box.wall_potential_v - s_box.minimum_potential_v
        self.assertGreater(barrier_box, 0)
        self.assertAlmostEqual(s_box.escaping_flux_m2_s / uniform_bin_flux_above(box, barrier_box), 1, delta=1.e-11)
        self.assertAlmostEqual((s_box.ion_flux_m2_s + s_box.escaping_flux_m2_s) / s_box.electron_flux_m2_s, 1, delta=1.e-10)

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

    def test_supersonic_ions_reproduce_the_fixed_entry_roots(self):
        """Without a wave the model is the fixed-entry sheath: Type A is the limited state, Type C the monotone one."""
        for speed, flux, branch in ((1.6e5, 5.4e12, "A"), (4.68e5, 2.0e13, "A"), (1.6e5, 1.0e12, "C")):
            wind = RarefactionWind((MaxwellianElectrons(DENSITY, 12.0),), ion_speed_mps=speed)
            sheath = solve_rarefaction_sheath(wind, MaxwellianEmission(flux, 2.2))
            emitted = flux / math.sqrt(QE * 2.2 / (2 * math.pi * ME))
            inputs = FixedEntryParams(ion_density_m3=DENSITY, ion_entry_speed_mps=speed, electron_temperature_ev=12.0,
                                      emission_density_m3=emitted, emission_temperature_ev=2.2)
            root = SheathSolver().solve_equilibrium(inputs, branch=branch)
            self.assertEqual(sheath.edge_potential_v, 0)
            self.assertAlmostEqual(sheath.wall_potential_v, root.surface_potential_v, delta=2e-5)
            self.assertAlmostEqual(sheath.minimum_potential_v, root.minimum_potential_v, delta=2e-5)
            self.assertAlmostEqual(sheath.electron_normalization, root.ambient_electron_density_m3 / DENSITY, delta=1e-6)
            self.assertEqual(sheath.minimum_potential_v < sheath.wall_potential_v, branch == "A")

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
