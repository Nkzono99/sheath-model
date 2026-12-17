"""Impact-driven emission in the cross-flow layer and both exterior closures."""

from dataclasses import replace
import math
import unittest

import numpy as np
from scipy.integrate import quad

from sheath_model import (
    BinnedEmission, CrossflowSecondaries, DiurnalWind, FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
    RarefactionSecondaries, solve_crossflow_disk, solve_crossflow_exterior, solve_crossflow_exteriors, solve_crossflow_layer,
    solve_crossflow_sphere, solve_diurnal_sheath,
)
from sheath_model._constants import ME, MP, QE

PHOTO = MaxwellianEmission(64e6 * math.sqrt(QE * 2.2 / (2 * math.pi * ME)), 2.2)
WIND = FixedReservoir((MaxwellianElectrons(8.7e6, 12., 468e3),), 8.7e6, 468e3, 0.)
SEC = CrossflowSecondaries(1.2)
DAY = DiurnalWind(8.7e6, 12., 468e3, PHOTO.flux_m2_s, rarefaction_kappa=4.5,
                  rarefaction_secondaries=RarefactionSecondaries(1.2), crossflow_secondaries=SEC)


class CrossflowSecondaryTest(unittest.TestCase):
    def check_balance(self, layer, wind=WIND, source=PHOTO, law=SEC):
        # Integrate in perpendicular energy with adaptive quadrature. Use the
        # wind-orbit labels to exclude the band returned by the exterior.
        v = layer.inward_speed_mps
        normal = .5 * wind.electron_mass_kg / QE * v**2 + layer.wall_potential_v - layer.edge_potential_v
        barrier = layer.wall_potential_v - layer.minimum_potential_v
        hit = np.isfinite(layer.wind_inward_speed_mps) & (normal > barrier)
        flux = (layer.speed_weights_mps * layer.inward_vdf_s_m4 * v)[hit]
        temp = law.perpendicular_temperature_ev or wind.electrons[0].temperature_ev

        def integrand(x):
            t = (normal[hit] + temp * x) / law.peak_energy_ev
            return 7.4 * law.peak_yield * np.dot(flux, t * np.exp(-2 * np.sqrt(t))) * math.exp(-x)

        expected = quad(integrand, 0., np.inf, epsrel=1.e-10)[0]
        self.assertAlmostEqual(layer.secondary_flux_m2_s / expected, 1., delta=1.e-7)
        self.assertAlmostEqual(layer.secondary_yield, expected / flux.sum(), delta=1.e-7)
        escaping = (source.flux_m2_s * math.exp(-barrier / source.temperature_ev)
                    + expected * math.exp(-barrier / law.temperature_ev))
        self.assertAlmostEqual(layer.escaping_flux_m2_s / escaping, 1., delta=1.e-7)
        self.assertAlmostEqual((wind.ion_flux_m2_s + escaping - layer.returned_flux_m2_s) / flux.sum(),
                               1., delta=1.e-7)

    def test_two_spectra_and_recapture(self):
        outer = solve_crossflow_exterior(WIND, PHOTO, secondaries=SEC)
        layer = outer.layer
        self.assertEqual(layer.branch, "A")
        self.check_balance(layer)
        batch = solve_crossflow_exteriors([(WIND, PHOTO)] * 2, secondaries=SEC)
        for case in batch:
            self.assertEqual(case.layer.secondary_flux_m2_s, layer.secondary_flux_m2_s)
            np.testing.assert_array_equal(case.potential_v, outer.potential_v)
        p = solve_diurnal_sheath(DAY, 90., with_profile=True)
        self.assertFalse(p.linear_exterior)
        self.assertAlmostEqual(p.selected.wall_potential_v, layer.wall_potential_v)
        self.assertAlmostEqual(p.selected.emitted_flux_m2_s / (PHOTO.flux_m2_s + layer.secondary_flux_m2_s), 1.)
        np.testing.assert_allclose(p.profile.electron_density_m3, layer.electron_density_m3)
        np.testing.assert_allclose(p.exterior.potential_v, outer.potential_v)
        self.assertLess(p.selected.escaping_flux_m2_s, p.selected.emitted_flux_m2_s)

    def test_overlap_linear_exterior_and_current(self):
        speed = math.sqrt(12 * QE / MP)
        angle = math.degrees(math.asin(speed / DAY.speed_mps))
        p = solve_diurnal_sheath(DAY, angle, with_profile=True)
        off = solve_diurnal_sheath(replace(DAY, crossflow_secondaries=None), angle, with_profile=True)
        self.assertEqual(p.rarefaction, off.rarefaction)
        self.assertTrue(p.linear_exterior)
        self.assertLess(abs(p.crossflow.wall_potential_v - p.rarefaction.wall_potential_v), 4.)
        self.assertGreater(p.crossflow.wall_potential_v, off.crossflow.wall_potential_v)
        wind = FixedReservoir((MaxwellianElectrons(8.7e6, 12., p.ion_speed_mps),), 8.7e6, p.ion_speed_mps, 0.)
        photo = MaxwellianEmission(p.photo_flux_m2_s, 2.2)
        layer = solve_crossflow_disk(wind, photo, secondaries=SEC).layer
        self.assertEqual(layer.branch, "C")
        self.assertAlmostEqual(layer.wall_potential_v, p.crossflow.wall_potential_v)
        self.check_balance(layer, wind, photo)
        self.assertAlmostEqual(p.crossflow.escaping_flux_m2_s / p.crossflow.emitted_flux_m2_s, 1.)
        self.assertLess(abs(p.estimate.net_current_a_m2), QE * p.estimate.electron_flux_m2_s * 1.e-7)

    def test_custom_yield_and_equal_temperatures(self):
        law = CrossflowSecondaries(.7, 280., PHOTO.temperature_ev, 6.)
        layer = solve_crossflow_sphere(WIND, PHOTO, secondaries=law).layer
        self.check_balance(layer, law=law)
        # Equal emission temperatures reduce exactly to one prescribed source.
        combined = replace(PHOTO, flux_m2_s=PHOTO.flux_m2_s + layer.secondary_flux_m2_s)
        direct = solve_crossflow_layer(WIND, combined, exterior="linear")
        self.assertAlmostEqual(layer.wall_potential_v, direct.wall_potential_v, places=7)
        np.testing.assert_allclose(layer.electron_density_m3, direct.electron_density_m3, rtol=1.e-7)

    def test_turned_emission_is_not_an_impact(self):
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 4.2, 400.e3),), 20.e6, 400.e3, 10.)
        source = MaxwellianEmission(36.e-6 / QE, 2.2)
        law = CrossflowSecondaries(.4, temperature_ev=2.2)
        layer = solve_crossflow_layer(wind, source, secondaries=law)
        self.assertEqual(layer.branch, "B")
        self.assertGreater(layer.returned_flux_m2_s, 0.)
        self.check_balance(layer, wind, source, law)

    def test_disabled_and_invalid(self):
        layer = solve_crossflow_layer(WIND, PHOTO, secondaries=CrossflowSecondaries(0.))
        self.assertEqual((layer.secondary_yield, layer.secondary_flux_m2_s), (0., 0.))
        self.assertEqual(layer.wall_potential_v, solve_crossflow_layer(WIND, PHOTO).wall_potential_v)
        with self.assertRaises(ValueError):
            CrossflowSecondaries(1., perpendicular_temperature_ev=-1.)
        with self.assertRaises(ValueError):
            solve_crossflow_layer(WIND, BinnedEmission([0., 1.], [1.e13]), secondaries=SEC)
        with self.assertRaises(ValueError):
            solve_diurnal_sheath(replace(DAY, crossflow_secondaries=RarefactionSecondaries(1.)), 90.)
        with self.assertRaises(ValueError):
            solve_diurnal_sheath(replace(DAY, ion_temperature_ev=2.0, crossflow_mobile_ions=True), 90.)

    def test_kappa_mixture_and_mobile_ions_at_sonic_switch(self):
        speed = math.sqrt(12 * QE / MP)
        angle = math.degrees(math.asin(speed / DAY.speed_mps))
        base = solve_diurnal_sheath(replace(DAY, crossflow_secondaries=None), angle, with_profile=True)
        sec_only = solve_diurnal_sheath(DAY, angle, with_profile=True)
        sym = solve_diurnal_sheath(replace(DAY, crossflow_kappa=True, crossflow_mobile_ions=True),
                                   angle, with_profile=True)
        gap_base = abs(base.rarefaction.wall_potential_v - base.crossflow.wall_potential_v)
        gap_sec = abs(sec_only.rarefaction.wall_potential_v - sec_only.crossflow.wall_potential_v)
        gap_sym = abs(sym.rarefaction.wall_potential_v - sym.crossflow.wall_potential_v)
        self.assertLess(gap_sec, gap_base)
        self.assertLess(gap_sym, gap_sec)
        self.assertLess(gap_sym, 2.0)
        # Mobile ions eliminate most of the wall-field discontinuity across M_n = 1.
        field_gap_frozen = abs(sec_only.rarefaction.wall_field_v_m - sec_only.crossflow.wall_field_v_m)
        field_gap_mobile = abs(sym.rarefaction.wall_field_v_m - sym.crossflow.wall_field_v_m)
        self.assertLess(field_gap_mobile, 0.25 * field_gap_frozen)
        # Verify accelerated ion density profile on the cross-flow side just above M_n = 1.
        above = solve_diurnal_sheath(replace(DAY, crossflow_kappa=True, crossflow_mobile_ions=True),
                                     angle + 0.1, with_profile=True)
        self.assertEqual(above.model, "crossflow")
        self.assertLess(above.profile.ion_density_m3[0], 0.7 * DAY.density_m3)
        self.assertAlmostEqual(above.profile.ion_density_m3[-1] / DAY.density_m3, 1.0, delta=5.e-3)
