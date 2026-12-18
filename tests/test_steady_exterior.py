"""Similarity profile of the exterior above a layer of the nonlinear edge condition."""

import unittest

import numpy as np

from sheath_model import (
    BinnedEmission, FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_disk,
    solve_crossflow_sphere,
)
from sheath_model._constants import QE
from sheath_model.steady_exterior import CrossflowExterior, solve_crossflow_exterior
from tests._steady_reference import _Similarity, _Valley, _modes, _moments


def _wind(temperature_ev):
    return FixedReservoir((MaxwellianElectrons(20.e6, temperature_ev, 400.e3),), 20.e6, 400.e3, 10.)


def _source(current_ua_m2):
    return MaxwellianEmission(current_ua_m2*1.e-6/QE, 2.2)


class SteadyExteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for key, temperature, current in (("A", 7., 36.), ("B", 3.5, 36.), ("C", 12., .36)):
            wind, source = _wind(temperature), _source(current)
            model = _Valley(wind, source)
            cls.cases[key] = model, solve_crossflow_exterior(wind, source)

    def moments(self, key):
        """Moments of the returned profile, recomputed from its knots alone."""
        model, exterior = self.cases[key]
        xi = exterior.speed_mps/model.v0
        phi = exterior.potential_v/model.temp
        sim = _Similarity(model, exterior.layer, xi, int(np.argmin(phi)))
        density, flux, stress, ok = _moments(sim, phi)
        self.assertTrue(ok)
        return model, exterior, xi, phi, density, flux, stress

    def check_conservation(self, key):
        # The fit imposes the density and the momentum balance at the interior knots. The
        # electron flux is not imposed: it stays at the net flux of the wind only where the
        # density is constant along the whole profile.
        model, exterior, xi, phi, density, flux, stress = self.moments(key)
        drift = sum(p*d for p, d, _ in model.components)
        self.assertAlmostEqual(drift, model.drift, places=12)
        np.testing.assert_allclose(flux, drift, rtol=0., atol=1.e-4)
        self.assertAlmostEqual(abs(density - 1.).max(), exterior.density_error, places=12)
        self.assertAlmostEqual(abs(phi - (stress - model.far_stress)).max()*model.temp,
                               exterior.pressure_error_v, places=12)
        # The undisturbed wind at the last knot.
        self.assertAlmostEqual(density[-1], 1., places=9)
        self.assertAlmostEqual(stress[-1], model.far_stress, places=9)

    def test_rising_profile_above_a_valley(self):
        model, exterior = self.cases["A"]
        self.assertIsInstance(exterior, CrossflowExterior)
        self.assertEqual((exterior.layer.exterior, exterior.layer.branch), ("nonlinear", "A"))
        self.assertEqual(exterior.layer.returned_speed_mps, 0.)
        phi = exterior.potential_v
        self.assertEqual(exterior.speed_mps[0], 0.)
        self.assertAlmostEqual(exterior.speed_mps[-1]/model.v0, 6.5, places=12)
        self.assertTrue(np.all(np.diff(exterior.speed_mps) > 0))
        self.assertAlmostEqual(phi[0], exterior.layer.edge_potential_v, places=12)
        self.assertEqual(phi[-1], 0.)
        # Below the edge only so gently that no electron returns (at 7 eV less than a microvolt).
        low = int(np.argmin(phi))
        self.assertEqual(phi[1], phi[0])
        self.assertTrue(np.all(np.diff(phi[:low + 1]) <= 0.))
        self.assertTrue(np.all(np.diff(phi[low:]) >= 0.))
        xi = exterior.speed_mps/model.v0
        self.assertTrue(np.all(-np.diff(phi[:low + 1])/model.temp <= np.diff(xi[:low + 1])*xi[:low]/4 + 1.e-12))
        self.assertGreater(exterior.minimum_potential_v, exterior.layer.edge_potential_v - 1.e-6)
        self.assertEqual(exterior.minimum_potential_v, phi[low])
        self.assertEqual(exterior.returned_speed_mps, 0.)
        self.assertLess(exterior.density_error, 1.e-4)
        self.assertLess(exterior.pressure_error_v, 2.e-3)
        self.assertLess(exterior.edge_mismatch, 1.e-3)
        xi = exterior.speed_mps/model.v0
        for speed, value in ((.1, -1.537101), (.8, -.958575), (2., -.224377)):
            self.assertAlmostEqual(phi[np.argmin(abs(xi - speed))], value, delta=2.e-4)
        self.assertAlmostEqual(exterior.layer.edge_potential_v, -1.58525, delta=2.e-5)
        self.check_conservation("A")

    def test_profile_falls_first_above_returned_electrons(self):
        model, exterior = self.cases["B"]
        self.assertEqual(exterior.layer.branch, "B")
        self.assertGreater(exterior.layer.returned_speed_mps, 0.)
        phi = exterior.potential_v
        low = int(np.argmin(phi))
        self.assertTrue(0 < low < len(phi) - 1)
        self.assertAlmostEqual(phi[0], exterior.layer.edge_potential_v, places=12)
        self.assertEqual(phi[-1], 0.)
        # Down to the lowest knot, then up to the wind.
        self.assertTrue(np.all(np.diff(phi[:low + 1]) <= 0.))
        self.assertTrue(np.all(np.diff(phi[low:]) >= 0.))
        self.assertLess(phi[low], exterior.layer.edge_potential_v - .05)
        self.assertAlmostEqual(exterior.minimum_potential_v, -.09939, delta=3.e-4)
        self.assertAlmostEqual(exterior.minimum_speed_mps/model.v0, .7, places=12)
        self.assertEqual(exterior.minimum_potential_v, phi[low])
        self.assertLess(exterior.density_error, 1.e-4)
        self.assertLess(exterior.pressure_error_v, 2.e-3)
        self.assertLess(exterior.edge_mismatch, 1.e-3)
        self.check_conservation("B")

    def test_rising_profile_above_a_wall_minimum(self):
        model, exterior = self.cases["C"]
        self.assertEqual(exterior.layer.branch, "C")
        phi = exterior.potential_v
        self.assertTrue(np.all(np.diff(phi) >= 0.))
        self.assertLess(exterior.density_error, 1.e-4)
        self.assertLess(exterior.pressure_error_v, 4.e-3)
        self.assertLess(exterior.edge_mismatch, 1.e-3)
        xi = exterior.speed_mps/model.v0
        for speed, value in ((.1, -2.359147), (.8, -1.972863), (2., -.455911)):
            self.assertAlmostEqual(phi[np.argmin(abs(xi - speed))], value, delta=2.e-4)
        self.check_conservation("C")

    def test_fronts_add_up_to_the_profile(self):
        for key in ("A", "B"):
            _, exterior = self.cases[key]
            speed, voltage = _modes(exterior)
            knots = len(exterior.speed_mps)
            self.assertEqual(len(speed), 4*(knots - 1))
            self.assertTrue(np.all(np.diff(speed) > 0))
            self.assertAlmostEqual(voltage.sum(), exterior.layer.edge_potential_v, places=12)
            # The fronts slower than a knot have passed it; the others give the potential there.
            for k in (3, 9, knots - 2):
                ahead = speed > exterior.speed_mps[k]
                self.assertAlmostEqual(voltage[ahead].sum(), exterior.potential_v[k], places=12)
            speed, voltage = _modes(exterior, order=2)
            self.assertEqual(len(speed), 2*(knots - 1))
            self.assertAlmostEqual(voltage.sum(), exterior.layer.edge_potential_v, places=12)

    def test_density_derivatives_match_differences(self):
        model, exterior = self.cases["B"]
        xi = exterior.speed_mps/model.v0
        phi = exterior.potential_v/model.temp
        sim = _Similarity(model, exterior.layer, xi, int(np.argmin(phi)))
        density, _, stress, ok, dd, ds = _moments(sim, phi, jacobian=True)
        self.assertTrue(ok)
        for j in (2, 12, 25):
            moved = phi.copy()
            moved[j] += 1.e-6
            other, _, pressure, ok = _moments(sim, moved)
            self.assertTrue(ok)
            np.testing.assert_allclose((other - density)/1.e-6, dd[:, j - 1], rtol=0., atol=1.e-3)
            np.testing.assert_allclose((pressure - stress)/1.e-6, ds[:, j - 1], rtol=0., atol=1.e-3)
            self.assertGreater(abs(dd[:, j - 1]).max(), .05)

    def test_one_sided_derivatives_at_held_steps(self):
        # A step of the fit held at zero leaves a flat cell. The boundary between the electrons from its two
        # sides is at rest there, and moves with the slope once the step opens: the derivative with respect to
        # the step is that of the opening, which decides whether the fit keeps holding it.
        for key in ("A", "B"):
            model, exterior = self.cases[key]
            xi = exterior.speed_mps/model.v0
            phi = exterior.potential_v/model.temp
            n, low = len(xi) - 1, int(np.argmin(phi))
            sim = _Similarity(model, exterior.layer, xi, low)
            density, _, stress, ok, dd, ds = _moments(sim, phi, jacobian=True)
            self.assertTrue(ok)
            below = phi[:n] < phi[n]
            # Without returned electrons the first cell may not fall: its step is held at the bound.
            fixed = {1} if low >= 1 and exterior.layer.returned_speed_mps == 0. else set()
            held = [k for k in range(1, n) if phi[k] == phi[k - 1] and below[k] and k not in fixed]
            self.assertTrue(held)
            for k in held:
                # The step k moves the knots from k on, away from the knot before it.
                sense = -1. if k <= low else 1.
                moved = np.flatnonzero((np.arange(n) >= k) & below)
                other = phi.copy()
                other[moved] += sense*1.e-7
                opened, _, pressure, ok = _moments(sim, other)
                self.assertTrue(ok)
                np.testing.assert_allclose((opened - density)/1.e-7, sense*dd[:, moved - 1].sum(axis=1),
                                           rtol=0., atol=2.e-4)
                np.testing.assert_allclose((pressure - stress)/1.e-7, sense*ds[:, moved - 1].sum(axis=1),
                                           rtol=0., atol=2.e-4)
                # The opening changes the density at the knot of the step at first order.
                self.assertGreater(abs(dd[k, moved - 1].sum()), 1.e-2)

    def test_returned_speed_of_the_exterior(self):
        # The exterior orbits return the slowest emitted electrons to the edge below a speed of their own,
        # which the layer does not impose on them.
        _, exterior = self.cases["B"]
        self.assertAlmostEqual(exterior.returned_speed_mps/exterior.layer.returned_speed_mps, 1., delta=1.e-2)
        for key in ("A", "C"):
            self.assertEqual(self.cases[key][1].returned_speed_mps, 0.)

    def test_exponential_bins_match_thermal_source(self):
        edges = 80.*np.linspace(0., 1., 17)**2
        for key, temperature, current in (("A", 7., 36.), ("C", 12., .36)):
            tail = current*1.e-6/QE*np.exp(-edges/2.2)
            tail[-1] = 0.
            source = BinnedEmission(edges, -np.diff(tail))
            actual = solve_crossflow_exterior(_wind(temperature), source)
            expected = self.cases[key][1]
            self.assertEqual(actual.layer.branch, key)
            for field in ("edge_potential_v", "minimum_potential_v", "wall_potential_v"):
                self.assertAlmostEqual(getattr(actual.layer, field), getattr(expected.layer, field), delta=2.e-6)
            np.testing.assert_allclose(actual.potential_v, expected.potential_v, atol=5.e-6, rtol=0.)

    def test_two_temperature_spectrum(self):
        wind = _wind(12.)
        # Hold both total flux and energy range fixed while refining the bins.
        profiles = []
        for count in (32, 64, 128):
            edges = 80.*np.linspace(0., 1., count+1)**2
            tail = 36.e-6/QE*(.8*np.exp(-edges/1.6) + .2*np.exp(-edges/4.))
            tail[-1] = 0.
            source = BinnedEmission(edges, -np.diff(tail))
            result = solve_crossflow_exterior(wind, source)
            self.assertEqual(result.layer.branch, "A")
            self.assertLess(result.density_error, 2.e-4)
            self.assertLess(result.pressure_error_v, 5.e-3)
            self.assertLess(result.edge_mismatch, 5.e-5)
            profiles.append(result.potential_v)
        self.assertLess(abs(profiles[2]-profiles[1]).max(), 2.e-4)
        self.assertLess(abs(profiles[2]-profiles[1]).max(), .1*abs(profiles[1]-profiles[0]).max())
        self.assertAlmostEqual(result.layer.wall_potential_v, 5.22786, delta=1.e-4)

        # Reintegrate the fitted potential with an independent velocity
        # mesh and test the flux, which is absent from the fit residual.
        model = _Valley(wind, source)
        phi = result.potential_v/model.temp
        sim = _Similarity(model, result.layer, result.speed_mps/model.v0, int(np.argmin(phi)))
        density, flux, stress, ok = _moments(sim, phi)
        self.assertTrue(ok)
        np.testing.assert_allclose(flux, model.drift, atol=2.e-4, rtol=0.)
        self.assertAlmostEqual(abs(density-1).max(), result.density_error, delta=1.e-5)
        self.assertAlmostEqual(abs(phi-stress+model.far_stress).max()*model.temp,
                               result.pressure_error_v, delta=3.e-4)

    def test_nonzero_threshold_and_empty_bins(self):
        wind = _wind(12.)
        for edges, flux in [([.1, 1., 2., 6.], [1.3e14, 4.e13, 2.e13]),
                            ([0., 1., 2., 3., 6.], [9.e13, 4.e13, 0., 2.e13])]:
            result = solve_crossflow_exterior(wind, BinnedEmission(edges, flux))
            extended = solve_crossflow_exterior(wind, BinnedEmission(edges+[100.], flux+[0.]))
            self.assertLess(result.density_error, 2.e-3)
            self.assertLess(result.pressure_error_v, .03)
            np.testing.assert_allclose(result.potential_v, extended.potential_v, atol=1.e-8, rtol=0.)

    def test_hot_valley_dips_without_returning(self):
        # Above a hot Type A layer the monotone fit leaves 2.97e-3 density error, 65 mV pressure
        # error and 1.09e-3 edge mismatch at 30 eV; a gentle fall bounded by -phi'(xi) <= xi/4
        # lowers all three while returning no electron to the edge.
        wind, source = _wind(30.), _source(36.)
        model = _Valley(wind, source)
        exterior = solve_crossflow_exterior(wind, source)
        self.assertEqual((exterior.layer.exterior, exterior.layer.branch), ("nonlinear", "A"))
        self.assertEqual(exterior.layer.returned_speed_mps, 0.)
        self.assertEqual(exterior.returned_speed_mps, 0.)
        self.assertLess(exterior.minimum_potential_v, exterior.layer.edge_potential_v)
        self.assertGreater(exterior.minimum_speed_mps, 0.)
        self.assertLess(exterior.density_error, 2.8e-3)
        self.assertLess(exterior.pressure_error_v, 5.5e-2)
        self.assertLess(exterior.edge_mismatch, 8.e-4)
        xi = exterior.speed_mps/model.v0
        phi = exterior.potential_v/model.temp
        low = int(np.argmin(phi))
        self.assertGreaterEqual(low, 2)
        self.assertAlmostEqual(phi[1], phi[0], places=14)
        self.assertTrue(np.all(np.diff(phi[:low + 1]) <= 0.))
        self.assertTrue(np.all(np.diff(phi[low:]) >= 0.))
        sim = _Similarity(model, exterior.layer, xi, low)
        density, flux, stress, ok = _moments(sim, phi)
        self.assertTrue(ok)
        # The flux follows the continuity of the similar layer, d(flux)/dxi = -xi d(density)/dxi.
        continuity = -np.concatenate([[0.], np.cumsum(.5*(xi[1:] + xi[:-1])*np.diff(density))])
        np.testing.assert_allclose(flux - flux[0], continuity, rtol=0., atol=2.e-4)
        self.assertAlmostEqual(flux[-1], model.drift, delta=1.e-4)
        self.assertAlmostEqual(abs(density - 1.).max(), exterior.density_error, places=12)
        self.assertAlmostEqual(abs(phi - (stress - model.far_stress)).max()*model.temp,
                               exterior.pressure_error_v, places=12)

    def test_zero_emission_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            solve_crossflow_exterior(_wind(12.), BinnedEmission([0., 2., 6.], [0., 0.]))


class SteadySimilarSheathTests(unittest.TestCase):
    """The layer of the nonlinear edge condition under the area average of its planar exterior."""

    def test_disk_average_of_the_profile(self):
        radius, flow = 1.e6, 3.e5
        wind, source = _wind(7.), _source(36.)
        sheath = solve_crossflow_disk(wind, source, radius_m=radius, transverse_speed_mps=flow, exterior="nonlinear")
        exterior = sheath.similarity
        self.assertIsInstance(exterior, CrossflowExterior)
        self.assertEqual((sheath.layer.exterior, sheath.layer.branch), ("nonlinear", "A"))
        self.assertIs(exterior.layer, sheath.layer)
        self.assertAlmostEqual(exterior.potential_v[0], -1.58525, delta=1.e-4)
        for values in (sheath.outward_speed_mps, sheath.outward_weights_mps, sheath.outward_vdf_s_m4):
            self.assertEqual(len(values), 0)
        self.assertTrue(np.isnan(sheath.distribution_fraction_lower_bound))
        self.assertAlmostEqual(sheath.exterior_voltage_at(0.), sheath.layer.edge_potential_v, places=12)
        speeds, voltages = _modes(exterior)
        np.testing.assert_allclose(sheath.mode_voltage_v, voltages, rtol=2.e-14, atol=1.e-16)
        np.testing.assert_allclose(sheath.mode_reach_m, 2*radius*speeds/flow, rtol=2.e-14)

        # Against the profile averaged directly over the disk, at the time each point has spent over it.
        count = 600
        across = radius*(2.*(np.arange(count) + .5)/count - 1.)
        chord = 2.*np.sqrt(radius**2 - across**2)
        along = chord[:, None]*(np.arange(count) + .5)/count
        for height in (3.e5, 2.e6, 8.e6):
            local = np.interp(height*flow/along, exterior.speed_mps, exterior.potential_v, right=0.)
            mean = float((chord[:, None]*local).sum())*(2.*radius/count)/count/(np.pi*radius**2)
            self.assertAlmostEqual(sheath.exterior_voltage_at(height), mean, delta=2.e-4)
        self.assertEqual(sheath.exterior_voltage_at(5.e7), 0.)

        # The integral of the exterior potential and the bounds of its field.
        step = 2.e4
        total = step*sum(sheath.exterior_voltage_at((i + .5)*step) for i in range(2500))
        self.assertAlmostEqual(sheath.potential_integral_vm, total, delta=1.e-4*abs(total))
        profile = sheath.profile_at([0., 1.e3, 1.e5, 1.e6, 5.e6])
        self.assertAlmostEqual(profile.potential_v[0], sheath.layer.wall_potential_v, places=9)
        low, high = sheath.field_bounds_v_m
        self.assertTrue(np.all(profile.electric_field_v_m[1:] >= low - 1.e-15))
        self.assertTrue(np.all(profile.electric_field_v_m[1:] <= high + 1.e-15))
        self.assertLess(profile.electric_field_v_m[3], 0.)

        with self.assertRaisesRegex(ValueError, "linear exterior only"):
            sheath.exterior_at(1.e5)

    def test_sphere_above_returned_electrons(self):
        wind, source = _wind(3.5), _source(36.)
        # The linear edge condition has no layer in this wind.
        with self.assertRaises(ArithmeticError):
            solve_crossflow_sphere(wind, source)
        sheath = solve_crossflow_sphere(wind, source, exterior="nonlinear")
        exterior = sheath.similarity
        self.assertEqual(sheath.layer.branch, "B")
        self.assertGreater(sheath.layer.returned_speed_mps, 0.)
        self.assertAlmostEqual(sheath.layer.wall_potential_v, 9.41105, delta=1.e-4)
        self.assertAlmostEqual(exterior.minimum_potential_v, -.0994, delta=2.e-3)
        self.assertLess(exterior.minimum_potential_v, sheath.layer.edge_potential_v)
        self.assertAlmostEqual(sheath.exterior_voltage_at(0.), sheath.layer.edge_potential_v, places=12)
        voltage = sheath.exterior_voltage_at(3.e6)
        self.assertLess(voltage, sheath.layer.edge_potential_v)
        self.assertGreaterEqual(voltage, exterior.minimum_potential_v)
        self.assertEqual(len(sheath.mode_voltage_v), 4*(len(exterior.speed_mps) - 1))
        self.assertIsNone(solve_crossflow_sphere(_wind(12.), source).similarity)

    def test_exterior_argument(self):
        wind = _wind(12.)
        with self.assertRaisesRegex(ValueError, "exterior must be"):
            solve_crossflow_disk(wind, _source(36.), exterior="smooth")

    def test_binned_nonlinear_projections(self):
        wind = _wind(12.)
        edges = np.arange(21.)
        source = BinnedEmission(edges, -36.e-6/QE*np.diff(np.exp(-edges/2.2)))
        exterior = solve_crossflow_exterior(wind, source)
        for solve in (solve_crossflow_disk, solve_crossflow_sphere):
            sheath = solve(wind, source, exterior="nonlinear")
            np.testing.assert_array_equal(sheath.similarity.potential_v, exterior.potential_v)
            self.assertAlmostEqual(sheath.exterior_voltage_at(0.), exterior.layer.edge_potential_v, places=12)
            self.assertGreater(sheath.exterior_voltage_at(1.e6), exterior.layer.edge_potential_v)
            self.assertLess(sheath.exterior_voltage_at(1.e6), 0.)


if __name__ == "__main__":
    unittest.main()
