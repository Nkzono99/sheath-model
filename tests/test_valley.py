"""Checks on the constant-ion-density limit, independent of the root residual."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import erf, erfcx

from sheath_model import (
    BinnedEmission, FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_layer,
    similarity_drop_lower_bound,
)
from sheath_model._constants import EPS0, ME, QE


class SimilarityTests(unittest.TestCase):
    def test_limiting_drop_at_the_edge(self):
        # A narrow stationary drop right at the edge saturates the bound.
        u = np.array([.67, .95, 1.1, 1.7])*math.sqrt(QE/ME)
        w = np.sqrt(u**2 - .4*QE/ME)
        for n in (2, 3, 4):
            for mass in (ME, 2*ME):
                def bound(err):
                    return similarity_drop_lower_bound(u[:n], w[:n], err, electron_mass_kg=mass)
                self.assertAlmostEqual(bound(0.), .2*(mass/ME), places=11)
                self.assertTrue(0 < bound(10.) < bound(0.))
                self.assertEqual(bound(2.e6), 0.)
            self.assertEqual(similarity_drop_lower_bound(u[:n], u[:n] + 1.e5, 0.), 0.)

    def test_multiple_moving_potential_steps(self):
        # At each jump, conserve energy in that particular front's frame.
        # All incoming electrons pass. Interiors may be nonmonotone.
        rng = np.random.default_rng(54)
        for _ in range(40):
            x = np.sort(rng.uniform(.001, 2., 12))
            phi = np.r_[0., rng.uniform(-.2, .1, len(x))]
            u = np.sort(rng.uniform(.7, 2., 4))
            w = u.copy()
            for speed, delta in zip(x, np.diff(phi)):
                w = np.sqrt((w + speed)**2 + 2*delta) - speed
            for n in (2, 3, 4):
                scale = math.sqrt(QE/ME)
                lower = similarity_drop_lower_bound(u[:n]*scale, w[:n]*scale, 0.)
                self.assertLessEqual(lower, -phi.min() + 1.e-11)

    def test_gaussian_interval_bounds(self):
        # Check the interval test on mixtures with a displaced, narrow beam.
        # Faddeeva's function gives the Cauchy integral on the real axis.
        from scipy.special import wofz
        from sheath_model._similarity import _wind
        components = [(.8, .35, 1.), (.18, -.6, 1.8), (.02, 2., .04)]
        rng = np.random.default_rng(210)
        lo = rng.uniform(-4., 4., 200)
        hi = lo + 10.**rng.uniform(-5., .8, len(lo))
        fmin, fmax, hmin, hmax, dfmax = _wind(components, lo, hi)
        u = np.linspace(lo, hi, 65)
        g, df = 0., 0.
        for p, d, sigma in components:
            x = (u-d)/sigma
            z = 1j*math.sqrt(math.pi/2)*p/sigma*wofz(x/math.sqrt(2))
            g += z
            df -= x*z.imag/(math.pi*sigma)
        self.assertTrue(np.all((g.imag/math.pi >= fmin-1.e-14) & (g.imag/math.pi <= fmax+1.e-14)))
        self.assertTrue(np.all((g.real >= hmin-1.e-14) & (g.real <= hmax+1.e-14)))
        self.assertTrue(np.all(df <= dfmax+1.e-14))

    def test_spectral_bounds_and_upturn(self):
        from types import SimpleNamespace
        from sheath_model._similarity import _spectral_limits
        edges = np.array([0., .2, .4, .7, 1., 2., 9., 15.])
        for flux in ([9., 7., 4., 2., 1., .01, 0.], [.3, .25, .2, 0., 1., 2., .7],
                     [1., 0., 0., 0., 0., 0., 0.]):
            src = BinnedEmission(edges, flux)
            model = SimpleNamespace(source=src, temp=2., n0=1., v0=2.)
            limit, v, upper = _spectral_limits(model, 0., .1)
            k = len(upper)
            points = edges[:k] + np.linspace(.0001, .9999, 1001)[:, None]*np.diff(edges[:k+1])
            differential = src.differential_flux(points)
            self.assertTrue(np.all(differential <= upper + 1.e-12))
            self.assertTrue(np.all(np.diff(differential[:, v <= limit], axis=0) <= 1.e-12))

    def test_order_and_uncertainty(self):
        for u, w, error in (([1], [2], 0), ([1, 2], [2], 0), ([1, 1], [2, 3], 0),
                            ([0, 1], [2, 3], 0), ([1, 2], [3, 2], 0), ([1, 2], [3, 4], -1),
                            ([1, 2], [3, np.inf], 0), (range(1, 6), range(5), 0)):
            with self.assertRaises(ValueError):
                similarity_drop_lower_bound(u, w, error)


class NonlinearLayerTests(unittest.TestCase):
    def check_layer(self, s, wind):
        z, phi, field = s.z_m, s.potential_v, s.electric_field_v_m
        ne = s.electron_density_m3
        j = np.argmin(phi)
        self.assertEqual(z[0], 0.)
        self.assertTrue(np.all(np.diff(z) > 0))
        self.assertAlmostEqual(phi[0], s.wall_potential_v)
        self.assertAlmostEqual(z[j], s.minimum_height_m)
        self.assertAlmostEqual(phi[j], s.minimum_potential_v)
        self.assertAlmostEqual((s.edge_potential_v - phi[-1]) /
                               (s.edge_potential_v - phi[j]), 1.e-4, places=10)
        self.assertTrue(np.all(field[:j] > 0))
        self.assertEqual(field[j], 0.)
        self.assertTrue(np.all(field[j+1:] < 0))
        self.assertTrue(np.all(s.emitted_electron_density_m3 >= 0))
        self.assertTrue(np.all(ne >= s.emitted_electron_density_m3))
        self.assertGreater(ne[j], wind.ion_density_m3)
        # Integrate Gauss's law and -E independently on the spatial grid.
        charge = QE / EPS0 * (wind.ion_density_m3 - ne)
        np.testing.assert_allclose(CubicSpline(z, charge).antiderivative()(z), field - field[0],
                                   atol=2.e-6, rtol=0.)
        np.testing.assert_allclose(CubicSpline(z, -field).antiderivative()(z), phi - phi[0],
                                   atol=3.e-6, rtol=0.)

    def test_incident_characteristics_and_stress(self):
        c = math.sqrt(.75)
        n, temperature, speed = 8.7e6, 12., 468.e3 * c
        v0 = math.sqrt(QE * temperature / ME)
        wind = FixedReservoir((MaxwellianElectrons(n, temperature, speed),), n, speed)
        source = MaxwellianEmission(64.e6 * c * math.sqrt(QE * 2.2 / (2 * math.pi * ME)), 2.2)
        s = solve_crossflow_layer(wind, source)
        self.check_layer(s, wind)
        self.assertAlmostEqual(s.wall_potential_v, -.369348622, places=6)
        self.assertAlmostEqual(s.minimum_height_m, 12.3909755, places=5)
        self.assertLess(s.ion_density_change, .003)
        self.assertTrue(s.similarity_minimum_excluded)
        u, w = s.inward_speed_mps / v0, s.speed_weights_mps / v0
        initial = s.wind_inward_speed_mps / v0
        self.assertTrue(np.all(np.diff(initial) > 0.))
        f = s.inward_vdf_s_m4 * v0 / n
        drift = speed / v0
        def gaussian(v):
            return np.exp(-.5 * (v - drift)**2) / math.sqrt(2 * math.pi)
        np.testing.assert_allclose(f, gaussian(initial), rtol=1.e-11)
        b = math.sqrt(2 * (s.edge_potential_v - s.minimum_potential_v) / temperature)
        tau = source.temperature_ev / temperature
        flux = source.flux_above(s.wall_potential_v - s.minimum_potential_v) / (n * v0)
        # At the wall side both directions below the barrier are populated.
        # Only the transmitted thermal tail remains on the opposite side.
        y = (s.potential_v - s.minimum_potential_v) / source.temperature_ev
        factor = np.where(s.z_m <= s.minimum_height_m, np.exp(y)*(1 + erf(np.sqrt(y))), erfcx(np.sqrt(y)))
        np.testing.assert_allclose(s.emitted_electron_density_m3 / n,
                                   flux * math.sqrt(math.pi / (2*tau)) * factor, atol=1.e-11)
        def outward(v):
            return flux / tau * math.exp(-.5 * (v*v - b*b) / tau)
        def moment(power):
            return quad(lambda v: outward(v) * v**power, b, np.inf)[0]
        # Neutrality, floating current, pressure and zero field at the minimum.
        mirror = u < b
        self.assertAlmostEqual(w @ (f * (1. + mirror)) + moment(0), 1., places=8)
        self.assertAlmostEqual(w @ (u * f * ~mirror) - moment(1), drift, places=8)
        stress = w @ (f * u**2 * (1. + mirror)) + moment(2)
        self.assertAlmostEqual(stress - 1. - drift**2, s.edge_potential_v / temperature, places=8)
        floor = w @ (u * np.sqrt(np.maximum(0., u*u - b*b)) * f) + flux * math.sqrt(math.pi * tau / 2)
        self.assertAlmostEqual(stress - floor, b*b/2, places=7)

        # Independent Cauchy principal values at off-grid incident velocities.
        incident = CubicSpline(u, f)
        mapping = CubicSpline(u, initial)
        for v in (.14, .63, 1.2):
            at_edge = quad(incident, 0., 9., weight="cauchy", wvar=v, limit=150, epsabs=1.e-7)[0]
            at_edge -= quad(lambda t: incident(t) / (t + v), 0., b)[0]
            at_edge -= quad(lambda t: outward(t) / (t + v), b, np.inf)[0]
            far = quad(gaussian, -10., 10., weight="cauchy", wvar=float(mapping(v)))[0]
            self.assertAlmostEqual(at_edge, far, delta=5.e-6)

        # At an exterior minimum the *outgoing* edge trace would have
        # to match both wind invariants. Match f exactly on each side
        # of the reflection threshold, then check the principal values
        # directly, without interval bounds or Dawson's function.
        for v in (.12, .24, .72, .78):
            value = gaussian(float(mapping(v))) if v < b else outward(v)
            origin = drift - math.sqrt(-2*math.log(value * math.sqrt(2*math.pi)))
            self.assertTrue(-v <= origin < initial[0])
            self.assertAlmostEqual(value, gaussian(origin), places=12)
            at_edge = quad(lambda t: incident(t)/(t+v), 0., 9., epsabs=1.e-7)[0]
            at_edge -= quad(incident, 0., b, weight="cauchy", wvar=v, epsabs=1.e-7)[0]
            at_edge -= quad(outward, b, 9., weight="cauchy", wvar=v, epsabs=1.e-7)[0]
            far = quad(gaussian, -10., 10., weight="cauchy", wvar=origin)[0]
            if v < b:
                self.assertLess(at_edge - far, -.15)
            else:
                self.assertGreater(at_edge - far, .7)

    def test_rising_layer_from_the_wind(self):
        # Weak emission: the wall is the lowest potential and every emitted electron leaves.
        n, temperature, speed = 20.e6, 12., 4.e5
        v0 = math.sqrt(QE * temperature / ME)
        wind = FixedReservoir((MaxwellianElectrons(n, temperature, speed),), n, speed, 10.)
        source = MaxwellianEmission(.36e-6 / QE, 2.2)
        s = solve_crossflow_layer(wind, source)
        self.assertEqual(s.branch, "C")
        self.assertEqual(s.minimum_height_m, 0.)
        self.assertEqual(s.minimum_potential_v, s.wall_potential_v)
        self.assertFalse(s.similarity_minimum_excluded)
        self.assertAlmostEqual(s.escaping_flux_m2_s / source.flux_m2_s, 1., places=12)
        self.assertAlmostEqual(s.wall_potential_v, -7.7793, places=3)
        self.assertAlmostEqual(s.edge_potential_v, -2.3648, places=3)
        z, phi, field = s.z_m, s.potential_v, s.electric_field_v_m
        self.assertEqual(z[0], 0.)
        self.assertTrue(np.all(np.diff(z) > 0) and np.all(np.diff(phi) > 0) and np.all(field < 0))
        self.assertAlmostEqual(phi[0], s.wall_potential_v)
        charge = QE / EPS0 * (n - s.electron_density_m3)
        np.testing.assert_allclose(CubicSpline(z, charge).antiderivative()(z), field - field[0], atol=2.e-6, rtol=0.)
        np.testing.assert_allclose(CubicSpline(z, -field).antiderivative()(z), phi - phi[0], atol=3.e-6, rtol=0.)

        u, w = s.inward_speed_mps / v0, s.speed_weights_mps / v0
        initial = s.wind_inward_speed_mps / v0
        self.assertTrue(initial[0] > 0. and np.all(np.diff(initial) > 0.))
        f = s.inward_vdf_s_m4 * v0 / n
        drift = speed / v0
        def gaussian(v):
            return np.exp(-.5 * (v - drift)**2) / math.sqrt(2 * math.pi)
        np.testing.assert_allclose(f, gaussian(initial), rtol=1.e-11)
        b = math.sqrt(2 * (s.edge_potential_v - s.wall_potential_v) / temperature)
        tau = source.temperature_ev / temperature
        flux = source.flux_m2_s / (n * v0)
        y = (phi - s.wall_potential_v) / source.temperature_ev
        np.testing.assert_allclose(s.emitted_electron_density_m3 / n,
                                   flux * math.sqrt(math.pi / (2*tau)) * erfcx(np.sqrt(y)), atol=1.e-11)
        def outward(v):
            return flux / tau * math.exp(-.5 * (v*v - b*b) / tau)
        def moment(power):
            return quad(lambda v: outward(v) * v**power, b, np.inf)[0]
        # Neutrality, floating current and pressure at the edge.
        mirror = u < b
        self.assertAlmostEqual(w @ (f * (1. + mirror)) + moment(0), 1., places=8)
        self.assertAlmostEqual(w @ (u * f * ~mirror) - moment(1), drift, places=8)
        stress = w @ (f * u**2 * (1. + mirror)) + moment(2)
        self.assertAlmostEqual(stress - 1. - drift**2, s.edge_potential_v / temperature, places=8)
        # Independent Cauchy principal values at off-grid incident velocities.
        incident = CubicSpline(u, f)
        mapping = CubicSpline(u, initial)
        for v in (.14, .63, 1.2):
            at_edge = quad(incident, 0., 9., weight="cauchy", wvar=v, limit=150, epsabs=1.e-7)[0]
            at_edge -= quad(lambda t: incident(t) / (t + v), 0., b)[0]
            at_edge -= quad(lambda t: outward(t) / (t + v), b, np.inf)[0]
            far = quad(gaussian, -10., 10., weight="cauchy", wvar=float(mapping(v)))[0]
            self.assertAlmostEqual(at_edge, far, delta=5.e-6)

    def test_root_reached_from_the_linear_exterior(self):
        # The fixed starts converge to a root with returning incident orbits (coarse order) or not at all (fine
        # order) for this cooler source; the start from the linear root reaches the physical one.
        n, speed = 20.e6, 4.e5
        wind = FixedReservoir((MaxwellianElectrons(n, 12., speed),), n, speed, 10.)
        s = solve_crossflow_layer(wind, MaxwellianEmission(.9 * 36.e-6 / QE, 2.))
        self.check_layer(s, wind)
        self.assertEqual(s.branch, "A")
        self.assertAlmostEqual(s.wall_potential_v, 2.85358, places=4)
        self.assertAlmostEqual(s.edge_potential_v, -3.66032, places=4)
        self.assertTrue(s.wind_inward_speed_mps[0] > 0. and np.all(np.diff(s.wind_inward_speed_mps) > 0.))
        # A cooler wind brings the valley within a millivolt of the edge.
        wind = FixedReservoir((MaxwellianElectrons(n, 4.6, speed),), n, speed, 10.)
        s = solve_crossflow_layer(wind, MaxwellianEmission(36.e-6 / QE, 2.2))
        self.assertEqual(s.branch, "A")
        self.assertAlmostEqual(s.wall_potential_v, 8.6859, places=3)
        self.assertTrue(5.e-4 < s.edge_potential_v - s.minimum_potential_v < 2.e-3)

    def test_exterior_conditions(self):
        n, speed = 20.e6, 4.e5
        wind = FixedReservoir((MaxwellianElectrons(n, 12., speed),), n, speed, 10.)
        for current, branch in ((36., "A"), (.36, "C")):
            source = MaxwellianEmission(current * 1.e-6 / QE, 2.2)
            nonlinear = solve_crossflow_layer(wind, source, exterior="nonlinear")
            linear = solve_crossflow_layer(wind, source, exterior="linear")
            self.assertEqual((nonlinear.branch, linear.branch), (branch, branch))
            self.assertEqual(nonlinear.wall_potential_v, solve_crossflow_layer(wind, source).wall_potential_v)
            self.assertFalse(linear.similarity_minimum_excluded)
            # The linear response underestimates the edge and wall potentials of this wind.
            self.assertTrue(.05 < nonlinear.edge_potential_v - linear.edge_potential_v < .6)
            self.assertLess(abs(nonlinear.wall_potential_v - linear.wall_potential_v), .2)
        with self.assertRaises(ValueError):
            solve_crossflow_layer(wind, source, exterior="frozen")

    def test_spectral_source_and_wind_mixture(self):
        from examples.wind_connection import wind_case
        wind, emission, _ = wind_case("uv-tail")
        s = solve_crossflow_layer(wind, emission)
        self.check_layer(s, wind)
        self.assertAlmostEqual(s.wall_potential_v, -2.40829229, places=5)
        self.assertAlmostEqual(s.edge_potential_v, -3.69117973, places=5)
        self.assertAlmostEqual(s.minimum_potential_v, -5.1506263, places=5)
        self.assertAlmostEqual(s.minimum_height_m, 6.2311044, places=5)
        self.assertAlmostEqual(s.escaping_flux_m2_s / emission.flux_above(
            s.wall_potential_v - s.minimum_potential_v), 1.)
        self.assertTrue(.01 < s.ion_density_change < .011)
        v0 = math.sqrt(QE*wind.electrons[0].temperature_ev/ME)
        j = s.inward_speed_mps.searchsorted(v0*np.array([.07, .10, .15, .23]))
        lower = similarity_drop_lower_bound(s.inward_speed_mps[j], s.wind_inward_speed_mps[j], 1.e-5*v0)
        self.assertAlmostEqual(lower, .001035716, places=7)
        self.assertTrue(s.similarity_minimum_excluded)

    def test_minimum_is_local_to_the_layer(self):
        # A small hot tail can put the entire inner valley above the
        # potential of the distant wind. Do not clip its floor to zero.
        wind = FixedReservoir((MaxwellianElectrons(18.5e6, 5., 223.e3),), 18.5e6, 223.e3, 4.7)
        k = np.arange(101.)
        source = BinnedEmission(k, -8.e-6/QE*np.diff(.92*np.exp(-k/.8) + .08*np.exp(-k/12.)))
        s = solve_crossflow_layer(wind, source)
        self.check_layer(s, wind)
        self.assertFalse(s.similarity_minimum_excluded)
        self.assertAlmostEqual(s.minimum_potential_v, .216998396, places=6)
        self.assertAlmostEqual(s.edge_potential_v, .307400180, places=6)
        self.assertAlmostEqual(s.wall_potential_v, 2.913330267, places=6)

    def test_nonmonotonic_outflow_keeps_minimum_inconclusive(self):
        c = math.sqrt(.75)
        n, speed = 8.7e6, 468.e3*c
        wind = FixedReservoir((MaxwellianElectrons(n, 12., speed),), n, speed)
        k = np.arange(101.)*.6
        bins = -64.e6*c*math.sqrt(2.2*QE/(2*math.pi*ME))*np.diff(np.exp(-k/2.2))
        bins[10] *= 1.5
        source = BinnedEmission(k, bins)
        self.assertTrue(np.any(np.diff(source.differential_flux(np.linspace(5., 7., 100))) > 0.))
        s = solve_crossflow_layer(wind, source)
        self.assertAlmostEqual(s.wall_potential_v, -.242197935, places=6)
        self.assertFalse(s.similarity_minimum_excluded)

    def test_falling_layer_with_returned_electrons(self):
        # A cold wind: the wall is the highest potential and the exterior returns the slowest emitted electrons.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 3., 400.e3),), 20.e6, 400.e3, 10.)
        source = MaxwellianEmission(36.e-6 / QE, 2.2)
        s = solve_crossflow_layer(wind, source)
        self.assertEqual((s.exterior, s.branch), ("nonlinear", "B"))
        self.assertAlmostEqual(s.wall_potential_v, 9.743734486, places=6)
        self.assertAlmostEqual(s.edge_potential_v, .193602740, places=6)
        self.assertEqual(s.minimum_potential_v, s.edge_potential_v)
        self.assertEqual(s.minimum_height_m, s.z_m[-1])
        self.assertFalse(s.similarity_minimum_excluded)
        v0 = math.sqrt(QE * 3. / ME)
        self.assertAlmostEqual(s.returned_speed_mps / v0, .1159667, places=5)
        self.assertAlmostEqual(s.returned_flux_m2_s / s.escaping_flux_m2_s, .008980407, places=7)
        self.assertAlmostEqual(s.escaping_flux_m2_s / source.flux_above(s.wall_potential_v - s.edge_potential_v), 1.)
        # The incident nodes ascend through the returned electrons into the wind, and the wall current vanishes.
        u, w, f, initial = s.inward_speed_mps, s.speed_weights_mps, s.inward_vdf_s_m4, s.wind_inward_speed_mps
        self.assertTrue(np.all(np.diff(u) > 0) and np.all(f > 0))
        returned = u < s.returned_speed_mps
        np.testing.assert_array_equal(np.isnan(initial), returned)
        self.assertAlmostEqual((w * u * f)[returned].sum() / s.returned_flux_m2_s, 1.)
        self.assertAlmostEqual(((w * u * f).sum() - s.escaping_flux_m2_s) / wind.ion_flux_m2_s, 1., places=7)
        # Wind electrons keep their phase-space density. The slowest left the wind moving outward.
        d = wind.ion_speed_mps / v0
        np.testing.assert_allclose(f[~returned] * v0 / 20.e6,
                                   np.exp(-.5 * (initial[~returned] / v0 - d)**2) / math.sqrt(2 * math.pi), rtol=1.e-11)
        self.assertLess(initial[~returned][0], 0.)
        resolved = u - s.returned_speed_mps > 1.e-5 * v0
        self.assertTrue(np.all(np.diff(initial[resolved]) > 0))
        # Returned electrons left faster than they come back, so they are fewer than the emitted electrons
        # that leave at the same speed; the slowest return almost as they left.
        barrier = s.wall_potential_v - s.edge_potential_v
        leaving = source.differential_flux(barrier + .5 * ME * u[returned]**2 / QE) * ME / QE
        self.assertTrue(np.all(f[returned] <= leaving * (1. + 1.e-12)))
        self.assertAlmostEqual(f[returned][0] / leaving[0], 1., places=2)
        self.assertLess(f[returned][-1] / leaving[-1], .7)
        # The profile falls from the wall and stops at 1e-3 of the span, with a positive field throughout.
        z, phi, field, ne = s.z_m, s.potential_v, s.electric_field_v_m, s.electron_density_m3
        self.assertEqual(z[0], 0.)
        self.assertTrue(np.all(np.diff(z) > 0) and np.all(np.diff(phi) < 0) and np.all(field > 0))
        self.assertAlmostEqual(phi[0], s.wall_potential_v)
        self.assertAlmostEqual((phi[-1] - s.edge_potential_v) / (s.wall_potential_v - s.edge_potential_v), 1.e-3, places=10)
        self.assertTrue(np.all(ne >= s.emitted_electron_density_m3) and np.all(s.emitted_electron_density_m3 > 0))
        self.assertLess(abs(ne[-1] / wind.ion_density_m3 - 1.), 2.e-4)
        # Integrate Gauss's law and -E independently. The grid is uniform in x = ln(phi - edge), so integrate
        # there: d(E^2/2) = -(rho/eps0) dphi and dz = -dphi/E.
        drop = phi - s.edge_potential_v
        x = np.log(drop)[::-1]
        self.assertLess(np.ptp(np.diff(x)), 1.e-9)
        charge = CubicSpline(x, (QE / EPS0 * (wind.ion_density_m3 - ne) * drop)[::-1]).antiderivative()
        np.testing.assert_allclose(.5 * field**2 - .5 * field[0]**2, charge(x[-1]) - charge(x[::-1]),
                                   atol=1.e-4 * .5 * field[0]**2, rtol=0.)
        height = CubicSpline(x, (drop / field)[::-1]).antiderivative()
        np.testing.assert_allclose(height(x[-1]) - height(x[::-1]), z, atol=1.e-6, rtol=0.)

    def test_falling_layer_joins_the_valley_and_needs_the_nonlinear_exterior(self):
        source = MaxwellianEmission(36.e-6 / QE, 2.2)
        # Just above the transition the valley lies 0.4 mV below the edge.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 4.5, 400.e3),), 20.e6, 400.e3, 10.)
        s = solve_crossflow_layer(wind, source)
        self.assertEqual(s.branch, "A")
        self.assertEqual((s.returned_flux_m2_s, s.returned_speed_mps), (0., 0.))
        self.assertAlmostEqual(s.wall_potential_v, 8.751450110, places=6)
        self.assertAlmostEqual(s.edge_potential_v - s.minimum_potential_v, 3.60794e-4, places=7)
        # Just below it the returned electrons are few and the wall continues the same line.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 4.2, 400.e3),), 20.e6, 400.e3, 10.)
        s = solve_crossflow_layer(wind, source)
        self.assertEqual(s.branch, "B")
        self.assertAlmostEqual(s.wall_potential_v, 8.948607987, places=6)
        self.assertAlmostEqual(s.edge_potential_v, -.351454559, places=6)
        self.assertLess(s.returned_flux_m2_s / s.escaping_flux_m2_s, 2.e-4)
        # Between them neither the valley nor the returned electrons are resolved, and the marginal layer stands
        # for the root: a falling layer without returned electrons. The wall continues both sides.
        walls = {}
        for te in (4.49, 4.4, 4.35, 4.348):
            cold = FixedReservoir((MaxwellianElectrons(20.e6, te, 400.e3),), 20.e6, 400.e3, 10.)
            m = solve_crossflow_layer(cold, source)
            walls[te] = m.wall_potential_v
            self.assertEqual(m.branch, "A" if te == 4.49 else "B")
            if te in (4.4, 4.35):
                self.assertEqual((m.returned_flux_m2_s, m.returned_speed_mps), (0., 0.))
                self.assertFalse(np.any(np.isnan(m.wind_inward_speed_mps)))
                self.assertEqual(m.minimum_potential_v, m.edge_potential_v)
                flux = (m.speed_weights_mps * m.inward_speed_mps * m.inward_vdf_s_m4).sum()
                self.assertAlmostEqual((flux - m.escaping_flux_m2_s) / cold.ion_flux_m2_s, 1., places=7)
            elif te == 4.348:
                self.assertGreater(m.returned_speed_mps, 0.)
                self.assertLess(m.returned_flux_m2_s / m.escaping_flux_m2_s, 1.e-7)
        self.assertAlmostEqual(walls[4.4], 8.817106, places=5)
        self.assertAlmostEqual(walls[4.35], 8.849957, places=5)
        # The wall potential is linear in the temperature across the transition to 2e-5 V.
        slope = (walls[4.348] - walls[4.49]) / (4.348 - 4.49)
        for te in (4.4, 4.35):
            self.assertAlmostEqual(walls[te], walls[4.49] + slope * (te - 4.49), delta=2.e-4)
        # A binned source of the same spectrum gives the same layer.
        k = np.arange(101.) * .6
        binned = solve_crossflow_layer(wind, BinnedEmission(k, -36.e-6 / QE * np.diff(np.exp(-k / 2.2))))
        self.assertEqual(binned.branch, "B")
        self.assertAlmostEqual(binned.wall_potential_v, s.wall_potential_v, places=6)
        self.assertAlmostEqual(binned.edge_potential_v, s.edge_potential_v, places=6)
        self.assertAlmostEqual(binned.returned_flux_m2_s / s.returned_flux_m2_s, 1., places=4)
        # The linear exterior has no such layer and must not return a valley.
        with self.assertRaises(ArithmeticError):
            solve_crossflow_layer(wind, source, exterior="linear")
        with self.assertRaises(ValueError):
            solve_crossflow_layer(wind, MaxwellianEmission(0., 2.2))

    def test_blocked_ion_beam_ends_the_search(self):
        # Slow, cold ions stop at the positive wall of the accepted layer. No other root, and no layer
        # without returned electrons, is tried in its place.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 3., 3.e4),), 20.e6, 3.e4, .5)
        for exterior in ("nonlinear", "linear"):
            with self.assertRaisesRegex(ArithmeticError, "ion beam"):
                solve_crossflow_layer(wind, MaxwellianEmission(36.e-6/QE, 2.2), exterior=exterior)

    def test_narrow_field_aligned_beams(self):
        # Rounded Wind mixtures. A mesh resolving the core can miss the
        # strahl even when it supplies only a small fraction of the density.
        for density, temp, speed, ion_temp, current, wall, edge in (
            ([5581300, 501900, 6800], [11.94, 65.99, .28], [235, 903, 5153],
             13., 2.84, -3.95012944, -5.44350868),
            ([5107200, 776000, 11600], [11.18, 53.64, 1.03], [302, 809, 4699],
             13., 3.74, -3.21651047, -5.53449415),
        ):
            with self.subTest(beam_temperature=temp[-1]):
                components = tuple(MaxwellianElectrons(n, t, 1.e3 * d)
                                   for n, t, d in zip(density, temp, speed))
                inlet = np.average(speed, weights=density) * 1.e3
                wind = FixedReservoir(components, sum(density), inlet, ion_temp)
                source = MaxwellianEmission(current * 1.e-6 / QE, 1.47)
                s = solve_crossflow_layer(wind, source)
                self.assertAlmostEqual(s.wall_potential_v, wall, places=5)
                self.assertAlmostEqual(s.edge_potential_v, edge, places=5)
                passing = s.inward_speed_mps**2 > 2 * QE * (edge - s.minimum_potential_v) / ME
                incident = s.speed_weights_mps @ (s.inward_vdf_s_m4 * s.inward_speed_mps * passing)
                self.assertAlmostEqual((incident - s.escaping_flux_m2_s) / sum(density) / inlet, 1., places=6)
