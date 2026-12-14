"""Independent conservation, limiting solutions and magnetic geometry tests."""

from dataclasses import replace
import math
import unittest

import numpy as np

from sheath_model import (
    BinnedEmission, ConnectionOptions, FixedReservoir, KappaElectrons, KineticWind,
    MaxwellianElectrons, MaxwellianEmission, lambertian_emission, solve_connection,
    steady_density_lower_bound, steady_inflow_balance, steady_ion_reflection_bound, steady_outflow_above,
    trace_electron_orbit, trace_magnetic_connection, valley_density_upper_bound,
)
from sheath_model._constants import EPS0, ME, QE
from tests._transport_reference import Streaming, accelerate, ion_stream


class SteadyOutflowTests(unittest.TestCase):
    def test_valley_bound_at_maxwellian_turning_point(self):
        n, speed, t = 20.e6, 400.e3, 3.5
        wind = FixedReservoir((MaxwellianElectrons(n, t, speed),), n, speed)
        source = MaxwellianEmission(36.e-6/QE, 2.2)
        for a in (0., 3., 8., 9.6, 10., 12.):
            # Work directly in m/s. A filled interval of incident speeds
            # attains the largest possible density under a phase cap.
            v = math.sqrt(QE*t/ME)
            w = math.sqrt(QE*source.temperature_ev/ME)
            flux = source.flux_m2_s*math.exp(-a/source.temperature_ev)
            peak = max(n/(v*math.sqrt(2*math.pi)), flux/w**2)
            vmax = math.sqrt(2*(n*speed + flux)/peak)
            expected = peak*vmax + flux/w*math.sqrt(math.pi/2)
            cap = valley_density_upper_bound(wind, source, minimum_drop_v=a)
            self.assertAlmostEqual(cap/n, expected/n, places=12)
        self.assertLess(cap, n)
        for a in (-1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                valley_density_upper_bound(wind, source, minimum_drop_v=a)

    def test_valley_bound_covers_shifted_emission_peaks_and_gaps(self):
        n = 4.e6
        wind = FixedReservoir((KappaElectrons(n, .5, 2.),), n, 4.e5)
        peak = 2*n/(math.pi*wind.speed_unit)
        x, w = np.polynomial.legendre.leggauss(48)
        for spectrum in (BinnedEmission((0., 1.), (0.,)), BinnedEmission((2., 4.), (2.e12,)),
                         BinnedEmission((0., 2., 5.), (4.e12, 2.e12)),
                         BinnedEmission((.1, 1., 1.5, 4., 4.01, 8.), (0., 2.e11, 0., 8.e12, 2.e9))):
            edges = np.asarray(spectrum.energy_edges_ev)
            trials = np.unique(np.r_[edges, np.linspace(0., 8., 33)])
            caps = [valley_density_upper_bound(wind, spectrum, minimum_drop_v=a) for a in trials]
            self.assertLessEqual(max(np.diff(caps)), n*1.e-12)
            # Direct quadrature in physical outward speed. The density
            # bound at ANY lower barrier must cover this shifted spectrum.
            for j, a in enumerate(trials):
                u = wind.speed_unit*np.sqrt(np.maximum(edges-a, 0.))
                v = .5*(u[1:] + u[:-1] + x[:, None]*np.diff(u))
                dv = .5*w[:, None]*np.diff(u)
                g = spectrum.differential_flux(a + .5*ME/QE*v*v)*ME/QE
                flux = wind.ion_flux_m2_s + np.sum(dv*v*g)
                density = math.sqrt(2*max(peak, g.max())*flux) + np.sum(dv*g)
                self.assertLessEqual(density, min(caps[:j+1])*(1+1.e-10))

    def test_all_depths_against_explicit_floating_pairs(self):
        from scipy.optimize import brentq
        n, speed = 20.e6, 400.e3
        for temperature in (2.75, 3.5, 4.):
            wind = FixedReservoir((MaxwellianElectrons(n, temperature, speed),), n, speed)
            flux = 36.e-6/QE
            # A Maxwellian, the same normal flux binned, a gapped
            # spectrum and a weak source unable to sustain shallow wells.
            edge = np.linspace(0., 65., 1301)
            for source in (MaxwellianEmission(flux, 2.2),
                           BinnedEmission(edge, -flux*np.diff(np.exp(-edge/2.2))),
                           BinnedEmission((.1, .5, 2., 9.), (4.e12, 0., 8.e12)),
                           MaxwellianEmission(flux/400., 3.)):
                bounds = [steady_density_lower_bound(wind, source, panels=k)/n for k in (1, 64, 128, 512)]
                self.assertGreaterEqual(min(np.diff(bounds)), -1.e-13)
                if isinstance(source, MaxwellianEmission) and source.flux_m2_s == flux:
                    self.assertEqual(bounds[-1] > 1., temperature != 2.75)
                # Solve for W independently at both shallow and deep minima.
                def need(b):
                    return wind.inward_flux(b) - wind.ion_flux_m2_s
                last = brentq(need, 0., 500.)
                first = 0. if need(0.) < source.flux_above(0.) else brentq(
                    lambda b: need(b) - source.flux_above(0.), 0., last)
                for depth in np.linspace(first, last, 14)[1:-1]:
                    drop = brentq(lambda a: source.flux_above(a) - need(depth), 0., 500.)
                    s = steady_inflow_balance(wind, source, wall_potential_v=drop-depth,
                                              minimum_potential_v=-depth)
                    self.assertLess(abs(s.current_a_m2), 1.e-17)
                    self.assertLessEqual(bounds[-1], 1. + s.electron_excess_m3/n + 1.e-10)

    def test_reflection_bound_against_integrated_distributions(self):
        from scipy.integrate import quad
        from scipy.optimize import brentq

        n = 4.e6
        source = MaxwellianEmission(1.e13, 1.7)
        spectrum = BinnedEmission([.2, 1., 2., 3., 8., 25.], [2.e12, 0., 3.e12, 1.e12, 4.e11])
        # Use SI velocities with nonstandard masses. Include subsonic
        # cases where the incident ion density is far from the full one.
        for drift in (0., 170.e3, -150.e3):
            wind = KineticWind((MaxwellianElectrons(n, 2., drift),), 6., ion_mass_kg=16*ME, electron_mass_kg=2*ME)
            vi, ve = math.sqrt(6.*QE/wind.ion_mass_kg), math.sqrt(2.*QE/wind.electron_mass_kg)

            def moment(v, a, b, k=0):
                def g(t):
                    return math.exp(-.5*(t-drift/v)**2)*(v*t)**k
                return n/math.sqrt(2*math.pi)*quad(g, a/v, min(13., b/v))[0]

            incoming = moment(vi, 0., math.inf)
            for emission in (source, spectrum):
                used = 0
                last = math.inf
                for cap in (0., 1., 4., 10., 32.):
                    r = steady_ion_reflection_bound(wind, emission, potential_ceiling_v=cap)
                    cutoff = math.sqrt(2*cap*QE/wind.ion_mass_kg)
                    self.assertAlmostEqual(r.incoming_ion_m3/n, incoming/n, places=13)
                    self.assertAlmostEqual(r.reflected_ion_upper_m3/n, moment(vi, 0., cutoff)/n, places=13)
                    self.assertLessEqual(r.excess_lower_m3, last+1.e-8)
                    last = r.excess_lower_m3
                    for peak in (cap*.3, cap):
                        v = math.sqrt(2*peak*QE/wind.ion_mass_kg)
                        ions = incoming + moment(vi, 0., v)
                        for b in (.2, 1.2, 3., 5.):
                            flux = moment(ve, b*ve, math.inf, 1) - moment(vi, v, math.inf, 1)
                            if not 0 < flux < emission.flux_above(0.):
                                continue
                            drop = brentq(lambda z: emission.flux_above(z)-flux, 0., 150.)
                            wall = drop-b*b
                            if wall > peak:
                                continue
                            # Recover far density from the tail of the wall flux by parts.
                            def integrand(u):
                                return emission.flux_above(wall+u*u)/(u*u)
                            cuts = [b, 18.]
                            if emission is spectrum:
                                cuts += [math.sqrt(k-wall) for k in spectrum.energy_edges_ev if k > drop]
                            cuts.sort()
                            loss = sum(quad(integrand, lo, hi)[0] for lo, hi in zip(cuts, cuts[1:]))
                            emitted = (flux/b-loss)/ve
                            electrons = moment(ve, 0., math.inf) + moment(ve, 0., b*ve) + emitted
                            self.assertLessEqual(r.electron_lower_m3, electrons+1.e-5)
                            self.assertLessEqual(r.excess_lower_m3, electrons-ions+1.e-5)
                            used += 1
                self.assertGreater(used, 1)

    def test_reflection_ceiling_and_insufficient_incidence(self):
        wind = KineticWind((MaxwellianElectrons(20.e6, 3.5, 400.e3),), 10.)
        source = MaxwellianEmission(36.e-6/QE, 2.2)
        test = steady_ion_reflection_bound(wind, source, potential_ceiling_v=500.)
        self.assertAlmostEqual(test.excess_lower_m3, 4898.89629, places=4)
        test = steady_ion_reflection_bound(wind, source, potential_ceiling_v=600.)
        self.assertLess(test.excess_lower_m3, 0.)
        for v in (-1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                steady_ion_reflection_bound(wind, source, potential_ceiling_v=v)
        with self.assertRaises(ValueError):
            steady_ion_reflection_bound(wind, source, potential_ceiling_v=0., panels=0)
        # The unreflected kinetic incident flux can exceed even the
        # entire incident electron flux. A high barrier changes this.
        hot = replace(wind, ion_mass_kg=ME, ion_temperature_ev=16.)
        with self.assertRaises(ArithmeticError):
            steady_ion_reflection_bound(hot, source, potential_ceiling_v=0.)
        test = steady_ion_reflection_bound(hot, source, potential_ceiling_v=100.)
        self.assertLess(test.excess_lower_m3, 0.)

    def test_density_bound_exceptions_and_dark_plane(self):
        n = 5.e6
        wind = FixedReservoir((MaxwellianElectrons(n, 3., 4.e5),), n, 4.e5)
        dark = BinnedEmission((1., 2.), (0.,))
        self.assertGreater(steady_density_lower_bound(wind, dark), 0.)
        with self.assertRaises(ValueError):
            steady_density_lower_bound(wind, dark, panels=0)
        with self.assertRaises(ArithmeticError):
            steady_density_lower_bound(replace(wind, ion_speed_mps=1.e7), dark)

    def test_incoming_half_is_not_the_whole_reservoir(self):
        from scipy.integrate import quad
        n, speed = 4.e6, 400.e3
        wind = FixedReservoir((KappaElectrons(n, .5, 2.),), n, speed)
        source = BinnedEmission((0., 2., 5.), (4.e12, 2.e12))
        with self.assertRaises(ArithmeticError):
            steady_density_lower_bound(wind, source)
        self.assertAlmostEqual(steady_density_lower_bound(replace(wind, ion_speed_mps=1.e5), source)/n,
                               .5864309130980135, places=12)
        s = steady_inflow_balance(wind, source, wall_potential_v=0., minimum_potential_v=-1.)
        q = steady_outflow_above(wind, source, wall_potential_v=0., minimum_potential_v=-1., threshold_ev=0.)
        # Log-linear cumulative flux in the first bin, with threshold halfway through.
        self.assertAlmostEqual(q.emitted_flux_m2_s / 1.e12, math.sqrt(6*2))
        self.assertEqual(s.inflow_slope_m3_ev, 0.)
        self.assertEqual(s.incoming_density_m3, n/2)
        self.assertAlmostEqual(s.reflected_density_m3/n, .25 + .5/math.pi)
        density = quad(lambda e: source.differential_flux(e)/math.sqrt(e), 1., 5., points=[2.])[0]
        self.assertAlmostEqual(s.emitted_density_m3/n, density/(wind.speed_unit*n), places=11)
        self.assertAlmostEqual(s.electron_excess_m3/n, (s.reflected_density_m3+s.emitted_density_m3)/n-.5)
        passing = wind.speed_unit*n/(2*math.pi)
        self.assertAlmostEqual(s.current_a_m2/QE/(n*speed), (passing-q.emitted_flux_m2_s)/(n*speed)-1)
        with self.assertRaises(ValueError):
            steady_inflow_balance(wind, source, wall_potential_v=-1., minimum_potential_v=0.)

    def test_logarithmic_density_response_from_reflected_slow_electrons(self):
        from scipy.integrate import quad
        unit = math.sqrt(2*QE/ME)
        n = 5.e6
        wind = FixedReservoir((MaxwellianElectrons(n, 1., .625*unit),), n, .625*unit)
        dark = MaxwellianEmission(0., 1.)
        s = steady_inflow_balance(wind, dark, wall_potential_v=-.01, minimum_potential_v=-.01)
        self.assertGreater(s.inflow_slope_m3_ev, 0.)
        self.assertEqual(s.emitted_density_m3, 0.)
        # Integrate the incoming and reflected densities in the *local* speed.
        # Taking differences at two small potential drops eliminates the O(drop) term.
        def response(drop):
            def dist(u):
                return math.exp(-(math.sqrt(u*u+drop)-.625)**2) / math.sqrt(math.pi)
            cut = math.sqrt(.01-drop)
            density = (2*quad(dist, 0., cut, epsabs=2.e-15, epsrel=2.e-14)[0]
                       + quad(dist, cut, 12., epsabs=2.e-15, epsrel=2.e-14)[0])
            return (density - (s.incoming_density_m3+s.reflected_density_m3)/n) / drop
        coefficient = (response(1.e-8) - response(1.e-7))/math.log(10.)
        self.assertAlmostEqual(coefficient, .5*s.inflow_slope_m3_ev/n, places=5)

    def test_total_current_can_hide_a_missing_tail(self):
        # A fixed-reservoir sheath at 60 degrees. Test what would reach
        # infinity if all exterior replacement were removed.
        from scipy.integrate import quad
        c = math.sqrt(.75)
        n, v = 8.7e6, 468.e3 * c
        wind = FixedReservoir((MaxwellianElectrons(n, 12., v),), n, v)
        source = MaxwellianEmission(64.e6 * c * math.sqrt(QE * 2.2 / (2 * math.pi * ME)), 2.2)
        wall, depth = 1.1296130246884069, 2.7623346624615173
        sigma = math.sqrt(QE * 12. / ME)
        for k in (0., .8, depth, 10.):
            s = steady_outflow_above(wind, source, wall_potential_v=wall,
                                     minimum_potential_v=-depth, threshold_ev=k)
            lo, hi = math.sqrt(2*k/12), math.sqrt(2*depth/12)

            def integrand(u):
                return abs(u) * math.exp(-.5 * (u + v/sigma)**2) / math.sqrt(2 * math.pi)

            self.assertAlmostEqual(s.wind_flux_m2_s / (n*sigma), quad(integrand, lo, np.inf)[0])
            reflected = quad(integrand, -hi, -lo)[0] if k < depth else 0.
            self.assertAlmostEqual(s.reflected_flux_m2_s / (n*sigma), reflected)
            self.assertAlmostEqual(s.emitted_flux_m2_s / source.flux_m2_s,
                                   math.exp(-(wall + max(k, depth)) / 2.2))
            if k == 0:
                self.assertAlmostEqual(s.excess_m2_s / (n*v), 0., places=12)
            if k == 10.:
                self.assertAlmostEqual(s.excess_m2_s * QE * 1.e6, -.18868073, places=7)

    def test_reflection_of_even_part_and_global_minimum(self):
        wind = FixedReservoir((KappaElectrons(5.e6, 12., 4.),), 5.e6, 400.e3)
        source = BinnedEmission((0., 2., 5.), (4.e12, 2.e12))
        results = [steady_outflow_above(wind, source, wall_potential_v=-1.,
                                        minimum_potential_v=-3., threshold_ev=k) for k in (0., 1., 3., 6.)]
        for s in results[:3]:
            self.assertAlmostEqual(s.excess_m2_s/1.e12, results[0].excess_m2_s/1.e12)
            self.assertEqual(s.emitted_flux_m2_s, 2.e12)
        self.assertEqual(results[3].emitted_flux_m2_s, 0.)
        for w, m, k in [(1., .1, 0.), (-1., 0., 0.), (0., 0., -1.), (0., np.nan, 0.)]:
            with self.assertRaises(ValueError):
                steady_outflow_above(wind, source, wall_potential_v=w, minimum_potential_v=m, threshold_ev=k)


class ElectronOrbitTests(unittest.TestCase):
    def test_surface_release_and_return(self):
        # The centre is (1,1,0). After three quarters of a turn this
        # electron arrives at (0,1,0) with velocity (0,-1,0).
        r = np.array([1., 0., 0.])
        wind = np.zeros(3)
        field = [0., 0., ME/QE]
        hit = trace_electron_orbit(r, r, wind, field, 1., backward=False)
        self.assertAlmostEqual(hit.flight_time_s, 1.5 * math.pi)
        np.testing.assert_allclose(hit.position_m, [0., 1., 0.], atol=1.e-11)
        np.testing.assert_allclose(hit.velocity_mps, [0., -1., 0.], atol=1.e-11)
        self.assertAlmostEqual(hit.normal_energy_ev * 2 * QE / ME, 1.)
        old = trace_electron_orbit(hit.position_m, hit.velocity_mps, wind, field, 1.)
        np.testing.assert_allclose(old.position_m, r, atol=1.e-11)
        np.testing.assert_allclose(old.velocity_mps, r, atol=1.e-11)
        self.assertIsNone(trace_electron_orbit(2*r, r, wind, field, 1.))

    def test_oblique_wind_hit_against_lorentz_equation(self):
        from scipy.integrate import solve_ivp
        r = np.array([2., .2, .35])
        v = np.array([1., .35, .4])
        wind = np.array([.12, .25, -.2])
        field = np.array([1., .4, .5]) * ME/QE
        hit = trace_electron_orbit(r, v, wind, field, 1.)

        def lorentz(t, state):
            return np.r_[state[3:], -QE/ME * np.cross(state[3:] - wind, field)]

        def event(t, state):
            return np.linalg.norm(state[:3]) - 1.

        event.terminal = True
        direct = solve_ivp(lorentz, [0., -2.], np.r_[r, v], events=event, atol=1.e-12, rtol=1.e-12)
        self.assertAlmostEqual(hit.flight_time_s, -direct.t_events[0][0], places=10)
        np.testing.assert_allclose(np.r_[hit.position_m, hit.velocity_mps], direct.y_events[0][0], atol=1.e-10)
        self.assertAlmostEqual(np.linalg.norm(hit.velocity_mps - wind), np.linalg.norm(v - wind), places=12)

    def test_straight_flight_and_misses(self):
        r = np.array([0., 0., 3.])
        v = np.array([0., 0., 2.])
        for field in (r, 0*r):
            hit = trace_electron_orbit(r, v, 0*r, field, 1.)
            self.assertEqual(hit.flight_time_s, 1.)
            self.assertIsNone(trace_electron_orbit(r, -v, 0*r, field, 1.))
        self.assertIsNone(trace_electron_orbit(r, [1., 0., 0.], v, 0*r, 1.))
        with self.assertRaises(ValueError):
            trace_electron_orbit(0*r, v, v, r, 1.)


class ConnectionTests(unittest.TestCase):
    def setUp(self):
        self.wind = FixedReservoir((MaxwellianElectrons(9.5e6, 10., 225e3),
                                    MaxwellianElectrons(5.e5, 22., 725e3)), 1.e7, 250e3, 8.)
        self.source = BinnedEmission((0., .5, 3., 9., 14.), (1.5e12, 8.e12, 4.e12, 2.e12))
        self.opt = ConnectionOptions(velocity_cells=192, wall_step_debye=.1, max_step_omega_pe_t=.08)

    def test_floating_column_and_vdf(self):
        s = solve_connection(self.wind, self.source, end_omega_pe_t=8., options=self.opt)
        self.assertIsNone(s.emitted_electron_vdf_s_m4)
        self.assertIsNone(s.emitted_electron_flux_m2_s)
        self.assertIsNone(s.ion_vdf_s_m4)
        self.assertIsNone(s.ion_velocity_mps)
        self.assertIsNone(s.ion_energy)
        # Same warm two-component case as test/test_connection.f90.
        self.assertAlmostEqual(s.wall_potential_v, 2.345326660675, places=8)
        self.assertAlmostEqual(s.minimum_potential_v, -2.621628333643, places=8)
        self.assertAlmostEqual(s.minimum_height_m / s.debye_length_m, 2.4)
        self.assertAlmostEqual(s.mean_time_s * s.plasma_frequency_rad_s, 6.4)
        self.assertAlmostEqual(s.potential_std_v[0], .404186983910, places=8)
        self.assertEqual(s.wall_relative_std_v[0], 0.)
        self.assertEqual(s.wall_relative_std_v[-1], s.potential_std_v[0])
        self.assertEqual(s.potential_v[-1], 0.)
        self.assertLess(abs(s.electric_field_v_m[-1]), 1.e-12)
        self.assertGreater(abs(s.current_a_m2[0]), 1.e-9)  # still charging
        np.testing.assert_allclose(s.current_a_m2, -s.displacement_current_a_m2, atol=2.e-18)
        np.testing.assert_allclose(s.current_a_m2, QE * (s.ion_flux_m2_s - s.electron_flux_m2_s), atol=2.e-18)
        dz = np.diff(s.z_m)
        dv = s.electron_velocity_mps[1] - s.electron_velocity_mps[0]
        self.assertTrue(np.all(s.electron_vdf_s_m4 >= 0))
        ne = dv * s.electron_vdf_s_m4.sum(axis=1)
        np.testing.assert_allclose(ne, s.electron_density_m3, rtol=1.e-12)
        # Check Gauss locally, the integrated charge including the wall,
        # and E = -grad(phi) independently of the potential calculation.
        charge = QE * (s.ion_density_m3 - ne)
        np.testing.assert_allclose(charge, EPS0 * np.diff(s.electric_field_v_m) / dz, atol=1.e-22)
        self.assertLess(abs(dz @ charge + EPS0 * s.electric_field_v_m[0]), 1.e-21)
        np.testing.assert_allclose(np.diff(s.potential_v) / dz,
                                   -0.5 * (s.electric_field_v_m[:-1] + s.electric_field_v_m[1:]), atol=1.e-13)
        self.assertAlmostEqual(ne[-1] / self.wind.ion_density_m3, 1., places=12)
        far_flux = s.electron_vdf_s_m4[-1] @ s.electron_velocity_mps * dv
        self.assertAlmostEqual(far_flux / self.wind.ion_flux_m2_s, -1., places=12)

    def test_emission_origin_in_a_charging_column(self):
        opt = replace(self.opt, track_emission=True)
        s = solve_connection(self.wind, self.source, end_omega_pe_t=8., options=opt)
        base = solve_connection(self.wind, self.source, end_omega_pe_t=8., options=self.opt)
        np.testing.assert_array_equal(s.potential_v, base.potential_v)
        np.testing.assert_array_equal(s.electron_vdf_s_m4, base.electron_vdf_s_m4)
        g = s.emitted_electron_vdf_s_m4
        self.assertTrue(np.all((0. <= g) & (g <= s.electron_vdf_s_m4)))
        v = s.electron_velocity_mps
        # Compare the same case in test_connection.f90, including the
        # inward moment of the wall contribution one reference length up.
        self.assertAlmostEqual(s.emitted_electron_flux_m2_s[0] / 1.e12, 4.22308933330, places=8)
        self.assertAlmostEqual(g[10] @ np.minimum(v, 0.) * (v[1]-v[0]) / 1.e12, -.18794248253, places=8)
        self.assertLess(s.emitted_electron_flux_m2_s[0], self.source.flux_above(0.))
        with self.assertRaises(ValueError):
            replace(opt, track_emission="no")

    def test_initial_current_from_continuous_half_space_integral(self):
        for emission in (MaxwellianEmission(0., 2.), MaxwellianEmission(1.e13, 2.), self.source):
            # A single step with initial E=0 lets the incoming distribution
            # free stream all the way to the wall.
            opt = replace(self.opt, velocity_cells=1024, average_fraction=0., track_emission=True)
            s = solve_connection(self.wind, emission, end_omega_pe_t=.02, options=opt)
            incoming = 0.
            for c in self.wind.electrons:
                sigma = math.sqrt(QE * c.temperature_ev / ME)
                d = c.drift_mps / sigma
                incoming += c.density_m3 * sigma * (math.exp(-d*d/2) / math.sqrt(2*math.pi)
                                                     + .5*d*math.erfc(-d/math.sqrt(2)))
            self.assertAlmostEqual((emission.flux_above(0.) - s.electron_flux_m2_s[0]) / incoming,
                                   1., delta=4.e-5)
            self.assertAlmostEqual(s.ion_flux_m2_s[0] / self.wind.ion_flux_m2_s, -1.)
            self.assertAlmostEqual(-EPS0 * s.electric_field_v_m[0] / s.mean_time_s / s.current_a_m2[0], 1.)
            self.assertEqual(s.potential_std_v[0], 0.)
            dv = np.diff(s.electron_velocity_mps)[0]
            n = s.emitted_electron_vdf_s_m4.sum(axis=1) * dv
            np.testing.assert_allclose(np.diff(s.z_m) @ n, s.mean_time_s * emission.flux_above(0.), rtol=1.e-12)
            np.testing.assert_allclose(s.emitted_electron_flux_m2_s[0], emission.flux_above(0.), rtol=1.e-12)

    def test_single_step_matches_independent_transport(self):
        # With zero initial field the first transport is a free flight. The
        # farthest cell retains the initial wind. Compare both grids in SI.
        wind = KineticWind(self.wind.electrons, 8.)
        source = MaxwellianEmission(1.e13, 2.)
        opt = replace(self.opt, track_emission=True)
        s = solve_connection(wind, source, end_omega_pe_t=.08, options=opt)
        for speed, vdf, flux, electrons in (
                (s.electron_velocity_mps, s.electron_vdf_s_m4, s.electron_flux_m2_s, True),
                (s.ion_velocity_mps, s.ion_vdf_s_m4, s.ion_flux_m2_s, False)):
            dv = speed[1] - speed[0]
            initial = vdf[-1]*dv
            emitted = np.zeros_like(speed)
            if electrons:
                edges = np.arange(len(speed)//2 + 1)*dv
                tails = source.flux_m2_s*np.exp(-ME*edges**2/(2*QE*source.temperature_ev))
                emitted[speed > 0] = -np.diff(tails)/speed[speed > 0]
            stream = Streaming(s.z_m, speed, s.end_time_s, initial, emitted)
            f = np.broadcast_to(initial, vdf.shape)
            moved, transfer, wall, wall_transfer = stream.advance(f, np.zeros_like(f))
            np.testing.assert_allclose(vdf*dv, .5*(moved + f), rtol=1.e-11, atol=1.e-8)
            np.testing.assert_allclose(flux, transfer/s.end_time_s, rtol=1.e-11)
            if electrons:
                np.testing.assert_allclose(s.emitted_electron_vdf_s_m4*dv, .5*wall, rtol=1.e-11, atol=1.e-8)
                np.testing.assert_allclose(s.emitted_electron_flux_m2_s, wall_transfer/s.end_time_s,
                                           rtol=1.e-11, atol=1.e-3)

    def test_relative_voltage_statistics_from_snapshots(self):
        opt = replace(self.opt, max_step_omega_pe_t=.0625, average_fraction=0.)
        def solve(step, options):
            return solve_connection(self.wind, self.source, end_omega_pe_t=step/16, options=options)
        samples = np.array([solve(step, opt).potential_v[:31] for step in range(1, 9)])
        result = solve(8, replace(opt, average_fraction=1.))
        weight = np.sin(np.pi * (np.arange(8) + .5) / 8)**2
        mean = np.average(samples, axis=0, weights=weight)
        np.testing.assert_allclose(result.potential_v[:31], mean, atol=1.e-12)
        delta = samples - mean
        for d, actual in [(delta, result.potential_std_v), (delta[:, :1] - delta, result.wall_relative_std_v)]:
            std = np.sqrt(np.average(d**2, axis=0, weights=weight))
            np.testing.assert_allclose(actual[:31], std, atol=1.e-12)

    def test_path_barriers_use_only_extrema_on_each_side(self):
        s = solve_connection(self.wind, self.source, end_omega_pe_t=8., options=self.opt)
        at_wall = s.barriers_at(0., -1)
        self.assertEqual(at_wall.height_to_wall_ev, 0.)
        self.assertAlmostEqual(at_wall.height_to_wind_ev, s.wall_potential_v - s.minimum_potential_v)
        at_far = s.barriers_at(s.z_m[-1], -1)
        self.assertAlmostEqual(at_far.height_to_wall_ev, -s.minimum_potential_v)
        self.assertEqual(at_far.height_to_wind_ev, 0.)
        local = s.barriers_at(0.5 * s.z_m[1], -1)
        self.assertAlmostEqual(local.height_potential_v, s.potential_v[:2].mean())
        self.assertEqual(local.height_to_wall_ev, 0.)
        self.assertAlmostEqual(local.wind_to_height_ev, -s.minimum_potential_v)
        self.assertAlmostEqual(local.wall_to_height_ev, local.wall_relative_v)
        for z in (-1., math.nan, s.z_m[-1] + 1.):
            with self.assertRaises(ValueError):
                s.barriers_at(z, -1)
        for charge in (0, 1.5, True):
            with self.assertRaises(ValueError):
                s.barriers_at(0., charge)
        s = replace(s, z_m=np.arange(6.), potential_v=np.array([3., -2., 1., -3., 5., 0.]))
        for charge, expected in ((-1, (5., 1., 2., 3.)), (1, (0., 4., 6., 5.)), (2, (0., 8., 12., 10.))):
            b = s.barriers_at(2.5, charge)
            self.assertEqual((b.height_potential_v, b.wall_relative_v), (-1., 4.))
            self.assertEqual((b.wall_to_height_ev, b.height_to_wall_ev,
                              b.height_to_wind_ev, b.wind_to_height_ev), expected)

        strided = replace(s, z_m=s.z_m[::2], potential_v=s.potential_v[::2])
        self.assertEqual(strided.barriers_at(2., 2**32).height_to_wind_ev, 4.*2**32)
        with self.assertRaises(ValueError):
            replace(s, potential_v=s.potential_v[:-1]).barriers_at(1., 1)

    def test_local_flight_and_reflection_at_an_interpolated_height(self):
        from scipy.integrate import quad
        s = solve_connection(self.wind, self.source, end_omega_pe_t=.5, options=self.opt)
        s = replace(s, z_m=np.array([0., 1., 3., 5.]), potential_v=np.array([3., -2., 2., 0.]))
        h = 2.5
        speed = math.sqrt(2 * QE / ME)
        zero = np.zeros(3)
        for direction in (-1, 1):
            def ray(u):
                v = speed * np.array([direction*u, .7, 0.])
                return trace_electron_orbit([10., 0., 0.], v, zero, zero, 10., backward=direction > 0)

            hit = ray(1.)
            ref = hit.through_sheath(s, h)
            self.assertFalse(ref.reaches_wall)
            self.assertAlmostEqual(ref.closest_height_m, 2.)
            self.assertAlmostEqual(ref.flight_time_s * speed, 2.)
            np.testing.assert_allclose(ref.displacement_m, [0., -1.4*direction, 0.])
            np.testing.assert_allclose(ref.velocity_mps / speed, [-direction, .7, 0.])
            # Only the normal component can surmount the 3 eV barrier.
            with self.assertRaises(ArithmeticError):
                ray(math.sqrt(3)).through_sheath(s, h)
            with self.assertRaises(ValueError):
                hit.through_sheath(s, 10.)
            direct = ray(2.).through_sheath(s, h)
            self.assertTrue(direct.reaches_wall)
            self.assertEqual(direct.closest_height_m, 0.)
            # Independent quadrature of dt = dz / |v_z|, with the
            # potential referenced at h. Check energy and tangent drift.
            dt = quad(lambda z: (3 + np.interp(z, s.z_m, s.potential_v))**(-.5), 0., h, points=[1.])[0]
            self.assertAlmostEqual(direct.flight_time_s * speed, dt)
            np.testing.assert_allclose(direct.displacement_m, [-h, -.7*direction*dt, 0.])
            np.testing.assert_allclose(direct.velocity_mps / speed, [direction*math.sqrt(6), .7, 0.])

    def test_subsonic_kinetic_ions(self):
        wind = KineticWind((MaxwellianElectrons(4.e6, 12., 20.e3),), 45.)
        s = solve_connection(wind, MaxwellianEmission(1.e13, 2.), end_omega_pe_t=8., options=self.opt)
        self.assertAlmostEqual(s.wall_potential_v, -1.452930749774, places=8)
        self.assertAlmostEqual(s.minimum_potential_v, -5.223417495344, places=8)
        self.assertAlmostEqual(s.ion_flux_m2_s[0] / 1.e12, -.142936884427, places=9)
        self.assertTrue(np.all(s.ion_vdf_s_m4 >= 0))
        vi = s.ion_velocity_mps
        di = vi[1] - vi[0]
        ni = s.ion_vdf_s_m4.sum(axis=1) * di
        np.testing.assert_allclose(ni, s.ion_density_m3, rtol=1.e-12)
        far = s.ion_vdf_s_m4[-1] * di / wind.ion_density_m3
        self.assertAlmostEqual(far @ vi, -wind.ion_speed_mps, places=7)
        self.assertAlmostEqual((far @ (vi + wind.ion_speed_mps)**2) * wind.ion_mass_kg / QE, 45.)
        charge = QE * (ni - s.electron_density_m3)
        np.testing.assert_allclose(EPS0 * np.diff(s.electric_field_v_m) / np.diff(s.z_m), charge, atol=1.e-22)
        np.testing.assert_allclose(s.current_a_m2 + s.displacement_current_a_m2, 0., atol=2.e-18)

    def test_energy_fluxes_and_electric_work(self):
        wind = KineticWind((MaxwellianElectrons(4.e6, 12., 20.e3),), 45.)
        source = MaxwellianEmission(1.e13, 2.)
        def run(h, **flags):
            opt = replace(self.opt, wall_step_debye=h, max_step_omega_pe_t=.8*h, **flags)
            s = solve_connection(wind, source, end_omega_pe_t=8., options=opt)
            e, i = s.electron_energy, s.ion_energy
            # The field gains precisely the work lost by the face currents.
            self.assertGreater(s.field_energy_j_m2, 0.)
            self.assertAlmostEqual(-(e.electric_work_j_m2 + i.electric_work_j_m2)
                                   / s.field_energy_j_m2, 1., places=11)
            # Maxwell flux weighted mean normal energy is T_em. The code
            # measures the actual finite velocity quadrature of the source.
            self.assertAlmostEqual(s.emission_energy_j_m2 / (QE*2.e13*s.end_time_s),
                                   1., delta=.002)
            return s
        first = run(.1)
        tagged = run(.1, average_fraction=0., track_emission=True)
        self.assertEqual(first.electron_energy, tagged.electron_energy)
        self.assertEqual(first.ion_energy, tagged.ion_energy)
        self.assertEqual(first.field_energy_j_m2, tagged.field_energy_j_m2)
        fine = run(.05)
        for a, b in ((first.electron_energy, fine.electron_energy), (first.ion_energy, fine.ion_energy)):
            self.assertLess(abs(b.residual_j_m2), .35*abs(a.residual_j_m2))

    def test_identical_populations_have_no_field(self):
        # The two signs of charge leave the same spatial deficit. The
        # reduced distributions free stream into an absorbing boundary.
        opt = replace(self.opt, velocity_cells=512, track_emission=True)
        for drift in (0., -2.e5, 2.e5):
            wind = KineticWind((MaxwellianElectrons(4.e6, 12., drift),), 12., ion_mass_kg=ME)
            s = solve_connection(wind, MaxwellianEmission(0., 1.), end_omega_pe_t=1., options=opt)
            self.assertFalse(np.any(s.emitted_electron_vdf_s_m4))
            self.assertFalse(np.any(s.emitted_electron_flux_m2_s))
            np.testing.assert_allclose(s.potential_v, 0., atol=1.e-12)
            np.testing.assert_allclose(s.ion_density_m3, s.electron_density_m3, rtol=1.e-12)
            self.assertLess(s.ion_density_m3[0], .7 * wind.ion_density_m3)
            sigma = math.sqrt(QE * 12 / ME)
            direct = sigma * math.exp(-.5 * (drift / sigma)**2) / math.sqrt(2 * math.pi)
            direct += .5 * drift * math.erfc(-drift / (math.sqrt(2) * sigma))
            self.assertAlmostEqual(-s.ion_flux_m2_s[0] / (wind.ion_density_m3 * direct), 1., delta=7.e-5)
            # The missing outward half stream has an analytic third moment.
            out = sigma * (drift**2 + 2*sigma**2) * math.exp(-.5*(drift/sigma)**2) / math.sqrt(2*math.pi)
            out -= .5*drift*(drift**2 + 3*sigma**2)*math.erfc(drift / (math.sqrt(2)*sigma))
            lost = .5*ME*wind.ion_density_m3*out*s.end_time_s
            self.assertEqual(s.emission_energy_j_m2, 0.)
            for b in (s.electron_energy, s.ion_energy):
                self.assertAlmostEqual(-b.net_inflow_j_m2 / lost, 1., delta=2.e-7)
                self.assertAlmostEqual(-b.change_j_m2 / lost, 1., delta=2.e-7)
                self.assertLess(abs(b.residual_j_m2), 1.e-12*lost)

    def test_kinetic_wind_inputs(self):
        with self.assertRaises(ValueError):
            KineticWind(self.wind.electrons, 0.)
        with self.assertRaises(ValueError):
            KineticWind((), 4.)
        with self.assertRaises(ValueError):
            KineticWind((KappaElectrons(1.e6, 10., 4.),), 4.)
        with self.assertRaisesRegex(ValueError, "ion Maxwellian"):
            solve_connection(KineticWind(self.wind.electrons, 1.e-3), self.source, end_omega_pe_t=1., options=self.opt)

    def test_ion_characteristics_limit_the_step(self):
        # A fast cold wind on a fine grid would cross several cells per
        # requested step. The automatic bound must match an explicit run.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 2.75, 400.e3),), 20.e6, 400.e3, 10.)
        opt = replace(self.opt, wall_step_debye=.04, max_step_omega_pe_t=.4, average_fraction=0.)
        s = solve_connection(wind, self.source, end_omega_pe_t=1., options=opt)
        sound = math.sqrt(QE * wind.ion_pressure_ev / wind.ion_mass_kg)
        dt = 2 * (s.end_time_s - s.mean_time_s)
        self.assertLess(dt * (wind.ion_speed_mps + sound) / s.z_m[1], .5)
        self.assertTrue(np.all(s.ion_density_m3 > 0))
        small = replace(opt, max_step_omega_pe_t=dt*s.plasma_frequency_rad_s * 1.001)
        ref = solve_connection(wind, self.source, end_omega_pe_t=1., options=small)
        np.testing.assert_allclose(s.potential_v, ref.potential_v, atol=1.e-12)
        # A subsonic cell can be hidden by one-sided reconstruction.
        with self.assertRaisesRegex(ArithmeticError, "supersonic"):
            ion_stream(np.ones(3), np.array([-.95, -1.3, -1.3]), np.ones(3), .01, 1.3, 1.)

    def test_lambertian_energy_projection(self):
        # A shell [1,3] with dGamma/dE = 2E. For a 1 eV barrier the
        # accepted angular fraction at energy E is 1 - 1/E.
        shell = lambertian_emission([1., 3.], [8.])
        self.assertEqual(shell.energy_edges_ev, (0., 1., 3.))
        self.assertEqual(shell.bin_flux_m2_s, (4., 4.))
        # Independently integrate the isotropic Maxwellian in total
        # energy, which must give an exponential tail in normal energy.
        edges = np.linspace(0., 40., 801)
        tails = (1 + edges) * np.exp(-edges)
        projected = lambertian_emission(edges, -np.diff(tails))
        self.assertAlmostEqual(sum(projected.bin_flux_m2_s), 1., places=12)
        for k in [.25, 1., 3., 5., 10.]:
            self.assertAlmostEqual(projected.flux_above(k) * math.exp(k), 1., delta=3.e-4)
        self.assertEqual(lambertian_emission([0., 1., 2.], [0., 0.]).flux_above(0.), 0.)
        for edges, bins in [([1., 1.], [2.]), ([1., 2.], [-1.]), ([0., 1.], [1., 3.])]:
            with self.assertRaises(ValueError):
                lambertian_emission(edges, bins)

    def test_exactly_matched_outflow_has_no_sheath(self):
        # Emit the missing outward half of the initial Maxwellian. There
        # is then a homogeneous solution, including at the absorbing wall.
        n, u, temperature = 5.e6, 300.e3, 12.
        wind = FixedReservoir((MaxwellianElectrons(n, temperature, u),), n, u)
        v0 = math.sqrt(QE * temperature / ME)
        dv = 2 * (8.5 * v0 + u) / self.opt.velocity_cells
        edges = np.arange(1 + int(7.3 * v0 / dv)) * dv
        v = edges[1:] - .5 * dv
        bins = n * v * dv * np.exp(-.5 * ((v + u) / v0)**2) / (math.sqrt(2 * math.pi) * v0)
        source = BinnedEmission(.5 * ME * edges**2 / QE, bins)
        s = solve_connection(wind, source, end_omega_pe_t=6., options=replace(self.opt, track_emission=True))
        self.assertLess(max(abs(s.potential_v)), 1.e-9)
        self.assertLess(max(abs(s.electron_density_m3 / n - 1)), 1.e-10)
        # For free streaming the integrated, time-averaged population in
        # each outward velocity bin equals emitted flux times mean age.
        column = np.diff(s.z_m) @ s.emitted_electron_vdf_s_m4 * dv
        expected = np.zeros_like(column)
        expected[len(column)//2:len(column)//2+len(bins)] = bins * s.mean_time_s
        np.testing.assert_allclose(column, expected, atol=1.e-10*max(expected))

    def test_density_and_length_scaling(self):
        s = solve_connection(self.wind, self.source, end_omega_pe_t=3., options=self.opt)
        scaled = replace(self.wind, ion_density_m3=4 * self.wind.ion_density_m3,
                         electrons=tuple(replace(c, density_m3=c.density_m3*4) for c in self.wind.electrons))
        source = replace(self.source, bin_flux_m2_s=4 * np.array(self.source.bin_flux_m2_s))
        r = solve_connection(scaled, source, end_omega_pe_t=3., options=self.opt)
        np.testing.assert_allclose(r.potential_v, s.potential_v, atol=1.e-12)
        np.testing.assert_allclose(2*r.z_m, s.z_m)
        np.testing.assert_allclose(.5*r.electric_field_v_m, s.electric_field_v_m, atol=1.e-12)
        np.testing.assert_allclose(.25*r.current_a_m2, s.current_a_m2, atol=1.e-18)
        self.assertAlmostEqual(2*r.end_time_s / s.end_time_s, 1.)

    def test_invalid_initial_state_or_resolution(self):
        for reservoir in (replace(self.wind, ion_density_m3=1.01e7), replace(self.wind, ion_speed_mps=240e3),
                          replace(self.wind, electrons=(KappaElectrons(1.e7, 10., 3.),))):
            with self.assertRaises(ValueError):
                solve_connection(reservoir, self.source, end_omega_pe_t=1.)
        for age in [0., -1., math.inf, math.nan, 1.e12]:
            with self.assertRaises(ValueError):
                solve_connection(self.wind, self.source, end_omega_pe_t=age)
        for kwargs in (dict(velocity_cells=67), dict(wall_step_debye=0.), dict(grid_growth=.9),
                       dict(average_fraction=-.01), dict(outer_step_debye=.05), dict(max_step_omega_pe_t=math.nan)):
            with self.assertRaises(ValueError):
                ConnectionOptions(**kwargs)
        with self.assertRaisesRegex(ValueError, "velocity_cells"):
            solve_connection(self.wind, self.source, end_omega_pe_t=1., options=ConnectionOptions(velocity_cells=4))

        # A large Python integer must not wrap to a valid C velocity count.
        with self.assertRaises(ValueError):
            solve_connection(self.wind, self.source, end_omega_pe_t=1.,
                             options=replace(self.opt, velocity_cells=2**32 + self.opt.velocity_cells))

    def test_multicell_transport(self):
        # An exact integral test for the spatial remap with nonuniform
        # cells, two inflow boundaries and multi-cell flights.
        z = np.array([0., .1, .2, .6, 1., 2., 4.])
        v = np.array([-2., -1., 1., 2.])
        wind, wall = np.array([1., 2., 3., 4.]), np.array([0., 0., 5., 6.])
        f = np.tile(wind, (len(z)-1, 1))
        moved, transfer = Streaming(z, v, .5, wind, wall).advance(f)
        expected = f.copy()
        for j in (2, 3):
            expected[:, j] += np.clip((v[j] * .5 - z[:-1]) / np.diff(z), 0., 1.) * (wall[j] - wind[j])
        np.testing.assert_allclose(moved, expected, atol=1.e-13)
        np.testing.assert_allclose(np.diff(transfer), (f - moved).sum(axis=1) * np.diff(z), atol=1.e-13)
        f = np.zeros((2, 12))
        f[:, 5] = 1.
        self.assertEqual(accelerate(f, np.array([2.25, -3.5])), 0.)
        np.testing.assert_allclose(f.sum(axis=1), 1.)
        np.testing.assert_allclose(f @ np.arange(12), [7.25, 1.5])

    def test_drifting_uniform_wind_does_not_drive_grid_oscillations(self):
        # Deliberately coarse Debye spacing. Isolate the unperturbed wind
        # with periodic ghost cells and integrate Poisson independently.
        n, m, dx, dt = 12, 96, 40., .1
        dv = 16. / m
        v = dv * (np.arange(m) + .5 - .5*m)
        wind = np.exp(-.5 * (v + .51)**2)
        wind /= wind.sum()
        stream = Streaming(dx * np.arange(n + 5), v, dt, wind, wind)
        wave = np.cos(2 * np.pi * 5 * np.arange(n) / n)
        f = (1 + 1.e-7 * wave[:, None]) * wind
        for _ in range(800):
            charge = 1. - f.sum(axis=1)
            field = dx * (np.cumsum(charge) - .5 * charge)
            shift = -dt / dv * (field - field.mean())
            self.assertLess(accelerate(f, shift), 1.e-12)
            moved, _ = stream.advance(np.concatenate((f[-2:], f, f[:2])))
            f = moved[2:-2].copy()
            self.assertLess(np.abs(f.sum(axis=1) - 1.).max(), 1.1e-7)
        self.assertAlmostEqual(f.sum(), n, places=11)

    def test_spatial_flux_conservation_on_sharp_velocity_fronts(self):
        rng = np.random.default_rng(876)
        dx = np.geomspace(.05, 60., 90)
        v = np.linspace(-6., 6., 80)
        wind = np.exp(-.5 * (v + 1.)**2)
        for dt in (.01, .1, 1.):
            stream = Streaming(np.r_[0., dx.cumsum()], v, dt, wind, wind)
            f = rng.random((len(dx), len(v)))**6
            f[rng.random(f.shape) < .4] = 0.
            moved, transfer = stream.advance(f)
            self.assertTrue(np.all(moved >= 0.))
            np.testing.assert_allclose((f - moved).sum(axis=1) * dx, np.diff(transfer), atol=3.e-12, rtol=0.)

    def test_both_origins_conserved_through_multicell_shifts(self):
        rng = np.random.default_rng(531)
        dx = np.geomspace(.05, 60., 90)
        v = np.linspace(-6., 6., 80)
        wind = np.exp(-.5 * (v + 1.)**2)
        for dt in (.01, .1, 1.):
            stream = Streaming(np.r_[0., dx.cumsum()], v, dt, wind, .25*wind)
            f = rng.random((len(dx), len(v)))**6
            g = f*rng.choice([0., .25, 1.], f.shape)
            n = g.sum(axis=1)
            accelerate(f, rng.uniform(-7., 7., len(f)), g)
            np.testing.assert_allclose(g.sum(axis=1), n, atol=1.e-13)
            self.assertTrue(np.all((0. <= g) & (g <= f)))
            ft, _, gt, net = stream.advance(f, g)
            self.assertTrue(np.all((0. <= gt) & (gt <= ft)))
            np.testing.assert_allclose((g - gt).sum(axis=1) * dx, np.diff(net), atol=3.e-12, rtol=0.)


class MagneticConnectionTests(unittest.TestCase):
    def test_oblique_bimaxwellian_projection(self):
        # Integrate the joint normal/gyro velocity distribution by conditioning
        # on the parallel velocity. The other transverse component integrates to 1.
        line = trace_magnetic_connection([3., 0., 7.], [2.e5, 0., -5.e5], [0., 0., 1.], 5.)
        n, t, tp, drift = 5.e6, 8., 14., -1.e5
        p = line.project_electrons(n, t, tp, inward_drift_mps=drift)
        x, weight = np.polynomial.hermite.hermgauss(64)
        mean = .8 * (line.parallel_inflow_mps + drift + np.sqrt(2*QE*t/ME) * x)
        spread = .6 * math.sqrt(QE*tp/ME)
        direct = n / math.sqrt(math.pi) * sum(
            w * (spread * math.exp(-.5 * (m / spread)**2) / math.sqrt(2*math.pi)
                 + .5*m*math.erfc(-m / (math.sqrt(2)*spread))) for m, w in zip(mean, weight))
        self.assertAlmostEqual(p.inward_flux_m2_s / direct, 1., places=12)
        self.assertAlmostEqual(p.normal.temperature_ev, .64*t + .36*tp)
        self.assertAlmostEqual(p.normal.drift_mps, 200.e3)
        self.assertGreater(p.inward_flux_m2_s, p.guiding_center_flux_m2_s)
        still = trace_magnetic_connection([3., 0., 7.], [0., 0., 0.], [0., 0., 1.], 5.)
        iso = still.project_electrons(n, t, t)
        self.assertAlmostEqual(iso.guiding_center_flux_m2_s / iso.inward_flux_m2_s, .8)
        with self.assertRaises(ValueError):
            line.project_electrons(n, t, -1.)

    def test_orientation_contact_and_retarded_origin(self):
        r, u, b = np.array([0., 0., 6.]), np.array([3., 0., -2.]), np.array([0., 0., -1.])
        for field in (b, -5.e-9*b):
            line = trace_magnetic_connection(r, u, field, 5.)
            np.testing.assert_allclose(line.footpoint_m, [0., 0., 5.])
            self.assertAlmostEqual(line.distance_m, 1.)
            self.assertAlmostEqual(line.age_s, 5/3)
            self.assertEqual(line.normal_inflow_mps, 2.)
            self.assertEqual(line.parallel_inflow_mps, 2.)
            np.testing.assert_allclose(line.footpoint_velocity_mps, [3., 0., 0.])
            # The line intersects now. A slow outward electron still misses.
            self.assertIsNone(line.ballistic_source(1.))
            source = line.ballistic_source(4.)
            self.assertAlmostEqual(np.linalg.norm(source.position_m), 5.)
            np.testing.assert_allclose(source.position_m + source.flight_time_s * np.array([3., 0., 4.]), r)
            self.assertLess(source.flight_time_s, line.age_s)
            with self.assertRaises(ValueError):
                line.ballistic_source(-1.)

    def test_oblique_first_contact_stationary_and_miss(self):
        for x in (-3., 3.):
            line = trace_magnetic_connection([x, 0., 7.], [2., 0., -4.], [0., 0., 1.], 5.)
            self.assertAlmostEqual(line.age_s, (x + 5.) / 2.)
            self.assertAlmostEqual(line.normal @ line.footpoint_velocity_mps, 0.)
            self.assertAlmostEqual(line.parallel_inflow_mps * .8, line.normal_inflow_mps)
            self.assertAlmostEqual(line.distance_m, 3.)
        line = trace_magnetic_connection([0., 0., 5.], [0., 0., -4.], [0., 0., 1.], 5.)
        self.assertEqual(line.age_s, math.inf)
        self.assertEqual(line.ballistic_source(3.).flight_time_s, 0.)
        for x in (5., 6.):
            self.assertIsNone(trace_magnetic_connection([x, 0., 1.], [1., 0., -4.], [0., 0., 1.], 5.))
        for r, b in (([0, 1, 1], [1, 0, 0]), ([0, 1, 5], [0, 0, 0]), ([0, 1], [1, 1, 1])):
            with self.assertRaises(ValueError):
                trace_magnetic_connection(r, [1., 2., 3.], b, 5.)
