"""Independent velocity integrals, exact sheet fields and magnetized first returns."""

import copy
import gc
import math
import unittest
import weakref

import numpy as np

from sheath_model import (
    BinnedEmission, GyrotropicElectrons, GyrotropicWind, LambertianSpectrum,
    MagnetizedOptions, MaxwellianEmission, solve_magnetized_connection,
)
from sheath_model._constants import EPS0, QE
from tests._characteristics_reference import advance, emitted_samples, volume_field, wind_samples


class CharacteristicTest(unittest.TestCase):
    def test_component_moments(self):
        # Include a dilute, hotter beam. The parallel variance includes drift.
        parts = np.array([[.8, 1., .6, -.25], [.2, 2., 1., 1.]])
        v = wind_samples(65536, 17, parts, .6, .8)
        p = np.stack([.6*v[0]+.8*v[1], -.8*v[0]+.6*v[1], v[2]])
        np.testing.assert_allclose(p.mean(axis=1), 0., atol=.001)
        np.testing.assert_allclose(p @ p.T/p.shape[1], np.diag([1.45, .68, .68]), atol=.002)

    def test_outward_flux_laws(self):
        n = 65536
        shells = np.array([1., 3., 7.]), np.array([.6, 1.])
        v = emitted_samples(n, 17, 1., None)
        np.testing.assert_allclose((.5*v**2).mean(axis=1), [1., .5, .5], atol=.001)
        k = .5*v[0]**2
        for barrier in (1., 2., 3.):
            self.assertAlmostEqual(np.mean(k > barrier), math.exp(-barrier), delta=.001)
        v = emitted_samples(n, 17, 0., shells)
        self.assertTrue(np.all(v[0] > 0))
        energy = .5*(v*v).sum(axis=0)
        self.assertAlmostEqual(np.mean(energy < 3), .6, delta=.0001)
        k = .5*v[0]**2
        # Integrate 2(E-H)/(b²-a²) above a normal barrier H in a shell [a,b].
        for barrier in (1., 2., 3., 6.):
            exact = sum(p * ((b-barrier)**2-(max(a, barrier)-barrier)**2)/(b*b-a*a)
                        for a, b, p in [(1., 3., .6), (3., 7., .4)] if b > barrier)
            self.assertAlmostEqual(np.mean(k > barrier), exact, delta=.001)

    def test_rotation_sense_and_kick(self):
        v = np.array([[1., 2., 3.], [4., 5., 6.]]).T
        q = advance(v, math.pi/2, 0., 1., 1., 0.)
        np.testing.assert_allclose(q, (v[0], -v[2], v[1]), atol=2.e-15)
        q = advance(v, .27, 0., -3., .6, .8)
        np.testing.assert_allclose(np.sum(q*q, axis=0), np.sum(v*v, axis=0), rtol=2.e-15)
        np.testing.assert_allclose(.6*q[0]+.8*q[1], .6*v[0]+.8*v[1], atol=2.e-15)
        q = advance(v, .27, np.array([1., -2.]), 0., .6, .8)
        np.testing.assert_allclose(q-v, [[-.27, .54], [0., 0.], [0., 0.]], atol=2.e-15)

    def test_gauss_integral(self):
        # Linear assignment gives the exact integrals of point-sheet
        # fields between nodes even if the actual sheets lie off grid.
        x = np.array([.033, .49, 1.6, 1.7, 2.25, 3.9, 5.])
        h = .4
        surface = -.13
        field, faces, counts = volume_field(x, 6, 2, h, surface)
        self.assertAlmostEqual(sum(counts), len(x))
        i = np.arange(1, 7)
        integral = surface*h*i + (h*i)**2/2 - .5*h*h*np.maximum(i[:, None]-x, 0.).sum(axis=1)
        np.testing.assert_allclose(h*np.cumsum(faces), integral, atol=2.e-15)
        np.testing.assert_allclose(field[1:-1], (faces[1:]+faces[:-1])/2, atol=2.e-15)


class MagnetizedTest(unittest.TestCase):
    def setUp(self):
        self.electrons = (GyrotropicElectrons(9.e6, 12., 11.),)
        self.wind = GyrotropicWind([-300.e3, 10.e3, 0.], [.6, .8, 0.], self.electrons)
        self.normal = [1., 0., 0.]
        self.thermal = MaxwellianEmission(4.5e-6/QE, 1.47)
        self.shells = LambertianSpectrum([0., 2., 4., 8.], [1.e13, 1.3e13, 5.e12])
        self.opt = MagnetizedOptions(4, 12, .125, .5, sequence=23)

    def solve(self, emission, *, wind=None, options=None, b=4.e-7):
        return solve_magnetized_connection(wind or self.wind, emission, self.normal, b,
                                           end_omega_pe_t=8., monitor_height_m=.9, options=options or self.opt)

    def balances(self, r):
        total = r.ion_inflow_m2 + r.emitted_m2 - r.wind_absorbed_m2 - r.reabsorbed_m2
        self.assertAlmostEqual(r.surface_charge_c_m2/QE, total, delta=1.e-5)
        dz = r.height_m[1]
        rho = QE*(9.e6-r.wind_density_m3-r.emitted_density_m3)
        np.testing.assert_allclose(-np.diff(r.potential_v, 2)/dz**2, rho[1:-1]/EPS0, atol=2.e-13)
        np.testing.assert_allclose(r.field_v_m[1:-1], -np.gradient(r.potential_v, dz)[1:-1], atol=1.e-13)
        self.assertAlmostEqual(r.field_v_m[0], (r.potential_v[0]-r.potential_v[1])/dz-.5*dz*rho[0]/EPS0,
                               delta=1.e-13)
        far = slice(4*(len(r.height_m)-1)//5, None)
        self.assertAlmostEqual(np.mean(r.potential_v[far]), 0., delta=1.e-13)
        self.assertAlmostEqual(np.mean(r.force_potential_v[far]), 0., delta=1.e-13)
        correction = r.force_potential_v - r.potential_v
        cell = .25*dz**2*rho/EPS0
        cell[0] *= .5
        np.testing.assert_allclose(correction[:-1]+cell[:-1], correction[0]+cell[0], atol=1.e-13)

    def test_coupled_results(self):
        # Reference values from the original independent Python solver
        # check agreement at a fixed quadrature order.
        for emission, potential, phase in ((self.thermal, -3.30457682912, .72267648264+.02605536059j),
                                           (self.shells, -3.31904414529, .75062076595+.02560934381j)):
            with self.subTest(source=emission):
                r = self.solve(emission)
                self.balances(r)
                self.assertAlmostEqual(r.potential_v[0], potential, delta=1.e-8)
                half = .5*r.end_time_s
                a = r.return_response(0., half, half, wavevector_rad_m=(0., .001, .004),
                                      angular_frequency_rad_s=4000.)
                self.assertAlmostEqual(a.kernel, phase, delta=1.e-8)
                self.assertLessEqual(a.reabsorbed_m2, a.returned_m2)
                self.assertGreater(a.rms_displacement_m, 0.)
                self.assertTrue(0 < a.mean_delay_s < half)
                f = r.return_response(0., half, half)
                self.assertAlmostEqual(f.kernel, f.returned_m2/f.outgoing_m2)
                self.assertGreater(f.kernel.real, abs(a.kernel))
                self.assertLessEqual(f.outgoing_m2, r.emitted_m2)
                self.assertEqual(r.return_response(0., half, 0.).returned_m2, 0.)
                self.assertEqual(f.lost_m2, 0.)
                with self.assertRaises(ValueError):
                    r.return_response(0., half, r.end_time_s)
                with self.assertRaises(ValueError):
                    r.return_response(0., half, half, wavevector_rad_m=(.01, 0., 0.))

    def test_single_step_matches_independent_quadrature(self):
        # At B=0 the first wind and emission samples free-stream. Deposit
        # their positions independently to check the field and total density.
        dt = .0625
        r = solve_magnetized_connection(self.wind, self.thermal, self.normal, 0., end_omega_pe_t=dt,
                                         monitor_height_m=.9, options=self.opt)
        grid, per_cell = self.opt.cells_per_debye, self.opt.samples_per_cell
        cells = len(r.height_m) - 1
        v0 = r.plasma_frequency_rad_s*r.reference_length_m
        u = self.wind.velocity_mps[0]/v0
        guard = abs(u) + self.opt.guard_sigma*math.sqrt(.6**2 + .8**2*11/12)
        count = (cells + math.ceil(guard*dt*grid))*per_cell
        ambient = wind_samples(count, self.opt.sequence, np.array([[1., 1., 11/12, 0.]]), .6, .8)
        x = (np.arange(count)+.5)/per_cell + dt*grid*(u+ambient[0])
        rate = grid*per_cell*self.thermal.flux_m2_s/(9.e6*v0)
        total = round(rate*dt)
        launch = emitted_samples(total, self.opt.sequence, self.thermal.temperature_ev/12, None)
        y = (dt - (np.arange(total)+.5)/rate)*grid*launch[0]
        surface = (total - np.count_nonzero(x <= 0))/(grid*per_cell) - dt*u
        positions = np.r_[x[(x > 0) & (x < cells)], y]
        nodes, _, counts = volume_field(positions, cells, per_cell, 1./grid, surface)
        nodes[0] = surface
        counts[[0, -1]] *= 2
        np.testing.assert_allclose(r.field_v_m*r.reference_length_m/12, nodes, atol=1.e-12)
        np.testing.assert_allclose((r.wind_density_m3 + r.emitted_density_m3)/9.e6, counts/per_cell,
                                   atol=1.e-12)

    def test_return_history_lifetime(self):
        r = self.solve(self.shells)
        owner = weakref.ref(r._passages)
        half = .5*r.end_time_s
        k = np.array([0., 10., .1, 20., .2])[::2]
        expected = r.return_response(0., half, half, wavevector_rad_m=k.tolist())
        profile = r.potential_v
        clone = copy.deepcopy(r)
        del r
        self.assertEqual(clone.return_response(0., half, half, wavevector_rad_m=k), expected)
        del clone
        gc.collect()
        self.assertIsNone(owner())
        self.assertAlmostEqual(profile[0], -3.31904414529, delta=1.e-8)

    def test_no_emitter_and_parallel_limit(self):
        src = MaxwellianEmission(0., 1.)
        options = MagnetizedOptions(4, 12, .125, 0., sequence=23)
        w = GyrotropicWind(self.wind.velocity_mps, self.normal, self.electrons)
        r = self.solve(src, options=options, wind=w)
        s = self.solve(src, options=options, wind=w, b=0.)
        self.balances(r)
        np.testing.assert_allclose(r.potential_v, s.potential_v, atol=1.e-13)
        self.assertAlmostEqual(r.field_v_m[0], r.surface_charge_c_m2/EPS0)
        self.assertEqual(r.mean_time_s, r.end_time_s)
        self.assertTrue(np.all(r.emitted_density_m3 == 0))
        with self.assertRaises(ValueError):
            r.return_response(0., r.end_time_s, 0.)

    def test_frame_rotation(self):
        a = self.solve(self.shells)
        w = GyrotropicWind([0., -300.e3, 10.e3], [0., .6, .8], self.electrons)
        self.normal = [0., 1., 0.]
        b = self.solve(self.shells, wind=w)
        np.testing.assert_allclose(a.potential_v, b.potential_v, atol=1.e-12)
        h = .5*a.end_time_s
        fa = a.return_response(0., h, h, wavevector_rad_m=(0., .1, .2))
        fb = b.return_response(0., h, h, wavevector_rad_m=(.2, 0., .1))
        self.assertAlmostEqual(fa.kernel, fb.kernel)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            GyrotropicWind(self.wind.velocity_mps, self.normal, [GyrotropicElectrons(1., 2., 3., 1.)])
        with self.assertRaises(ValueError):
            self.solve(self.thermal, wind=GyrotropicWind([1., 0., 0.], self.normal, self.electrons))
        with self.assertRaises(ValueError):
            self.solve(BinnedEmission([0., 2.], [1.e13]))
        with self.assertRaises(ValueError):
            LambertianSpectrum([0., 2.], [-1.])
        with self.assertRaises(ValueError):
            MagnetizedOptions(cells_per_debye=0)
        with self.assertRaises(ValueError):
            self.solve(self.thermal, options=MagnetizedOptions(max_step_omega_pe_t=1.e-15))
        with self.assertRaises(ValueError):
            self.solve(self.thermal, b=math.nan)
