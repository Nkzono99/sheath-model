import math
import unittest

import numpy as np
from scipy.integrate import quad

from sheath_model import linear_spherical_response, trace_magnetic_connection
from sheath_model._constants import ME, QE


class SphericalResponseTests(unittest.TestCase):
    wind = np.array([4.e5, 0., -4.e5])
    field = np.array([0., 0., 6.e-9])
    temperature = 3.5
    outgoing = 2.2

    def solve(self, r, wind=None, field=None, radius=1.):
        line = trace_magnetic_connection(r, self.wind if wind is None else wind,
                                         self.field if field is None else field, radius)
        return linear_spherical_response(line, self.temperature, self.outgoing)

    def test_half_space_moments(self):
        # At the surface reconstruct the entire incoming distribution
        # from the potential modes. The outgoing side is prescribed. Do
        # independent integrals for neutrality, current and pressure.
        r = np.array([.2, .3, math.sqrt(.87)])
        line = trace_magnetic_connection(r, self.wind, self.field, 1.)
        v0 = math.sqrt(QE * self.temperature / ME)
        d = line.parallel_inflow_mps / v0
        ratio = self.outgoing / self.temperature
        state = linear_spherical_response(line, self.temperature, self.outgoing)
        speed = state.phase_speed_mps / v0
        weight = state.contribution_v / self.temperature
        amp = state.edge_outward_flux_per_density_mps / (v0 * r[2] * ratio)

        def perturbation(v):
            wind = math.exp(-v*v / 2) / math.sqrt(2 * math.pi)
            if v < d:
                return -v * wind * np.sum(weight / (speed - v))
            return amp * math.exp(-.5 * (v - d)**2 / ratio) - wind

        for k, target in enumerate((0., 0., state.edge_potential_v / self.temperature)):
            moment = quad(lambda v: v**k * perturbation(v), -12., 12., points=[d],
                          epsabs=1.e-11, epsrel=1.e-10)[0]
            self.assertAlmostEqual(moment, target, delta=2.e-9)
        self.assertAlmostEqual(state.potential_v, state.edge_potential_v, delta=5.e-9)
        np.testing.assert_allclose(state.source_positions_m, np.broadcast_to(r, (len(speed), 3)), atol=1.e-11)

    def test_ray_origins_and_tangent_speed(self):
        r = np.array([.2, .1, 1.1])
        state = self.solve(r)
        self.assertAlmostEqual(state.edge_potential_v, -.164026977768, delta=1.e-9)
        self.assertAlmostEqual(state.potential_v, -.124724428400, delta=1.e-9)
        p = state.phase_speed_mps
        self.assertTrue(np.all(np.diff(p) > 0))
        self.assertGreater(p[0], state.minimum_phase_speed_mps)
        # At threshold the infinite line grazes the sphere. Every faster
        # mode must come from the first intersection of its own ray.
        v = self.wind + state.minimum_phase_speed_mps * np.array([0., 0., 1.])
        self.assertAlmostEqual(np.linalg.norm(np.cross(v, r)) / np.linalg.norm(v), 1., delta=2.e-14)
        v = self.wind + np.outer(p, [0., 0., 1.])
        origins = state.source_positions_m
        np.testing.assert_allclose(np.linalg.norm(origins, axis=1), 1., atol=3.e-13, rtol=0)
        self.assertTrue(np.all((v * origins).sum(axis=1) > 0.))
        time = (r[0] - origins[:, 0]) / self.wind[0]
        self.assertTrue(np.all(time > 0))
        np.testing.assert_allclose(origins + time[:, None] * v, np.broadcast_to(r, origins.shape), atol=1.e-12)
        # Magnetization is an ordering, polarity is arbitrary.
        rotated = self.solve(7 * np.roll(r, 1), np.roll(self.wind, 1), -np.roll(self.field, 1), 7.)
        np.testing.assert_allclose(np.roll(7 * origins, 1, axis=1), rotated.source_positions_m, atol=2.e-11)
        np.testing.assert_allclose(state.contribution_v, rotated.contribution_v, atol=1.e-11)

    def test_spatial_transport(self):
        # Off resonance divide the Vlasov equation by M'(v). This
        # differentiates *both* origin and phase-speed cutoff with
        # observer position. Free streaming of particles alone fails it.
        wind = self.wind / math.sqrt(QE * self.temperature / ME)
        r = np.array([.2, .1, 1.1])
        v = .1

        def values(pos):
            s = self.solve(pos)
            speed = s.phase_speed_mps / math.sqrt(QE * self.temperature / ME)
            return np.array([np.sum(s.contribution_v / (speed - v)), s.potential_v])

        delta = 1.e-4
        grad = np.array([(values(r + delta * e) - values(r - delta * e)) / (2 * delta) for e in np.eye(3)])
        transport = (wind + [0., 0., v]) @ grad[:, 0]
        self.assertGreater(abs(grad[2, 1]), .1)
        self.assertAlmostEqual(transport, -grad[2, 1], delta=2.e-8)

    def test_parallel_axis_and_far_limit(self):
        for h, expected in [(0., -.050128237677), (.005, -.052514226526), (2., .053326918210), (8., .000512176588)]:
            s = self.solve([0., 0., 1 + h])
            self.assertAlmostEqual(s.minimum_phase_speed_mps, 4.e5 * (1 + math.sqrt(h * (2 + h))), delta=2.e-8)
            self.assertAlmostEqual(s.edge_outward_flux_per_density_mps, 152301.613437, delta=1.e-5)
            self.assertAlmostEqual(s.potential_v, expected, delta=2.e-9)
        s = self.solve([0., 0., 51.])
        self.assertEqual(s.potential_v, 0.)
        self.assertEqual(s.source_positions_m.shape, (0, 3))

    def test_outgoing_frame_and_undisturbed_wind(self):
        line = trace_magnetic_connection([.2, .1, 1.1], self.wind, self.field, 1.)
        # Restoring the very same Gaussian on the other half must
        # generate no perturbation, even where the footprint moves.
        q = linear_spherical_response(line, self.temperature, self.temperature,
                                      outward_center_mps=self.wind[2])
        v0 = math.sqrt(QE * self.temperature / ME)
        d = line.parallel_inflow_mps / v0
        tail = math.exp(-.5 * d**2) / math.sqrt(2 * math.pi) - .5 * d * math.erfc(d / math.sqrt(2))
        self.assertAlmostEqual(q.edge_outward_flux_per_density_mps, line.normal[2] * v0 * tail, delta=1.e-6)
        self.assertAlmostEqual(q.edge_potential_v, 0., delta=2.e-12)
        self.assertLess(np.abs(q.contribution_v).sum(), 2.e-12)
        self.assertLess(q.edge_mismatch_fraction, 2.e-12)
        self.assertLess(q.source_mismatch_fraction.max(), 2.e-12)
        q = linear_spherical_response(line, self.temperature, self.outgoing, outward_center_mps=0.)
        self.assertAlmostEqual(q.potential_v, -.066484999558, delta=1.e-9)
        self.assertAlmostEqual(q.edge_outward_flux_per_density_mps, 176285.307240, delta=1.e-5)

    def test_distribution_change_at_distinct_sources(self):
        line = trace_magnetic_connection([.2, .1, 1.1], self.wind, self.field, 1.)
        v0 = math.sqrt(QE * self.temperature / ME)
        for temp, center in ((2.2, None), (3.5, 0.), (2.2, 1.e5), (5., -3.e5)):
            state = linear_spherical_response(line, 3.5, temp, outward_center_mps=center)
            for r, actual in zip(state.source_positions_m[::23], state.source_mismatch_fraction[::23]):
                origin = trace_magnetic_connection(r, self.wind, self.field, 1.)
                local = linear_spherical_response(origin, 3.5, temp, outward_center_mps=center)
                self.assertAlmostEqual(actual, local.edge_mismatch_fraction, delta=2.e-10)
                d = origin.parallel_inflow_mps / v0
                offset = 0. if center is None else (center - self.wind[2]) / v0 - d

                def shape(u):
                    return math.exp(-.5 * (u - offset)**2 * self.temperature / temp)

                def difference(u):
                    wind = math.exp(-.5 * (d + u)**2) / math.sqrt(2 * math.pi)
                    return abs(amp * shape(u) - wind)

                flux = local.edge_outward_flux_per_density_mps / (v0 * r[2])
                amp = flux / quad(lambda u: u * shape(u), 0, 20., epsabs=1.e-12)[0]
                value = quad(difference, 0., 20., points=np.linspace(.05, 6, 120),
                             limit=300, epsabs=1.e-11)[0]
                self.assertAlmostEqual(actual, value, delta=1.e-9)

    def test_outside_assumptions(self):
        for u in ([0., 0., -4.e5], [1.e5, 0., 1.e5]):
            with self.assertRaises(ValueError):
                self.solve([0., 0., 2.], u)
        with self.assertRaises(ValueError):
            self.solve([2., 0., 1.])
        line = trace_magnetic_connection([0., 0., 2.], self.wind, self.field, 1.)
        for te, out in [(0., 1.), (1., -1.), (np.nan, 1.)]:
            with self.assertRaises(ValueError):
                linear_spherical_response(line, te, out)
        with self.assertRaises(ValueError):
            linear_spherical_response(line, 3., 1., outward_center_mps=math.nan)
        with self.assertRaises(ArithmeticError):
            linear_spherical_response(line, 3., 1., outward_center_mps=1.e7)
        # Almost all the source lies between the quadrature nodes.
        with self.assertRaises(ArithmeticError):
            linear_spherical_response(line, 3.5, 1.e-8, outward_center_mps=6.e5)

