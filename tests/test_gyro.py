import math
import unittest

import numpy as np
from scipy.special import ndtri, roots_legendre
from scipy.stats import qmc

from sheath_model import (
    BinnedEmission, MaxwellianEmission, linear_spherical_response,
    maxwellian_gyro_escape, trace_magnetic_connection,
)
from sheath_model._constants import ME, QE


class GyroEscapeTests(unittest.TestCase):
    wind = np.array([4.e5, 0., -4.e5])
    field = np.array([0., 0., 6.e-9])
    source = MaxwellianEmission(1.e12, 2.2)
    sigma = math.sqrt(QE * source.temperature_ev / ME)

    def test_parallel_and_zero_convection_limits(self):
        for normal, wind in [([0., 0., 1.], self.wind), ([.6, 0., .8], [0., 0., -4.e5])]:
            line = trace_magnetic_connection(normal, wind, self.field, 1.)
            u = self.sigma * np.array([0., 1., 2., 4.])
            g = maxwellian_gyro_escape(line, self.source, u, potential_drop_v=3.)
            expected = self.source.flux_above(3.)
            np.testing.assert_allclose(g.outward_vdf_s_m4,
                                       (expected / self.sigma**2)*np.exp(-.5*(u/self.sigma)**2), rtol=1.e-13)
            self.assertAlmostEqual(g.outward_flux_m2_s / expected, normal[2], delta=1.e-13)
            self.assertAlmostEqual(g.magnetic_return_flux_m2_s / expected, 1 - normal[2], delta=1.e-13)
            self.assertAlmostEqual((g.outward_flux_m2_s + g.magnetic_return_flux_m2_s +
                                    g.barrier_return_flux_m2_s) / self.source.flux_m2_s, 1., delta=1.e-13)

    def test_launches_from_wall(self):
        # Independently sample the physical half-space flux in the body
        # frame. Find the first forward minimum of each normal orbit.
        # Angles and weights are not sampled from the escape quadrature.
        n = np.array([math.sqrt(.75), 0., .5])
        wind = np.array([0., 4.e5, -4.e5])
        tangent = np.array([.5, 0., -math.sqrt(.75)])
        random = qmc.Sobol(3, scramble=True, seed=42).random_base2(16)
        v = (np.sqrt(-2*np.log(random[:, :1]))*n + ndtri(random[:, 1:2])*tangent +
             ndtri(random[:, 2:])*np.array([0., 1., 0.]))
        edges = np.array([0., .5, 1., 1.5, 2., 3., 10.])
        x, w = roots_legendre(32)
        du = .5*np.diff(edges)[:, None]
        u = edges[:-1, None] + du*(1+x)
        for sign, expected in [(1, .597759342139), (-1, .369011058340)]:
            line = trace_magnetic_connection(n, wind, sign*self.field, 1.)
            self.assertEqual(line.field_polarity, sign)
            velocity = v - line.footpoint_velocity_mps / self.sigma
            parallel = velocity[:, 2]
            a = n[2]*parallel
            b = velocity @ n - a
            c = -sign*n[0]*velocity[:, 1]
            radius = np.hypot(b, c)
            escapes = a >= radius
            turns = (a > 0) & (a < radius)
            t = (np.arctan2(c[turns], b[turns]) - np.arccos(-a[turns]/radius[turns])) % math.tau
            escapes[turns] = (a[turns]*t + b[turns]*np.sin(t) + c[turns]*(1-np.cos(t))) > 0
            counts = np.histogram(parallel[escapes], bins=edges)[0] / len(v)

            g = maxwellian_gyro_escape(line, self.source, self.sigma*u.ravel())
            flux = self.source.flux_m2_s
            bins = (n[2]*self.sigma**2/flux) * np.sum(du*w*u*g.outward_vdf_s_m4.reshape(u.shape), axis=1)
            np.testing.assert_allclose(bins, counts, atol=.0015, rtol=0.)
            self.assertAlmostEqual(g.outward_flux_m2_s/flux, expected, delta=2.e-9)
            self.assertAlmostEqual(sum(bins), expected, delta=1.e-8)

    def test_polarity_and_escaping_shape_in_spherical_solution(self):
        # The source normalization is chosen by the outer solver.
        # At the edge use the separately computed escape distribution,
        # normalized by that flux, to integrate the full moments.
        r = np.array([.2, .1, math.sqrt(.95)])
        line = trace_magnetic_connection(r, self.wind, self.field, 1.)
        s = linear_spherical_response(line, 3.5, 2.2, gyro_emission=True)
        self.assertAlmostEqual(s.edge_potential_v, .2400080041, delta=1.e-8)
        self.assertAlmostEqual(s.potential_v, s.edge_potential_v, delta=1.e-8)
        self.assertAlmostEqual(s.edge_mismatch_fraction, .07910808571, delta=2.e-8)
        x, w = roots_legendre(180)
        u, du = 3*(1+x)**2, 6*(1+x)*w
        v0 = math.sqrt(QE * 3.5 / ME)
        d = line.parallel_inflow_mps / v0
        g = maxwellian_gyro_escape(line, self.source, v0*u, potential_drop_v=.7)
        out = (s.edge_outward_flux_per_density_mps / g.outward_flux_m2_s) * v0*g.outward_vdf_s_m4
        v = d-u
        inside = (np.exp(-.5*v**2)/math.sqrt(2*math.pi)
                  * (1 - v*((s.contribution_v/3.5) @ (1/(s.phase_speed_mps[:, None]/v0 - v)))))
        for k, target in enumerate([1., 0., 1 + s.edge_potential_v/3.5]):
            moment = du @ (inside*v**k + out*(d+u)**k)
            self.assertAlmostEqual(moment, target, delta=2.e-8)

        reverse = trace_magnetic_connection([.2, .1, 1.1], self.wind, -self.field, 1.)
        other = linear_spherical_response(reverse, 3.5, 2.2, gyro_emission=True)
        self.assertAlmostEqual(other.potential_v, -.0290645109, delta=1.e-8)
        self.assertAlmostEqual(other.edge_potential_v, .1592895235, delta=1.e-8)
        self.assertGreater(np.ptp(other.source_mismatch_fraction), .01)

    def test_rejects_beyond_local_assumptions(self):
        line = trace_magnetic_connection([0., 0., 1.], self.wind, self.field, 1.)
        with self.assertRaises(ValueError):
            linear_spherical_response(line, 3.5, 2.2, gyro_emission=True, outward_center_mps=0.)
        with self.assertRaises(ValueError):
            maxwellian_gyro_escape(line, self.source, [1.e6], potential_drop_v=-1.)
        with self.assertRaises(ValueError):
            maxwellian_gyro_escape(line, BinnedEmission((0., 1.), (1.,)), [1.e6])
        for speeds in ([-1.], [math.nan], [], [[1.]]):
            with self.assertRaises(ValueError):
                maxwellian_gyro_escape(line, self.source, speeds)
        with self.assertRaises(ArithmeticError):
            maxwellian_gyro_escape(line, MaxwellianEmission(1.e12, 1.e-6), [1.e6])
