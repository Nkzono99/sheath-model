"""Integrated electron momentum in a planar column with an oblique field."""
import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from sheath_model import reconstruct_column_voltage
from sheath_model._constants import EPS0, ME, QE


class ColumnVoltageTests(unittest.TestCase):
    def test_normal_impulse_in_both_modes(self):
        # The normal Green function contains the two roots of
        # z^2-(1+|b|^2)z+(n.b)^2=0, z being squared frequency in plasma units.
        density = 1.1e7
        n = np.array([1., 0., 0.])
        for mass in (ME, 1.6*ME):
            omega = math.sqrt(density*QE**2/(EPS0*mass))
            for bx, by in ((0., 0.), (1., 0.), (0., 1.8), (-.17, .32), (.02, .005), (4., 9.)):
                b = np.array([bx, by, 0.])
                h = .14
                t = np.arange(501)*h
                s = reconstruct_column_voltage(n, [0.]*3, b*omega*mass/QE, density, h/omega,
                                               np.tile(n*1.8*density*QE, (500, 1)), np.zeros(501),
                                               electron_mass_kg=mass)
                a = 1 + b @ b
                z = (a+math.sqrt(a**2-4*bx*bx))/2
                y = bx*bx/z
                w = (1-y)/(z-y) if y != z else 1.
                v = np.zeros_like(t)
                mean = np.zeros(len(t)-1)
                for nu, weight in [(math.sqrt(z), w), (math.sqrt(y), 1-w)]:
                    v += 1.8*weight*(1-np.cos(t*nu))
                    mean += 1.8*weight*(1-np.sinc(h*nu/(2*math.pi))*np.cos(nu*(t[1:]-.5*h)))
                np.testing.assert_allclose(s.potential_v, v, rtol=0, atol=5.e-12)
                np.testing.assert_allclose(s.mean_potential_v, mean, rtol=0, atol=5.e-12)
                np.testing.assert_allclose(s.normal_stress_v, 1.8)
                if by == 0.:
                    np.testing.assert_array_equal(s.magnetic_v, 0.)

    def test_dimensional_momentum_equation(self):
        n = np.array([.36, .8, -.48])
        wind = np.array([-3., 1., 4.])*1.e5
        field = np.array([.4, -.1, .5])*1.e-6
        rho = 8.e6*QE
        flux = rho*np.array([[1., -.6, .4], [1.2, 1., .8], [1., 0., -.3], [-.5, 0., .2]])
        e = np.array([0., .2, -.1, .7, .4])
        dt = 4.e-6
        s = reconstruct_column_voltage(n, wind, field, 8.e6, dt, flux, e)
        np.testing.assert_allclose(s.integrated_current_a_m @ n, -EPS0*np.diff(s.potential_v)/dt,
                                   atol=2.e-19, rtol=1.e-13)
        # Integrate in dimensional time, with the excess integrated number
        # flux multiplied by e/eps0 (units of V/s) and a voltage accumulator.
        state = np.zeros(8)
        self.assertEqual(s.potential_v[0], 0.)
        for k, pressure in enumerate(flux):
            state[4:] = 0.
            stress = pressure - EPS0*.5*np.mean(e[k:k+2]**2)*n
            drift = np.mean(e[k:k+2])*wind

            def ode(time, x):
                rate = (stress - rho*n*x[0])/EPS0 + np.cross(field, x[1:4]-drift)
                return np.r_[n @ x[1:4], (QE/ME)*rate, x[:4]/dt]

            start = state[1:4].copy()
            state = solve_ivp(ode, [0., dt], state, method="DOP853", rtol=1.e-12, atol=1.e-14).y[:, -1]
            self.assertAlmostEqual(s.potential_v[k+1], state[0], places=11)
            self.assertAlmostEqual(s.mean_potential_v[k], state[4], places=11)
            np.testing.assert_allclose(s.integrated_current_a_m[k], -EPS0*state[5:], atol=2.e-18, rtol=5.e-12)
            self.assertAlmostEqual(s.normal_stress_v[k], n @ stress/rho, places=12)
            inertia = -n @ (state[1:4]-start)*EPS0*ME/(rho*QE*dt)
            self.assertAlmostEqual(s.inertia_v[k], inertia, places=11)
            self.assertAlmostEqual(s.magnetic_v[k], state[4]-inertia-n @ stress/rho, places=11)

    def test_transverse_rotation_and_short_steps(self):
        rng = np.random.default_rng(21)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        self.assertAlmostEqual(np.linalg.det(q), 1.)
        n = np.array([0., 0., 1.])
        u = np.array([.8, .2, -.1])*1.e6
        b = np.array([2., -.7, 1.1])*1.e-8
        flux = 1.e-11*rng.normal(size=(121, 3))
        e = np.r_[0., rng.normal(size=121)]
        for dt in [3.e-10, 8.e-6]:
            a = reconstruct_column_voltage(n, u, b, 9.e6, dt, flux, e)
            r = reconstruct_column_voltage(q @ n, q @ u, q @ b, 9.e6, dt, flux @ q.T, e)
            np.testing.assert_allclose(a.integrated_current_a_m @ q.T, r.integrated_current_a_m, atol=3.e-16)
            for key in ("potential_v", "mean_potential_v", "normal_stress_v", "magnetic_v"):
                np.testing.assert_allclose(getattr(a, key), getattr(r, key), atol=2.e-11, rtol=2.e-11)
        short = reconstruct_column_voltage(n, u, [0.]*3, 9.e6, 1.e-14, [n*9.e6*QE], [0., 0.])
        h2 = 1.e-28*9.e6*QE**2/(EPS0*ME)
        self.assertAlmostEqual(short.potential_v[1]/h2, .5, places=12)
        self.assertAlmostEqual(short.mean_potential_v[0]/h2, 1./6, places=12)

    def test_bad_history(self):
        args = [[1., 0., 0.], [0.]*3, [0.]*3, 3.e6, 1.e-5, [[0.]*3], [0., 0.]]
        for k, value in ((0, [0., 0., .8]), (1, [0., np.inf, 0.]), (2, [0., 1.]),
                         (3, 0.), (4, -1.), (5, []), (5, np.ones((3, 1))),
                         (5, [[0., np.nan, 0.]]), (6, [0.]), (6, [1., 0.]), (6, [0., np.nan])):
            with self.assertRaises(ValueError):
                reconstruct_column_voltage(*(args[:k] + [value] + args[k+1:]))
        with self.assertRaises(ValueError):
            reconstruct_column_voltage(*args, electron_mass_kg=0.)
