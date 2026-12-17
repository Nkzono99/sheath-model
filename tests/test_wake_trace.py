"""Trajectory geometry, energy and time interpolation of incoming electrons."""

import unittest

import numpy as np

from sheath_model import FieldLineWind, trace_wake_electrons
from sheath_model._constants import QE


W = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)
VTE = np.sqrt(QE*W.electron_temperature_ev / W.electron_mass_kg)


def geometry(last):
    x = np.array([-1., -.3, .1, .9, last])
    grid = np.sqrt(np.maximum(1-x*x, 0.))[:, None] + [0., .01, .1, 3., 5., 8.]
    return x, grid


class TraceTests(unittest.TestCase):
    def test_tangent_cones_and_mirror(self):
        for last in (1., 1.01, 2., 4.):
            x, grid = geometry(last)
            y = np.array([.075, .2, .9, 1.1])
            z = np.sqrt(last**2 - 1 + y*y)
            upper = W.speed_mps*(y*y-1)/(z + last*y)
            lower = W.speed_mps*(z+last*y)/(last**2-1) if last > 1 else np.full_like(y, np.inf)
            boundaries = np.r_[upper, lower[np.isfinite(lower)]]
            v = np.sort(np.r_[boundaries-1., boundaries+1., 0.])
            zero = np.zeros_like(grid)
            r = trace_wake_electrons(W, x, grid, zero, y, v, max_step_r=10.)
            mirror = trace_wake_electrons(W, x, grid, zero, -y, -v, max_step_r=.05)
            origin = (v < upper[:, None]).astype(int) - (v > lower[:, None]).astype(int)
            np.testing.assert_array_equal(r.origin, origin)
            np.testing.assert_array_equal(mirror.origin, -origin)
            np.testing.assert_allclose(r.upstream_velocity_mps, (origin != 0)*v)
            f = W.density_m3*np.exp(-.5*(v/VTE)**2)/np.sqrt(2*np.pi)/VTE
            np.testing.assert_allclose(r.phase_density_s_m4, f*(origin != 0))
            np.testing.assert_allclose(mirror.phase_density_s_m4, r.phase_density_s_m4)

    def test_uniform_acceleration_and_linear_time_dependence(self):
        x, grid = geometry(1.4)
        a = .002*(x+3.)
        field = -a[:, None]*np.ones_like(grid)*W.electron_temperature_ev / W.radius_m
        v = np.array([-.01, 0., .01])*VTE
        r = trace_wake_electrons(W, x, grid, field, [5.], v, max_step_r=.015)
        np.testing.assert_array_equal(r.origin, np.ones((1, len(v))))
        duration = (x[-1]-x[0])*VTE/W.speed_mps
        expected = v - duration*(a[0]+a[-1])*.5*VTE
        np.testing.assert_allclose(r.upstream_velocity_mps[0], expected, rtol=1.e-12)

    def test_harmonic_orbit_second_order(self):
        x, grid = geometry(1.2)
        omega = .09
        field = omega**2 * grid * W.electron_temperature_ev/W.radius_m
        exact = 4*omega*np.sin(omega*(x[-1]-x[0])*VTE/W.speed_mps)
        errors = []
        for step in (.04, .02, .01):
            r = trace_wake_electrons(W, x, grid, field, [4., -4.], [0.], max_step_r=step)
            np.testing.assert_array_equal(r.origin[:, 0], [1, -1])
            np.testing.assert_allclose(r.upstream_velocity_mps[1], -r.upstream_velocity_mps[0])
            errors.append(abs(exact-r.upstream_velocity_mps[0, 0]/VTE))
        self.assertLess(errors[-1], 1.e-7)
        np.testing.assert_allclose(np.array(errors[1:])/errors[:-1], .25, atol=.01)

    def test_invalid_histories(self):
        x, y = geometry(1.)
        e = np.zeros_like(y)
        for a, b, f in ((x[1:], y[1:], e[1:]), (x, y, e[:, :-1]), (x, y+1., e),
                        (x, y[:, ::-1], e), (x, y, e+np.nan), (x[::-1], y, e)):
            with self.assertRaises(ValueError):
                trace_wake_electrons(W, a, b, f, [0.], [0.])
        for sample, velocity, step in (([9.], [0.], .1), ([.1], [], .1), ([.1], [1.], 0.), ([0.], [np.nan], .1)):
            with self.assertRaises(ValueError):
                trace_wake_electrons(W, x, y, e, sample, velocity, max_step_r=step)
