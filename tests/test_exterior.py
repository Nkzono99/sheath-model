import copy
import gc
import math
import unittest
import weakref

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from sheath_model import PlanarExterior
from sheath_model._constants import ME, QE


N = [1., 0., 0.]
ZERO = np.zeros(3)


def field(z, t, phi, b=ZERO):
    # q/m = 1 in analytic checks.
    return PlanarExterior(N, ZERO, b, z, t, phi, electron_mass_kg=QE)


class TestExterior(unittest.TestCase):
    def test_two_slopes(self):
        p = field([1., 2., 4.5], [0., 10.], [[1., .625, -1.875]])
        r = p.trace_electron([1., 2., -1.], 3.)
        self.assertTrue(r.returned)
        self.assertFalse(r.reached_top)
        self.assertAlmostEqual(r.maximum_height_m, 2.125)
        self.assertAlmostEqual(r.flight_time_s, 11/3)
        np.testing.assert_allclose(r.displacement_m, [0., 22/3, -11/3], atol=1.e-13)
        np.testing.assert_allclose(r.velocity_mps, [-1., 2., -1.])
        self.assertAlmostEqual(r.field_work_ev, 0.)

    def test_time_of_launch_and_last_interval(self):
        z = [4., 8.]
        t = [1., 2., 6.]
        phi = np.array([[0., 0.], [0., -4.]])
        p = field(z, t, phi)
        # A gauge change between intervals does not give the electron an impulse.
        other = field(z, t, phi+np.array([[-7.], [17.]]))
        r = p.trace_electron(N, 1.5)
        self.assertTrue(r.returned)
        self.assertAlmostEqual(r.flight_time_s, 1.5+math.sqrt(2))
        self.assertAlmostEqual(r.maximum_height_m, 5.)
        self.assertAlmostEqual(r.velocity_mps[0], -math.sqrt(2))
        self.assertAlmostEqual(r.field_work_ev, .5)
        self.assertAlmostEqual(other.trace_electron(N, 1.5).field_work_ev, .5)
        self.assertAlmostEqual(p.trace_electron(N, 2.).flight_time_s, 2.)
        r = p.trace_electron(N, 1.5, end_time_s=3.25)
        self.assertFalse(r.returned or r.reached_top)
        self.assertAlmostEqual(r.flight_time_s, 1.75)
        self.assertAlmostEqual(r.maximum_height_m, 5.)
        self.assertAlmostEqual(r.velocity_mps[0], -.25)
        self.assertAlmostEqual(r.displacement_m[0], 1.-.25**2/2)

    def test_exterior_owns_strided_history(self):
        z = np.arange(5, dtype=np.float32)[::2]
        t = np.array([0., 1., 6.])
        phi = np.array([[0., 0., 0.], [0., -2., -4.]], order="F")
        p = field(z, t, phi)
        owner = weakref.ref(p._history)
        clone = copy.deepcopy(p)
        z[:] = t[:] = phi[:] = np.nan
        del p
        r = clone.trace_electron(np.array([1., 7., 0., 8., 0.])[::2], 0.)
        self.assertTrue(r.returned)
        self.assertAlmostEqual(r.flight_time_s, 2. + math.sqrt(3.))
        del clone
        gc.collect()
        self.assertIsNone(owner())
        np.testing.assert_allclose(r.velocity_mps, [-math.sqrt(3.), 0., 0.])

    def test_first_crossing_between_snapshots(self):
        # Same normal kinetic energy. Tangential velocity changes the
        # first return by half a turn. There is no electrostatic barrier.
        B = [0., 0., 1.]
        p = field([0., 4.], [0., 100.], [[0., 0.]], B)
        for vy in (-1., 1.):
            r = p.trace_electron([1., vy, -.3], 0.)
            self.assertTrue(r.returned)
            self.assertAlmostEqual(r.flight_time_s, (1.-vy/2)*math.pi)
            self.assertAlmostEqual(r.maximum_height_m, math.sqrt(2)-vy)
            np.testing.assert_allclose(r.velocity_mps, [-1., vy, -.3], atol=1.e-13)
            np.testing.assert_allclose(r.displacement_m, [0., 2., -.3*r.flight_time_s], atol=1.e-13)
            self.assertEqual(r.field_work_ev+r.convection_work_ev, 0.)
        p = field([0., .5], [0., 100.], [[0., 0.]], B)
        r = p.trace_electron(N, 0.)
        self.assertFalse(r.returned)
        self.assertTrue(r.reached_top)
        self.assertAlmostEqual(r.flight_time_s, math.pi/6)
        self.assertAlmostEqual(r.maximum_height_m, .5)

    def test_orbit_in_body_frame(self):
        # Independent integration, resolving jumps of the force with adaptive steps.
        z = np.array([2., 2.25, 2.5, 3., 5.])
        time = np.array([0., .6, 1.4, 4.3, 7.])
        phi = np.array([[1., .88, .8, .65, .05], [-.3, -.1, .05, .01, -.2],
                        [1., .8, .6, .2, -1.4], [0., 0., 0., 0., 0.]])
        b = np.array([.4, -.8, .6])
        u = np.array([-.3, .65, -.24])
        v = np.array([1.4, .5, -.7])
        theta = .1
        slope = np.diff(phi)/np.diff(z)

        def force(t, y):
            j = min(3, time.searchsorted(t, side="right")-1)
            i = max(0, min(3, z.searchsorted(z[0]+y[0], side="right")-1))
            a = -np.cross(y[3:]-u, b)
            a[0] += slope[j, i]
            return np.r_[y[3:], a]

        def back(t, y):
            return y[0]

        def apex(t, y):
            return y[3]

        back.terminal = True
        back.direction = -1
        sol = solve_ivp(force, (theta, time[-1]), np.r_[ZERO, v], method="DOP853",
                        events=(back, apex), rtol=1.e-11, atol=1.e-12, max_step=.04)
        self.assertEqual(sol.status, 1)
        rot = Rotation.from_rotvec([1., -.2, .4]).as_matrix()
        # Scale to SI with v0=1.e6 m/s and a unit length of 500 m.
        unit = 1.e6
        length = 500.
        second = length/unit
        voltage = ME*unit**2/QE
        p = PlanarExterior(rot@N, unit*(rot@u), (rot@b)*(ME/QE/second), length*z, second*time, voltage*phi)
        r = p.trace_electron(unit*(rot@v), theta*second)
        self.assertTrue(r.returned)
        self.assertAlmostEqual(r.flight_time_s/second+theta, sol.t[-1], delta=1.e-7)
        self.assertAlmostEqual(r.maximum_height_m/length, z[0]+sol.y_events[1][0, 0], delta=1.e-7)
        np.testing.assert_allclose(r.displacement_m/length, rot@sol.y[:3, -1], atol=1.e-7)
        np.testing.assert_allclose(r.velocity_mps/unit, rot@sol.y[3:, -1], atol=1.e-7)
        change = .5*voltage*((r.velocity_mps@r.velocity_mps)/unit**2-v@v)
        self.assertAlmostEqual(change, r.field_work_ev+r.convection_work_ev, delta=1.e-11)
        self.assertAlmostEqual(r.convection_work_ev/voltage, np.cross(u, b)@sol.y[:3, -1], delta=1.e-7)

    def test_subdivision_and_zero_field_limit(self):
        for n in (1, 31):
            z = np.linspace(10., 14., n+1)
            for bz in (0., 1.e-14, 1.e-5):
                p = field(z, np.linspace(0., 20., n+1), np.tile(.5*z, (n, 1)), [0., 0., bz])
                r = p.trace_electron([.5, 0., 0.], 0.)
                self.assertTrue(r.reached_top)
                self.assertAlmostEqual(r.flight_time_s, math.sqrt(17.)-1, delta=1.e-8)
                self.assertAlmostEqual(r.field_work_ev, 2., delta=1.e-11)

    def test_invalid_and_unresolved(self):
        for z, t, a in [([0., 0.], [0., 1.], [[0., 0.]]), ([-1., 0.], [0., 1.], [[0., 0.]]),
                        ([0., 1.], [0., 1.], [[0., math.nan]]), ([0., 1.], [1., 0.], [[0., 0.]]),
                        ([0., 1.], [0., 1., 2.], [[0., 0.]])]:
            with self.assertRaises(ValueError):
                field(z, t, a)
        p = field([0., .5, .8], [0., 2.], [[1., .5, 2.]])
        with self.assertRaises(ArithmeticError):
            p.trace_electron(N, 0.)
        for v, t, end in [(ZERO, 1., 2.), (N, -1., 2.), (N, 1., 1.), (N, 1., 3.)]:
            with self.assertRaises(ValueError):
                p.trace_electron(v, t, end_time_s=end)
