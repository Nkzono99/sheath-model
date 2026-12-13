"""Exterior matching and independent piecewise solutions of Laplace's equation."""
import unittest

import numpy as np

from sheath_model import planar_charge_mode, spherical_charge_mode
from sheath_model._constants import EPS0


def boundary_system(z, charge, er, mode, radius=None):
    # Two harmonic functions on each open interval. Impose continuity
    # and the free-charge jump in D. Only one coefficient at either end.
    n = len(z)
    a = np.zeros((2*n, 2*n+2))
    samples = np.zeros_like(a)

    def basis(x, j):
        if radius is None:
            k = mode
            u = np.exp(k*(x-z[j]))
            return np.array([[u, 1/u], [-k*u, k/u]])
        r = radius + x
        ratio = r/(radius + z[j])
        u, v = ratio**mode, ratio**(-mode-1)
        return np.array([[u, v], [-mode*u/r, (mode+1)*v/r]])

    for i, x in enumerate(z):
        left = basis(x, max(i-1, 0))
        right = basis(x, i)
        if i == 0:
            left[1] *= er
        row = slice(2*i, 2*i+2)
        a[row, 2*i:2*i+2] -= left
        samples[row, 2*i+2:2*i+4] = right
        a[row] += samples[row]
    b = np.zeros(2*n)
    b[1::2] = charge/EPS0
    if radius is not None:
        b[1::2] *= (radius/(radius+z))**2
    # Omit the singular solution in the interior and the growing one
    # in the exterior. Reorder components so the outside term decays.
    keep = np.delete(np.arange(2*n+2), [1, 2*n])
    return (samples[:, keep] @ np.linalg.solve(a[:, keep], b)).reshape(n, 2).T


class TestModes(unittest.TestCase):
    def test_planar_mean(self):
        z = [0., .5, 1.5, 3., 4.]
        q = EPS0*np.array([3., 0., -4., 1., 0.])
        a = planar_charge_mode(0., 3., z, q)
        np.testing.assert_allclose(a.potential_v, [3., 1.5, -1.5, 0., 0.])
        np.testing.assert_allclose(a.normal_field_v_m, [3., 3., -1., 0., 0.])
        np.testing.assert_allclose(a.exterior_charge_c_m2, -a.normal_field_v_m*EPS0)
        with self.assertRaisesRegex(ValueError, "bounded exterior"):
            planar_charge_mode(0., 3., z, q + EPS0*1.e-9)

    def test_independent_jumps_and_matching(self):
        z = np.array([0., .01, .5, 1.75, 1.88, 3., 4.])
        q = EPS0*np.array([.36, .17, 0., -.55, .062, -.15, 0.])
        for radius, order in ((None, .7), (None, .011), (1.9, 0), (1.9, 1), (1.9, 8)):
            for er in (1., 3.75, 30.):
                expected = boundary_system(z, q, er, order, radius)
                if radius is None:
                    out = planar_charge_mode(order, er, z, q)
                    k = order
                    outer = np.array([q[i+1:] @ np.exp(-order*(z[i+1:]-x)) for i, x in enumerate(z)])
                else:
                    out = spherical_charge_mode(radius, order, er, z, q)
                    r = radius+z
                    k = (order+1)/r
                    outer = (radius/r)**2 * [q[i+1:] @ ((x/r[i+1:])**(order+1)) for i, x in enumerate(r)]
                np.testing.assert_allclose(out.potential_v, expected[0], rtol=3.e-12, atol=2.e-13)
                np.testing.assert_allclose(out.normal_field_v_m, expected[1], rtol=3.e-12, atol=2.e-13)
                np.testing.assert_allclose(out.exterior_charge_c_m2, outer, atol=0., rtol=1.e-13)
                load = k*out.potential_v - out.normal_field_v_m
                np.testing.assert_allclose(load, outer/EPS0, atol=2.e-15)

    def test_net_charge_and_distant_field(self):
        r = 1737400.
        z = np.array([0., 2., 10000., r, 1.e6*r])
        sigma = EPS0*5/r
        out = spherical_charge_mode(r, 0, 3., z, [sigma, 0., 0., 0., 0.])
        np.testing.assert_allclose(out.potential_v, 5*r/(r+z), rtol=1.e-14)
        np.testing.assert_allclose(out.normal_field_v_m, 5*r/(r+z)**2, rtol=1.e-14)
        self.assertTrue(np.all(out.exterior_charge_c_m2 == 0))
        self.assertAlmostEqual(planar_charge_mode(2., 4., [0.], [EPS0]).potential_v[0], .1)

    def test_planar_limit(self):
        z = [0., .02, 1., 12.]
        q = EPS0*np.array([.7, -.1, -.5, .1])
        a = planar_charge_mode(.2, 3., z, q)
        b = spherical_charge_mode(1.e9, 200000000, 3., z, q)
        np.testing.assert_allclose(a.potential_v, b.potential_v, atol=1.e-8)
        np.testing.assert_allclose(a.normal_field_v_m, b.normal_field_v_m, atol=1.e-8)

    def test_close_and_distant_sheets(self):
        # The constant term cancels before multiplication by 1/k or R.
        # A long but finite transverse wavelength has a different
        # voltage reference from the exactly uniform planar solution.
        q = EPS0*np.array([1., -1.])
        z = [0., 1.]
        out = planar_charge_mode(1.e-19, 3., z, q)
        np.testing.assert_allclose(out.potential_v, [.25, -.75], atol=2.e-15)
        sphere = spherical_charge_mode(1.e19, 0, 3., z, q)
        np.testing.assert_allclose(sphere.potential_v, [1., 0.], atol=2.e-15)
        far = planar_charge_mode(1000., 3., z, q)
        np.testing.assert_allclose(far.potential_v, [.00025, -.0005], atol=2.e-15)

    def test_input(self):
        for z, q in (([], []), ([1.], [0.]), ([0., 0.], [1., -1.]), ([0.], [1., -1.]),
                     ([0., np.inf], [1., -1.]), ([0.], [np.nan]), ([0.], np.array([1.j]))):
            with self.assertRaises(ValueError):
                planar_charge_mode(1., 1., z, q)
        for k, er in ((-1., 1.), (0., 0.), (1., np.inf), (np.nan, 2.)):
            with self.assertRaises(ValueError):
                planar_charge_mode(k, er, [0.], [0.])
        for r, ell in ((1., -1), (0., 1), (np.inf, 0), (1., 1.2)):
            with self.assertRaises((ValueError, TypeError)):
                spherical_charge_mode(r, ell, 1., [0.], [0.])
