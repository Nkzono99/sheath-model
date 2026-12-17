"""Independent velocity and finite-volume checks for the directional closure."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.integrate import quad

from sheath_model import FieldLineWind, solve_arrival_wake, wake_continuity_flux, wake_ion_fans
from sheath_model._constants import QE


WIND = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)
VTE = np.sqrt(QE * WIND.electron_temperature_ev / WIND.electron_mass_kg)


def integrate_branches(x, y, psi, axis, moment=0, left=-np.inf, right=np.inf, *, speeds=None):
    """Integrate in laboratory velocity, using the energy at the reservoir."""
    c = WIND.speed_mps / VTE
    # Tangency means y - x*a = sqrt(1+a*a). Use the direct quadratic root.
    if x == 1:
        d, b = c * max(0., (1-y*y)/(2*y)), np.inf
    else:
        z = np.sqrt(x*x+y*y-1)
        d = max(0., c*(z-x*y)/(x*x-1))
        b = c*(z+x*y)/(x*x-1)
    turn = np.sqrt(2 * max(0., psi-axis)) - d

    def branch(vmin, vmax, speed):
        lo, hi = max(left, vmin), min(right, vmax)
        if lo >= hi:
            return 0.

        def integrand(v):
            upstream = abs(speed) + np.sqrt((v-speed)**2 - 2*min(psi, 0.))
            return v**moment * np.exp(max(psi, 0.) - .5*upstream**2) / np.sqrt(2*np.pi)
        return quad(integrand, lo, hi, epsabs=1.e-30, epsrel=1.e-10)[0]

    if speeds is None:
        return np.array([branch(-np.inf, -d, -d), branch(-d, turn, -d), branch(max(b, turn), np.inf, b)])
    near, far = speeds
    p = np.sqrt(2*max(0., psi-axis))
    return np.array([branch(-np.inf, -d, -near), branch(d-2*near, p-near, -near),
                     branch(max(b, far+p, far+d-near), np.inf, far)])


class ArrivalTests(unittest.TestCase):
    def test_potential_weighted_speeds_and_flux(self):
        faces = 2.*np.linspace(0., 1., 401)**1.15
        edges = np.array([-6., -2., -.3, 0., .16, 1.5, 6.])
        for x in (1., 1.05, 1.25, 2., 3., 4.):
            r = solve_arrival_wake(WIND, x, faces, velocity_edges_mps=edges*VTE, potential_weighted=True)
            psi = r.potential_v/12
            y = faces[1:]
            a = (1-y*y)/(np.sqrt(x*x-1+y*y)+x*y)
            speed = np.clip(WIND.speed_mps*a/VTE, 0., 40.)
            drop = np.maximum(0., np.diff(np.r_[np.minimum(0., psi), 0.]))

            def mean(i):
                if drop[i:].sum() == 0.:
                    return 0.
                return np.average(speed[i:], weights=drop[i:])

            for i in (28, 56, 110, 191, 310):
                args = x, (faces[i]+faces[i+1])/2, psi[i], psi[0]
                speeds = mean(i), mean(0)

                def integrate(*args2, **kw):
                    return integrate_branches(*args, *args2, speeds=speeds, **kw)*WIND.density_m3

                direct, reflected, opposite = integrate()
                n = direct+reflected+opposite
                v = integrate(1).sum()/n
                self.assertGreater(n, 0.)
                np.testing.assert_allclose(
                    [r.electron_density_m3[i]/n, r.reflected_electron_m3[i]/n, r.opposite_electron_m3[i]/n,
                     r.inward_electron_m3[i]/n, r.electron_flux_m2_s[i]/(VTE*n), r.electron_temperature_ev[i]],
                    [1., reflected/n, opposite/n, integrate(right=0.).sum()/n, v,
                     12*(integrate(2).sum()/n-v*v)], atol=3.e-8, rtol=2.e-8)
                bins = [integrate(left=l, right=h).sum() for l, h in zip(edges, edges[1:])]
                np.testing.assert_allclose(r.electron_bins_m3[i]/n, np.array(bins)/n, atol=1.e-8)

    def test_weighted_poisson_and_grid_refinement(self):
        for x in (1., 1.01, 1.05, 1.5, 3., 4.):
            faces = np.linspace(0., 2., 801)
            r = solve_arrival_wake(WIND, x, faces, potential_weighted=True)
            a = solve_arrival_wake(WIND, x, faces, ion_density_m3=r.ion_density_m3,
                                   potential_weighted=True, quadrature_order=80)
            b = solve_arrival_wake(WIND, x, np.linspace(0., 2., 1601), potential_weighted=True)
            self.assertAlmostEqual(r.potential_v[:40].mean(), b.potential_v[:80].mean(), delta=.08)
            np.testing.assert_allclose(r.potential_v, a.potential_v, atol=2.e-6)
            h = np.diff(faces)*WIND.radius_m
            field = np.r_[0., -2*np.diff(r.potential_v)/(h[:-1]+h[1:]), 2*r.potential_v[-1]/h[-1]]
            charge = r.ion_density_m3-r.electron_density_m3
            self.assertLess(max(abs(8.8541878128e-12*np.diff(field)/h/QE-charge))/WIND.density_m3, 1.e-9)
            self.assertEqual(r.opposite_electron_m3.any(), x > 1)

    def test_velocity_support_moments_and_spectral_windows(self):
        faces = np.linspace(0., 2., 401)
        edges = np.array([-4., -2., -.3, 0., .16, 1.5, 4.])
        for x in (1., 1.1, 2., 4.):
            r = solve_arrival_wake(WIND, x, faces, velocity_edges_mps=edges*VTE)
            self.assertEqual(r.electron_bins_m3.shape, (400, len(edges)-1))
            for i in (19, 53, 130, 190, 330):
                y = (faces[i] + faces[i+1]) / 2
                args = x, y, r.potential_v[i]/12, r.potential_v[0]/12
                a, b, h = integrate_branches(*args) * WIND.density_m3
                n = a+b+h
                flux = integrate_branches(*args, 1).sum() * WIND.density_m3
                variance = integrate_branches(*args, 2).sum() * WIND.density_m3 / n - (flux/n)**2
                inward = integrate_branches(*args, right=0.).sum() * WIND.density_m3
                np.testing.assert_allclose(
                    [r.electron_density_m3[i], r.reflected_electron_m3[i], r.opposite_electron_m3[i],
                     r.inward_electron_m3[i], r.electron_flux_m2_s[i]/VTE, r.electron_temperature_ev[i]],
                    [n, b, h, inward, flux, 12*variance], atol=2.e-9*n, rtol=2.e-8)
                bins = [integrate_branches(*args, left=l, right=u).sum() for l, u in zip(edges, edges[1:])]
                np.testing.assert_allclose(r.electron_bins_m3[i]/n, np.array(bins)*WIND.density_m3/n, atol=1.e-8)

    def test_opposite_access_and_empty_cells(self):
        faces = np.linspace(0., 2., 801)
        edges = np.array([-24., 0., 24.]) * VTE
        for x in (1., 1.05, 1.5, 2., 4.):
            r = solve_arrival_wake(WIND, x, faces, velocity_edges_mps=edges)
            self.assertEqual(r.opposite_electron_m3.any(), x > 1)
            self.assertLess(r.iterations, 25)
            np.testing.assert_allclose(r.electron_bins_m3.sum(1), r.electron_density_m3, rtol=2.e-9, atol=1.e-25)
            np.testing.assert_allclose(r.electron_bins_m3[:, 0], r.inward_electron_m3, rtol=2.e-9, atol=1.e-25)
            np.testing.assert_array_equal(np.isnan(r.electron_temperature_ev), r.electron_density_m3 == 0)
            if x == 1.:
                self.assertGreater(r.reflected_electron_m3.max(), 0.)
                self.assertEqual(r.electron_density_m3[0], 0.)
                self.assertLess(r.electron_flux_m2_s[39], 0.)
                self.assertEqual(r.electron_bins_m3[39, 1], 0.)
            else:
                self.assertGreater(r.opposite_electron_m3[0], 0.)

    def test_poisson_and_prescribed_cold_fans(self):
        faces = 2*np.linspace(0., 1., 517)**1.25
        h = np.diff(faces) * WIND.radius_m
        y = (faces[1:]+faces[:-1])/2
        for x in (1.005, 1.25, 1.5, 2., 4.):
            fans = wake_ion_fans(WIND, x, y)
            a, b = fans.plus_density_m3, fans.minus_density_m3
            r = solve_arrival_wake(WIND, x, faces)
            p = solve_arrival_wake(WIND, x, faces, ion_density_m3=a+b, quadrature_order=80)
            self.assertEqual(r.electron_bins_m3.shape, (len(y), 0))
            np.testing.assert_allclose(r.ion_density_m3, a+b, atol=1.e-18)
            np.testing.assert_allclose(p.potential_v, r.potential_v, atol=1.e-6)
            field = np.r_[0., -2*np.diff(r.potential_v)/(h[:-1]+h[1:]), 2*r.potential_v[-1]/h[-1]]
            residual = 8.8541878128e-12*np.diff(field)/h/QE - a - b + r.electron_density_m3
            self.assertLess(max(abs(residual))/WIND.density_m3, 1.e-9)
            self.assertLess(r.gauss_error, 1.e-9)

    def test_exact_column_balance(self):
        x = np.array([1., 1.25, 2., 3.1])
        f = np.array([0., .02, .1, .7, 1.5, 2.])
        mid = .5*(f[1:]+f[:-1])
        # n = n0 (1 + X**2 Y) has exact interval mean flux -U n0 (X1+X2) Y**2 / 2.
        n = WIND.density_m3*(1+x[:, None]**2*mid)
        flux = wake_continuity_flux(WIND.speed_mps, x, f, np.asfortranarray(n))
        expected = -.5*WIND.speed_mps*WIND.density_m3*(x[1:]+x[:-1])[:, None]*f**2
        np.testing.assert_allclose(flux, expected, rtol=1.e-12)
        np.testing.assert_array_equal(flux[:, 0], 0.)
        # The sign and normalization also apply to arbitrary non-monotone changes.
        n[2] = n[0]
        flux = wake_continuity_flux(WIND.speed_mps, x, f, n)
        recovery = -np.diff(flux, axis=1)*np.diff(x)[:, None]/np.diff(f)/WIND.speed_mps
        np.testing.assert_allclose(recovery, np.diff(n, axis=0))
        for args in ((0., x, f, n), (1., x[::-1], f, n), (1., x, f+.1, n),
                     (1., x, f, n.T), (1., x, f, -n), (1., x, f, n*np.nan)):
            with self.assertRaises(ValueError):
                wake_continuity_flux(*args)

    def test_reject_invalid_inputs(self):
        for x in (.99, np.nan, np.inf):
            with self.assertRaises(ValueError):
                solve_arrival_wake(WIND, x, [0, 1, 2])
        for faces in ([], [0., 1.], [.01, .2, 1.], [0, 1, 1], [0, np.nan, 1], [[0., 1., 2.]]):
            with self.assertRaises(ValueError):
                solve_arrival_wake(WIND, 1., faces)
        for kw in (dict(ion_density_m3=[1]), dict(ion_density_m3=[-1, 1]), dict(ion_density_m3=[1, np.nan]),
                   dict(velocity_edges_mps=[]), dict(velocity_edges_mps=[0, 0]), dict(velocity_edges_mps=[0, np.inf]),
                   dict(quadrature_order=4), dict(quadrature_order=5000)):
            with self.assertRaises(ValueError):
                solve_arrival_wake(WIND, 2., [0, 1, 2], **kw)
        with self.assertRaises(ValueError):
            solve_arrival_wake(replace(WIND, speed_mps=1.), 1., [0, 1, 2])
