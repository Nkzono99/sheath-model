"""Independent integral, symmetry and conservation checks of the wake models."""

import unittest

import numpy as np
from scipy.integrate import quad

from sheath_model import FieldLineWind, solve_kinetic_line, solve_wake_response, wake_ion_fans
from sheath_model._constants import QE


W = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)
GRID = dict(first_height_r=.025, growth=1.12, extent_r=26., half_bins=48)


class WakeTests(unittest.TestCase):
    def test_density_from_energy_integrals(self):
        faces = np.linspace(0., 2., 401)**1.3
        ions = W.density_m3 * np.minimum(1., (faces[1:]/1.5)**6)
        for kappa, cutoff in [(0., 0.), (4.5, 0.), (0., 15.)]:
            s = solve_wake_response(W, faces, ions, electron_kappa=kappa, cutoff_ev=cutoff*12)
            u = s.potential_v/12
            self.assertLess(u[0], -1)
            self.assertTrue(np.all(np.diff(u) >= -1.e-10))

            def integral(psi):
                def phase(v):
                    energy = v*v/2 - psi
                    if kappa:
                        return (1 + energy/(kappa - 1.5))**(-kappa)
                    return np.exp(-energy) - (np.exp(-cutoff) if cutoff else 0.)
                end = np.sqrt(2*max(0., psi+cutoff)) if cutoff else np.inf
                return quad(phase, 0., end, epsabs=1.e-16)[0]

            ids = [0, 21, 70, 180, 300]
            expected = np.array([integral(u[i]) for i in ids])/integral(0.)
            np.testing.assert_allclose(s.electron_density_m3[ids]/W.density_m3, expected, atol=1.e-14, rtol=1.e-7)
            h = np.diff(faces)*W.radius_m
            field = np.r_[0., -np.diff(s.potential_v)*2/(h[:-1]+h[1:]), 2*s.potential_v[-1]/h[-1]]
            gauss = 8.8541878128e-12*np.diff(field)/h/QE - ions + s.electron_density_m3
            self.assertLess(max(abs(gauss))/W.density_m3, 1.e-9)

    def test_oblique_fans_and_two_boundaries(self):
        faces = np.linspace(-4., 4., 801)
        y = (faces[1:]+faces[:-1])/2
        up = wake_ion_fans(W, 2., y, tilt_rad=.25)
        down = wake_ion_fans(W, 2., y, tilt_rad=-.25)
        a, b = up.plus_density_m3, up.minus_density_m3
        c, d = down.plus_density_m3, down.minus_density_m3
        np.testing.assert_allclose(a, d[::-1])
        np.testing.assert_allclose(b, c[::-1])
        np.testing.assert_allclose(up.plus_flux_m2_s, -down.minus_flux_m2_s[::-1])
        np.testing.assert_allclose(up.minus_flux_m2_s, -down.plus_flux_m2_s[::-1])
        np.testing.assert_allclose(up.plus_flux_m2_s[-1], W.density_m3*W.speed_mps*np.sin(.25))
        np.testing.assert_allclose(up.minus_flux_m2_s[0], W.density_m3*W.speed_mps*np.sin(.25))
        self.assertGreater(y[np.argmin(a+b)], 0)
        p = solve_wake_response(W, faces, a+b, symmetric=False)
        q = solve_wake_response(W, faces, c+d, symmetric=False)
        np.testing.assert_allclose(p.potential_v, q.potential_v[::-1], atol=1.e-9)
        axis = wake_ion_fans(W, 2., [0.])
        left, right = axis.plus_density_m3, axis.minus_density_m3
        mach = W.speed_mps/np.sqrt(QE*12/W.ion_mass_kg)
        np.testing.assert_allclose(left+right, 2*W.density_m3*np.exp(-1-mach/np.sqrt(3)))
        np.testing.assert_allclose(axis.plus_flux_m2_s, -axis.minus_flux_m2_s)
        np.testing.assert_allclose(axis.plus_flux_m2_s/left, -W.speed_mps*(1/mach+1/np.sqrt(3)))

    def test_each_fan_satisfies_continuity_with_the_perpendicular_speed(self):
        # Compare the analytic particle flux at both faces with the changing
        # integrated number between them, independent of the Riemann invariant.
        s, weights = np.polynomial.legendre.leggauss(40)
        lo, hi = -.08, .14
        y = lo+.5*(s+1.)*(hi-lo)
        for tilt in (0., .18, -.22):
            for x in (1.6, 2., 4.):
                delta = 1.e-5
                before = wake_ion_fans(W, x-delta, y, tilt_rad=tilt)
                after = wake_ion_fans(W, x+delta, y, tilt_rad=tilt)
                face = wake_ion_fans(W, x, [lo, hi], tilt_rad=tilt)
                for side in ("plus", "minus"):
                    key = side+"_density_m3"
                    change = weights @ (getattr(after, key)-getattr(before, key))
                    inflow = W.speed_mps*np.cos(tilt)*(hi-lo)*change/(4*delta)
                    flux = getattr(face, side+"_flux_m2_s")
                    np.testing.assert_allclose(inflow, flux[0]-flux[1], rtol=5.e-8)

    def test_fan_at_a_vanishing_density(self):
        p = wake_ion_fans(W, np.nextafter(1., 2.), [-.1, 0., .1])
        for val in vars(p).values():
            self.assertTrue(np.isfinite(val).all())
        self.assertEqual(p.minus_flux_m2_s[-1], 0.)
        self.assertEqual(p.plus_flux_m2_s[0], 0.)
        self.assertGreater(p.minus_flux_m2_s[0], 0.)
        self.assertLess(p.plus_flux_m2_s[-1], 0.)

    def test_kinetic_moments_and_tags(self):
        s = solve_kinetic_line(W, [-1., 0., 1., 2., 4.], **GRID, sonic_estimate=False,
                               electron_kappa=6., ion_temperature_ev=6., electron_limit_thermal=12.)
        self.assertLess(max(s.max_current_error, s.max_inventory_error, s.max_gauss_error), 1.e-9)
        self.assertTrue(0 < s.corrected_column < s.crossing_column)
        self.assertFalse(s.photo_bins_m3.any())
        self.assertFalse(s.opposite_density_m3[:3].any())
        self.assertGreater(s.opposite_density_m3[-1, 0], 0)
        self.assertTrue(np.isnan(s.trapped_electron_m3[:3]).all())
        np.testing.assert_allclose(s.ion_bins_m3 @ s.ion_velocity_mps, s.ion_flux_m2_s, atol=.01)
        np.testing.assert_allclose(s.ion_temperature_ev[0], 6., atol=1.e-4)
        np.testing.assert_allclose(s.electron_temperature_ev[0], 12., atol=.001)
        e = s.wind_bins_m3 + s.photo_bins_m3
        n = e.sum(axis=-1)
        np.testing.assert_allclose(n, s.electron_density_m3, atol=1.e-7)
        good = n > 1.e-6
        v = s.electron_velocity_mps
        t = ((e[good] @ (v*v))/n[good] - ((e[good] @ v)/n[good])**2)*W.electron_mass_kg/QE
        np.testing.assert_allclose(s.electron_temperature_ev[good], t, atol=1.e-7)
        phi = s.potential_v[-1]
        delta = (phi[1:]+phi[:-1])/2 - np.minimum.accumulate(phi[:0:-1])[::-1]
        bound = .5*W.electron_mass_kg*v**2/QE < delta[:, None]
        np.testing.assert_allclose(s.trapped_electron_m3[-1], (e[-1]*bound).sum(axis=-1))

    def test_overflow_reports_species_and_position(self):
        # The initial temperature is resolved, but the accelerated tail is not.
        pattern = r"Velocity grid overflow at X=\s*-0\.\d+ wind=.+ photo=.+ ions=.+"
        with self.assertRaisesRegex(ArithmeticError, pattern):
            solve_kinetic_line(W, [.5], first_height_r=.025, growth=1.12, extent_r=26.,
                               half_bins=32, electron_limit_thermal=3.25)

    def test_rejected_inputs(self):
        for x in ([], [-2.], [1., 1.], [np.nan], [[0.]]):
            with self.assertRaises(ValueError):
                solve_kinetic_line(W, x)
        for kw in (dict(ion_temperature_ev=1.), dict(correction_scale=0.), dict(electron_kappa=1.5),
                   dict(half_bins=0), dict(electron_limit_thermal=1.)):
            with self.assertRaises(ValueError):
                solve_kinetic_line(W, [-1.], **kw)
        for kw in (dict(electron_kappa=1.), dict(cutoff_ev=-1.), dict(cutoff_ev=100., electron_kappa=3.)):
            with self.assertRaises(ValueError):
                solve_wake_response(W, [0., 1., 2.], [0., 4.], **kw)
        with self.assertRaises(ValueError):
            wake_ion_fans(W, 1., [0.])
        with self.assertRaises(ValueError):
            wake_ion_fans(W, 2., [0.], tilt_rad=np.pi/2)
