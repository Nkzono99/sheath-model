"""Independent projection and source checks for a moving pair of cold ion streams."""

import unittest

import numpy as np

from sheath_model import FieldLineWind, evolve_arrival_wake, solve_arrival_wake
from sheath_model._constants import QE


WIND = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)


def project(z, y, density, velocity, f):
    """Integrate in the initial coordinate, cutting at preimages of all faces."""
    sf = np.r_[-f[:0:-1], f]
    edges = np.union1d(z, np.interp(sf, y, z))
    dz = np.diff(edges)
    centres = .5*(edges[:-1]+edges[1:])
    j = np.searchsorted(sf, np.interp(centres, z, y))
    q = centres + np.array([[-1.], [1.]])*dz/np.sqrt(12.)
    w = np.interp(q, z, density)*dz/2
    mass = np.bincount(j, weights=w.sum(axis=0), minlength=len(sf)+1)
    flux = np.bincount(j, weights=(w*np.interp(q, z, velocity)).sum(axis=0), minlength=len(sf)+1)
    mid = len(f)
    h = np.diff(f)
    return (mass[mid:-1]/h, mass[mid-1:0:-1]/h, flux[mid:-1]/h, -flux[mid-1:0:-1]/h,
            mass[0]*WIND.radius_m)


class TestWakeEvolution(unittest.TestCase):
    def test_single_step(self):
        # Unequal cell widths. Some trajectories leave the opposite edge.
        f = np.linspace(0., 2., 101)
        f[1::2] -= .004
        dx = .032
        sub = 3
        x = [1., 1.+dx]
        r = evolve_arrival_wake(WIND, x, f, max_step_r=dx, subdivisions=sub)
        self.assertEqual(r.steps, 1)
        cs = np.sqrt(QE*WIND.electron_temperature_ev/WIND.ion_mass_kg)
        u = WIND.speed_mps
        z = np.interp(np.arange(301)/sub, np.arange(101), f)
        z[0] = z[1]/2
        v0 = np.minimum(u*(z-1./z)/2-cs, 0.)
        n = WIND.density_m3*np.exp(v0/cs)

        def transfer(q):
            # Equivalent conservative exchanges, assembled interface by interface.
            h = np.diff(f)
            flux = np.diff(q)/(2*(1/h[:-1]+1/h[1:]))
            return q + np.diff(np.r_[0., flux, 0.])/h

        def kick(j, y):
            # Force reconstructed independently from the potential in volts.
            c = .5*(f[1:]+f[:-1])
            phi = r.potential_v[j]
            raw = np.r_[0., -np.diff(phi)/np.diff(c), phi[-1]/(f[-1]-c[-1])]
            np.testing.assert_allclose(raw/WIND.radius_m, r.field_v_m[j], atol=1.e-15)
            ions = r.plus_density_m3[j] + r.minus_density_m3[j]
            np.testing.assert_allclose(transfer(ions), r.ion_source_m3[j], atol=1.e-18)
            np.testing.assert_allclose((ions*transfer(phi))@np.diff(f),
                                       (r.ion_source_m3[j]*phi)@np.diff(f), rtol=1.e-13)
            e = np.r_[0., -np.diff(transfer(phi))/np.diff(c), 0.]
            np.testing.assert_allclose(e/WIND.radius_m, r.ion_field_v_m[j], atol=1.e-15)
            # Test the projection with exactly the verified force. Forming
            # the transfer as flux differences changes roundoff at zero.
            sampled = np.interp(abs(y), f, r.ion_field_v_m[j])
            return np.sign(y)*sampled*WIND.radius_m*QE/WIND.ion_mass_kg*dx/(2*u)

        half = v0 + kick(0, z)
        final = z + half*dx/u
        v = half + kick(1, final)
        self.assertLess(final[0], -f[-1])
        for i, (y, vel) in enumerate([(z, v0), (final, v)]):
            values = project(z, y, n, vel, f)
            for name, expected in zip(("plus_density_m3", "minus_density_m3", "plus_flux_m2_s",
                                       "minus_flux_m2_s", "escaped_column_m2"), values):
                np.testing.assert_allclose(getattr(r, name)[i], expected, rtol=1.e-10, atol=1.e-17)

    def test_shared_potential_and_inventory(self):
        f = np.linspace(0., 2., 121)
        x = np.array([1., 1.25, 1.5, 2.])
        opts = dict(max_step_r=.0125, potential_weighted=True, quadrature_order=24)
        a = evolve_arrival_wake(WIND, x, f, **opts)
        b = evolve_arrival_wake(WIND, x[[0, -1]], f, **opts)
        self.assertEqual(a.steps, b.steps)
        self.assertEqual(a.steps, 80)
        self.assertIsNone(a.front_y_r)
        self.assertIsNone(a.front_velocity_mps)
        self.assertGreater(a.escaped_column_m2[-1], 0.)
        self.assertGreater(a.min_stretch, 0.)
        self.assertLess(a.max_gauss_error, 1.e-9)
        self.assertLess(a.max_mass_error, 1.e-12)
        self.assertTrue((a.minus_density_m3[0] == 0.).all())
        self.assertLess(a.plus_flux_m2_s[-1, 0], 0.)
        self.assertGreater(a.minus_flux_m2_s[-1, 0], 0.)
        self.assertTrue((a.inward_electron_m3 <= a.electron_density_m3*(1.+1.e-12)).all())
        total = a.plus_density_m3+a.minus_density_m3
        count = total@np.diff(f)*WIND.radius_m + a.escaped_column_m2
        np.testing.assert_allclose(count/count[0], 1., atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(a.potential_v[-1], b.potential_v[-1], atol=1.e-7)
        for j, xi in enumerate(x):
            n = np.pad(total[j], 1, mode="edge")
            np.testing.assert_allclose(a.ion_source_m3[j], .25*(n[:-2]+2*n[1:-1]+n[2:]), atol=1.e-19)
            cold = solve_arrival_wake(WIND, xi, f, ion_density_m3=a.ion_source_m3[j], potential_weighted=True,
                                      quadrature_order=24)
            for field in ("potential_v", "electron_density_m3", "electron_flux_m2_s", "inward_electron_m3"):
                np.testing.assert_allclose(getattr(a, field)[j], getattr(cold, field), atol=1.e-7,
                                           rtol=1.e-8, err_msg=field)

    def test_front_from_scales(self):
        # Independent check of the density scale from the slope of the
        # simple wave and of the support boundary in the transported sheet.
        cs = np.sqrt(QE*WIND.electron_temperature_ev/WIND.ion_mass_kg)
        mach = WIND.speed_mps/cs

        def density(y):
            return WIND.density_m3*np.exp(.5*mach*(y-1./y)-1.)

        f = np.linspace(0., 2., 161)
        previous = np.inf
        for ratio in (.5, 1., 2.):
            a = evolve_arrival_wake(WIND, [1., 1.125], f, front_debye_ratio=ratio, potential_weighted=True)
            y = a.front_y_r[0]
            self.assertLess(y, previous)
            previous = y
            eps = 1.e-6
            grad = (density(y+eps)-density(y-eps))/(2*eps*WIND.radius_m)
            debye = np.sqrt(8.8541878128e-12*WIND.electron_temperature_ev/(QE*density(y)))
            self.assertAlmostEqual(debye*grad/density(y), ratio, places=8)
            self.assertAlmostEqual(a.front_velocity_mps[0]/cs, np.log(density(y)/WIND.density_m3), places=10)
            self.assertLess(a.front_y_r[1], y)
            for j, tip in enumerate(a.front_y_r):
                self.assertEqual(np.searchsorted(f, tip)-1, np.flatnonzero(a.plus_density_m3[j])[0])
                self.assertFalse(a.minus_density_m3[j].any())

    def test_front_is_advected(self):
        f = np.linspace(0., 2., 201)
        x = [1., 1.2, 1.25, 1.35, 1.5]
        a = evolve_arrival_wake(WIND, x, f, max_step_r=.01, front_debye_ratio=1.)
        self.assertTrue(np.all(np.diff(a.front_y_r) < 0.))
        self.assertGreater(a.front_y_r[1], .1)
        self.assertLess(a.front_y_r[2], .1)
        self.assertLess(a.front_y_r[-1], 0.)
        self.assertFalse(a.minus_density_m3[:3].any())
        self.assertGreater(a.minus_density_m3[-1, 0], 0.)
        self.assertTrue((a.plus_density_m3[1, :10] == 0.).all())
        self.assertTrue(a.plus_density_m3[2, :10].any())
        self.assertLess(a.max_mass_error, 1.e-12)

    def test_opening_state(self):
        f = np.linspace(0., 2., 101)
        f[1::2] += .003
        v = -4.e5*np.maximum(1.-f, 0.)
        n = WIND.density_m3*np.clip((f-.12)/.88, 0., 1.)**5
        x = [1., 1.35]
        # Exact cell integrals of linear density and the quadratic product n*v.
        expected = .5*(n[:-1]+n[1:])
        flux = expected*.5*(v[:-1]+v[1:]) + np.diff(n)*np.diff(v)/12.
        for sub in (1, 5):
            a = evolve_arrival_wake(WIND, x, f, max_step_r=.01, subdivisions=sub,
                                    opening_density_m3=n, opening_velocity_mps=v, potential_weighted=True)
            self.assertIsNone(a.front_y_r)
            self.assertIsNone(a.front_velocity_mps)
            np.testing.assert_allclose(a.plus_density_m3[0], expected, rtol=1.e-12)
            np.testing.assert_allclose(a.plus_flux_m2_s[0], flux, rtol=1.e-12, atol=1.e-8)
            self.assertFalse(a.minus_density_m3[0].any())
            self.assertGreater(a.minus_density_m3[1, 0], 0.)
            self.assertGreater(a.minus_flux_m2_s[1, 0], 0.)
            self.assertLess(a.max_mass_error, 1.e-12)
            self.assertLess(a.max_gauss_error, 1.e-9)

    def test_opening_invalid(self):
        f = np.linspace(0., 2., 61)
        n = np.full_like(f, WIND.density_m3)
        v = np.zeros_like(f)
        for d, u in ((n, None), (None, v), (n[1:], v), (n, v[:-1]), (n, v[:, None]),
                     (-n, v), (n, v+1.), (n*0., v), (np.r_[np.nan, n[1:]], v),
                     (n, np.r_[np.inf, v[1:]])):
            with self.assertRaises(ValueError):
                evolve_arrival_wake(WIND, [1., 1.25], f, opening_density_m3=d, opening_velocity_mps=u)
        with self.assertRaises(ValueError):
            evolve_arrival_wake(WIND, [1., 1.25], f, opening_density_m3=n, opening_velocity_mps=v,
                                front_debye_ratio=1.)

    def test_multiple_folds(self):
        # One large, artificial kick. Include both boundaries, both
        # orientations, an axis crossing, and nonuniform mesh spacing.
        f = np.linspace(0., 2., 81)
        f[1::2] += .004
        n = WIND.density_m3*np.minimum(f, 1.)**4
        v = -1.e5*np.maximum(1.-f, 0.)
        v[[3, 13, 17, 50, 79]] = WIND.speed_mps*np.array([-39., -8., -3., -5., 2.])
        dx = .0625
        kw = dict(opening_density_m3=n, opening_velocity_mps=v, max_step_r=dx, subdivisions=1)
        with self.assertRaisesRegex(ArithmeticError, "lost ordering"):
            evolve_arrival_wake(WIND, [1., 1.+dx], f, **kw)
        a = evolve_arrival_wake(WIND, [1., 1.+dx], f, **kw, allow_folds=True)
        self.assertEqual(a.steps, 1)
        self.assertEqual(a.first_fold_x_r, 1.+dx)
        scale = WIND.radius_m*QE*dx/(2*WIND.speed_mps*WIND.ion_mass_kg)
        half = v+scale*a.ion_field_v_m[0]
        y = f+half*dx/WIND.speed_mps
        self.assertLess(y.min(), -f[-1])
        self.assertGreater(y.max(), f[-1])
        vel = half+scale*np.sign(y)*np.interp(abs(y), f, a.ion_field_v_m[1], right=0.)
        self.assertAlmostEqual(a.min_stretch, (np.diff(y)/np.diff(f)).min(), places=11)
        weights = .5*(n[1:]+n[:-1])*np.diff(f)
        self.assertAlmostEqual(a.max_inverted_fraction, weights[np.diff(y)<0].sum()/weights.sum())
        # Independently intersect each signed cell with all affine strips
        # and integrate n(z) and n(z)*v(z) using Simpson quadrature.
        def integrate(left, right):
            cuts = (np.array([[left], [right]])-y[:-1])/np.diff(y)
            lo, hi = np.sort(cuts.clip(0., 1.), axis=0)
            t = np.array([lo, .5*(lo+hi), hi])
            g = (hi-lo)*np.diff(f)*(n[:-1]+t*np.diff(n))*np.array([[1.], [4.], [1.]])/6.
            return g.sum(), (g*(vel[:-1]+t*np.diff(vel))).sum()

        for sign, den, flux in [(1, a.plus_density_m3[1], a.plus_flux_m2_s[1]),
                                (-1, a.minus_density_m3[1], a.minus_flux_m2_s[1])]:
            expected = np.array([integrate(sign*l, sign*h) for l, h in zip(f[:-1], f[1:])])
            np.testing.assert_allclose(den*np.diff(f), expected[:, 0], rtol=1.e-9, atol=1.e-10)
            np.testing.assert_allclose(flux*np.diff(f), sign*expected[:, 1], rtol=1.e-9, atol=1.e-4)
        escaped = integrate(-np.inf, -f[-1])[0]+integrate(f[-1], np.inf)[0]
        self.assertAlmostEqual(a.escaped_column_m2[-1]/(escaped*WIND.radius_m), 1.)
        self.assertLess(a.max_mass_error, 1.e-12)

    def test_no_fold_matches_ordered_stepper(self):
        f = np.linspace(0., 2., 101)
        a = evolve_arrival_wake(WIND, [1., 1.25], f, front_debye_ratio=1.)
        b = evolve_arrival_wake(WIND, [1., 1.25], f, front_debye_ratio=1., allow_folds=True)
        self.assertIsNone(b.first_fold_x_r)
        self.assertEqual(b.max_inverted_fraction, 0.)
        for key, value in vars(a).items():
            np.testing.assert_equal(getattr(b, key), value)

    def test_equal_charge_and_force_width(self):
        # Construct cell-to-face weights independently for an unequal mesh.
        f = np.linspace(0., 2., 81)
        f[1::2] += .003
        h = np.diff(f)
        c = .5*(f[1:] + f[:-1])
        faces = np.zeros((f.size, h.size))
        faces[0, 0] = faces[-1, -1] = 1.
        for i in range(1, h.size):
            faces[i, i-1:i+1] = h[i-1:i+1]/(h[i-1] + h[i])
        one = .5*(faces[:-1] + faces[1:])
        x = [1., 1.04]
        for count in (1, 2, 4):
            r = evolve_arrival_wake(WIND, x, f, transfer_passes=count)
            kernel = np.linalg.matrix_power(one, count)
            density = r.plus_density_m3 + r.minus_density_m3
            source = density @ kernel.T
            phi = r.potential_v @ kernel.T
            field = -np.diff(phi, axis=1)/(np.diff(c)*WIND.radius_m)
            np.testing.assert_allclose(r.ion_source_m3, source, rtol=1.e-12)
            np.testing.assert_allclose(r.ion_field_v_m[:, 1:-1], field, atol=1.e-15)
            np.testing.assert_allclose(source @ h, density @ h, rtol=1.e-13)
            np.testing.assert_allclose((density*phi) @ h, (source*r.potential_v) @ h, rtol=1.e-13)
            if count == 1:
                default = evolve_arrival_wake(WIND, x, f)
                np.testing.assert_array_equal(default.potential_v, r.potential_v)

    def test_invalid(self):
        f = np.linspace(0., 2., 61)
        for x in ([1.], [1., 1.], [1., .9], [1., np.nan], [1.1, 1.2]):
            with self.assertRaises(ValueError):
                evolve_arrival_wake(WIND, x, f)
        for grid in (f[:30], f[1:], f[::-1], [0., 1., 1., 2.], [0., np.inf, 2.]):
            with self.assertRaises(ValueError):
                evolve_arrival_wake(WIND, [1., 2.], grid)
        for kw in (dict(subdivisions=0), dict(subdivisions=1<<30), dict(max_step_r=0.),
                   dict(transfer_passes=0), dict(transfer_passes=-1), dict(transfer_passes=1<<32),
                   dict(front_debye_ratio=0.), dict(front_debye_ratio=-1.), dict(front_debye_ratio=1.e-10),
                   dict(front_debye_ratio=np.nan), dict(front_debye_ratio=np.inf),
                   dict(max_step_r=1.e-30), dict(max_step_r=np.nan), dict(quadrature_order=5)):
            with self.assertRaises(ValueError):
                evolve_arrival_wake(WIND, [1., 2.], f, **kw)


if __name__ == "__main__":
    unittest.main()
