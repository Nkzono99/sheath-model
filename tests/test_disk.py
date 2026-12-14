"""Independent checks of the finite-disk projection and kinetic matching."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import wofz

from sheath_model import (
    CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_SOLAR_COSINE, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
    BinnedEmission, FixedReservoir, InnerLayer, MaxwellianElectrons, MaxwellianEmission,
    disk_projection_weights, solve_crossflow_disk, solve_crossflow_sphere, sphere_projection_weights,
)
from sheath_model._constants import EPS0, ME, QE


class SteadyDiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, cls.temp, cls.speed = 5.e6, 10., 4.e5
        cls.R, cls.flow = 1.e6, 3.e5
        cls.wind = FixedReservoir(
            (MaxwellianElectrons(cls.n, cls.temp, cls.speed),), cls.n, cls.speed, 10.)
        cls.source = MaxwellianEmission(4.5e-6/QE, 2.2)
        cls.disk = solve_crossflow_disk(cls.wind, cls.source, radius_m=cls.R, transverse_speed_mps=cls.flow)
        cls.sphere = solve_crossflow_sphere(cls.wind, cls.source, radius_m=cls.R,
                                            transverse_speed_mps=cls.flow, solar_cosine=.6)
        cls.v0 = math.sqrt(cls.temp*QE/ME)
        cls.d = cls.speed/cls.v0
        layer = cls.disk.layer
        cls.x = np.r_[-layer.inward_speed_mps, cls.disk.outward_speed_mps]/cls.v0
        cls.w = np.r_[layer.speed_weights_mps, cls.disk.outward_weights_mps]/cls.v0
        cls.m = np.exp(-.5*(cls.x+cls.d)**2)/math.sqrt(2*math.pi)

    def reduced(self, p):
        return np.r_[p.inward_vdf_s_m4, p.outward_vdf_s_m4]*(self.v0/self.n)

    def test_reflection_and_escaping_flux(self):
        s = self.disk
        a, p = s.layer, s.exterior_at(0.)
        self.assertIsInstance(a, InnerLayer)
        self.assertAlmostEqual(p.potential_v, a.edge_potential_v, delta=1.e-7)
        self.assertAlmostEqual(a.minimum_height_m, 21.37900912, places=6)
        self.assertAlmostEqual(a.wall_potential_v, 3.577387774, places=7)
        np.testing.assert_array_equal(p.inward_vdf_s_m4, a.inward_vdf_s_m4)
        barrier = a.wall_potential_v-a.minimum_potential_v
        escaped = self.source.flux_m2_s*math.exp(-barrier/self.source.temperature_ev)
        self.assertAlmostEqual(a.escaping_flux_m2_s/escaped, 1., places=10)
        floor = math.sqrt(2*QE/ME*(a.edge_potential_v-a.minimum_potential_v))
        v = s.outward_speed_mps
        seen = v < floor
        np.testing.assert_array_equal(v[seen], a.inward_speed_mps[a.inward_speed_mps < floor])
        np.testing.assert_allclose(p.outward_vdf_s_m4[seen], a.inward_vdf_s_m4[a.inward_speed_mps < floor], rtol=1.e-15)
        out = p.outward_vdf_s_m4[~seen]*s.outward_weights_mps[~seen]
        self.assertAlmostEqual(out @ v[~seen]/escaped, 1., places=10)
        incoming = a.inward_speed_mps >= floor
        collected = ((a.inward_vdf_s_m4*a.speed_weights_mps)[incoming] @ a.inward_speed_mps[incoming])
        self.assertAlmostEqual((collected-escaped)/(self.n*self.speed), 1., places=8)

    def test_rising_layer_at_weak_emission(self):
        n, temp, flux = 20.e6, 12., .4e-6/QE
        wind = FixedReservoir((MaxwellianElectrons(n, temp, self.speed),), n, self.speed, 10.)
        source = MaxwellianEmission(flux, 2.2)
        sol = solve_crossflow_disk(wind, source, radius_m=self.R, transverse_speed_mps=self.flow)
        a = sol.layer
        self.assertEqual(a.minimum_height_m, 0.)
        self.assertEqual(a.minimum_potential_v, a.wall_potential_v)
        self.assertTrue(np.all(a.electric_field_v_m < 0.))
        self.assertAlmostEqual(a.wall_potential_v, -7.43561268, delta=1.e-5)
        self.assertAlmostEqual(a.escaping_flux_m2_s/flux, 1., places=10)
        # Integrate the transmitted wind down to the wall. The half
        # Maxwellian contributes flux times its flux-weighted mean speed.
        floor = math.sqrt(2.*QE*(a.edge_potential_v-a.wall_potential_v)/ME)
        u = a.inward_speed_mps
        dj = (u*a.speed_weights_mps*a.inward_vdf_s_m4)[u > floor]
        self.assertAlmostEqual((dj.sum()-flux)/(n*self.speed), 1., delta=1.e-7)
        pressure = ME*(dj @ np.sqrt(u[u > floor]**2-floor**2)
                       + flux*math.sqrt(math.pi*QE*source.temperature_ev/(2.*ME)))
        far = n*(QE*temp+ME*self.speed**2)
        # Total momentum flux includes ion work and the Maxwell stress.
        stress = .5*EPS0*a.electric_field_v_m[0]**2
        self.assertAlmostEqual((pressure-far-QE*n*a.wall_potential_v)/stress, 1., delta=3.e-6)
        z = np.r_[a.z_m, 1.e3, self.R, 1.e4*self.R]
        r = sol.profile_at(z)
        self.assertTrue(np.all(np.diff(r.potential_v) > 0))
        self.assertTrue(np.all(r.cell_electron_density_m3 > 0))
        self.assertAlmostEqual(r.potential_v[-1], 0.)

    def test_photoelectrons_bound_the_fast_tail(self):
        # The perturbation alone exceeds the drifting wind in the far
        # tail. Keep the edge term in the bound and compare at altitude.
        n, temp = 20.e6, 1.25
        wind = FixedReservoir((MaxwellianElectrons(n, temp, self.speed),), n, self.speed, 10.)
        sol = solve_crossflow_sphere(wind, MaxwellianEmission(.2e-6/QE, 2.2), radius_m=1737400.,
                                   transverse_speed_mps=4.e5, solar_cosine=math.sqrt(.5))
        self.assertAlmostEqual(sol.distribution_fraction_lower_bound, .0109131984, delta=1.e-6)
        v0 = math.sqrt(temp*QE/ME)
        u = np.r_[-sol.layer.inward_speed_mps, sol.outward_speed_mps]
        m = n/v0*np.exp(-.5*((u+self.speed)/v0)**2)/math.sqrt(2*math.pi)
        edge = np.r_[sol.layer.inward_vdf_s_m4, sol.outward_vdf_s_m4]
        for ratio in (.01, .1, 1., 3., 8., 30.):
            h = sol.radius_m*ratio
            theta = np.arccos(np.minimum(1., h/sol.mode_reach_m))
            p = np.r_[np.zeros(len(sol.layer.inward_speed_mps)), (2*theta-np.sin(2*theta))/math.pi]
            plane = sol.exterior_at(h)
            f = np.r_[plane.inward_vdf_s_m4, plane.outward_vdf_s_m4]
            self.assertTrue(np.all(f >= sol.distribution_fraction_lower_bound*(p*edge+(1.-p)*m)))

    def test_displaced_chords_and_normal_field(self):
        s = self.disk
        h = .81*self.R

        def area(shift):
            # Integrate the common length of two chords directly.
            if shift >= 2.:
                return 0.
            return quad(lambda y: 2.*np.sqrt(1.-y*y)-shift, 0.,
                        math.sqrt(1.-.25*shift*shift), epsabs=1.e-12)[0]*(2./math.pi)

        f = np.array([area(h*self.flow/(v*self.R)) for v in s.outward_speed_mps])
        p = s.exterior_at(h)
        self.assertAlmostEqual(f @ s.mode_voltage_v, p.potential_v, places=9)
        self.assertAlmostEqual(s.exterior_voltage_at(h), p.potential_v, places=12)
        dh = self.R*1.e-5
        expected = (s.exterior_voltage_at(h-dh)-s.exterior_voltage_at(h+dh))/(2.*dh)
        self.assertAlmostEqual(p.field_v_m, expected, delta=1.e-13)
        self.assertLess(s.mode_voltage_v.min(), 0.)
        self.assertGreater(s.mode_voltage_v.max(), 0.)

    def test_moments_and_outgoing_spectrum(self):
        s = self.disk
        v = s.outward_speed_mps/self.v0
        for h in (0., .19, 1., 3.):
            p = s.exterior_at(h*self.R)
            diff = (self.reduced(p)-self.m)*self.w
            self.assertAlmostEqual(abs(diff).sum()*.5, p.mismatch_fraction, places=11)
            self.assertAlmostEqual(diff.sum(), 0., delta=3.e-7)
            self.assertAlmostEqual(diff @ self.x, 0., delta=1.e-7)
            self.assertAlmostEqual(diff @ self.x**2, p.potential_v/self.temp, delta=1.e-7)
            # A missing incoming wave spoils this analytic identity away from the real axis.
            cutoff = np.minimum(1., .5*h*self.flow/(self.v0*v))
            cover = (2./math.pi)*(np.arccos(cutoff)-cutoff*np.sqrt(1.-cutoff**2))
            for z in (-.3+.15j, 1.2j, 1.+.1j):
                q = (z+self.d)/math.sqrt(2)
                derivative = -1.-q*1j*math.sqrt(math.pi)*wofz(q)
                incident = np.sum(diff/(self.x-z))
                outgoing = derivative*np.sum(cover*s.mode_voltage_v/self.temp/(v-z))
                self.assertLess(abs(incident-outgoing), 5.e-7)

    def test_height_integral_from_energy_flux(self):
        s = self.disk
        a = s.layer
        # At the minimum, reflected wind contributes no net energy flux.
        # Integrate the incoming part there by energy conservation. The
        # mean excess normal energy of a transmitted Maxwellian is T_ph.
        b2 = 2.*(a.edge_potential_v-a.minimum_potential_v)/self.temp
        u = a.inward_speed_mps/self.v0
        g = a.inward_vdf_s_m4*a.speed_weights_mps/self.n
        incoming = g @ (u*np.maximum(u*u-b2, 0.))
        emitted = 2.*self.source.temperature_ev/self.temp*a.escaping_flux_m2_s/(self.n*self.v0)
        far = -self.d*(self.d**2+3.)
        net = (emitted-incoming-far)*self.temp+2.*self.d*a.minimum_potential_v
        expected = 8./(3.*math.pi)*self.v0/self.flow*net
        self.assertAlmostEqual(s.potential_integral_vm/self.R, expected, delta=1.e-6)
        # Direct height integration without using the spectral first moment.
        # Split where the displaced disks first cease to overlap.
        cuts = np.r_[0., 2.*s.outward_speed_mps/self.flow]
        t, w = np.polynomial.legendre.leggauss(8)
        height = cuts[:-1, None]+np.diff(cuts)[:, None]*(1.+t)/2.
        volts = np.array([s.exterior_voltage_at(x*self.R) for x in height.ravel()]).reshape(height.shape)
        integral = np.diff(cuts) @ (volts @ w)/2.
        self.assertAlmostEqual(s.potential_integral_vm/self.R, integral, delta=2.e-8)

    def test_field_and_distribution_bounds(self):
        s = self.disk
        lo, hi = s.field_bounds_v_m
        self.assertEqual(hi, 0.)
        self.assertGreater(s.distribution_fraction_lower_bound, .7)
        edge = self.reduced(s.exterior_at(0.))
        last = s.exterior_voltage_at(0.)
        for h in np.geomspace(1.e-5, 200., 24):
            p = s.exterior_at(h*self.R)
            self.assertLessEqual(lo, p.field_v_m)
            self.assertLessEqual(p.field_v_m, hi)
            self.assertLessEqual(last, p.potential_v)
            last = p.potential_v
            angle = np.arccos(np.clip(.5*h*self.flow/(self.v0*self.x), 0., 1.))
            cover = np.where(self.x < 0, 0., (2*angle-np.sin(2*angle))/math.pi)
            bound = s.distribution_fraction_lower_bound*(cover*edge+(1.-cover)*self.m)
            self.assertGreaterEqual((self.reduced(p)-bound).min(), -2.e-13)
        self.assertEqual(last, 0.)
        self.assertEqual(p.mismatch_fraction, 0.)
        np.testing.assert_allclose(self.reduced(p), self.m, rtol=1.e-12)

    def test_scale_and_tabulated_emission(self):
        t = self.source.temperature_ev
        bins = np.arange(0., 82.)
        flux = -self.source.flux_m2_s*np.diff(np.exp(-bins/t))
        s = solve_crossflow_disk(self.wind, BinnedEmission(bins, flux),
                                 radius_m=3.*self.R, transverse_speed_mps=2.*self.flow)
        a, b = self.disk.exterior_at(self.R), s.exterior_at(1.5*self.R)
        self.assertAlmostEqual(s.layer.wall_potential_v, self.disk.layer.wall_potential_v, places=7)
        self.assertAlmostEqual(a.potential_v, b.potential_v, places=6)
        self.assertAlmostEqual(s.potential_integral_vm/self.disk.potential_integral_vm, 1.5, places=6)
        self.assertAlmostEqual(a.field_v_m, b.field_v_m*1.5, delta=1.e-12)

    def test_projected_sphere_flux(self):
        # Directly trace the backward ray from points (x,y,z+h) on a
        # displaced unit sphere. Project area by the local normal flux.
        s = self.sphere
        mu = .6
        m = 900
        angle = -math.pi/2+(np.arange(m)+.5)*(math.pi/2+math.asin(mu))/m
        a = np.cos((np.arange(m)+.5)*(math.pi/2)/m)[:, None]
        x, z = a*np.sin(angle), a*np.cos(angle)
        for target in (.2, 1., 5.):
            i = np.abs(s.outward_speed_mps/self.flow-target).argmin()
            k = s.outward_speed_mps[i]/self.flow
            height = .4*s.mode_reach_m[i]/self.R
            flux = np.maximum(0., a*(x+k*z))
            dot = x+k*(z+height)
            det = dot**2-(1+k*k)*height*(2*z+height)
            back = (dot-np.sqrt(np.maximum(0., det)))/(1+k*k)
            lit = mu*(z+height-k*back) >= math.sqrt(1.-mu*mu)*(x-back)
            # All rays counted by the reduction emerge from the day side.
            observed = flux[(det >= 0) & (back >= 0) & lit].sum()/flux.sum()
            expected = (2./math.pi)*(math.acos(.4)-.4*math.sqrt(1.-.4**2))
            self.assertAlmostEqual(observed, expected, delta=4.e-4)

    def test_sphere_reconstruction(self):
        s = self.sphere
        self.assertAlmostEqual(s.potential_integral_vm/self.R, -8.049542001, places=7)
        self.assertEqual(s.layer.wall_potential_v, self.disk.layer.wall_potential_v)
        self.assertGreater(s.distribution_fraction_lower_bound, .7)
        edge = self.reduced(s.exterior_at(0.))
        for h in (0., .2, 1., 4., 20., 1000.):
            p = s.exterior_at(h*self.R)
            f = self.reduced(p)
            x = np.minimum(1., h*self.R/s.mode_reach_m)
            theta = np.arccos(x)
            cover = np.r_[np.zeros(len(s.layer.inward_speed_mps)), (2*theta-np.sin(2*theta))/math.pi]
            bound = s.distribution_fraction_lower_bound*(cover*edge+(1.-cover)*self.m)
            self.assertGreaterEqual(np.min(f-bound), -1.e-13)
            diff = (f-self.m)*self.w
            self.assertAlmostEqual(diff.sum(), 0., delta=3.e-7)
            self.assertAlmostEqual(diff @ self.x, 0., delta=2.e-7)
            self.assertAlmostEqual(diff @ self.x**2, p.potential_v/self.temp, delta=1.e-7)
            self.assertTrue(s.field_bounds_v_m[0] <= p.field_v_m <= s.field_bounds_v_m[1])
            if h == 1.:
                self.assertAlmostEqual(p.potential_v, -2.23176199, places=7)
                self.assertAlmostEqual(p.mismatch_fraction, .0986726343, places=8)
            if h:
                dh = 1.e-6*self.R
                delta = s.exterior_voltage_at(h*self.R-dh)-s.exterior_voltage_at(h*self.R+dh)
                self.assertAlmostEqual(delta/(2*dh), p.field_v_m, delta=1.e-13)
        np.testing.assert_allclose(f, self.m, atol=1.e-14)
        self.assertEqual(p.potential_v, 0.)

    def test_matched_column(self):
        for s in (self.disk, self.sphere):
            a = s.layer
            z = np.r_[a.z_m, 1.e3, self.R, 1.e4*self.R]
            r = s.profile_at(z)
            m = len(a.z_m)
            self.assertEqual(len(r.cell_charge_c_m3), len(z)-1)
            self.assertAlmostEqual(r.potential_v[0], a.wall_potential_v, delta=1.e-7)
            # There is no prescribed plane at the end of the inner table.
            outer = np.array([s.exterior_voltage_at(h) for h in a.z_m])
            np.testing.assert_allclose(r.potential_v[:m]-outer, a.potential_v-a.edge_potential_v, atol=1.e-11)
            self.assertEqual(r.potential_v[-1], 0.)
            self.assertEqual(r.electric_field_v_m[-1], 0.)
            self.assertAlmostEqual(r.potential_v[-2], s.exterior_voltage_at(self.R))
            self.assertTrue(np.all(r.cell_electron_density_m3 > 0))
            # The effective space charge and the surface charge must cancel.
            sigma = EPS0*r.electric_field_v_m[0]
            self.assertAlmostEqual((r.cell_charge_c_m3 @ np.diff(z))/sigma, -1., places=13)
            np.testing.assert_allclose((self.n-r.cell_electron_density_m3)*QE, r.cell_charge_c_m3, atol=2.e-26)
            # Integrate the field between knots, including the residual tail.
            t, w = np.polynomial.legendre.leggauss(12)
            left, right = z[:m], np.r_[z[1:m], z[m-1]+10.]
            dx = .5*(right-left)
            sample = (left[:, None]+dx[:, None]*(1.+t)).ravel()
            e = s.profile_at(sample).electric_field_v_m.reshape(m, -1)
            drop = r.potential_v[:m]-s.profile_at(right).potential_v
            np.testing.assert_allclose(dx*(e @ w), drop, atol=3.e-11, rtol=1.e-9)

    def test_nonlinear_column_projection(self):
        # Integrate over distance from the windward rim independently.
        # At each distance the 1D similarity profile uses s = h*C/l.
        edges = self.flow*np.array([.04, .38, 1.1, 2.4])
        values = np.array([.23, -.07, -.05, .02, 0.])
        h = .31*self.R
        g = dict(radius_m=self.R, transverse_speed_mps=self.flow)
        weights = disk_projection_weights(edges, h, **g)
        points = h*self.flow/(2*self.R*edges)
        def integral(r):
            i = np.searchsorted(edges, h*self.flow/(2*self.R*r))
            return values[i]*4*math.sqrt(1-r*r)/math.pi

        expected = quad(integral, 0., 1., points=points[points < 1.], epsabs=1.e-12)[0]
        self.assertAlmostEqual(weights.mean @ values, expected, delta=2.e-12)
        # Nonnegative distributions with different pressures but common
        # density and drift. The same weights must preserve both moments.
        v = np.array([-1., 0., 1.])
        f = np.array([.4, .4, .2])+np.outer(values, [.5, -1., .5])
        for projection, extra in [(disk_projection_weights, {}), (sphere_projection_weights, dict(solar_cosine=.6))]:
            def at(z):
                return projection(edges, z, **g, **extra)
            np.testing.assert_array_equal(at(0.).mean, [1., 0., 0., 0., 0.])
            np.testing.assert_array_equal(at(20*self.R).mean, [0., 0., 0., 0., 1.])
            for z in [h, self.R, 2.*self.R]:
                p = at(z)
                self.assertTrue(np.all(p.mean >= 0.))
                y = p.mean @ f
                self.assertGreater(np.min(y), 0.)
                self.assertAlmostEqual(y.sum(), 1.)
                self.assertAlmostEqual(y @ v, -.2)
                self.assertAlmostEqual(y @ (v*v), .6+p.mean @ values)
                dz = 1.e-5*self.R
                field = ((at(z-dz).mean-at(z+dz).mean) @ values)/(2*dz)
                self.assertAlmostEqual(self.R*(field-p.field_per_m @ values), 0., delta=1.e-9)
                self.assertAlmostEqual(self.R*p.field_per_m.sum(), 0., delta=1.e-13)

    def test_project_linear_modes_as_steps(self):
        # Bin values are the voltages on the two sides of every front,
        # as distinct from the signed amplitudes of the fronts themselves.
        for s, projection, extra in [(self.disk, disk_projection_weights, {}),
                                     (self.sphere, sphere_projection_weights, dict(solar_cosine=.6))]:
            values = np.r_[np.cumsum(s.mode_voltage_v[::-1])[::-1], 0.]
            for h in (0., .2*self.R, self.R, 20*self.R):
                p = projection(s.outward_speed_mps, h, radius_m=self.R, transverse_speed_mps=self.flow, **extra)
                direct = s.exterior_at(h)
                self.assertAlmostEqual(p.mean @ values, direct.potential_v, delta=1.e-12)
                self.assertAlmostEqual(p.field_per_m @ values, direct.field_v_m, delta=1.e-15)

    def test_interval_input(self):
        args = dict(radius_m=3., transverse_speed_mps=8.)
        for x in ([], [[1.]], [0., 1.], [2., 2.], [1., math.inf], [math.nan], [1., .5]):
            with self.assertRaises(ValueError):
                disk_projection_weights(x, 1., **args)
        with self.assertRaises(ValueError):
            disk_projection_weights([2.], -1., **args)
        with self.assertRaises(ValueError):
            sphere_projection_weights([2.], 1., **args, solar_cosine=0.)
        self.assertEqual(len(disk_projection_weights([2.], 1., **args).mean), 2)

    def test_projection_inputs(self):
        for bad in (-1., 0., math.nan, math.inf, 1.001):
            with self.assertRaises(ValueError):
                solve_crossflow_sphere(self.wind, self.source, radius_m=self.R,
                                       transverse_speed_mps=self.flow, solar_cosine=bad)
        for bad in ([], [0., 0.], [10., 2.], [-1.], [math.inf], [0., math.nan], [[1.]]):
            with self.assertRaises(ValueError):
                self.sphere.profile_at(bad)
        self.assertEqual(self.sphere.profile_at(0.).cell_charge_c_m3.size, 0)

    def test_deprecated_names(self):
        # The names up to version 0.6 resolve to the current objects with a warning and stay out of __all__.
        import sheath_model
        for old, new in sheath_model._DEPRECATED.items():
            with self.assertWarns(DeprecationWarning):
                self.assertIs(getattr(sheath_model, old), getattr(sheath_model, new))
        self.assertTrue(set(sheath_model._DEPRECATED).isdisjoint(sheath_model.__all__))
        with self.assertRaises(AttributeError):
            sheath_model.solve_steady_cylinder

    def test_default_geometry(self):
        # Lunar radius, and one 468 km/s wind from the Sun at 45 degrees to the field: its E x B drift, and the
        # Sun 45 degrees from the zenith where the normal is along the field.
        self.assertEqual(CROSSFLOW_DEFAULT_RADIUS_M, 1737.4e3)
        self.assertAlmostEqual(CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS, 468e3*math.sin(math.pi/4), delta=1.e-9)
        self.assertAlmostEqual(CROSSFLOW_DEFAULT_SOLAR_COSINE, math.cos(math.pi/4), delta=1.e-15)
        self.assertAlmostEqual(math.hypot(CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS/468e3, CROSSFLOW_DEFAULT_SOLAR_COSINE),
                               1., delta=1.e-15)
        sphere = solve_crossflow_sphere(self.wind, self.source)
        self.assertEqual((sphere.radius_m, sphere.transverse_speed_mps, sphere.solar_cosine),
                         (CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                          CROSSFLOW_DEFAULT_SOLAR_COSINE))
        explicit = solve_crossflow_sphere(self.wind, self.source, radius_m=1737.4e3,
                                          transverse_speed_mps=CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
                                          solar_cosine=math.sqrt(.5))
        self.assertEqual(sphere.profile_at([0., 1.e5]).potential_v.tolist(),
                         explicit.profile_at([0., 1.e5]).potential_v.tolist())
        disk = solve_crossflow_disk(self.wind, self.source)
        self.assertIsNone(disk.solar_cosine)
        self.assertEqual(self.sphere.solar_cosine, .6)
        self.assertEqual((disk.radius_m, disk.transverse_speed_mps),
                         (CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS))
        # The plane conditions do not depend on the geometry, only the recovery does.
        self.assertEqual(disk.layer.wall_potential_v, self.disk.layer.wall_potential_v)
        self.assertNotEqual(disk.exterior_voltage_at(1.e5), self.disk.exterior_voltage_at(1.e5))

    def test_domain(self):
        for bad in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                solve_crossflow_disk(self.wind, self.source, radius_m=bad, transverse_speed_mps=self.flow)
            with self.assertRaises(ValueError):
                solve_crossflow_disk(self.wind, self.source, radius_m=self.R, transverse_speed_mps=bad)
            if bad != 0.:
                with self.assertRaises(ValueError):
                    self.disk.exterior_at(bad)
                with self.assertRaises(ValueError):
                    self.disk.exterior_voltage_at(bad)


if __name__ == "__main__":
    unittest.main()
