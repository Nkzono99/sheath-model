"""Physical invariants and failure semantics of the field-line bindings."""

import copy
from dataclasses import replace
import gc
import unittest

import numpy as np

from sheath_model import (
    FieldLineWind, FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
    evaluate_field_line_boundary, evaluate_field_line_wake_boundary,
    prepare_field_line, solve_crossflow_layer, solve_field_line_contact,
    solve_field_line_contacts, wake_ion_fans,
)
from sheath_model._constants import QE


WIND = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3, 1.58822518786716e13)


class FieldLineTest(unittest.TestCase):
    def test_contact_profile(self):
        c = solve_field_line_contact(WIND, 0., with_profile=True)
        self.assertTrue(c.resolved and c.thin)
        self.assertEqual((c.status, c.branch, c.transition), (0, "C", "curvature"))
        self.assertAlmostEqual(c.background_v, -12.)
        self.assertAlmostEqual(c.wall_v, -47.089728, places=4)
        self.assertAlmostEqual(c.edge_v, -12.538609, places=4)
        self.assertAlmostEqual(c.edge_field_v_m, -.02528645, places=6)
        self.assertEqual((c.source_flux_m2_s, c.escaping_flux_m2_s), (0., 0.))
        self.assertAlmostEqual(c.ion_flux_m2_s / c.electron_flux_m2_s, 1., delta=1.e-6)
        self.assertTrue(0. < c.layer_to_curvature < 1.)
        p = c.profile
        self.assertIsNone(p.fan)
        self.assertEqual((p.height_m[0], p.height_m[-1]), (0., c.layer_height_m))
        self.assertAlmostEqual(p.potential_v[0], c.wall_v, places=10)
        self.assertEqual(p.field_v_m[0], c.parallel_field_v_m)
        self.assertTrue(np.all(np.diff(p.height_m) > 0))
        self.assertTrue(np.all(p.photo_density_m3 == 0))
        speed2 = c.relative_speed_mps**2 + 2*QE*(c.edge_v - p.potential_v)/WIND.ion_mass_kg
        np.testing.assert_allclose(p.ion_density_m3*np.sqrt(speed2), c.ion_flux_m2_s, rtol=2.e-13)
        control = solve_field_line_contact(WIND, 0., transition="frozen")
        self.assertIsNone(control.profile)
        self.assertAlmostEqual(c.wall_v, control.wall_v, places=5)
        self.assertGreater(abs(control.parallel_field_v_m), 1.5*abs(c.parallel_field_v_m))

    def test_fan_and_batch(self):
        x = [0., .5, -.5, 0.]
        contacts = solve_field_line_contacts(WIND, x, transition="fan", with_profile=True)
        self.assertEqual([c.x_r for c in contacts], x)
        self.assertEqual([c.status for c in contacts], [0, 2, 0, 0])
        c, missing, day, duplicate = contacts
        self.assertFalse(missing.resolved or missing.thin)
        self.assertIsNone(missing.profile)
        self.assertEqual(missing.branch, "")
        self.assertTrue(np.isnan(missing.wall_v))
        np.testing.assert_array_equal(c.profile.field_v_m, duplicate.profile.field_v_m)
        f = c.profile.fan
        self.assertAlmostEqual(f.potential_v[0], c.background_v)
        self.assertAlmostEqual(f.field_v_m[0], -.01773755, places=6)
        self.assertGreater(f.iterations, 0)
        self.assertLess(f.gauss_error, 1.e-10)
        self.assertTrue(np.all(np.diff(f.height_m) > 0))
        np.testing.assert_allclose(f.electron_density_m3, WIND.density_m3*np.exp(f.potential_v/12.))
        self.assertEqual((day.branch, day.profile.fan.height_m.size), ("A", 1))
        self.assertLess(day.minimum_v, day.wall_v)
        self.assertLess(day.escaping_flux_m2_s, day.source_flux_m2_s)
        self.assertGreater(day.profile.photo_density_m3.max(), 0.)
        bare = solve_field_line_contacts(WIND, [-.5, .5])
        self.assertTrue(all(p.profile is None for p in bare))
        self.assertEqual([p.resolved for p in bare], [True, False])
        with self.assertRaises(ArithmeticError):
            solve_field_line_contact(WIND, .5)

    def test_reuse_across_dark_contacts(self):
        # Scramble densities and put an unresolved contact between two
        # resolved ones. Reference solves never reuse the dark action.
        positions = [.3, .65, .1, 0., .45, .3]
        for mode in ("curvature", "fan", "frozen"):
            kw = dict(transition=mode, with_profile=True)
            batch = solve_field_line_contacts(WIND, positions, **kw)
            for x, actual in zip(positions, batch):
                with self.subTest(mode=mode, x=x):
                    self.assertEqual(actual.x_r, x)
                    if not actual.resolved:
                        self.assertEqual(x, .65)
                        self.assertIsNone(actual.profile)
                        self.assertTrue(np.isnan(actual.wall_v))
                        with self.assertRaises(ArithmeticError):
                            solve_field_line_contact(WIND, x, **kw)
                        continue
                    expected = solve_field_line_contact(WIND, x, **kw)
                    for name in ("status", "branch", "transition", "thin"):
                        self.assertEqual(getattr(actual, name), getattr(expected, name))
                    for name, value in vars(expected).items():
                        if isinstance(value, float):
                            np.testing.assert_allclose(getattr(actual, name), value, rtol=1.e-8, atol=1.e-10)
                    for name, arr in vars(expected.profile).items():
                        if name != "fan":
                            np.testing.assert_allclose(getattr(actual.profile, name), arr, rtol=1.e-8, atol=1.e-10)
                    if mode == "fan":
                        for name, arr in vars(expected.profile.fan).items():
                            np.testing.assert_array_equal(getattr(actual.profile.fan, name), arr)

    def test_open_wake_and_ownership(self):
        h = prepare_field_line(WIND, 12, bins=16, allow_partial=True)
        self.assertEqual(len(h.contacts), 24)
        self.assertGreater(h.missed_day, 0)
        self.assertGreater(h.missed_night, 0)
        self.assertGreater(h.launched_column_m2, 0.)
        self.assertGreaterEqual(h.missing_source_bound_m2, 0.)
        z = h.sample(0., dy_r=.025, cells=4800)
        self.assertEqual(z.missed_night, 0)
        self.assertTrue(np.all(z.opposite_density_m3 == 0))
        self.assertGreater(z.photo_density_m3.max(), 0.)
        self.assertAlmostEqual(z.photo_density_m3.sum()*z.dy_r*WIND.radius_m/h.launched_column_m2, 1., places=7)
        same = copy.deepcopy(h)
        del h
        gc.collect()
        far = same.sample(4., dy_r=.0005, cells=4000)
        self.assertEqual((far.x_r, far.y0_r, far.dy_r), (4., 0., .0005))
        self.assertGreater(far.opposite_density_m3[0], 0.)
        self.assertAlmostEqual(far.ion_density_m3[0]/far.opposite_density_m3[0], 2., delta=.004)
        self.assertAlmostEqual(far.time_s, 5*WIND.radius_m/WIND.speed_mps)
        self.assertEqual(far.launched_column_m2, z.launched_column_m2)
        repeat = same.sample(0., dy_r=.025, cells=4800)
        np.testing.assert_array_equal(z.mode_v, repeat.mode_v)
        with self.assertRaises(ValueError):
            same.sample(1., dy_r=.002, cells=10)
        with self.assertRaises(ArithmeticError):
            prepare_field_line(WIND, 12)

    def test_invalid_inputs(self):
        for x in (-1., 1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                solve_field_line_contact(WIND, x)
        for xs in ([], [0., np.nan], [[.5]]):
            with self.assertRaises(ValueError):
                solve_field_line_contacts(WIND, xs)
        for kw in (dict(transition="other"), dict(bins=0), dict(bins=2**32 + 1)):
            with self.assertRaises(ValueError):
                solve_field_line_contact(WIND, 0., **kw)
        for w in (replace(WIND, speed_mps=100.), replace(WIND, radius_m=0.), replace(WIND, zenith_photo_flux_m2_s=-1.)):
            with self.assertRaises(ValueError):
                prepare_field_line(w, 3, allow_partial=True)
        with self.assertRaises(ValueError):
            prepare_field_line(WIND, -1)

    def test_high_sun_and_full_poisson_circle(self):
        # High solar elevation (+86 deg and +87.5 deg) previously cancelled in tail_flux and hit y > -6.
        for deg in (86.0, 87.5):
            x_high = -np.sin(np.radians(deg))
            c_high = solve_field_line_contact(WIND, float(x_high))
            self.assertTrue(c_high.resolved)
            self.assertGreater(c_high.source_flux_m2_s, 0.)
            self.assertAlmostEqual(
                (c_high.ion_flux_m2_s + c_high.escaping_flux_m2_s) / c_high.electron_flux_m2_s,
                1.0, delta=1.e-6,
            )

        # Stretched finite-Debye 'poisson' closure resolves every contact across the full circle.
        h_full = prepare_field_line(WIND, 24, bins=16, transition="poisson")
        self.assertEqual((h_full.missed_day, h_full.missed_night), (0, 0))
        self.assertTrue(all(c.resolved for c in h_full.contacts))
        deep = solve_field_line_contact(WIND, 0.85, transition="poisson", with_profile=True)
        self.assertTrue(deep.resolved)
        self.assertFalse(deep.thin)
        self.assertIsNotNone(deep.profile.fan)
        self.assertGreater(deep.wall_v, -320.0)
        batch_deep = solve_field_line_contacts(WIND, [0.0, 0.85], transition="poisson")[1]
        self.assertAlmostEqual(batch_deep.wall_v, deep.wall_v, places=7)

        # Finite-Debye 'poisson' contact and wall-coupled slice agree to < 0.05 V at X = 0.
        c_curv = solve_field_line_contact(WIND, 0.0, transition="curvature")
        c0 = solve_field_line_contact(WIND, 0.0, transition="poisson")
        s_legacy = h_full.sample(0.0, dy_r=5.e-6, cells=1000, wall_coupled=False)
        s_coupled = h_full.sample(0.0, dy_r=5.e-6, cells=1000, wall_coupled=True)
        err_legacy = abs(s_legacy.background_v[0] - c_curv.background_v)
        err_coupled = abs(s_coupled.background_v[0] - c0.background_v)
        self.assertGreater(err_legacy, 0.5)
        self.assertLess(err_coupled, 0.05)

    def test_oblique_regression_and_crossflow_match(self):
        # 90 deg explicit matches default to < 1e-13 and side=-1 is mirror symmetric.
        c_def = solve_field_line_contact(WIND, -0.5)
        c_90p = solve_field_line_contact(WIND, -0.5, cone_angle_deg=90.0, side=1)
        c_90m = solve_field_line_contact(WIND, -0.5, cone_angle_deg=90.0, side=-1)
        self.assertAlmostEqual(c_def.wall_v, c_90p.wall_v, places=13)
        self.assertAlmostEqual(c_90p.wall_v, c_90m.wall_v, places=13)
        self.assertAlmostEqual(c_90p.y_r, -c_90m.y_r, places=14)

        # At theta_B = 45 deg, X_perp = 0, side = -1 (09:00 LT, alpha = 45 deg, B || n):
        # exact agreement with crossflow_linear at alpha = 45 deg.
        c_froz = solve_field_line_contact(WIND, 0.0, transition="frozen", cone_angle_deg=45.0, side=-1)
        c_pois = solve_field_line_contact(WIND, 0.0, transition="poisson", cone_angle_deg=45.0, side=-1)
        self.assertAlmostEqual(c_pois.solar_elevation_deg, 45.0, places=11)
        self.assertAlmostEqual(c_pois.magnetic_tilt_rad, 0.0, places=14)
        self.assertAlmostEqual(c_pois.background_v, 0.0, places=12)
        u_45 = WIND.speed_mps * np.cos(np.radians(45.0))
        res = FixedReservoir(
            electrons=(MaxwellianElectrons(WIND.density_m3, WIND.electron_temperature_ev, u_45),),
            ion_density_m3=WIND.density_m3,
            ion_speed_mps=u_45,
            ion_mass_kg=WIND.ion_mass_kg,
            electron_mass_kg=WIND.electron_mass_kg,
        )
        photo = MaxwellianEmission(WIND.zenith_photo_flux_m2_s * np.sin(np.radians(45.0)), WIND.photo_temperature_ev)
        ref_froz = solve_crossflow_layer(res, photo, exterior="linear")
        self.assertAlmostEqual(c_froz.wall_v, ref_froz.wall_potential_v, places=6)
        self.assertAlmostEqual(c_froz.minimum_v, ref_froz.minimum_potential_v, places=6)
        self.assertAlmostEqual(c_froz.edge_v, ref_froz.edge_potential_v, places=6)

        # Dawn/morning (side=-1, sunlit) vs evening/night (side=+1, dark) asymmetry at X_perp = 0.
        c_night = solve_field_line_contact(WIND, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        self.assertEqual((c_pois.branch, c_night.branch), ("A", "C"))
        self.assertGreater(c_pois.wall_v, -10.0)
        self.assertLess(c_night.wall_v, -50.0)
        self.assertGreater(c_pois.wall_v - c_night.wall_v, 50.0)

    def test_oblique_full_circle_and_asymmetric_wake(self):
        for cone in (30.0, 45.0, 60.0):
            with self.subTest(cone_angle_deg=cone):
                h = prepare_field_line(WIND, 16, bins=16, transition="poisson", cone_angle_deg=cone)
                self.assertEqual((h.missed_day, h.missed_night, h.minus_missed_day, h.minus_missed_night),
                                 (0, 0, 0, 0))
                self.assertTrue(all(c.resolved for c in h.contacts))
                self.assertTrue(all(c.resolved for c in h.minus_contacts))
                self.assertGreater(h.minus_launched_column_m2, h.launched_column_m2)

                # Wall-coupled slices on both sides match contact background_v at X_perp = 0.
                for side in (1, -1):
                    c0 = solve_field_line_contact(WIND, 0.0, transition="poisson", cone_angle_deg=cone, side=side)
                    sl = h.sample(0.0, dy_r=2.e-5, cells=1000, wall_coupled=True, side=side)
                    self.assertEqual(sl.side, side)
                    self.assertLess(abs(sl.background_v[0] - c0.background_v), 0.05)

                # Asymmetric wake at X_perp = 2.0: tilted minimum, exact ion fans & column conservation.
                wake = h.sample(2.0, dy_r=0.04, cells=4000)
                self.assertEqual(wake.side, 0)
                y_min_pot = wake.y_r[int(np.argmin(wake.background_v))]
                self.assertGreater(y_min_pot, 0.5)
                fans = wake_ion_fans(WIND, 2.0, wake.y_r, tilt_rad=np.radians(90.0 - cone))
                np.testing.assert_allclose(wake.ion_density_m3, fans.plus_density_m3 + fans.minus_density_m3, rtol=1.e-11)
                np.testing.assert_allclose(wake.parallel_flux_m2_s, fans.plus_flux_m2_s + fans.minus_flux_m2_s, rtol=1.e-11)
                self.assertAlmostEqual(
                    wake.photo_density_m3.sum() * wake.dy_r * WIND.radius_m / wake.launched_column_m2,
                    1.0, delta=1.e-6,
                )

    def test_boundary_export_and_invalid_cone(self):
        # Surface contact boundary export at 45 deg, X_perp = 0 (B || n) and X_perp = -0.5 (oblique B).
        for x, side in ((0.0, -1), (-0.5, -1), (0.0, 1)):
            with self.subTest(x_r=x, side=side):
                c = solve_field_line_contact(WIND, x, transition="poisson", cone_angle_deg=45.0, side=side)
                b = evaluate_field_line_boundary(WIND, x, transition="poisson", cone_angle_deg=45.0, side=side)
                self.assertEqual(b.n_ion_streams, 1)
                self.assertEqual(len(b.ion_streams), 1)
                self.assertAlmostEqual(b.phi_wall_v, c.wall_v, places=10)
                self.assertAlmostEqual(b.phi_min_v, c.minimum_v, places=10)
                self.assertAlmostEqual(b.phi_edge_v, c.edge_v, places=10)
                self.assertAlmostEqual(b.electron_inward_flux_total_m2_s, c.electron_flux_m2_s, delta=1.e-6 * c.electron_flux_m2_s)
                self.assertAlmostEqual(b.electron_inward_energy_edges_ev[0], -b.phi_edge_v, places=10)
                self.assertTrue(np.all(np.diff(b.electron_inward_energy_edges_ev) > 0.0))
                self.assertTrue(np.all(b.electron_inward_flux_m2_s >= 0.0))
                self.assertLess(abs(b.net_current_a_m2), 1.e-6 * QE * b.electron_inward_flux_total_m2_s)
                s = np.sqrt(1.0 - x * x)
                self.assertAlmostEqual(b.magnetic_normal_cosine, s, places=14)
                self.assertAlmostEqual(b.magnetic_tilt_rad, np.arccos(s), places=14)
                self.assertTrue(b.gyro_escape_resolved)
                if x == 0.0:
                    self.assertAlmostEqual(b.gyro_escape_fraction, 1.0, places=6)
                else:
                    self.assertTrue(0.0 < b.gyro_escape_fraction <= 1.0)

        # Wake cell boundary export (2 ion streams).
        h = prepare_field_line(WIND, 12, bins=16, transition="poisson", cone_angle_deg=45.0)
        wake = h.sample(2.0, dy_r=0.05, cells=400)
        idx = int(np.argmin(wake.background_v))
        wb = evaluate_field_line_wake_boundary(WIND, wake, idx)
        self.assertEqual(wb.n_ion_streams, 2)
        self.assertAlmostEqual(
            wb.ion_streams[0].density_m3 + wb.ion_streams[1].density_m3,
            wake.ion_density_m3[idx],
            delta=1.e-11 * max(1.0, wake.ion_density_m3[idx]),
        )
        self.assertAlmostEqual(
            wb.ion_streams[0].density_m3 * wb.ion_streams[0].parallel_speed_mps
            + wb.ion_streams[1].density_m3 * wb.ion_streams[1].parallel_speed_mps,
            wake.parallel_flux_m2_s[idx],
            delta=1.e-11 * max(1.0, abs(wake.parallel_flux_m2_s[idx])),
        )

        # Invalid cone angles and sides rejected cleanly.
        for bad_cone in (0.0, 4.9, 90.1, np.nan):
            with self.assertRaises(ValueError):
                solve_field_line_contact(WIND, 0.0, cone_angle_deg=bad_cone)
        for bad_side in (0, 2, -2):
            with self.assertRaises(ValueError):
                solve_field_line_contact(WIND, 0.0, cone_angle_deg=45.0, side=bad_side)
