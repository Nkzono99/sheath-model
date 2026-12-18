"""Tests for polytropic warm-ion closure in the field-line advection and wake bindings."""

from dataclasses import replace
import unittest

import numpy as np

from sheath_model import (
    FieldLineWind,
    RarefactionWind,
    MaxwellianElectrons,
    evaluate_field_line_boundary,
    evaluate_field_line_wake_boundary,
    prepare_field_line,
    solve_field_line_contact,
    solve_field_line_contacts,
    solve_rarefaction_sheath,
    wake_ion_fans,
)
from sheath_model._constants import QE


WIND_COLD = FieldLineWind(1737.4e3, 8.7e6, 12.0, 468.0e3, 1.58822518786716e13)
WIND_ISO = replace(WIND_COLD, ion_temperature_ev=10.0, ion_polytropic_index=1.0)
WIND_AD3 = replace(WIND_COLD, ion_temperature_ev=10.0, ion_polytropic_index=3.0)
WIND_AD53 = replace(WIND_COLD, ion_temperature_ev=10.0, ion_polytropic_index=5.0 / 3.0)


class PolytropicFieldLineTest(unittest.TestCase):
    def test_cold_backward_compatibility(self):
        c0 = solve_field_line_contact(WIND_COLD, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        c3 = solve_field_line_contact(
            replace(WIND_COLD, ion_polytropic_index=3.0),
            0.0,
            transition="poisson",
            cone_angle_deg=45.0,
            side=1,
        )
        self.assertAlmostEqual(c0.wall_v, c3.wall_v, places=13)
        self.assertAlmostEqual(c0.edge_v, c3.edge_v, places=13)
        self.assertEqual(c0.ion_temperature_ev, 0.0)
        self.assertEqual(c3.ion_temperature_ev, 0.0)

    def test_gamma_to_one_continuity(self):
        c_iso = solve_field_line_contact(WIND_ISO, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        c_near = solve_field_line_contact(
            replace(WIND_ISO, ion_polytropic_index=1.0 + 1.0e-7),
            0.0,
            transition="poisson",
            cone_angle_deg=45.0,
            side=1,
        )
        self.assertAlmostEqual(c_iso.wall_v, c_near.wall_v, places=4)
        self.assertAlmostEqual(c_iso.edge_v, c_near.edge_v, places=4)
        self.assertAlmostEqual(c_iso.ion_temperature_ev, 10.0, places=12)

    def test_isothermal_matches_rarefaction_terminator(self):
        # At vertical IMF, X = 0 (terminator, normal ion speed = 0, zero emission),
        # the isothermal field-line contact (gamma = 1) has the same sound speed
        # cs = sqrt(e*(Te + Ti)/m_i) and background potential -Te as planar rarefaction.
        c_fl = solve_field_line_contact(WIND_ISO, 0.0, transition="curvature")
        r_wind = RarefactionWind(
            electrons=(MaxwellianElectrons(WIND_ISO.density_m3, WIND_ISO.electron_temperature_ev, 0.0),),
            ion_speed_mps=0.0,
            ion_temperature_ev=WIND_ISO.ion_temperature_ev,
            ion_pressure_factor=1.0,
            ion_mass_kg=WIND_ISO.ion_mass_kg,
            electron_mass_kg=WIND_ISO.electron_mass_kg,
        )
        c_rar = solve_rarefaction_sheath(r_wind)
        self.assertAlmostEqual(c_fl.background_v, -WIND_ISO.electron_temperature_ev, places=10)
        self.assertAlmostEqual(c_fl.edge_v, c_rar.edge_potential_v, delta=1.2)
        self.assertAlmostEqual(c_fl.wall_v, c_rar.wall_potential_v, delta=1.5)

    def test_polytropic_45deg_full_circle_and_wakes(self):
        c_cold = solve_field_line_contact(WIND_COLD, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        c_iso = solve_field_line_contact(WIND_ISO, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        c_53 = solve_field_line_contact(WIND_AD53, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
        c_ad3 = solve_field_line_contact(WIND_AD3, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)

        # Monotonic ordering in nightside potential depth: cold < gamma=3 < gamma=5/3 < gamma=1.
        self.assertLess(c_cold.wall_v, c_ad3.wall_v)
        self.assertLess(c_ad3.wall_v, c_53.wall_v)
        self.assertLess(c_53.wall_v, c_iso.wall_v)
        # Adiabatic cooling on nightside contacts for gamma > 1.
        self.assertTrue(0.0 < c_ad3.ion_temperature_ev < c_53.ion_temperature_ev < c_iso.ion_temperature_ev)

        # Full-circle poisson histories resolve with zero misses for both gamma = 1 and gamma = 3.
        for wind in (WIND_ISO, WIND_AD3):
            with self.subTest(gamma=wind.ion_polytropic_index):
                h = prepare_field_line(wind, 12, bins=16, transition="poisson", cone_angle_deg=45.0)
                self.assertEqual((h.missed_day, h.missed_night, h.minus_missed_day, h.minus_missed_night),
                                 (0, 0, 0, 0))
                sl = h.sample(0.0, dy_r=2.0e-5, cells=1000, wall_coupled=True, side=1)
                c_ref = solve_field_line_contact(wind, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
                self.assertLess(abs(sl.background_v[0] - c_ref.background_v), 0.05)

                wake = h.sample(2.0, dy_r=0.05, cells=500)
                fans = wake_ion_fans(wind, 2.0, wake.y_r, tilt_rad=np.radians(45.0))
                np.testing.assert_allclose(wake.ion_density_m3, fans.plus_density_m3 + fans.minus_density_m3, rtol=1.0e-10)
                np.testing.assert_allclose(wake.parallel_flux_m2_s, fans.plus_flux_m2_s + fans.minus_flux_m2_s, rtol=1.0e-10)

                # Surface and wake boundary exports carry local polytropic ion temperatures.
                bnd = evaluate_field_line_boundary(wind, 0.0, transition="poisson", cone_angle_deg=45.0, side=1)
                self.assertAlmostEqual(bnd.ion_streams[0].temperature_ev, c_ref.ion_temperature_ev, places=12)
                self.assertLess(abs(bnd.net_current_a_m2), 1.0e-6 * QE * bnd.electron_inward_flux_total_m2_s)

                idx = int(np.argmin(wake.background_v))
                wb = evaluate_field_line_wake_boundary(wind, wake, idx)
                self.assertEqual(wb.n_ion_streams, 2)
                for st in wb.ion_streams:
                    expected_ti = wind.ion_temperature_ev * (st.density_m3 / wind.density_m3) ** (wind.ion_polytropic_index - 1.0)
                    self.assertAlmostEqual(st.temperature_ev, expected_ti, delta=1.0e-9 * max(1.0, expected_ti))

    def test_polytropic_batch_and_fan_transition(self):
        # Batch dark contacts with gamma = 3 must match independent single solves (no invalid dark-side reuse).
        xs = [0.0, 0.3, 0.6]
        batch = solve_field_line_contacts(WIND_AD3, xs, transition="poisson", cone_angle_deg=45.0, side=1)
        for x, c_b in zip(xs, batch):
            c_s = solve_field_line_contact(WIND_AD3, x, transition="poisson", cone_angle_deg=45.0, side=1)
            self.assertAlmostEqual(c_b.wall_v, c_s.wall_v, places=8)
            self.assertAlmostEqual(c_b.ion_temperature_ev, c_s.ion_temperature_ev, places=12)

        # Finite-Debye 'fan' transition with warm ions.
        c_fan = solve_field_line_contact(WIND_ISO, 0.0, transition="fan", with_profile=True)
        self.assertTrue(c_fan.resolved and c_fan.thin)
        self.assertIsNotNone(c_fan.profile.fan)
        self.assertLess(c_fan.profile.fan.gauss_error, 1.0e-9)

    def test_invalid_polytropic_inputs(self):
        for bad in (
            replace(WIND_COLD, ion_temperature_ev=-0.1),
            replace(WIND_COLD, ion_temperature_ev=np.nan),
            replace(WIND_COLD, ion_polytropic_index=0.9),
            replace(WIND_COLD, ion_polytropic_index=np.inf),
        ):
            with self.assertRaises(ValueError):
                solve_field_line_contact(bad, 0.0)
        # Subsonic perpendicular wind when warm-ion sound speed cs0 exceeds U sin(theta_B).
        with self.assertRaises(ValueError):
            solve_field_line_contact(WIND_AD3, 0.0, cone_angle_deg=7.0)


if __name__ == "__main__":
    unittest.main()
