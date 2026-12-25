import math
import unittest
from dataclasses import replace

from scipy.integrate import quad

from sheath_model import CrossflowSecondaries, SurfaceShadow, WallReflection, solve_kinetic_line
from sheath_model._constants import ME, QE
from sheath_model.field_line import (FieldLineWind, evaluate_field_line_boundary, prepare_field_line,
                                     solve_field_line_contact, solve_field_line_contacts)

WIND = FieldLineWind(1737.4e3, 3.95e6, 12., 379e3, 1.58822518786716e13)
TAIL = replace(WIND, photo_temperature_ev=0.75, photo_kappa=3.3)
LAW = CrossflowSecondaries(2., 400., 3.)
FOOT = dict(transition="poisson", cone_angle_deg=45., side=-1)


def balance(contact):
    return (contact.electron_flux_m2_s - contact.escaping_flux_m2_s) / contact.ion_flux_m2_s


class ContactSecondaryTest(unittest.TestCase):
    def test_fluxes_of_a_moving_foot(self):
        # Only the wind electrons that pass the minimum strike the surface, and only the secondaries that outrun
        # the contact and the barrier leave it. Both are recomputed from the electrons arriving at the edge.
        for wind in (WIND, TAIL):
            for x in (-0.8, -0.4, 0.3):
                with self.subTest(kappa=wind.photo_kappa, x=x):
                    self.check(replace(wind, secondaries=LAW), x)

    def check(self, wind, x):
        c = solve_field_line_contact(wind, x, **FOOT)
        s = abs(c.y_r)
        w = max(0., -wind.speed_mps * math.sin(math.radians(45.)) * x / s)
        self.assertAlmostEqual(balance(c), 1., delta=1e-5)
        b = w / math.sqrt(QE * LAW.temperature_ev / ME)
        z = math.sqrt(2 * (c.wall_v - c.minimum_v) / LAW.temperature_ev)
        flux = lambda low: quad(lambda u: u * math.exp(-.5 * (u + b)**2), low, 40., epsrel=1e-10)[0]
        past = flux(z) / flux(0.)
        # The secondaries that escape are part of the escaping flux; the photoelectrons are the rest.
        photo = c.escaping_flux_m2_s - c.secondary_flux_m2_s * past
        self.assertGreater(photo, 0.)
        self.assertLess(photo, c.source_flux_m2_s)
        # Yield bounds: no electron releases more than the peak yield, reduced by the slope and the motion.
        self.assertLess(c.secondary_flux_m2_s, LAW.peak_yield * s * flux(0.) * c.electron_flux_m2_s)
        self.assertGreater(c.secondary_flux_m2_s, 0.05 * LAW.peak_yield * s * flux(0.) * c.electron_flux_m2_s)
        if not wind.photo_kappa:
            sigma = math.sqrt(QE * wind.photo_temperature_ev / ME)
            shift, cut = w / sigma, math.sqrt(2 * (c.wall_v - c.minimum_v) / wind.photo_temperature_ev)
            part = lambda low: quad(lambda u: u * math.exp(-.5 * (u + shift)**2), low, 40., epsrel=1e-10)[0]
            # The photoelectrons are binned over a moving foot.
            self.assertAlmostEqual(photo / (c.source_flux_m2_s * part(cut) / part(0.)), 1., delta=2e-2)

    def test_edge_moves_little_and_wall_rises(self):
        # The escaping flux is set by the floating current, so secondaries mostly deepen the barrier.
        for wind in (WIND, TAIL):
            bare = solve_field_line_contact(wind, -0.4, **FOOT)
            c = solve_field_line_contact(replace(wind, secondaries=LAW), -0.4, **FOOT)
            self.assertEqual((bare.branch, c.branch), ("A", "A"))
            self.assertGreater(c.wall_v, bare.wall_v + 0.1)
            self.assertLess(abs(c.edge_v - bare.edge_v), 0.15)
            self.assertEqual(bare.secondary_flux_m2_s, 0.)

    def test_reflection_and_shadow(self):
        both = replace(TAIL, secondaries=LAW, reflection=WallReflection(0., 0.1))
        some = solve_field_line_contact(both, 0., **FOOT)
        bare = solve_field_line_contact(replace(both, reflection=None), 0., **FOOT)
        # Reflected electrons release no secondaries.
        self.assertLess(some.secondary_flux_m2_s, bare.secondary_flux_m2_s)
        self.assertAlmostEqual(balance(some), 1., delta=1e-5)
        rough = replace(TAIL, secondaries=LAW, shadow=SurfaceShadow([0.], [0.3]))
        mixed = solve_field_line_contact(rough, 0., **FOOT)
        lit = solve_field_line_contact(
            replace(rough, shadow=None, zenith_photo_flux_m2_s=WIND.zenith_photo_flux_m2_s / 0.7), 0., **FOOT)
        dark = solve_field_line_contact(replace(rough, shadow=None, zenith_photo_flux_m2_s=0.), 0., **FOOT)
        self.assertGreater(dark.secondary_flux_m2_s, 0.)
        self.assertAlmostEqual(mixed.edge_v, 0.7 * lit.edge_v + 0.3 * dark.edge_v, places=9)
        self.assertAlmostEqual(mixed.secondary_flux_m2_s /
                               (0.7 * lit.secondary_flux_m2_s + 0.3 * dark.secondary_flux_m2_s), 1., places=9)

    def test_dark_contacts_are_solved_one_by_one(self):
        # The release follows the slope, so the dark contacts are not one rescaled layer.
        wind = replace(WIND, secondaries=LAW)
        x = [0.75, 0.85]
        for c in solve_field_line_contacts(wind, x, **FOOT):
            alone = solve_field_line_contact(wind, c.x_r, **FOOT)
            self.assertLess(c.solar_elevation_deg, 0.)
            self.assertAlmostEqual(c.edge_v, alone.edge_v, delta=1e-9)
            self.assertAlmostEqual(c.secondary_flux_m2_s / alone.secondary_flux_m2_s, 1., delta=1e-9)
            self.assertAlmostEqual(balance(c), 1., delta=1e-5)

    def test_history_carries_the_secondaries(self):
        wind = replace(WIND, secondaries=LAW)
        history = prepare_field_line(wind, 2, bins=16, transition="poisson", cone_angle_deg=45., allow_partial=True)
        contacts = [c for c in history.minus_contacts if c.resolved and c.thin]
        self.assertGreater(len(contacts), 2)
        for c in contacts:
            self.assertGreater(c.secondary_flux_m2_s, 0.)
            self.assertAlmostEqual(balance(c), 1., delta=1e-5)

    def test_boundary_and_kinetic_line(self):
        wind = replace(WIND, secondaries=LAW)
        c = solve_field_line_contact(wind, -0.4, **FOOT)
        edge = evaluate_field_line_boundary(wind, -0.4, with_gyro=False, **FOOT)
        self.assertAlmostEqual(edge.phi_edge_v, c.edge_v, places=12)
        self.assertAlmostEqual(edge.escaping_flux_m2_s / c.escaping_flux_m2_s, 1., places=12)
        self.assertLess(abs(edge.net_current_a_m2), 1e-2 * QE * c.ion_flux_m2_s)
        with self.assertRaises(ValueError):
            solve_kinetic_line(wind, [0.])
        with self.assertRaises(ValueError):
            solve_field_line_contacts(replace(WIND, secondaries=WallReflection(0., 0.2)), [-0.4])


if __name__ == "__main__":
    unittest.main()
