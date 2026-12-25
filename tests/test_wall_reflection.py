import unittest
from dataclasses import replace

import numpy as np

from sheath_model import (BinnedEmission, CrossflowSecondaries, FixedReservoir, MaxwellianElectrons, MaxwellianEmission, WallReflection,
                          solve_crossflow_layer, solve_crossflow_sphere)
from sheath_model._constants import ME, QE
from sheath_model.field_line import (FieldLineWind, evaluate_field_line_boundary, prepare_field_line,
                                     solve_field_line_contact)

N, TE, TPH = 7.5e6, 12., 2.2
UN = 400e3 * np.sqrt(0.5)
WIND = FixedReservoir((MaxwellianElectrons(N, TE, UN),), ion_density_m3=N, ion_speed_mps=UN, ion_temperature_ev=10.)
PHOTO = MaxwellianEmission(4.5e-6 / QE * np.sqrt(0.5), TPH)
TABLE = WallReflection([10., 30., 100., 300.], [0.4, 0.3, 0.2, 0.2])


def fraction(law, energy):
    """The table as Fortran reads it: monotone cubic between the entries, the end values outside."""
    x, y = np.array(law.energy_ev), np.array(law.fraction)
    if len(x) == 1:
        return np.full_like(energy, y[0])
    h, s = np.diff(x), np.diff(y) / np.diff(x)
    d = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        if s[i - 1] * s[i] > 0:
            d[i] = 3 * (h[i - 1] + h[i]) / ((2 * h[i] + h[i - 1]) / s[i - 1] + (h[i] + 2 * h[i - 1]) / s[i])
    e = np.clip(energy, x[0], x[-1])
    i = np.clip(np.searchsorted(x, e, side="right") - 1, 0, len(x) - 2)
    t = (e - x[i]) / h[i]
    return (y[i] * (1 + 2 * t) * (1 - t)**2 + y[i + 1] * t * t * (3 - 2 * t)
            + h[i] * t * (1 - t) * (d[i] * (1 - t) - d[i + 1] * t))


class WallReflectionTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(TABLE.energy_ev, (10., 30., 100., 300.))
        self.assertEqual(WallReflection(0., 0.3).fraction, (0.3,))
        for energy, value in (([1., 0.], [0.1, 0.2]), ([0., 1.], [0.1]), ([-1.], [0.1]), ([0.], [1.2]), ([0.], [1.]), ([], [])):
            with self.assertRaises(ValueError):
                WallReflection(energy, value)

    def test_layer_balances(self):
        """Zero wall current, neutrality and the edge pressure from the returned incident quadrature."""
        v0 = np.sqrt(QE * TE / ME)
        d, tau = UN / v0, TPH / TE
        bare = solve_crossflow_layer(WIND, PHOTO, exterior="linear")
        self.assertEqual(bare.reflected_flux_m2_s, 0.)
        previous = bare
        for law, loose in ((WallReflection(0., 0.15), 0.), (WallReflection(0., 0.3), 0.), (TABLE, 1e-5)):
            for exterior in ("linear", "nonlinear"):
                with self.subTest(law=law, exterior=exterior):
                    q = solve_crossflow_layer(WIND, PHOTO, exterior=exterior, reflection=law)
                    u, w, f = q.inward_speed_mps / v0, q.speed_weights_mps / v0, q.inward_vdf_s_m4 * v0 / N
                    a = (q.wall_potential_v - q.minimum_potential_v) / TE
                    b = np.sqrt(2 * (q.edge_potential_v - q.minimum_potential_v) / TE)
                    over = u > b
                    r = np.where(over, fraction(law, TE * (a + 0.5 * (u**2 - b**2))), 0.)
                    flux = q.escaping_flux_m2_s / (N * v0)
                    back = (r * w * u * f)[over].sum()
                    self.assertAlmostEqual(back, q.reflected_flux_m2_s / (N * v0), delta=1e-9 + loose)
                    self.assertAlmostEqual((w * u * f)[over].sum() - back - flux, d, delta=1e-7 + loose)
                    # Emitted half Maxwellian above the barrier, at the edge.
                    from scipy.special import erfcx
                    density = flux * np.sqrt(np.pi / (2 * tau)) * erfcx(b / np.sqrt(2 * tau))
                    stress = tau * density + b * flux
                    weight = np.where(over, 1 + r, 2.) * w * f
                    self.assertAlmostEqual(density + weight.sum(), 1., delta=1e-7 + loose)
                    self.assertAlmostEqual(stress + (weight * u * u).sum() - (1 + d * d), q.edge_potential_v / TE,
                                           delta=1e-7 + loose)
                    self.assertEqual(q.branch, "A")
            linear = solve_crossflow_layer(WIND, PHOTO, exterior="linear", reflection=law)
            if law is not TABLE:
                self.assertGreater(linear.edge_potential_v, previous.edge_potential_v + 0.5)
                previous = linear
        self.assertGreater(solve_crossflow_layer(WIND, PHOTO, exterior="linear", reflection=TABLE).edge_potential_v,
                           bare.edge_potential_v + 1.)

    def test_absorbing_wall_is_unchanged(self):
        bare = solve_crossflow_layer(WIND, PHOTO)
        zero = solve_crossflow_layer(WIND, PHOTO, reflection=WallReflection([0., 50.], [0., 0.]))
        self.assertEqual(bare.edge_potential_v, zero.edge_potential_v)
        self.assertEqual(bare.wall_potential_v, zero.wall_potential_v)

    def test_too_much_reflection(self):
        """The absorbed electrons cannot carry the ion flux: about half of the electron flux here."""
        with self.assertRaises(ArithmeticError):
            solve_crossflow_layer(WIND, PHOTO, exterior="linear", reflection=WallReflection(0., 0.8))

    def test_photoelectron_tail(self):
        edges = 60. * (np.arange(41) / 40.)**2
        part = lambda t: np.exp(-edges[:-1] / t) - np.exp(-edges[1:] / t)
        share = 0.98 * part(TPH) + 0.02 * part(15.)
        tailed = BinnedEmission(edges, PHOTO.flux_m2_s * share / share.sum())
        bare = solve_crossflow_layer(WIND, tailed, exterior="linear")
        back = solve_crossflow_layer(WIND, tailed, exterior="linear", reflection=TABLE)
        self.assertGreater(back.edge_potential_v, bare.edge_potential_v + 1.)
        self.assertGreater(back.reflected_flux_m2_s, 0.)

    def test_sphere_modes(self):
        sphere = solve_crossflow_sphere(WIND, PHOTO, transverse_speed_mps=UN, solar_cosine=np.sqrt(0.5), reflection=TABLE)
        self.assertAlmostEqual(sphere.mode_voltage_v.sum(), sphere.layer.edge_potential_v, delta=1e-4)
        with self.assertRaises(ValueError):
            solve_crossflow_sphere(WIND, PHOTO, exterior="nonlinear", reflection=TABLE)

    def test_field_line(self):
        wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468e3, 1.58822518786716e13)
        lit = solve_field_line_contact(wind, -0.5)
        back_wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468e3, 1.58822518786716e13, reflection=WallReflection(0., 0.2))
        back = solve_field_line_contact(back_wind, -0.5)
        self.assertGreater(back.edge_v, lit.edge_v + 0.5)
        self.assertLess(back.electron_flux_m2_s, lit.electron_flux_m2_s)
        self.assertAlmostEqual(back.electron_flux_m2_s - back.escaping_flux_m2_s, back.ion_flux_m2_s,
                               delta=1e-5 * back.ion_flux_m2_s)
        # The conditions for a simulator count what the surface sends back, too.
        edge = evaluate_field_line_boundary(back_wind, -0.5, with_gyro=False)
        self.assertLess(abs(edge.net_current_a_m2), 1e-2 * QE * back.ion_flux_m2_s)
        history = prepare_field_line(back_wind, 8, bins=16, allow_partial=True)
        self.assertGreater(len(history.contacts), 0)

    def test_field_line_nonlinear_exterior(self):
        """The layer solved together with the exterior: close to the linear one, and the same wall current."""
        wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468e3, 1.58822518786716e13)
        linear = solve_field_line_contact(wind, -0.5)
        contact = solve_field_line_contact(replace(wind, exterior="nonlinear"), -0.5)
        self.assertTrue(contact.resolved)
        self.assertNotEqual(contact.edge_v, linear.edge_v)
        self.assertAlmostEqual(contact.edge_v, linear.edge_v, delta=0.5)
        self.assertAlmostEqual(contact.electron_flux_m2_s - contact.escaping_flux_m2_s, contact.ion_flux_m2_s,
                               delta=2e-4 * contact.ion_flux_m2_s)
        with self.assertRaises(ValueError):
            solve_field_line_contact(replace(wind, exterior="other"), -0.5)
        with self.assertRaises(ValueError):
            solve_field_line_contact(replace(wind, exterior="nonlinear", secondaries=CrossflowSecondaries(1., 350., 3.)), -0.5)
        # The unlit side keeps the linear exterior.
        self.assertEqual(solve_field_line_contact(replace(wind, exterior="nonlinear"), 0.2).edge_v,
                         solve_field_line_contact(wind, 0.2).edge_v)


if __name__ == "__main__":
    unittest.main()
