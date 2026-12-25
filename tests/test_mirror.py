"""Field lines that narrow between the plasma above a sunlit contact and its layer."""

import unittest
from dataclasses import replace

from sheath_model import MagneticMirror, WallReflection
from sheath_model.field_line import FieldLineWind, evaluate_field_line_boundary, solve_field_line_contact

WIND = FieldLineWind(1737.4e3, 7.5e6, 12., 400e3, 1.588e13, exterior="nonlinear")
RATIO = (1., 1.2, 1.6, 3.)
X = -0.5


def current(contact):
    return (contact.electron_flux_m2_s - contact.escaping_flux_m2_s) / contact.ion_flux_m2_s


class MirrorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plain = solve_field_line_contact(WIND, X)
        cls.narrow = solve_field_line_contact(replace(WIND, mirror=MagneticMirror(RATIO)), X)

    def test_ratios(self):
        self.assertEqual(MagneticMirror(2.).ratio, (2.,))
        self.assertEqual(MagneticMirror([1, 3]).ratio, (1., 3.))
        for ratio in ([], [0.9], [1.2, float("nan")], [float("inf")], [[1., 2.]]):
            with self.assertRaises(ValueError):
                MagneticMirror(ratio)

    def test_contact(self):
        """The mirror returns wind electrons: fewer reach the surface, and the edge rises. The current stays zero."""
        for contact in (self.plain, self.narrow):
            self.assertAlmostEqual(current(contact), 1., delta=1e-3)
        self.assertGreater(self.narrow.edge_v, self.plain.edge_v + 0.3)
        self.assertLess(self.narrow.electron_flux_m2_s, 0.8 * self.plain.electron_flux_m2_s)
        # The order of the lines is irrelevant, and a line counts by its share of the area.
        twice = solve_field_line_contact(replace(WIND, mirror=MagneticMirror(RATIO[::-1] + RATIO)), X)
        self.assertAlmostEqual(twice.edge_v, self.narrow.edge_v, delta=1e-3)

    def test_uniform_field(self):
        same = solve_field_line_contact(replace(WIND, mirror=MagneticMirror((1., 1.))), X)
        self.assertEqual(repr(same), repr(self.plain))

    def test_refused_combinations(self):
        mirror = MagneticMirror(RATIO)
        for change in (dict(exterior="linear"), dict(mirror=RATIO),
                       dict(reflection=WallReflection([1., 10.], [0.1, 0.2]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                solve_field_line_contact(replace(WIND, **(dict(mirror=mirror) | change)), X)
        with self.assertRaises(ValueError):
            evaluate_field_line_boundary(replace(WIND, mirror=mirror), X)


if __name__ == "__main__":
    unittest.main()
