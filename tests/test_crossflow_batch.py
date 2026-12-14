"""Independent nonlinear profiles in one native call."""

import unittest
import numpy as np

from sheath_model import (FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
                          solve_crossflow_exterior, solve_crossflow_exteriors)
from sheath_model._constants import QE


def _case(temperature, current, components):
    electrons = (MaxwellianElectrons(20.e6/components, temperature, 400.e3),)*components
    wind = FixedReservoir(electrons, 20.e6, 400.e3, 10.)
    return wind, MaxwellianEmission(current*1.e-6/QE, 2.2)


class CrossflowBatchTests(unittest.TestCase):
    def test_different_component_counts_and_order(self):
        cases = [_case(12., .36, 2), _case(7., 36., 1)]
        batch = solve_crossflow_exteriors(iter(cases))
        self.assertIsInstance(batch, tuple)
        self.assertEqual([item.layer.branch for item in batch], ["C", "A"])
        for result, case in zip(batch, cases):
            single = solve_crossflow_exterior(*case)
            np.testing.assert_array_equal(result.potential_v, single.potential_v)
            np.testing.assert_array_equal(result.layer.inward_vdf_s_m4, single.layer.inward_vdf_s_m4)
            self.assertEqual(result.density_error, single.density_error)
            self.assertEqual(result.edge_mismatch, single.edge_mismatch)

    def test_empty_and_bad_case(self):
        self.assertEqual(solve_crossflow_exteriors([]), ())
        with self.assertRaisesRegex(ValueError, r"cases\[1\]"):
            solve_crossflow_exteriors([_case(7., 36., 1), _case(7., 0., 1)])
