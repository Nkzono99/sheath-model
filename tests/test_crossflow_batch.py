"""Independent nonlinear profiles in one native call."""

import unittest
import numpy as np

from sheath_model import (BinnedEmission, FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
                          solve_crossflow_exterior, solve_crossflow_exteriors)
from sheath_model._constants import QE


def _case(temperature, current, components):
    electrons = (MaxwellianElectrons(20.e6/components, temperature, 400.e3),)*components
    wind = FixedReservoir(electrons, 20.e6, 400.e3, 10.)
    return wind, MaxwellianEmission(current*1.e-6/QE, 2.2)


class CrossflowBatchTests(unittest.TestCase):
    def test_different_component_counts_and_order(self):
        # Mix different grids and component counts around a scalar
        # thermal source. The cold binned case returns emitted electrons.
        edges = 80.*np.linspace(0., 1., 17)**2
        tail = 36.e-6/QE*(.8*np.exp(-edges/1.6) + .2*np.exp(-edges/4.))
        tail[-1] = 0.
        cases = [(_case(3.5, 36., 1)[0], BinnedEmission(edges, -np.diff(tail))),
                 _case(12., .36, 2),
                 (_case(12., 36., 1)[0], BinnedEmission([0., 2., 6.], [1.5e14, .7e14])),
                 _case(7., 36., 1)]
        batch = solve_crossflow_exteriors(iter(cases))
        self.assertIsInstance(batch, tuple)
        self.assertEqual([item.layer.branch for item in batch], ["B", "C", "A", "A"])
        self.assertGreater(batch[0].layer.returned_flux_m2_s, 0.)
        self.assertLess(batch[0].edge_mismatch, 3.e-4)
        self.assertAlmostEqual(batch[0].layer.wall_potential_v, 10.92269, delta=2.e-4)
        for result, case in zip(batch, cases):
            single = solve_crossflow_exterior(*case)
            np.testing.assert_array_equal(result.potential_v, single.potential_v)
            np.testing.assert_array_equal(result.layer.inward_vdf_s_m4, single.layer.inward_vdf_s_m4)
            self.assertEqual(result.density_error, single.density_error)
            self.assertEqual(result.edge_mismatch, single.edge_mismatch)

    def test_rejected_exterior_identifies_index_and_residuals(self):
        # A layer alone is possible at this low drift. The rising
        # outer profile violates the momentum tolerance at its knots.
        wind = FixedReservoir((MaxwellianElectrons(8.7e6, 12., 34.e3),), 8.7e6, 34.e3)
        edges = 80.*np.linspace(0., 1., 17)**2
        tail = 1.05e12*np.exp(-edges/2.2)
        tail[-1] = 0.
        with self.assertRaisesRegex(ArithmeticError, r"cases\[1\].*density error.*pressure error.*limit"):
            solve_crossflow_exteriors([_case(7., 36., 1), (wind, BinnedEmission(edges, -np.diff(tail)))])

    def test_empty_and_bad_case(self):
        self.assertEqual(solve_crossflow_exteriors([]), ())
        with self.assertRaisesRegex(ValueError, r"cases\[1\]"):
            solve_crossflow_exteriors([_case(7., 36., 1), _case(7., 0., 1)])
        with self.assertRaisesRegex(ValueError, r"cases\[1\]"):
            solve_crossflow_exteriors([_case(7., 36., 1), (_case(12., 36., 1)[0], BinnedEmission([0., 1.], [0.]))])
