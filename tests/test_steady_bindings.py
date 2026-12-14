"""Boundary and ownership checks for the steady model's C interface."""

import copy
from dataclasses import replace
import gc
import unittest
import weakref

import numpy as np

from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, disk_projection_weights,
    edge_inward_table, solve_crossflow_disk,
)
from sheath_model._constants import ME, QE


class SteadyBindingsTests(unittest.TestCase):
    def test_projected_solution_lifetime(self):
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 12., 400.e3),), 20.e6, 400.e3, 10.)
        source = MaxwellianEmission(36.e-6 / QE, 2.2)
        disk = solve_crossflow_disk(wind, source)
        owner = weakref.ref(disk._solution)
        layer = disk.layer
        heights = np.arange(20., dtype=np.float32)[::2]
        profile = disk.profile_at(heights)
        clone = copy.deepcopy(disk)
        del disk
        gc.collect()
        np.testing.assert_array_equal(clone.profile_at(heights).potential_v, profile.potential_v)
        plane = clone.exterior_at(0.)
        del clone
        gc.collect()
        self.assertIsNone(owner())
        # Arrays returned to Python survive the release of the Fortran solution.
        np.testing.assert_array_equal(plane.inward_vdf_s_m4, layer.inward_vdf_s_m4)
        np.testing.assert_allclose(profile.potential_v[0], layer.wall_potential_v, atol=1.e-8)
        self.assertTrue(profile.potential_v.flags.owndata)
        self.assertTrue(layer.inward_speed_mps.flags.owndata)
        with self.assertRaises(ValueError):
            edge_inward_table(replace(layer, speed_weights_mps=layer.speed_weights_mps[1:]), ME)

    def test_strided_arrays_and_rank_checks(self):
        args = dict(height_m=1., radius_m=2., transverse_speed_mps=3.)
        edges = np.arange(1, 10, dtype=np.float32)[::2]
        a = disk_projection_weights(edges, **args)
        b = disk_projection_weights(edges.tolist(), **args)
        np.testing.assert_array_equal(a.mean, b.mean)
        np.testing.assert_array_equal(a.field_per_m, b.field_per_m)
        with self.assertRaises(ValueError):
            disk_projection_weights(edges[:, None], **args)
