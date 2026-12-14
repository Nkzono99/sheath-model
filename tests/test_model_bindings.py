"""Array shape, ordering and callback checks across the shared Fortran ABI."""

from dataclasses import replace
import unittest

import numpy as np

from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, ion_density_ratio, maxwellian_gyro_escape,
    planar_charge_mode, spherical_charge_mode, steady_outflow_above, trace_electron_orbit, trace_magnetic_connection,
)


class ModelBindingTests(unittest.TestCase):
    def test_strided_ions_and_charge_modes(self):
        phi = np.arange(24.).reshape(4, 6).T[::2, ::-1]
        np.testing.assert_allclose(ion_density_ratio(phi, 48.), (1 - phi/48.)**-0.5)
        self.assertEqual(ion_density_ratio(phi[:0], 48.).shape, (0, 4))
        with self.assertRaises(ValueError):
            ion_density_ratio([], -1.)
        z = np.arange(6.)[::2]
        q = np.array([1., 0., -1.])[::-1]
        for mode, params in ((planar_charge_mode, (0., 1.)), (spherical_charge_mode, (2., 1, 2.))):
            expected = mode(*params, z.copy(), q.copy())
            actual = mode(*params, z, q)
            for key in vars(expected):
                np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
            with self.assertRaises(ValueError):
                mode(*params, z[:, None], q)
        with self.assertRaises(ValueError):
            spherical_charge_mode(1., 2**32, 1., z, q)

    def test_cartesian_shapes_and_strides(self):
        r = np.array([2., 0., 0.])[::-1]
        b = np.array([0., 0., 1.])
        line = trace_magnetic_connection(r, -b, b, 1.)
        np.testing.assert_array_equal(line.footpoint_m, b)
        source = MaxwellianEmission(1.e12, 2.)
        speed = np.arange(6.)[::-2]*1.e5
        actual = maxwellian_gyro_escape(line, source, speed)
        expected = maxwellian_gyro_escape(line, source, speed.copy())
        np.testing.assert_array_equal(actual.outward_vdf_s_m4, expected.outward_vdf_s_m4)
        for invalid in (b[:2], b[:, None], np.ones(4)):
            with self.assertRaises(ValueError):
                trace_electron_orbit(r, invalid, -b, b, 1.)
            with self.assertRaises(ValueError):
                trace_magnetic_connection(r, -b, invalid, 1.)
            with self.assertRaises(ValueError):
                replace(line, normal=invalid).ballistic_source(1.)

    def test_spectrum_receives_the_native_threshold(self):
        class CustomSpectrum:
            def flux_above(self, energy):
                return 1.e12/(1. + energy)

        wind = FixedReservoir((MaxwellianElectrons(1.e6, 3.),), 1.e6, 4.e5)
        for threshold, limit in ((0., 5.), (7., 9.)):
            result = steady_outflow_above(wind, CustomSpectrum(), wall_potential_v=2.,
                                          minimum_potential_v=-3., threshold_ev=threshold)
            self.assertEqual(result.emitted_flux_m2_s, 1.e12/(1. + limit))
