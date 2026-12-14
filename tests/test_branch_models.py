"""Fixed-reservoir branch models against independent integrals and paper cases."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import dawsn, erfcx

from sheath_model import (
    BinnedEmission,
    FixedReservoir,
    KappaElectrons,
    MaxwellianElectrons,
    MaxwellianEmission,
    OuterWellSeed,
    classify_branch,
    replacement_targets,
    solve_finite_column,
    solve_presheath,
    turning_field_difference,
)
from sheath_model._constants import EPS0, ME, QE
from tests._outer_reference import OuterProfile, ScaledProfile, segment_exponents, ReferenceOrbits


def wind(temperature):
    return FixedReservoir((MaxwellianElectrons(20e6, temperature, 400e3),), 20e6, 400e3, 10.0)


def grazing(elevation_deg, drift_fraction):
    """5 cm^-3, 12 eV wind at 400 km/s and 4.5 uA/m^2 emission, projected on the surface normal."""
    normal = np.sin(np.radians(elevation_deg))
    reservoir = FixedReservoir((MaxwellianElectrons(5e6, 12.0, drift_fraction*400e3*normal),), 5e6, 400e3*normal)
    return reservoir, MaxwellianEmission(4.5e-6*normal/QE, 2.2)


def still(elevation_deg, temperature=12.0):
    """8.7 cm^-3 wind (12 eV unless given) without electron drift and 64 cm^-3, 2.2 eV emission at a solar
    elevation."""
    normal = np.sin(np.radians(elevation_deg))
    flux = 64e6*normal*np.sqrt(2*QE*2.2/ME)/(2*np.sqrt(np.pi))
    return (FixedReservoir((MaxwellianElectrons(8.7e6, temperature, 0.0),), 8.7e6, 468e3*normal),
            MaxwellianEmission(flux, 2.2))


def flowing(elevation_deg, temperature=12.0):
    """still() with the electrons drifting at the ion speed, so that the far reservoir carries no current."""
    reservoir, emission = still(elevation_deg, temperature)
    electrons = MaxwellianElectrons(reservoir.ion_density_m3, temperature, reservoir.ion_speed_mps)
    return FixedReservoir((electrons,), reservoir.ion_density_m3, reservoir.ion_speed_mps), emission


class BranchModelsTest(unittest.TestCase):
    def test_custom_emission_uses_the_same_valley_and_integral(self):
        reservoir = FixedReservoir((MaxwellianElectrons(18e6, 5.0, 400e3), KappaElectrons(2e6, 8., 3.)),
                                   20e6, 400e3, 10.0, 1.5, electron_mass_kg=1.1*ME)
        source = MaxwellianEmission(36e-6/QE, 2.2)

        class Exponential:
            def flux_above(self, barrier_ev):
                return source.flux_m2_s*np.exp(-barrier_ev/source.temperature_ev)

            def differential_flux(self, energy_ev):
                return self.flux_above(energy_ev)/source.temperature_ev

        native = classify_branch(reservoir, source)
        custom = classify_branch(reservoir, Exponential(), scan_points=32)
        self.assertIn(native.outcome, ("A", "B"))
        self.assertEqual(custom.outcome, native.outcome)
        self.assertAlmostEqual(custom.neutral_depth_v, native.neutral_depth_v, places=10)
        self.assertAlmostEqual(custom.emission_barrier_ev, native.emission_barrier_ev, places=10)
        self.assertAlmostEqual(custom.ratio, native.ratio, places=10)
        self.assertAlmostEqual(custom.effective_emission_temperature_ev, 2.2, places=10)
        self.assertAlmostEqual(turning_field_difference(reservoir, source, 1.2, 2.3, 1.0),
                               turning_field_difference(reservoir, Exponential(), 1.2, 2.3, 1.0), places=12)

        class Invalid(Exponential):
            def differential_flux(self, energy_ev):
                raise RuntimeError("bad spectrum sample")

        with self.assertRaisesRegex(RuntimeError, "bad spectrum sample"):
            classify_branch(reservoir, Invalid())
        with self.assertRaisesRegex(RuntimeError, "bad spectrum sample"):
            turning_field_difference(reservoir, Invalid(), 1.2, 2.3, 1.0)

        class Unbounded(Exponential):
            def flux_above(self, barrier_ev):
                return source.flux_m2_s

        with self.assertRaisesRegex(ValueError, "bracket"):
            classify_branch(reservoir, Unbounded())

    def test_spectrum_arrays_and_empty_branch(self):
        source = BinnedEmission((0., 0.5, 1.0, 2.), (2., 3., 0.))
        values = np.arange(12).reshape(3, 4)[:, ::-2]/10
        np.testing.assert_allclose(source.differential_flux(values),
                                   [[source.differential_flux(k) for k in row] for row in values])
        shifts = np.array([[0.], [0.2]])
        limits = np.array([0., 0.75, np.inf])
        integrals = source.speed_integral(shifts, 0., limits)
        self.assertEqual(integrals.shape, (2, 3))
        for i, shift in enumerate(shifts[:, 0]):
            for j, limit in enumerate(limits):
                top = min(limit, np.sqrt(1. - shift))
                expected = quad(lambda w: source.differential_flux(w*w + shift), 0., top,
                                points=[np.sqrt(0.5 - shift)])[0]
                self.assertAlmostEqual(integrals[i, j], expected, places=9)
        self.assertEqual(source.differential_flux(np.empty((0, 2))).shape, (0, 2))
        result = classify_branch(wind(5), BinnedEmission([0., 1.], [0.]))
        self.assertEqual(result.outcome, "no_current")
        self.assertIsNone(result.neutral_depth_v)
        self.assertIsNone(result.ratio)

    def test_neutral_valley_boundary_and_flux(self):
        emission = MaxwellianEmission(36e-6/QE, 2.2)
        self.assertEqual(classify_branch(wind(4), emission).outcome, "B")
        self.assertEqual(classify_branch(wind(5), emission).outcome, "A")
        threshold = brentq(lambda te: classify_branch(wind(te), emission).ratio-1, 4, 5)
        self.assertAlmostEqual(threshold, 4.6426455, places=5)
        reservoir = wind(threshold)
        marginal = classify_branch(reservoir, emission)
        self.assertEqual(marginal.outcome, "marginal")
        self.assertAlmostEqual(marginal.effective_emission_temperature_ev, 2.2, places=12)
        depth = marginal.neutral_depth_v
        incoming = quad(lambda v: v*reservoir.phase(v), np.sqrt(depth), 40)[0]*reservoir.speed_unit
        self.assertAlmostEqual((incoming-reservoir.ion_flux_m2_s)/emission.flux_above(marginal.emission_barrier_ev),
                               1.0, places=12)
        # The local boundary cancels the emission amplitude for a Maxwellian.
        reduced = classify_branch(reservoir, MaxwellianEmission(4.5e-6/QE, 2.2))
        self.assertAlmostEqual(reduced.ratio, marginal.ratio, places=12)

    def test_maxwellian_ratio_closed_forms(self):
        # docs/model.md 3.1: R = (T_e/T_em)[1 + sqrt(pi) u erfcx(b - u) - 2 sqrt(pi) Gamma_i e^{(b-u)^2}/(n v_th)],
        # and without drift R = (n_em,m/n_bg,m)(T_e/T_em)^{1/2} with the densities crossing the valley.
        for te, drift, ion_speed, tem, outcome in ((10.0, 0.0, 100e3, 2.2, "A"), (10.0, 400e3, 200e3, 1.0, "A"),
                                                   (20.0, -200e3, 100e3, 5.0, "A"), (5.0, 500e3, 30e3, 8.0, "B")):
            with self.subTest(te=te, drift=drift):
                reservoir = FixedReservoir((MaxwellianElectrons(5e6, te, drift),), 5e6, ion_speed)
                criterion = classify_branch(reservoir, MaxwellianEmission(4.5e-6/QE, tem))
                self.assertEqual(criterion.outcome, outcome)
                thermal = np.sqrt(2*QE*te/ME)
                u = drift/thermal
                b = np.sqrt(criterion.neutral_depth_v/te)
                closed = te/tem*(1 + np.sqrt(np.pi)*u*erfcx(b - u)
                                 - 2*np.sqrt(np.pi)*reservoir.ion_flux_m2_s/(5e6*thermal)*np.exp((b - u)**2))
                self.assertAlmostEqual(criterion.ratio/closed, 1.0, places=10)
                if drift == 0:
                    escape = reservoir.inward_flux(criterion.neutral_depth_v) - reservoir.ion_flux_m2_s
                    emitted = escape*np.sqrt(np.pi*ME/(2*QE*tem))
                    wind_density = 2.5e6*np.exp(-criterion.neutral_depth_v/te)
                    self.assertAlmostEqual(criterion.ratio/(emitted/wind_density*np.sqrt(te/tem)), 1.0, places=10)

    def test_non_maxwellian_inputs_and_field_identity(self):
        population = KappaElectrons(20e6, 8.0, 3.0)
        reservoir = FixedReservoir((population,), 20e6, 400e3)
        density = quad(lambda v: reservoir.phase(np.sqrt(0.2+v*v)), 0, np.inf)[0]
        self.assertAlmostEqual(reservoir.passing_density(0.2)/density, 1.0, places=12)
        emission = BinnedEmission((0.0, 2.0, 8.0, 10.0), (1e13, 2e13, 0))
        self.assertEqual(emission.flux_above(2.0), 2e13)
        self.assertEqual(emission.flux_above(8.0), 0.0)
        for low, high, flux in ((0, 2, 1e13), (2, 8, 2e13), (8, 10, 0)):
            self.assertAlmostEqual(quad(emission.differential_flux, low, high)[0]/1e13, flux/1e13, places=10)
        self.assertAlmostEqual(emission.differential_flux(2-1e-9)/emission.differential_flux(2+1e-9), 1, places=6)
        # A tabulated exponential is reproduced, so the criterion matches the Maxwellian source.
        edges = np.arange(31, dtype=float)
        tabulated = BinnedEmission(edges, -36e-6/QE*np.diff(np.exp(-edges)))
        shape = classify_branch(reservoir, tabulated)
        exact = classify_branch(reservoir, MaxwellianEmission(36e-6/QE, 1.0))
        self.assertEqual(shape.outcome, "A")
        self.assertAlmostEqual(shape.emission_barrier_ev, exact.emission_barrier_ev, places=9)
        self.assertAlmostEqual(shape.ratio, exact.ratio, places=9)
        self.assertAlmostEqual(shape.effective_emission_temperature_ev, 1.0, places=9)
        offset, depth, barrier = 1.0, 1.2, 2.3

        def integrand(t):
            photo = 2*emission.differential_flux(barrier-t)/reservoir.speed_unit
            return np.sqrt(offset-t)*(photo-reservoir.phase(np.sqrt(depth-t)))

        expected = 4*QE/EPS0 * quad(integrand, 0, offset, points=[barrier-2])[0]
        self.assertAlmostEqual(turning_field_difference(reservoir, emission, depth, barrier, offset),
                               expected, places=11)

    def test_binned_reconstruction_keeps_bins_and_exponentials(self):
        edges = np.r_[0, 1e-3*10**(np.arange(145)/24)]
        bins = 1e13*(0.7*-np.diff(np.exp(-edges/2.2)) + 0.3*-np.diff(np.exp(-edges/8.0)))
        bins[59] = 0
        emission = BinnedEmission(edges, bins)
        for k in range(50, 70):
            integral = quad(emission.differential_flux, edges[k], edges[k+1], epsabs=0, epsrel=1e-12)[0]
            self.assertLessEqual(abs(integral - bins[k]), 1e-9*max(bins[k], 1e-3*bins[50]))
        self.assertEqual(emission.differential_flux(0.5*(edges[59]+edges[60])), 0.0)
        exponential = BinnedEmission(edges, 1e13*-np.diff(np.exp(-edges/2.2)))
        energies = np.array([0.5, 2.2, 9.14, 30.0])
        np.testing.assert_allclose(exponential.differential_flux(energies), 1e13/2.2*np.exp(-energies/2.2),
                                   rtol=1e-10)
        self.assertAlmostEqual(exponential.barrier(1e13*np.exp(-9.14/2.2)), 9.14, places=12)
        # The binned exponential gives the Maxwellian solution.
        flux = 36e-6/QE
        reference = solve_finite_column(wind(4), MaxwellianEmission(flux, 2.2), 56.5, points=513)
        binned = solve_finite_column(wind(4), BinnedEmission(edges, flux*-np.diff(np.exp(-edges/2.2))), 56.5,
                                     points=513)
        self.assertEqual(binned.branch, reference.branch)
        self.assertAlmostEqual(binned.potential_v[0], reference.potential_v[0], places=9)
        self.assertAlmostEqual(np.min(binned.potential_v), np.min(reference.potential_v), places=9)

    def test_mixed_binned_presheath_against_reference_walls(self):
        # Same two-temperature data as binned_cross_check in test/test_fixed_reservoir.f90.
        edges = np.r_[0., 1e-3*10**(np.arange(145)/24)]
        bins = -np.diff(0.95*np.exp(-edges/2.2) + 0.05*np.exp(-edges/3.0))
        for temperature, current, branch, wall, minimum in (
            (4., 0.3e-6, "C", -0.9489244751645354, -0.9489244751645354),
            (5., 36e-6, "A", 8.93623119157608, -0.3942228794189268),
        ):
            reservoir, emission = wind(temperature), BinnedEmission(edges, current/QE*bins)
            solution = solve_presheath(reservoir, emission, branch, order=48, far_tau=10)
            self.assertEqual(solution.branch, branch)
            self.assertAlmostEqual(solution.wall_potential_v, wall, places=9)
            self.assertAlmostEqual(solution.minimum_potential_v, minimum, places=9)
            escape = emission.flux_above(solution.wall_potential_v - solution.minimum_potential_v)
            incoming = reservoir.inward_flux(-solution.minimum_potential_v)
            self.assertLess(abs(incoming - escape - reservoir.ion_flux_m2_s)/reservoir.ion_flux_m2_s, 1e-10)

    def test_finite_column_against_short_and_tall_reference_cases(self):
        hot = MaxwellianEmission(36e-6/QE, 2.2)
        short = solve_finite_column(wind(4), hot, 10.5, points=513)
        self.assertEqual(short.branch, "B")
        self.assertAlmostEqual(short.monotone_max_height_m, 14.555, places=2)
        self.assertTrue(np.all(short.field_v_m > 0))
        tall = solve_finite_column(wind(4), hot, 56.5, points=1025)
        self.assertEqual(tall.branch, "A")
        self.assertAlmostEqual(tall.minimum_height_m, 44.865, places=2)
        self.assertAlmostEqual(np.min(tall.potential_v), -0.149, places=3)
        self.assertAlmostEqual(tall.z_m[-1], 56.5, places=8)
        self.assertAlmostEqual(tall.potential_v[-1], 0.0, places=12)
        self.assertLess(tall.field_v_m[-1], 0)
        mono = solve_finite_column(wind(2.75), hot, 56.5, points=513)
        self.assertEqual(mono.branch, "B")
        self.assertAlmostEqual(np.interp(0.65*56.5, mono.z_m, mono.potential_v), 0.534, delta=0.005)

    def test_finite_column_height_is_bounded_without_a_neutral_level(self):
        # At 30 degrees the top field reaches zero while the top still carries charge: the longest turning orbit is
        # 49.6 m and no taller column exists.
        reservoir, emission = still(30.0)
        column = solve_finite_column(reservoir, emission, 48.0, points=513)
        self.assertEqual(column.branch, "A")
        self.assertAlmostEqual(column.potential_v[0], 1.59264, places=4)
        self.assertAlmostEqual(column.z_m[-1], 48.0, places=8)
        self.assertLess(column.field_v_m[-1], 0)
        for height in (60.0, 1000.0):
            with self.assertRaises(ArithmeticError):
                solve_finite_column(reservoir, emission, height, points=513)
        # At 20 degrees the field and the charge vanish together below the top, and that level takes any height.
        reservoir, emission = still(20.0)
        edge = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
        column = solve_finite_column(reservoir, emission, 1000.0, points=513)
        self.assertAlmostEqual(column.z_m[-1], 1000.0, places=8)
        self.assertTrue(np.all(np.diff(column.z_m) > 0))
        self.assertAlmostEqual(column.potential_v[0], edge.wall_potential_v, places=3)
        self.assertAlmostEqual(np.min(column.potential_v), edge.minimum_potential_v, places=3)
        self.assertAlmostEqual(np.interp(500.0, column.z_m, column.potential_v), edge.band_potential_v, delta=5e-3)

    def test_finite_column_auto_turns_when_negative_wall_cannot_span(self):
        # A matching plane 8.5 m above the surface of a 10 eV box sees the surface emission attenuated by the
        # descent to the plane. Every emitted electron escapes at 0 V, but the monotone negative-wall branch
        # reaches only about 27 m, so the auto search must go on to the turning root.
        mass = 9.1093837015e-31/0.000544617021778308
        box = FixedReservoir((MaxwellianElectrons(2e7, 10.0, 4e5),), 2e7, 4e5, 10.0, 1.0, mass)
        plane = MaxwellianEmission(36e-6/QE*np.exp(-(6.35782705+2.01612511)/2.2), 2.2)
        with self.assertRaises(ArithmeticError):
            solve_finite_column(box, plane, 48.0, branch="C", points=257)
        auto = solve_finite_column(box, plane, 48.0, points=257)
        turning = solve_finite_column(box, plane, 48.0, branch="A", points=257)
        self.assertEqual(auto.branch, "A")
        self.assertAlmostEqual(auto.potential_v[0], -2.0161, delta=2e-4)
        self.assertEqual(auto.potential_v[0], turning.potential_v[0])
        self.assertAlmostEqual(auto.monotone_max_height_m, 27.19, delta=0.01)
        self.assertEqual(auto.monotone_max_height_m, turning.monotone_max_height_m)

    def test_plane_just_above_a_valley_joins_a_and_c(self):
        # The same plane with 3% less emission: the valley above it is gone and the plane is the lowest point (C),
        # with the electron-rich layer of the former valley inside its sheath. The outer-region C edge is the
        # ion-rich-to-neutral point above that layer, and the plane is where every emitted electron escapes for zero
        # current, as in the finite column. With 1% less emission the valley stays just above the plane (A).
        mass = 9.1093837015e-31/0.000544617021778308
        box = FixedReservoir((MaxwellianElectrons(2e7, 10.0, 4e5),), 2e7, 4e5, 10.0, 1.0, mass)
        weak = MaxwellianEmission(0.97*4.995e12, 2.2)
        column = solve_finite_column(box, weak, 48.0, branch="C", points=257)
        outer = solve_presheath(box, weak, "C", order=48, far_tau=10)
        self.assertAlmostEqual(outer.wall_potential_v, column.potential_v[0], places=9)
        self.assertAlmostEqual(outer.wall_potential_v, -2.13618, places=4)
        self.assertLess(outer.sheath_field_v_m[0], 0)
        self.assertAlmostEqual(outer.sheath_field_v_m[0], column.field_v_m[0], delta=2e-3)
        self.assertLess(abs(outer.current_residual_a_m2), 1e-12)
        with self.assertRaises(ArithmeticError):
            solve_presheath(box, weak, "A", order=48, far_tau=10)
        # Every emitted electron escapes at 0 V, so no monotone outer solution carries zero current.
        with self.assertRaisesRegex(ArithmeticError, "escapes at 0 V"):
            solve_presheath(box, weak, "B_nw", order=48, far_tau=10)
        near = MaxwellianEmission(0.99*4.995e12, 2.2)
        inner = solve_presheath(box, near, "A", order=48, far_tau=10)
        self.assertGreater(inner.sheath_field_v_m[0], 0)
        self.assertAlmostEqual(inner.wall_potential_v, -2.04151, places=4)
        with self.assertRaises(ArithmeticError):
            solve_presheath(box, near, "C", order=48, far_tau=10)

    def test_outer_valley_matching_and_replacement_targets(self):
        # The outer region replaces an electron by the far distribution moving the same way, and an orbit below the
        # far 0 V by the far zero-speed value.
        reservoir = wind(4)
        emission = MaxwellianEmission(36e-6/QE, 2.2)
        energies = np.array([-1.0, 0.0, 0.25, 1.0])
        outward, inward = replacement_targets(reservoir, energies)
        speed = np.sqrt(np.maximum(energies, 0.0))
        np.testing.assert_allclose(outward, [reservoir.phase(-v) for v in speed], rtol=1e-14)
        np.testing.assert_allclose(inward, [reservoir.phase(v) for v in speed], rtol=1e-14)
        flux = reservoir.inward_flux(0.1487) - reservoir.ion_flux_m2_s
        seed = OuterWellSeed(0.1487, 0.0054, 0.0038, flux)
        outer = solve_presheath(reservoir, emission, "B_out", seed=seed, nodes=33, order=48, far_tau=10)
        self.assertAlmostEqual(outer.wall_potential_v, 9.2037335, places=6)
        self.assertAlmostEqual(outer.band_potential_v, -0.1433188, places=6)
        self.assertAlmostEqual(outer.minimum_potential_v, -0.1487103, places=6)
        self.assertAlmostEqual(outer.outer_well_seed.minimum_tau, 0.00384048, places=7)
        path = outer.outer_well_seed.turning_path
        self.assertEqual(len(path), 33)
        self.assertEqual((path[0][0], path[-1][0]), (0.0, 1.0))
        continued = solve_presheath(reservoir, emission, seed=outer.outer_well_seed, nodes=33, order=48, far_tau=10)
        self.assertEqual(continued.branch, "B_out")
        self.assertAlmostEqual(continued.minimum_potential_v, outer.minimum_potential_v, places=8)
        with self.assertRaisesRegex(ValueError, "path"):
            bad = OuterWellSeed(0.1487, 0.0054, 0.0038, flux, path[::-1])
            solve_presheath(reservoir, emission, "B_out", seed=bad)
        self.assertLess(abs(outer.current_residual_a_m2), 1e-12)
        self.assertLess(outer.outer_neutrality_residual_m3, 20.0)
        self.assertLess(abs(outer.outer_potential_v[-1]), 2e-4)
        self.assertTrue(np.all(np.diff(outer.sheath_z_m) > 0))
        self.assertAlmostEqual(outer.sheath_potential_v[0], outer.wall_potential_v)
        # The emission turning between the edge and the valley returns to the wall partly replaced.
        returned = outer.replaced_return_energy_ev
        self.assertAlmostEqual(returned[0], -outer.band_potential_v, places=12)
        self.assertAlmostEqual(returned[-1], -outer.minimum_potential_v, places=12)
        # At 3.5 eV the edge is above 0 V over the outer valley; a seed near the solution picks it directly.
        crossing = solve_presheath(wind(3.5), emission, "B_out", seed=OuterWellSeed(0.0245, 0.04, 0.11, flux),
                                   far_tau=8)
        self.assertAlmostEqual(crossing.wall_potential_v, 9.455527, places=5)
        self.assertAlmostEqual(crossing.band_potential_v, 0.0155682, places=6)
        self.assertAlmostEqual(crossing.minimum_potential_v, -0.0245302, places=6)
        self.assertAlmostEqual(crossing.outer_well_seed.minimum_tau, 0.109832, places=5)

    def test_inner_well_and_negative_wall_outer_matching(self):
        inner = solve_presheath(wind(5), MaxwellianEmission(36e-6/QE, 2.2), "A", order=48, far_tau=10)
        self.assertAlmostEqual(inner.minimum_potential_v, -0.4277, places=4)
        self.assertAlmostEqual(inner.wall_potential_v, 8.71428, places=4)
        self.assertLess(inner.minimum_potential_v, inner.band_potential_v)
        # Slow emission is replaced first, so the outer potential overshoots 0 V before it returns.
        outer = inner.outer_potential_v
        self.assertEqual(outer[0], inner.band_potential_v)
        self.assertGreater(np.max(outer), 0.02)
        self.assertTrue(np.all(np.diff(outer[:np.argmax(outer)]) > 0))
        self.assertLess(abs(outer[-1]), 1e-3)
        weak = solve_presheath(wind(4), MaxwellianEmission(0.3e-6/QE, 2.2), "C", order=48, far_tau=10)
        self.assertEqual(weak.wall_potential_v, weak.minimum_potential_v)
        self.assertTrue(np.all(weak.sheath_field_v_m < 0))
        self.assertLess(abs(weak.current_residual_a_m2), 1e-12)
        # Without a branch the criterion (A) and the escape at 0 V (all of the weak emission) pick the first try.
        auto = solve_presheath(wind(5), MaxwellianEmission(36e-6/QE, 2.2), order=48, far_tau=10)
        self.assertEqual((auto.branch, auto.wall_potential_v), ("A", inner.wall_potential_v))
        auto = solve_presheath(wind(4), MaxwellianEmission(0.3e-6/QE, 2.2), order=48, far_tau=10)
        self.assertEqual((auto.branch, auto.wall_potential_v), ("C", weak.wall_potential_v))

    def test_valley_above_a_negative_wall_and_edge_near_the_far_potential(self):
        # At 6 degrees the wind electrons outrun the emission at 0 V: the wall is negative, the valley lies below it
        # and the fields are weak. No monotone column reaches the height, so the default branch has to go on to A.
        reservoir, emission = grazing(6.0, 1.0)
        inner = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
        self.assertAlmostEqual(inner.wall_potential_v, -4.82137, places=4)
        self.assertAlmostEqual(inner.minimum_potential_v, -6.13898, places=4)
        self.assertAlmostEqual(inner.band_potential_v, -2.55868, places=4)
        column = solve_finite_column(reservoir, emission, 300.0, points=513)
        self.assertEqual(column.branch, "A")
        self.assertAlmostEqual(column.potential_v[0], inner.wall_potential_v, places=3)
        self.assertAlmostEqual(np.min(column.potential_v), inner.minimum_potential_v, places=3)
        self.assertAlmostEqual(column.monotone_max_height_m, 1.8243, places=3)
        with self.assertRaises(ArithmeticError):
            solve_finite_column(reservoir, emission, 300.0, branch="C", points=513)
        # At 5 degrees the ions enter at about the sound speed and their density follows the potential as fast as
        # the electrons': the sheath is solved, but the outer neutral root vanishes as the emission is replaced.
        with self.assertRaisesRegex(ArithmeticError, "root vanishes"):
            solve_presheath(*grazing(5.0, 1.0), "A", order=48, far_tau=10)
        # Without drift the neutral edge is just below the far potential and few valley depths have one.
        reservoir, emission = grazing(30.0, 0.0)
        inner = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
        self.assertAlmostEqual(inner.band_potential_v, -0.131911, places=5)
        column = solve_finite_column(reservoir, emission, 300.0, points=513)
        self.assertAlmostEqual(column.potential_v[0], inner.wall_potential_v, places=5)
        self.assertAlmostEqual(np.min(column.potential_v), inner.minimum_potential_v, places=5)

    def test_positive_edge_over_a_negative_valley(self):
        # Without drift at 30 degrees the neutral edge is positive above a negative valley. Far electrons with
        # -phi <= E < 0 turn on both sides of the potential hill and hold the zero-speed far value. The escaping
        # emission is replaced at a fixed rate in time, slow electrons first, so the outer potential rises past the
        # edge before it falls to the far 0 V.
        reservoir, emission = still(30.0)
        solution = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
        self.assertAlmostEqual(solution.wall_potential_v, 1.5957096, places=6)
        self.assertAlmostEqual(solution.minimum_potential_v, -0.7895579, places=6)
        self.assertAlmostEqual(solution.band_potential_v, 0.1652437, places=6)
        outer, taus = solution.outer_potential_v, solution.outer_tau
        self.assertEqual(outer[0], solution.band_potential_v)
        self.assertAlmostEqual(np.max(outer), 0.83276, places=4)
        self.assertTrue(np.all(outer > 0))
        self.assertLess(outer[-1], 2e-3)
        self.assertEqual(solution.replaced_return_energy_ev.size, 0)

        # Rebuild the outer distribution from the far wind and the emission and integrate it directly. The
        # replacement exponent is the time along the orbit in units of sqrt(T_e) / (distance unit).
        depth, wall = -solution.minimum_potential_v, solution.wall_potential_v
        temperature, flux = emission.temperature_ev, emission.flux_m2_s
        speed, density = reservoir.speed_unit, reservoir.ion_density_m3
        clock = np.sqrt(12.0)

        def emitted(energy):
            return 2*flux/(temperature*speed)*np.exp(-(energy+wall)/temperature)

        def residence(energy, end):
            return quad(lambda t: clock/np.sqrt(energy + np.interp(t, taus, outer)), 0.0, end,
                        points=taus[(taus > 0) & (taus < end)], epsabs=1e-13, epsrel=1e-10, limit=400)[0]

        for k in (0, 5, 30, 59, 92):
            tau, phi = taus[k], outer[k]

            def outward(v):
                energy = v*v - phi
                if energy < 0:
                    return reservoir.phase(0.0)
                far = reservoir.phase(-np.sqrt(energy))
                if energy < depth:
                    return far
                return far + np.exp(-residence(energy, tau))*(emitted(energy) - far)

            def inward(v):
                return reservoir.phase(np.sqrt(max(v*v - phi, 0.0)))

            points = [np.sqrt(phi), np.sqrt(phi + depth)]
            electrons = (quad(inward, 0, 40, points=points, epsabs=0, epsrel=1e-11, limit=200)[0]
                         + quad(outward, 0, 40, points=points, epsabs=0, epsrel=1e-11, limit=200)[0])
            self.assertLess(abs(electrons - reservoir.ion_density(phi))/density, 1e-7)

        # At 39 degrees the valley is just below 0 V and the outer potential still returns to it.
        near = solve_presheath(*still(39.0), "A", order=48, far_tau=10)
        self.assertAlmostEqual(near.minimum_potential_v, -0.0085115, places=6)
        self.assertLess(abs(near.outer_potential_v[-1]), 2e-3)

    def test_positive_valley_returns_replaced_emission(self):
        # Without drift at 60 degrees the valley is above 0 V. Emission that crosses it with -phi_m <= E < 0 turns in
        # the outer region and comes back to the wall partly replaced by the far zero-speed value, so the sheath and
        # the outer profile are solved together. Rebuild the returning distribution orbit by orbit.
        reservoir, emission = still(60.0)
        solution = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
        self.assertAlmostEqual(solution.wall_potential_v, 5.624473, places=5)
        self.assertAlmostEqual(solution.minimum_potential_v, 1.566301, places=5)
        self.assertAlmostEqual(solution.band_potential_v, 2.274890, places=5)
        valley, wall = solution.minimum_potential_v, solution.wall_potential_v
        temperature, flux = emission.temperature_ev, emission.flux_m2_s
        speed, density = reservoir.speed_unit, reservoir.ion_density_m3
        clock = np.sqrt(12.0)
        # Beyond the last node the outer potential returns linearly to 0 V over max(1, far_tau / 4).
        taus = np.r_[solution.outer_tau, solution.outer_tau[-1] + 2.5]
        outer = np.r_[solution.outer_potential_v, 0.0]
        rest = reservoir.phase(0.0)

        def emitted(energy):
            return 2*flux/(temperature*speed)*np.exp(-(energy+wall)/temperature)

        def turning(energy):
            k = np.flatnonzero(outer < -energy)[0]
            return brentq(lambda t: np.interp(t, taus, outer) + energy, taus[k-1], taus[k], xtol=1e-15)

        def residence(energy, end):
            inside = taus[(taus > 0) & (taus < end)]
            return quad(lambda t: clock/np.sqrt(energy + np.interp(t, taus, outer)), 0.0, end,
                        points=inside if inside.size else None, epsabs=1e-13, epsrel=1e-11, limit=400)[0]

        def to_turn(energy):
            # On the last linear piece the kinetic energy falls uniformly to zero, so the time there is the
            # distance over half the speed at its start.
            turn = turning(energy)
            last = taus[taus < turn][-1]
            return residence(energy, last) + 2*clock*(turn - last)/np.sqrt(energy + np.interp(last, taus, outer))

        def returned(energy):
            return rest + (emitted(energy) - rest)*np.exp(-2*to_turn(energy))

        table = solution.replaced_return_energy_ev
        self.assertAlmostEqual(table[0], -valley, places=12)
        for energy, value in list(zip(table, solution.replaced_return_flux_m2_s_ev))[1:-1:7]:
            self.assertAlmostEqual(value/(0.5*returned(energy)*speed), 1.0, places=8)
        # Zero current: far electrons above 0 eV and the returning emission balance the escaping emission and ions.
        back = 0.5*speed*quad(returned, -valley, -1e-9, epsabs=0, epsrel=1e-10, limit=200)[0]
        balance = back + reservoir.inward_flux(0.0) - emission.flux_above(wall - valley) - reservoir.ion_flux_m2_s
        self.assertLess(abs(balance)/reservoir.ion_flux_m2_s, 1e-7)
        # The bins between the table energies carry that returning flux.
        bins = solution.replaced_return_bin_flux_m2_s
        self.assertEqual(bins.size, table.size - 1)
        self.assertTrue(np.all(bins > 0))
        self.assertAlmostEqual(np.sum(bins)/back, 1.0, places=7)
        middle = table.size//2
        part = 0.5*speed*quad(returned, table[middle], table[middle + 1], epsabs=0, epsrel=1e-11)[0]
        self.assertAlmostEqual(bins[middle]/part, 1.0, places=7)
        for k in (1, 6, 20):
            tau, phi = taus[k], outer[k]

            def legs(v):
                energy = v*v - phi
                if energy >= 0:
                    far = reservoir.phase(np.sqrt(energy))
                    return 2*far + np.exp(-residence(energy, tau))*(emitted(energy) - far)
                if energy < -valley or turning(energy) < tau:
                    return 2*rest
                there = residence(energy, tau)
                back = 2*to_turn(energy) - there
                return 2*rest + (np.exp(-there) + np.exp(-back))*(emitted(energy) - rest)

            points = [np.sqrt(max(phi - solution.band_potential_v, 0.0)), np.sqrt(max(phi - valley, 0.0)), np.sqrt(phi)]
            electrons = quad(legs, 0, 40, points=points, epsabs=0, epsrel=1e-10, limit=400)[0]
            self.assertLess(abs(electrons - reservoir.ion_density(phi))/density, 1e-7)

    def test_distance_replacement_keeps_the_decoupled_sheath(self):
        # A segment's exponent is its length, or the length from a turning point, for every speed.
        theta, crossed = segment_exponents(np.array([0.5, -0.2, -2.0]), 0.0, 1.0, 0.3, np.sqrt(12.0), 0.0)
        np.testing.assert_allclose(theta, [0.3, 0.3*0.8, 0.0], rtol=1e-15)
        np.testing.assert_array_equal(crossed, [True, False, False])
        # With a valley below 0 V the sheath does not see the outer region: wall, valley and edge are those of the
        # replacement in time, while the outer potential now falls from the edge without rising past it.
        reservoir, emission = still(30.0)
        solution = solve_presheath(reservoir, emission, "A", order=48, far_tau=10, replacement="distance")
        self.assertEqual(solution.replacement, "distance")
        self.assertAlmostEqual(solution.wall_potential_v, 1.5957096, places=6)
        self.assertAlmostEqual(solution.minimum_potential_v, -0.7895579, places=6)
        self.assertAlmostEqual(solution.band_potential_v, 0.1652437, places=6)
        outer, taus = solution.outer_potential_v, solution.outer_tau
        self.assertTrue(np.all(np.diff(outer) <= 0) and np.all(outer > 0) and outer[-1] < 2e-3)
        # Rebuild the outer distribution: the escaping emission relaxes as exp(-tau) whatever its speed.
        depth, wall = -solution.minimum_potential_v, solution.wall_potential_v
        temperature, flux = emission.temperature_ev, emission.flux_m2_s
        speed, density = reservoir.speed_unit, reservoir.ion_density_m3
        for k in (0, 5, 40, 120, taus.size - 20):
            tau, phi = taus[k], outer[k]

            def outward(v):
                energy = v*v - phi
                if energy < 0:
                    return reservoir.phase(0.0)
                far = reservoir.phase(-np.sqrt(energy))
                if energy < depth:
                    return far
                return far + np.exp(-tau)*(2*flux/(temperature*speed)*np.exp(-(energy + wall)/temperature) - far)

            def inward(v):
                return reservoir.phase(np.sqrt(max(v*v - phi, 0.0)))

            points = [np.sqrt(phi), np.sqrt(phi + depth)]
            electrons = (quad(inward, 0, 40, points=points, epsabs=0, epsrel=1e-11, limit=200)[0]
                         + quad(outward, 0, 40, points=points, epsabs=0, epsrel=1e-11, limit=200)[0])
            self.assertLess(abs(electrons - reservoir.ion_density(phi))/density, 1e-7)

    def test_outer_current_follows_the_replacement_source(self):
        # The collisionless sheath carries the wall current to the edge. The replacement creates and removes electrons
        # but not ions, so the current changes across the outer region toward e (n u_d - ion flux) of the far
        # reservoir. With replacement in time the Krook term integrates over velocity to d(flux toward the wall)/dz =
        # (n_e - n_R)/t_conv, n_e = n_i at the neutral nodes and n_R the density of the targets at the local
        # potential; per tau that is clock (n_i - n_R) in units of the far density and speed.
        drift_free = still(30.0)
        current_free = (wind(5), MaxwellianEmission(36e-6/QE, 2.2))
        for (reservoir, emission), far in ((drift_free, -1.0), (current_free, 0.0)):
            solution = solve_presheath(reservoir, emission, "A", order=48, far_tau=10)
            ion = QE*reservoir.ion_flux_m2_s
            current = solution.outer_current_a_m2
            self.assertEqual(current.shape, solution.outer_tau.shape)
            self.assertLess(abs(current[0] - solution.current_residual_a_m2), 1e-9*ion)
            self.assertLess(abs(current[-1]/ion - far), 2e-3)
            unit = QE*reservoir.speed_unit*reservoir.ion_density_m3
            flux = current/unit + reservoir.ion_flux_m2_s/(reservoir.speed_unit*reservoir.ion_density_m3)
            middle = (solution.outer_potential_v[1:] + solution.outer_potential_v[:-1])/2
            clock = np.sqrt(reservoir.electrons[0].temperature_ev)
            targets = []
            for phi in middle:
                bottom = np.sqrt(max(phi, 0.0))
                passing = quad(lambda v: reservoir.phase(np.sqrt(v*v - phi)) + reservoir.phase(-np.sqrt(v*v - phi)),
                               bottom, 40, epsabs=0, epsrel=1e-11, limit=200)[0]
                targets.append(passing + 2*reservoir.phase(0.0)*bottom)
            source = clock*(reservoir.ion_density(middle) - np.array(targets))/reservoir.ion_density_m3
            slope = np.diff(flux)/np.diff(solution.outer_tau)
            # Each slope is a secant over a nonuniform step, first-order accurate at the step midpoint.
            self.assertLess(np.max(np.abs(slope - source)[1:]), 2e-3*np.max(np.abs(source)))

    def test_distance_replacement_returns_emission_by_path_length(self):
        # Without a valley (B_nw, 45 degrees, 3 eV) emitted electrons with -band <= E < 0 turn in the outer region
        # and come back replaced over twice the distance to their turning point.
        reservoir, emission = still(45.0, 3.0)
        solution = solve_presheath(reservoir, emission, "B_nw", order=48, far_tau=10, replacement="distance")
        self.assertAlmostEqual(solution.wall_potential_v, 6.942924, places=5)
        self.assertAlmostEqual(solution.band_potential_v, 2.476909, places=5)
        timed = solve_presheath(reservoir, emission, "B_nw", order=48, far_tau=10)
        self.assertAlmostEqual(timed.wall_potential_v, 6.768137, places=5)
        band, wall = solution.band_potential_v, solution.wall_potential_v
        temperature, flux, speed = emission.temperature_ev, emission.flux_m2_s, reservoir.speed_unit
        # Beyond the last node the outer potential returns linearly to 0 V over max(1, far_tau / 4).
        taus = np.r_[solution.outer_tau, solution.outer_tau[-1] + 2.5]
        outer = np.r_[solution.outer_potential_v, 0.0]
        rest = reservoir.phase(0.0)

        def returned(energy):
            k = np.flatnonzero(outer < -energy)[0]
            turn = brentq(lambda t: np.interp(t, taus, outer) + energy, taus[k-1], taus[k], xtol=1e-15)
            emitted = 2*flux/(temperature*speed)*np.exp(-(energy + wall)/temperature)
            return rest + (emitted - rest)*np.exp(-2*turn)

        table = solution.replaced_return_energy_ev
        self.assertAlmostEqual(table[0], -band, places=12)
        for energy, value in list(zip(table, solution.replaced_return_flux_m2_s_ev))[1:-1:7]:
            self.assertAlmostEqual(value/(0.5*returned(energy)*speed), 1.0, places=8)
        # The turning distance has a kink where the turning point passes a node.
        kinks = np.sort(-outer[1:-1][(outer[1:-1] < band) & (outer[1:-1] > 1e-9)])
        back = 0.5*speed*quad(returned, -band, -1e-9, points=kinks, epsabs=0, epsrel=1e-10, limit=200)[0]
        balance = back + reservoir.inward_flux(0.0) - emission.flux_above(wall - band) - reservoir.ion_flux_m2_s
        self.assertLess(abs(balance)/reservoir.ion_flux_m2_s, 1e-7)
        with self.assertRaisesRegex(ValueError, "replacement must be time, distance or conserving"):
            solve_presheath(reservoir, emission, "B_nw", replacement="length")

    def test_scaled_targets_with_amplitude_one_are_the_plain_targets(self):
        # A share between the laws weights their exponents on a crossed segment and on one with a turning point.
        energy, clock = np.array([0.5, -0.2, -2.0]), np.sqrt(12.0)
        length = segment_exponents(energy, 0.0, 1.0, 0.3, clock, 0.0)[0]
        time = segment_exponents(energy, 0.0, 1.0, 0.3, clock, 1.0)[0]
        np.testing.assert_allclose(time[:2], [2*clock*0.3/(np.sqrt(0.5) + np.sqrt(1.5)), 2*clock*0.3*np.sqrt(0.8)],
                                   rtol=1e-15)
        np.testing.assert_allclose(segment_exponents(energy, 0.0, 1.0, 0.3, clock, 0.25)[0], 0.75*length + 0.25*time,
                                   rtol=1e-15)
        # The amplitude profile follows every orbit by sweeps over the segments. On a profile with a positive edge,
        # a valley below 0 V and a hill above it (orbits from the wall, reflected in the sheath, turning on either
        # side and closed between two turning points) it returns the moments of the closed-form profile.
        tau = np.array([0.0, 0.1, 0.3, 0.7, 1.5, 3.0])
        potential = np.array([0.3, 0.1, -0.2, -0.05, 0.1, 0.02])
        for law in ("time", "distance", "conserving"):
            orbits = ReferenceOrbits(wind(4), MaxwellianEmission(36e-6/QE, 2.2), 48, law)
            plain = OuterProfile(orbits, tau, potential, 1.0, 5.0, 0.3)
            scaled = ScaledProfile(orbits, tau, potential, 1.0, 5.0, 0.3, np.ones(5))
            np.testing.assert_allclose(scaled.densities(), plain.densities(), rtol=1e-12)
            np.testing.assert_allclose(scaled.node_fluxes(), plain.node_fluxes(), rtol=0, atol=1e-13)
            self.assertAlmostEqual(scaled.wall_flux(), plain.wall_flux(), places=13)
            sample = np.array([-0.29, -0.15, -0.04, 0.03, 0.12, 0.25, 1.0])
            np.testing.assert_allclose(scaled.edge_return(sample), plain.edge_return(sample), rtol=1e-12)
        # An amplitude scales what the outward electrons relax to, not the incoming far ones.
        halved = ScaledProfile(orbits, tau[:2], np.array([0.3, 0.2]), 1.0, 5.0, 0.3, [0.5])
        outward, inward = halved.legs(np.array([1.0]), 1)
        emitted, target = orbits.photo(1.0, 5.0), orbits.wind(1.0, -1)
        self.assertAlmostEqual(outward[0], 0.5*target + (emitted - 0.5*target)*np.exp(-0.1), places=14)
        self.assertAlmostEqual(inward[0], orbits.wind(1.0, 1), places=14)

    def test_conserving_replacement_carries_the_ion_flux_below_0v(self):
        # A at 60 degrees with electrons drifting at the ion speed. The valley is below 0 V and so is the edge, so the
        # sheath does not see the outer region: wall, valley and edge are those of any replacement law.
        reservoir, emission = flowing(60.0)
        solution = solve_presheath(reservoir, emission, "A", nodes=17, order=48, far_tau=10, replacement="conserving")
        plain = solve_presheath(reservoir, emission, "A", order=48, far_tau=10, replacement="distance")
        self.assertEqual(solution.replacement, "conserving")
        for name in ("wall_potential_v", "minimum_potential_v", "band_potential_v"):
            self.assertAlmostEqual(getattr(solution, name), getattr(plain, name), places=12)
        self.assertAlmostEqual(solution.wall_potential_v, 1.1296130, places=6)
        self.assertAlmostEqual(solution.band_potential_v, -1.9123852, places=6)
        # kappa of a drifting Maxwellian and cold ions: the far electrons below a small depth psi carry the net flux
        # (2/3) F'(0) psi^(3/2) and their loss lowers the density by chi psi less than that of the ions.
        temperature, speed = 12.0, reservoir.speed_unit
        drift = reservoir.ion_speed_mps/speed
        x = drift/np.sqrt(temperature)
        chi = (1 - 2*x*dawsn(x))/temperature - 1/(2*reservoir.ion_energy_ev)
        slope = 2*drift*reservoir.phase(0.0)/(reservoir.ion_density_m3*temperature)
        kappa = 2*slope/(3*np.sqrt(temperature)*chi)
        self.assertAlmostEqual(solution.time_share_coefficient/kappa, 1.0, places=6)
        self.assertAlmostEqual(kappa, 0.04492494, places=7)
        outer, taus = solution.outer_potential_v, solution.outer_tau
        self.assertEqual(outer.size, 17)
        middle = (outer[1:] + outer[:-1])/2
        b = solution.time_share_coefficient*np.sqrt(-middle)
        np.testing.assert_allclose(solution.outer_time_share, b/(1 + b), rtol=1e-12)
        self.assertAlmostEqual(solution.outer_time_share[0], 0.0584, places=3)
        # The time share takes nearly all of the current of the distance law; the amplitudes remove the rest.
        ion = QE*reservoir.ion_flux_m2_s
        self.assertGreater(np.max(np.abs(plain.outer_current_a_m2)), 5e-3*ion)
        self.assertLess(np.max(np.abs(solution.outer_current_a_m2)), 1e-9*ion)
        self.assertLess(np.max(np.abs(solution.outer_amplitude - 1)), 2e-3)
        self.assertTrue(np.all(np.diff(outer) > 0) and outer[-1] < 0)
        self.assertGreater(np.interp(1.0, taus, outer) - np.interp(1.0, plain.outer_tau, plain.outer_potential_v), 0.05)
        # Rebuild the outward electrons orbit by orbit on the rising profile: emission above the valley energy, far
        # electrons reflected in the sheath below it, and far electrons that turned in the outer region below the
        # edge energy. Beyond the last node the potential returns linearly to 0 V over max(1, far_tau / 4).
        outer, amplitude = np.r_[outer, 0.0], np.r_[solution.outer_amplitude, 1.0]
        widths = np.r_[np.diff(taus), 2.5]
        share = np.r_[solution.outer_time_share, 0.0]
        wall, valley, clock = solution.wall_potential_v, solution.minimum_potential_v, np.sqrt(temperature)

        def exponent(energy, j, turning=False):
            low, high = outer[j], outer[j + 1]
            if turning:
                return widths[j]*((1 - share[j])*(energy + high)
                                  + share[j]*2*clock*np.sqrt(energy + high))/(high - low)
            return widths[j]*(1 - share[j] + share[j]*2*clock/(np.sqrt(energy + low) + np.sqrt(energy + high)))

        def outward(energy, node):
            target = reservoir.phase(-np.sqrt(energy))
            if energy + outer[0] >= 0:
                value = reservoir.phase(np.sqrt(energy))
                if energy >= -valley:
                    value = 2*emission.flux_m2_s/(2.2*speed)*np.exp(-(energy + wall)/2.2)
                j = 0
            else:
                j = np.flatnonzero(outer[:node + 1] + energy < 0)[-1]
                value = reservoir.phase(np.sqrt(energy))
                value = amplitude[j]*target + (value - amplitude[j]*target)*np.exp(-exponent(energy, j, True))
                j += 1
            for i in range(j, node):
                value = amplitude[i]*target + (value - amplitude[i]*target)*np.exp(-exponent(energy, i))
            return value

        for node in (0, 4, 9, 13, 16):
            phi = outer[node]
            kinks = np.unique(np.r_[-outer[:node], -valley])
            net = quad(lambda e: reservoir.phase(np.sqrt(e)) - outward(e, node), -phi, 600, points=kinks[kinks > -phi],
                       epsabs=0, epsrel=1e-11, limit=600)[0]
            self.assertLess(abs(0.5*speed*net/reservoir.ion_flux_m2_s - 1), 1e-7)
            points = np.unique(np.sqrt(np.maximum(np.r_[-outer[:node], -valley] + phi, 0.0)))
            electrons = quad(lambda v: reservoir.phase(np.sqrt(v*v - phi)) + outward(v*v - phi, node), 0, 80,
                             points=points, epsabs=0, epsrel=1e-11, limit=600)[0]
            self.assertLess(abs(electrons/reservoir.ion_density(phi) - 1), 1e-7)

    def test_conserving_replacement_scales_the_targets_above_0v(self):
        # B_nw at 2.75 eV: the outer potential stays above 0 V, so the rate is that of the distance law and the
        # amplitudes carry all of the conservation. Filling the bound band (-band <= E < 0) adds electrons, and the
        # amplitudes below 1 take them from what the outward and bound electrons are replaced by.
        reservoir, emission = wind(2.75), MaxwellianEmission(36e-6/QE, 2.2)
        solution = solve_presheath(reservoir, emission, nodes=17, order=48, far_tau=10, replacement="conserving")
        plain = solve_presheath(reservoir, emission, "B_nw", nodes=17, order=48, far_tau=10, replacement="distance")
        self.assertEqual(solution.branch, "B_nw")
        self.assertAlmostEqual(solution.wall_potential_v, 9.8616491, places=6)
        self.assertAlmostEqual(solution.band_potential_v, 0.3301398, places=6)
        self.assertAlmostEqual(plain.band_potential_v, 0.330114, places=5)
        self.assertTrue(np.all(solution.outer_time_share == 0))
        self.assertAlmostEqual(solution.outer_amplitude[0], 0.968855, places=5)
        self.assertTrue(np.all(solution.outer_amplitude <= 1 + 1e-9) and np.all(np.diff(solution.outer_amplitude) > -1e-9))
        ion = QE*reservoir.ion_flux_m2_s
        self.assertGreater(np.max(np.abs(plain.outer_current_a_m2)), 3e-3*ion)
        self.assertLess(np.max(np.abs(solution.outer_current_a_m2)), 1e-9*ion)
        self.assertLess(abs(solution.current_residual_a_m2), 1e-9*ion)
        outer, taus = np.r_[solution.outer_potential_v, 0.0], solution.outer_tau
        self.assertTrue(np.all(np.diff(outer) < 0))
        amplitude, widths = np.r_[solution.outer_amplitude, 1.0], np.r_[np.diff(taus), 2.5]
        wall, speed, rest = solution.wall_potential_v, reservoir.speed_unit, reservoir.phase(0.0)

        def legs(energy, node):
            """Outward and inward phase densities at a node: emission relaxing along the path, turned back below 0."""
            target = reservoir.phase(-np.sqrt(energy)) if energy >= 0 else rest
            value = 2*emission.flux_m2_s/(2.2*speed)*np.exp(-(energy + wall)/2.2)
            for j in range(node):
                value = amplitude[j]*target + (value - amplitude[j]*target)*np.exp(-widths[j])
            if energy >= 0:
                return value, reservoir.phase(np.sqrt(energy))
            back, j = value, node
            while outer[j + 1] + energy >= 0:
                back = amplitude[j]*rest + (back - amplitude[j]*rest)*np.exp(-widths[j])
                j += 1
            part = widths[j]*(outer[j] + energy)/(outer[j] - outer[j + 1])
            back = amplitude[j]*rest + (back - amplitude[j]*rest)*np.exp(-2*part)
            for i in range(j - 1, node - 1, -1):
                back = amplitude[i]*rest + (back - amplitude[i]*rest)*np.exp(-widths[i])
            return value, back

        for node in (0, 3, 8, 12, 16):
            phi = outer[node]
            kinks = np.sort(-outer[node + 1:-1])
            net = (quad(lambda e: np.subtract(*legs(e, node)[::-1]), -phi, 0, points=kinks[kinks > -phi], epsabs=0,
                        epsrel=1e-11, limit=400)[0]
                   + quad(lambda e: np.subtract(*legs(e, node)[::-1]), 0, 80, epsabs=0, epsrel=1e-11, limit=400)[0])
            self.assertLess(abs(0.5*speed*net/reservoir.ion_flux_m2_s - 1), 1e-7)
            points = np.unique(np.sqrt(np.r_[phi - outer[node + 1:], phi]))
            electrons = quad(lambda v: sum(legs(v*v - phi, node)), 0, 40, points=points, epsabs=0, epsrel=1e-11,
                             limit=400)[0]
            self.assertLess(abs(electrons/reservoir.ion_density(phi) - 1), 1e-6)

    def test_conserving_replacement_with_an_outer_valley_and_a_negative_wall(self):
        # B_out with a fold edge at 4 eV: the turning region between the edge and the valley is solved with its
        # amplitudes, then the profile beyond the valley on nodes - 1 more nodes.
        emission = MaxwellianEmission(36e-6/QE, 2.2)
        reservoir = wind(4)
        solution = solve_presheath(reservoir, emission, "B_out", nodes=17, order=48, far_tau=10,
                                   replacement="conserving")
        plain = solve_presheath(reservoir, emission, "B_out", nodes=17, order=48, far_tau=10, replacement="distance")
        self.assertEqual(solution.outer_tau.size, 33)
        self.assertAlmostEqual(solution.wall_potential_v, 9.203733, places=5)
        self.assertAlmostEqual(solution.band_potential_v, -0.143321, places=5)
        self.assertAlmostEqual(solution.minimum_potential_v, -0.148676, places=5)
        self.assertAlmostEqual(solution.minimum_potential_v, solution.outer_potential_v[16], places=12)
        self.assertLess(abs(solution.band_potential_v - plain.band_potential_v), 2e-5)
        ion = QE*reservoir.ion_flux_m2_s
        self.assertGreater(np.max(np.abs(plain.outer_current_a_m2)), 2e-3*ion)
        self.assertLess(np.max(np.abs(solution.outer_current_a_m2)), 1e-9*ion)
        self.assertLess(np.max(np.abs(solution.outer_amplitude - 1)), 1e-3)
        self.assertIsNotNone(solution.outer_well_seed)
        self.assertAlmostEqual(solution.outer_well_seed.minimum_depth_v, -solution.minimum_potential_v, places=12)
        # Integrate the solved amplitudes independently over each node's accessible velocities.
        orbits = ReferenceOrbits(reservoir, emission, 48, "conserving")
        profile = ScaledProfile(orbits, solution.outer_tau, solution.outer_potential_v,
                                solution.outer_tau[-1]/4, solution.wall_potential_v,
                                solution.band_potential_v, solution.outer_amplitude)
        current = QE*reservoir.speed_unit*reservoir.ion_density_m3*profile.node_fluxes() - ion
        np.testing.assert_allclose(solution.outer_current_a_m2, current, rtol=0., atol=1e-9*ion)
        # C: the wall is the lowest potential and the outer profile rises from the edge as for A.
        weak = MaxwellianEmission(0.3e-6/QE, 2.2)
        solution = solve_presheath(reservoir, weak, nodes=17, order=48, far_tau=10, replacement="conserving")
        plain = solve_presheath(reservoir, weak, "C", order=48, far_tau=10, replacement="distance")
        self.assertEqual(solution.branch, "C")
        self.assertAlmostEqual(solution.wall_potential_v, plain.wall_potential_v, places=12)
        self.assertAlmostEqual(solution.band_potential_v, plain.band_potential_v, places=12)
        ion = QE*reservoir.ion_flux_m2_s
        self.assertGreater(np.max(np.abs(plain.outer_current_a_m2)), 5e-3*ion)
        self.assertLess(np.max(np.abs(solution.outer_current_a_m2)), 1e-9*ion)
        self.assertLess(np.max(np.abs(solution.outer_amplitude - 1)), 1e-3)

    def test_conserving_replacement_needs_a_far_reservoir_without_current(self):
        # Electrons without drift bring no net flux from far away, so no height can carry the ion flux.
        with self.assertRaisesRegex(ValueError, "without current"):
            solve_presheath(*still(30.0), "A", replacement="conserving")
        # The plain laws report their time share and amplitude as well.
        solution = solve_presheath(*still(30.0), "A", order=48, far_tau=10)
        self.assertIsNone(solution.time_share_coefficient)
        self.assertTrue(np.all(solution.outer_time_share == 1) and np.all(solution.outer_amplitude == 1))
        self.assertEqual(solution.outer_amplitude.size, solution.outer_tau.size - 1)

    def test_fold_edge_on_the_valley_is_the_a_solution(self):
        # Above R = 1 (4.7 eV) the turning region closes onto the A solution, with the edge on the valley to the
        # solver tolerance; it is not returned as B_out.
        emission = MaxwellianEmission(36e-6/QE, 2.2)
        reservoir = wind(4.7)
        depth = classify_branch(reservoir, emission).neutral_depth_v
        flux = reservoir.inward_flux(depth) - reservoir.ion_flux_m2_s
        with self.assertRaisesRegex(ArithmeticError, "lies on the outer valley"):
            solve_presheath(reservoir, emission, "B_out", seed=OuterWellSeed(depth, 0.035*depth, 0.0021, flux))

    def test_outer_valley_without_a_fold_edge(self):
        # At 2.75 eV the outer potential falls from a positive edge, dips just below 0 V and returns: the edge is
        # regular, not the fold of the outer neutral curve, and the far electrons below the dip turn beyond it.
        emission = MaxwellianEmission(36e-6/QE, 2.2)
        solution = solve_presheath(wind(2.75), emission, "B_out", order=48, far_tau=12)
        self.assertIsNone(solution.outer_well_seed)
        self.assertAlmostEqual(solution.wall_potential_v, 9.856843, places=5)
        self.assertAlmostEqual(solution.band_potential_v, 0.306303, places=5)
        self.assertAlmostEqual(solution.minimum_potential_v, -0.0143288, places=6)
        self.assertEqual(solution.minimum_potential_v, np.min(solution.outer_potential_v))
        self.assertLess(abs(solution.current_residual_a_m2), 1e-12)
        with self.assertRaisesRegex(ArithmeticError, "dips below 0 V"):
            solve_presheath(wind(2.75), emission, "B_nw", order=48, far_tau=12)


if __name__ == "__main__":
    unittest.main()
