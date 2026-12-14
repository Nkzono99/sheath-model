import math
import unittest

import numpy as np
from scipy.integrate import quad

from sheath_model import (
    BinnedEmission, FixedReservoir, MaxwellianElectrons, MaxwellianEmission, RarefactionWind,
    solve_rarefaction_at_wall, solve_rarefaction_sheath,
)
from sheath_model._constants import EPS0, ME, MP, QE


def reflected_density(wind, scale, wall_v, potential_v):
    """Density of the wind electrons at a potential, from their distribution in the unperturbed plasma.

    An electron that enters with normal energy E (in eV) passes the potential
    with E + potential. It comes back if E is below the depth of the wall.
    """
    total = 0.
    for c in wind.electrons:
        def phase(speed, c=c):
            return c.density_m3 / math.sqrt(math.pi * c.temperature_ev) * math.exp(
                -(speed * speed - potential_v) / c.temperature_ev)
        turn = math.sqrt(potential_v - wall_v)
        total += quad(phase, 0., math.inf, epsabs=0., epsrel=1.e-13)[0]
        total += quad(phase, 0., turn, epsabs=0., epsrel=1.e-13)[0]
    return scale * total


def emitted_density(emission, mass_kg, gain_v):
    """Density of the emitted electrons after a potential rise, from their flux per normal energy."""
    unit = math.sqrt(2 * QE / mass_kg)
    return quad(lambda root: 2 * root * float(emission.differential_flux(root * root))
                / (unit * math.sqrt(root * root + gain_v)), 0., math.inf, epsabs=0., epsrel=1.e-12)[0]


class RarefactionSheathTests(unittest.TestCase):
    density = 8.7e6
    te = 12.

    def test_closed_form_with_a_deep_wall(self):
        # Ions so heavy that the wall absorbs a negligible part of the electrons:
        # the wave is the isothermal one, n = n0 exp(-(1 - M)) at the sonic edge.
        mass = 1.e10 * MP
        for ti, factor in [(0., 1.), (8., 3.)]:
            sound = math.sqrt(QE * (self.te + factor * ti) / mass)
            flux_speed = math.sqrt(QE * self.te / (2 * math.pi * ME))
            for mach in (-4., 0., .6):
                wind = RarefactionWind((MaxwellianElectrons(self.density, self.te),), mach * sound, ti, factor, mass)
                s = solve_rarefaction_sheath(wind)
                drop = 1 - mach
                self.assertAlmostEqual(s.normal_mach, mach, delta=1.e-6)
                self.assertAlmostEqual(s.edge_potential_v / (-self.te * drop), 1., delta=1.e-6)
                self.assertAlmostEqual(s.edge_density_m3 / (self.density * math.exp(-drop)), 1., delta=1.e-6)
                self.assertAlmostEqual(s.edge_speed_mps / sound, 1., delta=1.e-6)
                self.assertAlmostEqual(s.wall_potential_v / (-self.te * (drop + math.log(flux_speed / sound))), 1.,
                                       delta=1.e-6)
                self.assertAlmostEqual(s.wave_speed_mps[-1] / (sound * drop), 1., delta=1.e-6)
                self.assertAlmostEqual(s.electron_normalization, 1., delta=1.e-6)

    def test_balances_from_the_distribution(self):
        # Two electron temperatures, warm ions and protons: the wall absorbs a visible
        # part of the electrons. Every balance is recomputed from the distribution.
        wind = RarefactionWind((MaxwellianElectrons(7.e6, 10.), MaxwellianElectrons(1.7e6, 30.)), -2.e4, 6., 3.)
        s = solve_rarefaction_sheath(wind)
        scale, wall, edge = s.electron_normalization, s.wall_potential_v, s.edge_potential_v
        self.assertLess(wall, edge)
        self.assertLess(edge, 0.)
        self.assertGreater(scale, 1.)

        def density(potential_v):
            return reflected_density(wind, scale, wall, potential_v)

        self.assertAlmostEqual(density(0.) / wind.ion_density_m3, 1., delta=1.e-11)
        self.assertAlmostEqual(density(edge) / s.edge_density_m3, 1., delta=1.e-11)
        np.testing.assert_allclose([density(v) for v in s.wave_potential_v[::32]], s.wave_density_m3[::32],
                                   rtol=1.e-11)

        speed_unit = math.sqrt(2 * QE / ME)
        absorbed = scale * sum(c.inward_flux(-wall, speed_unit) for c in wind.electrons)
        self.assertAlmostEqual(absorbed / s.ion_flux_m2_s, 1., delta=1.e-11)
        self.assertAlmostEqual(s.ion_flux_m2_s / (s.edge_density_m3 * s.edge_speed_mps), 1., delta=1.e-14)

        # Sonic edge: the speed equals the sound speed of the electron response there.
        step = 1.e-4
        slope = (density(edge + step) - density(edge - step)) / (2 * step)
        sound = math.sqrt(QE / MP * (s.edge_density_m3 / slope + wind.ion_pressure_factor * wind.ion_temperature_ev))
        self.assertAlmostEqual(s.edge_speed_mps / sound, 1., delta=1.e-7)
        self.assertAlmostEqual(s.edge_debye_length_m / math.sqrt(EPS0 / (QE * slope)), 1., delta=1.e-7)

        # Simple wave: dv = -c dn / n along the returned states, with c = v + similarity speed.
        sound = s.wave_ion_speed_mps + s.wave_speed_mps
        log_density = np.log(s.wave_density_m3)
        gain = np.sum(.5 * (sound[1:] + sound[:-1]) * np.diff(log_density))
        self.assertAlmostEqual(gain / (s.edge_speed_mps - wind.ion_speed_mps), 1., delta=1.e-5)
        self.assertEqual(s.wave_speed_mps[0], 0.)
        self.assertEqual(s.wave_potential_v[-1], 0.)
        self.assertEqual(s.wave_ion_speed_mps[-1], wind.ion_speed_mps)
        self.assertTrue(np.all(np.diff(s.wave_speed_mps) > 0))

    def test_supersonic_flow_enters_the_sheath_directly(self):
        sound = math.sqrt(QE * self.te / MP)
        wind = RarefactionWind((MaxwellianElectrons(self.density, self.te),), 2.5 * sound)
        s = solve_rarefaction_sheath(wind)
        self.assertGreater(s.normal_mach, 1.)
        self.assertEqual(s.wave_speed_mps.size, 0)
        self.assertEqual(s.edge_potential_v, 0.)
        self.assertEqual(s.edge_density_m3, self.density)
        self.assertEqual(s.ion_flux_m2_s, self.density * wind.ion_speed_mps)
        # The same electrons and ions as the Zhao-type closure of a dark wall: N_e scales the electrons.
        scale = s.electron_normalization
        self.assertAlmostEqual(scale * .5 * (1 + math.erf(math.sqrt(-s.wall_potential_v / self.te))), 1., delta=1.e-13)
        reference = FixedReservoir((MaxwellianElectrons(self.density, self.te),), self.density, wind.ion_speed_mps)
        self.assertAlmostEqual(scale * reference.inward_flux(-s.wall_potential_v) / reference.ion_flux_m2_s, 1.,
                               delta=1.e-12)

    def test_wall_is_continuous_at_the_sound_speed(self):
        electrons = (MaxwellianElectrons(self.density, self.te),)
        head = math.sqrt(QE * self.te / MP)
        for _ in range(3):
            head *= 1. / solve_rarefaction_sheath(RarefactionWind(electrons, head)).normal_mach
        below = solve_rarefaction_sheath(RarefactionWind(electrons, head * (1 - 1.e-6)))
        above = solve_rarefaction_sheath(RarefactionWind(electrons, head * (1 + 1.e-6)))
        self.assertGreater(below.wave_speed_mps.size, 0)
        self.assertEqual(above.wave_speed_mps.size, 0)
        self.assertAlmostEqual(below.wall_potential_v, above.wall_potential_v, delta=1.e-4)
        self.assertAlmostEqual(below.ion_flux_m2_s / above.ion_flux_m2_s, 1., delta=1.e-5)

    def test_sheath_profile_solves_poisson(self):
        for ti, factor, speed in [(0., 1., 0.), (10.69, 3., -3.e4)]:
            wind = RarefactionWind((MaxwellianElectrons(5.e6, 10.),), speed, ti, factor)
            s = solve_rarefaction_sheath(wind)
            p = s.profile(points=400, closest=1.e-2)
            self.assertEqual(p.height_m[0], 0.)
            self.assertEqual(p.potential_v[0], s.wall_potential_v)
            self.assertEqual(p.electric_field_v_m[0], s.wall_field_v_m)
            self.assertTrue(np.all(np.diff(p.height_m) > 0) and np.all(p.electric_field_v_m < 0))
            self.assertTrue(np.all(p.ion_density_m3 > p.electron_density_m3))
            # E = -d(phi)/dz and d(E^2)/d(phi) = -2 rho / eps0, by centred differences on the returned arrays.
            inner = slice(1, -1)
            gradient = (p.potential_v[2:] - p.potential_v[:-2]) / (p.height_m[2:] - p.height_m[:-2])
            np.testing.assert_allclose(gradient, -p.electric_field_v_m[inner], rtol=2.e-3)
            charge = QE * (p.ion_density_m3 - p.electron_density_m3)
            change = np.gradient(p.electric_field_v_m**2, p.potential_v)
            np.testing.assert_allclose(change[inner], (-2 * charge / EPS0)[inner], rtol=2.e-3)
            # Ion fluid: flux and energy from the edge to the wall.
            if ti == 0.:
                fall = s.edge_potential_v - s.wall_potential_v
                self.assertAlmostEqual(s.ion_wall_energy_ev, MP * s.edge_speed_mps**2 / (2 * QE) + fall, delta=1.e-9)

    def test_emitting_wall_balances(self):
        # Low sun: photoelectrons from a wall that the ions reach through the wave.
        wind = RarefactionWind((MaxwellianElectrons(7.e6, 10.), MaxwellianElectrons(1.7e6, 30.)), 1.2e4, 4., 1.)
        emission = MaxwellianEmission(6.e11, 2.2)
        s = solve_rarefaction_sheath(wind, emission)
        dark = solve_rarefaction_sheath(wind)
        scale, wall, edge = s.electron_normalization, s.wall_potential_v, s.edge_potential_v
        self.assertLess(dark.wall_potential_v, wall)
        self.assertLess(wall, edge)
        self.assertLess(edge, 0.)
        # Zero current with every emitted electron escaping.
        self.assertAlmostEqual(s.emitted_flux_m2_s / emission.flux_m2_s, 1., delta=1.e-12)
        self.assertAlmostEqual(s.electron_flux_m2_s / (s.ion_flux_m2_s + emission.flux_m2_s), 1., delta=1.e-11)
        self.assertAlmostEqual(s.net_current_a_m2 / (QE * emission.flux_m2_s), 0., delta=1.e-11)
        absorbed = sum(scale * c.density_m3 * math.sqrt(QE * c.temperature_ev / (2 * math.pi * ME))
                       * math.exp(wall / c.temperature_ev) for c in wind.electrons)
        self.assertAlmostEqual(s.electron_flux_m2_s / absorbed, 1., delta=1.e-12)
        # Neutral above the wave and at the edge, with both electron populations from their distributions.
        def electrons(potential):
            return (reflected_density(wind, scale, wall, potential)
                    + emitted_density(emission, wind.electron_mass_kg, potential - wall))
        self.assertAlmostEqual(electrons(0.) / wind.ion_density_m3, 1., delta=1.e-10)
        self.assertAlmostEqual(electrons(edge) / s.edge_density_m3, 1., delta=1.e-10)
        np.testing.assert_allclose(s.wave_density_m3[::64], [electrons(v) for v in s.wave_potential_v[::64]],
                                   rtol=1.e-10)
        # Sonic edge with the slope of the whole electron density.
        step = 1.e-4
        slope = (electrons(edge + step) - electrons(edge - step)) / (2 * step)
        sound = math.sqrt(QE / MP * (s.edge_density_m3 / slope + 4.))
        self.assertAlmostEqual(s.edge_speed_mps / sound, 1., delta=1.e-7)
        # Poisson in the sheath, where the emitted electrons add their charge. Their density has a
        # square-root cusp at the wall, which the differences next to it do not resolve.
        p = s.profile(points=400, closest=1.e-2)
        self.assertAlmostEqual(p.electron_density_m3[0] / electrons(wall), 1., delta=1.e-10)
        charge = QE * (p.ion_density_m3 - p.electron_density_m3)
        change = np.gradient(p.electric_field_v_m**2, p.potential_v)
        np.testing.assert_allclose(change[6:-1], (-2 * charge / EPS0)[6:-1], rtol=2.e-3)
        # A vanishing emission is the dark wall.
        faint = solve_rarefaction_sheath(wind, MaxwellianEmission(1.e-3, 2.2))
        self.assertAlmostEqual(faint.wall_potential_v, dark.wall_potential_v, delta=1.e-9)
        none = solve_rarefaction_sheath(wind, MaxwellianEmission(0., 2.2))
        self.assertIsNone(none.emission)
        self.assertEqual(none.wall_potential_v, dark.wall_potential_v)

    def test_wall_held_at_a_potential(self):
        wind = RarefactionWind((MaxwellianElectrons(self.density, self.te),), 1.6e4)
        emission = MaxwellianEmission(5.e11, 2.2)
        floating = solve_rarefaction_sheath(wind, emission)
        held = solve_rarefaction_at_wall(wind, floating.wall_potential_v, emission)
        self.assertEqual(held.wall_field_v_m, floating.wall_field_v_m)
        self.assertEqual(held.edge_potential_v, floating.edge_potential_v)
        # A wall above the floating potential collects more electrons: the current away from it is positive.
        above = solve_rarefaction_at_wall(wind, floating.wall_potential_v + 3., emission)
        below = solve_rarefaction_at_wall(wind, floating.wall_potential_v - 3., emission)
        self.assertGreater(above.net_current_a_m2, 0.)
        self.assertLess(below.net_current_a_m2, 0.)
        self.assertLess(abs(above.wall_field_v_m), abs(below.wall_field_v_m))
        for state in (above, below):
            self.assertAlmostEqual(
                state.net_current_a_m2 / (QE * (state.electron_flux_m2_s - state.ion_flux_m2_s - emission.flux_m2_s)),
                1., delta=1.e-12)
        # The sheath edge follows the wall.
        self.assertLess(above.edge_potential_v, 0.)
        self.assertGreater(above.edge_potential_v, floating.edge_potential_v)
        with self.assertRaisesRegex(ArithmeticError, "not below the plasma"):
            solve_rarefaction_at_wall(wind, 1.)
        with self.assertRaises(ValueError):
            solve_rarefaction_at_wall(wind, math.nan)

    def test_strong_emission_has_no_monotone_state(self):
        # High sun: the photoelectrons outrun the ions and the wall rises above a potential minimum
        # (the state with the minimum is checked in test_rarefaction_night).
        wind = RarefactionWind((MaxwellianElectrons(self.density, self.te),), 1.6e5)
        with self.assertRaises(ArithmeticError):
            solve_rarefaction_sheath(wind, MaxwellianEmission(5.4e12, 2.2), monotone=True)
        slow = RarefactionWind((MaxwellianElectrons(self.density, self.te),), 0.)
        with self.assertRaises(ArithmeticError):
            solve_rarefaction_sheath(slow, MaxwellianEmission(5.4e12, 2.2), monotone=True)
        with self.assertRaises(ValueError):
            solve_rarefaction_sheath(slow, 5.4e12)

    def test_binned_emission(self):
        # The flux a simulator observes per normal energy bin, uniform inside each bin.
        wind = RarefactionWind((MaxwellianElectrons(self.density, self.te),), 1.6e4)
        smooth = solve_rarefaction_sheath(wind, MaxwellianEmission(5.e11, 2.2))
        edges = np.r_[0., np.geomspace(1.e-3, 1.e3, 145)]
        bins = 5.e11 * (np.exp(-edges[:-1] / 2.2) - np.exp(-edges[1:] / 2.2))
        binned = solve_rarefaction_sheath(wind, BinnedEmission(edges, bins))
        self.assertAlmostEqual(binned.emitted_flux_m2_s / bins.sum(), 1., delta=1.e-12)
        self.assertAlmostEqual(binned.wall_potential_v, smooth.wall_potential_v, delta=2.e-3)
        self.assertAlmostEqual(binned.electron_flux_m2_s / (binned.ion_flux_m2_s + binned.emitted_flux_m2_s), 1.,
                               delta=1.e-11)
        # Density at the wall of bins with a uniform flux per energy: sum of 2 g (sqrt(b) - sqrt(a)) / sqrt(2 e / m).
        unit = math.sqrt(2 * QE / ME)
        wall = float(np.sum(2 * bins / (np.sqrt(edges[1:]) + np.sqrt(edges[:-1])))) / unit
        p = binned.profile(points=50)
        wind_part = reflected_density(wind, binned.electron_normalization, binned.wall_potential_v,
                                      binned.wall_potential_v)
        # The first point sits within rounding of the wall, where the reflected electrons have a square-root cusp.
        self.assertAlmostEqual(p.electron_density_m3[0] / (wall + wind_part), 1., delta=1.e-6)

    def test_two_temperature_limits(self):
        # A cold dense and a hot thin component. Far enough down the wave the sound speed rises
        # so fast that the similarity speed is not monotone (a rarefaction shock).
        electrons = (MaxwellianElectrons(9.e6, 1.), MaxwellianElectrons(1.e6, 100.))
        with self.assertRaisesRegex(ArithmeticError, "rarefaction shock"):
            solve_rarefaction_sheath(RarefactionWind(electrons, -3.e4))
        # With the ions at rest the cold component sets a sonic point first, and the hot one
        # then outnumbers the ions below it: no monotone sheath hangs from that edge.
        with self.assertRaisesRegex(ArithmeticError, "not real"):
            solve_rarefaction_sheath(RarefactionWind(electrons, 0.))
        mild = RarefactionWind((MaxwellianElectrons(9.e6, 10.), MaxwellianElectrons(1.e6, 40.)), -3.e4)
        s = solve_rarefaction_sheath(mild)
        self.assertLess(s.wall_potential_v, s.edge_potential_v)
        self.assertTrue(np.all(np.diff(s.wave_speed_mps) > 0))

    def test_inputs(self):
        with self.assertRaises(ValueError):
            RarefactionWind((MaxwellianElectrons(self.density, self.te, 1.e4),), 0.)
        with self.assertRaises(ValueError):
            RarefactionWind((), 0.)
        with self.assertRaises(ValueError):
            RarefactionWind((MaxwellianElectrons(self.density, self.te),), math.nan)
        with self.assertRaises(ValueError):
            RarefactionWind((MaxwellianElectrons(self.density, self.te),), 0., -1.)
        with self.assertRaises(ValueError):
            solve_rarefaction_sheath(FixedReservoir((MaxwellianElectrons(self.density, self.te),), self.density, 4.e5))
        s = solve_rarefaction_sheath(RarefactionWind((MaxwellianElectrons(self.density, self.te),), 0.))
        with self.assertRaises(ValueError):
            s.profile(points=1)
        with self.assertRaises(ValueError):
            s.profile(closest=0.)
        # The ions cannot outrun the electrons: no wall below the plasma.
        fast = RarefactionWind((MaxwellianElectrons(self.density, .01),), 4.e5)
        with self.assertRaisesRegex(ArithmeticError, "not below the plasma"):
            solve_rarefaction_sheath(fast)


if __name__ == "__main__":
    unittest.main()
