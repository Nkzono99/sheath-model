"""Inner layers at a prescribed wall potential under a frozen steady exterior."""

import math
import unittest

import numpy as np
from scipy.special import erfc

from sheath_model import (
    BinnedEmission, CrossflowSecondaries, FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
    WallReflection, edge_inward_table, solve_crossflow_at_wall, solve_crossflow_layer,
)
from sheath_model._constants import EPS0, ME, QE


class FrozenExteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n, cls.speed = 20.e6, 4.e5
        cls.wind = FixedReservoir((MaxwellianElectrons(cls.n, 12., cls.speed),), cls.n, cls.speed, 10.)
        cls.flux, cls.temp = 36.e-6/QE, 2.2
        cls.source = MaxwellianEmission(cls.flux, cls.temp)
        cls.layer = solve_crossflow_layer(cls.wind, cls.source)
        cls.wall = cls.layer.wall_potential_v
        cls.edges, cls.bins = edge_inward_table(cls.layer, ME)
        cls.c = math.sqrt(2*QE/ME)
        x, w = np.polynomial.legendre.leggauss(8)
        cls.x, cls.w = .5*(x+1), .5*w

    def at(self, offset):
        return solve_crossflow_at_wall(self.wind, self.source, self.wall+offset, layer=self.layer)

    def table_density(self, psi, low, high):
        """Incoming electrons with low <= E < high at psi, one direction, by quadrature in sqrt(E - E_low)."""
        floor = max(low, -psi)
        a = np.clip(self.edges[:-1], floor, max(high, floor))
        b = np.clip(self.edges[1:], floor, max(high, floor))
        span = np.sqrt(b-a)[:, None]
        s = span*self.x
        rate = (self.bins/np.diff(self.edges))[:, None]
        speed = np.sqrt(s*s+(a+psi)[:, None])
        kernel = np.divide(2*s, speed, out=np.zeros_like(speed), where=speed > 0)
        return float(np.sum(rate*kernel*span*self.w))/(self.c*self.n)

    def emitted_density(self, wall, psi, low, high=math.inf):
        """Half-Maxwellian wall energies low <= K < high at psi, one direction."""
        shift = wall-psi
        low = max(low, shift, 0.)
        if high <= low:
            return 0.

        def tail(k):
            if not math.isfinite(k):
                return 0.
            return math.exp(-shift/self.temp)*math.sqrt(math.pi/self.temp)*erfc(math.sqrt((k-shift)/self.temp))
        return self.flux*(tail(low)-tail(high))/(self.c*self.n)

    def excess(self, state, psi, inside):
        """n_e/n_i - 1 at psi, outside or inside the lowest potential."""
        wall, low = state.wall_potential_v, state.minimum_potential_v
        value = self.table_density(psi, -low, math.inf)+self.emitted_density(wall, psi, wall-low)
        if inside:
            value += 2*self.emitted_density(wall, psi, 0., wall-low)
        else:
            value += 2*self.table_density(psi, -math.inf, -low)
        return value-1.

    def first_integral(self, state, upper, inside):
        """Integral of the charge excess from the lowest potential, on panels in sqrt(psi - lowest)."""
        low = state.minimum_potential_v
        t = np.linspace(0., math.sqrt(upper-low), 257)
        total = 0.
        for a, b in zip(t[:-1], t[1:]):
            for x, w in zip(self.x, self.w):
                s = a+(b-a)*x
                total += (b-a)*w*2*s*self.excess(state, low+s*s, inside)
        return total

    def test_root_is_recovered_at_its_wall(self):
        (state,) = self.at(0.)
        layer = self.layer
        self.assertEqual(state.branch, "A")
        self.assertAlmostEqual(state.minimum_potential_v, layer.minimum_potential_v, delta=1.e-3)
        self.assertAlmostEqual(state.top_potential_v, layer.edge_potential_v, delta=1.e-3)
        self.assertAlmostEqual(state.wall_field_v_m/layer.electric_field_v_m[0], 1., delta=1.e-4)
        self.assertAlmostEqual(state.escaping_flux_m2_s/layer.escaping_flux_m2_s, 1., delta=1.e-3)
        self.assertLess(abs(state.net_current_a_m2), 3.e-4*QE*self.n*self.speed)
        self.assertLess(abs(state.top_charge_excess), 3.e-4)

    def test_lowered_wall_ends_at_a_neutral_field_free_top(self):
        (state,) = self.at(-2.)
        self.assertEqual(state.branch, "A")
        self.assertLess(state.top_potential_v, self.layer.edge_potential_v)
        self.assertLess(state.minimum_potential_v, state.top_potential_v)
        self.assertAlmostEqual(state.top_charge_excess, 0., delta=1.e-12)
        self.assertLess(state.net_current_a_m2, 0.)
        # Independent quadratures of the frozen table and the emitted half-Maxwellian. The eight-point rule in
        # each energy bin limits the density to about 1e-7 where a bin starts just above the cutoff.
        self.assertAlmostEqual(self.excess(state, state.top_potential_v, False), 0., delta=1.e-6)
        span = state.top_potential_v-state.minimum_potential_v
        self.assertAlmostEqual(self.first_integral(state, state.top_potential_v, False)/span, 0., delta=1.e-6)
        self.assertGreater(self.first_integral(state, state.minimum_potential_v+.5*span, False), 0.)
        field2 = 2*QE*self.n/EPS0*self.first_integral(state, state.wall_potential_v, True)
        self.assertAlmostEqual(math.sqrt(field2)/state.wall_field_v_m, 1., delta=1.e-6)

    def test_raised_wall_keeps_the_frozen_edge(self):
        (state,) = self.at(.3)
        self.assertEqual(state.top_potential_v, self.layer.edge_potential_v)
        self.assertLess(state.top_charge_excess, 0.)
        self.assertGreater(state.top_charge_excess, -.02)
        self.assertGreater(state.net_current_a_m2, 0.)
        self.assertAlmostEqual(self.excess(state, state.top_potential_v, False), state.top_charge_excess, delta=1.e-6)
        span = state.top_potential_v-state.minimum_potential_v
        self.assertAlmostEqual(self.first_integral(state, state.top_potential_v, False)/span, 0., delta=1.e-6)
        field2 = 2*QE*self.n/EPS0*self.first_integral(state, state.wall_potential_v, True)
        self.assertAlmostEqual(math.sqrt(field2)/state.wall_field_v_m, 1., delta=1.e-6)

    def test_fluxes_and_current(self):
        previous = -math.inf
        for offset in (-6., -2., -.5, -.05, .05, .3, .6):
            (state,) = self.at(offset)
            barrier = -state.minimum_potential_v
            low = np.maximum(self.edges[:-1], barrier)
            high = np.maximum(self.edges[1:], barrier)
            inward = float(self.bins @ ((high-low)/np.diff(self.edges)))
            escaping = self.flux*math.exp(-(state.wall_potential_v-state.minimum_potential_v)/self.temp)
            self.assertAlmostEqual(state.inward_flux_m2_s/inward, 1., delta=1.e-12)
            self.assertAlmostEqual(state.escaping_flux_m2_s/escaping, 1., delta=1.e-12)
            current = QE*(inward-self.n*self.speed-escaping)
            self.assertAlmostEqual(state.net_current_a_m2, current, delta=1.e-12*QE*inward)
            self.assertGreater(state.net_current_a_m2, previous)
            self.assertGreater(state.wall_field_v_m, 0.)
            self.assertLess(state.ion_density_change, .02)
            previous = state.net_current_a_m2

    def test_valley_merges_into_the_edge_above_the_root(self):
        self.assertEqual(self.at(1.3), ())
        (state,) = self.at(1.)
        self.assertLess(state.top_potential_v-state.minimum_potential_v, .05)

    def test_rising_layer(self):
        source = MaxwellianEmission(.4e-6/QE, 2.2)
        layer = solve_crossflow_layer(self.wind, source)
        self.assertEqual(layer.minimum_height_m, 0.)
        previous = -math.inf
        for offset in (-3., -.2, 0., .2, 2.):
            (state,) = solve_crossflow_at_wall(self.wind, source, layer.wall_potential_v+offset, layer=layer)
            self.assertEqual(state.branch, "C")
            self.assertEqual(state.minimum_potential_v, state.wall_potential_v)
            self.assertLess(state.wall_field_v_m, 0.)
            self.assertAlmostEqual(state.escaping_flux_m2_s, source.flux_m2_s, delta=1.e-12*source.flux_m2_s)
            self.assertLessEqual(state.top_potential_v, layer.edge_potential_v)
            # Below the root the top is neutral; from the root upward it is the ion-rich frozen edge.
            self.assertEqual(state.top_charge_excess < -1.e-9, offset >= 0.)
            self.assertEqual(state.top_potential_v == layer.edge_potential_v, offset >= 0.)
            self.assertGreater(state.net_current_a_m2, previous)
            previous = state.net_current_a_m2
            if offset == 0.:
                self.assertAlmostEqual(state.wall_field_v_m/layer.electric_field_v_m[0], 1., delta=1.e-4)
                self.assertLess(abs(state.net_current_a_m2), 3.e-4*QE*self.n*self.speed)
        # A wall above the frozen edge cannot be the lowest potential.
        self.assertEqual(solve_crossflow_at_wall(self.wind, source, layer.edge_potential_v+.5, layer=layer), ())

    def test_binned_emission_follows_the_maxwellian(self):
        edges = np.linspace(0., 40., 161)
        tails = self.flux*np.exp(-edges/self.temp)
        binned = BinnedEmission(tuple(edges), tuple(-np.diff(tails)))
        layer = solve_crossflow_layer(self.wind, binned)
        for offset in (-2., .3):
            (smooth,) = self.at(offset)
            (state,) = solve_crossflow_at_wall(self.wind, binned, layer.wall_potential_v+offset, layer=layer)
            self.assertAlmostEqual(state.minimum_potential_v, smooth.minimum_potential_v, delta=1.e-4)
            self.assertAlmostEqual(state.top_potential_v, smooth.top_potential_v, delta=1.e-4)
            self.assertAlmostEqual(state.wall_field_v_m/smooth.wall_field_v_m, 1., delta=1.e-5)
            self.assertAlmostEqual(state.net_current_a_m2/smooth.net_current_a_m2, 1., delta=1.e-4)

    def test_linear_layer_can_be_frozen(self):
        layer = solve_crossflow_layer(self.wind, self.source, exterior="linear")
        (state,) = solve_crossflow_at_wall(self.wind, self.source, layer.wall_potential_v, layer=layer)
        self.assertAlmostEqual(state.minimum_potential_v, layer.minimum_potential_v, delta=1.e-3)
        self.assertAlmostEqual(state.top_potential_v, layer.edge_potential_v, delta=1.e-3)
        self.assertLess(abs(state.net_current_a_m2), 3.e-4*QE*self.n*self.speed)
        # The two edge conditions give different roots: the frozen states follow the layer that is passed.
        self.assertGreater(self.wall-layer.wall_potential_v, .1)

    def test_falling_root_is_not_frozen(self):
        # The charge at the edge of a falling layer has no slope in the potential: no layer at a prescribed
        # wall is defined on it.
        wind = FixedReservoir((MaxwellianElectrons(20.e6, 3., 400.e3),), 20.e6, 400.e3, 10.)
        source = MaxwellianEmission(36.e-6 / QE, 2.2)
        layer = solve_crossflow_layer(wind, source)
        self.assertEqual(layer.branch, "B")
        with self.assertRaises(ValueError):
            solve_crossflow_at_wall(wind, source, layer.wall_potential_v - 1., layer=layer)

    def test_default_layer_and_arguments(self):
        self.assertEqual(solve_crossflow_at_wall(self.wind, self.source, self.wall-1.), self.at(-1.))
        self.assertAlmostEqual(self.edges[0], -self.layer.edge_potential_v, delta=1.e-14)
        self.assertTrue(np.all(np.diff(self.edges) > 0) and np.all(self.bins >= 0))
        with self.assertRaises(ValueError):
            solve_crossflow_at_wall(self.wind, self.source, math.nan, layer=self.layer)
        with self.assertRaises(ValueError):
            solve_crossflow_at_wall(self.wind, MaxwellianEmission(0., 2.2), 1., layer=self.layer)
        # The wind is tested with a supplied layer too.
        charged = FixedReservoir((MaxwellianElectrons(self.n, 12., self.speed),), 1.1*self.n, self.speed, 10.)
        with self.assertRaisesRegex(ValueError, "neutral"):
            solve_crossflow_at_wall(charged, self.source, self.wall-1., layer=self.layer)
        # The states have an absorbing wall that emits the source alone.
        for surface in (dict(reflection=WallReflection(0., 0.1)), dict(secondaries=CrossflowSecondaries(1.))):
            other = solve_crossflow_layer(self.wind, self.source, exterior="linear", **surface)
            with self.assertRaises(ValueError):
                solve_crossflow_at_wall(self.wind, self.source, other.wall_potential_v, layer=other)

    def test_table_next_to_the_transition(self):
        # Without returned electrons (4.4 eV) and with unresolved ones (4.348 eV) the slowest nodes of the
        # layer are graded towards a speed that the energies do not tell apart: the bins stay distinct, keep
        # the flux, and cover the speeds from zero.
        for temperature, returned in ((4.4, False), (4.348, True)):
            wind = FixedReservoir((MaxwellianElectrons(self.n, temperature, self.speed),), self.n, self.speed, 10.)
            layer = solve_crossflow_layer(wind, self.source)
            self.assertEqual(layer.branch, "B")
            self.assertEqual(layer.returned_speed_mps > 0., returned)
            u, w, f = layer.inward_speed_mps, layer.speed_weights_mps, layer.inward_vdf_s_m4
            bound = np.r_[0., np.cumsum(w)]
            self.assertTrue(np.all((bound[:-1] < u) & (u < bound[1:])))
            edges, bins = edge_inward_table(layer, ME)
            self.assertEqual(len(edges), len(bins) + 1)
            self.assertLess(len(bins), len(u))
            self.assertTrue(np.all(np.diff(edges) > 1.e-13*abs(layer.edge_potential_v)))
            self.assertTrue(np.all(bins >= 0.))
            self.assertAlmostEqual(edges[0], -layer.edge_potential_v, delta=1.e-14)
            self.assertAlmostEqual(bins.sum()/(u*f*w).sum(), 1., places=13)
            # The incident flux less the escaping one is the net flux of the wind.
            self.assertAlmostEqual((bins.sum() - layer.escaping_flux_m2_s)/(self.n*self.speed), 1., places=6)


if __name__ == "__main__":
    unittest.main()
