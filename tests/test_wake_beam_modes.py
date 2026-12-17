"""Independent Landau dispersion and velocity integrals for the slow ion mode."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import wofz

from sheath_model import FieldLineWind, solve_wake_beam_modes, solve_wake_beam_vlasov
from sheath_model._constants import QE


W = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)
CS = np.sqrt(QE*W.electron_temperature_ev/W.ion_mass_kg)
N = 1.64e5
LD = np.sqrt(8.8541878128e-12*W.electron_temperature_ev/(QE*N))


def response(z):
    return 1 + 1j*np.sqrt(np.pi)*z*wofz(z)


class BeamTests(unittest.TestCase):
    def test_kinetic_dispersion(self):
        k = np.array([.01, .1, .33, .73, 1., 2.])
        for speed in (2.*CS, 146.e3, 284.e3, 410.e3):
            temperatures = (0., .02, .25, .5, 1., 3., 6.)
            if speed > 2.*CS:
                temperatures += (12.,)
            for temperature in temperatures:
                with self.subTest(speed=speed, ion_ev=temperature):
                    r = solve_wake_beam_modes(W, N, speed, temperature, k)
                    np.testing.assert_allclose(r.wavelength_m, 2*np.pi*LD/k)
                    z = (r.frequency_rad_s + 1j*r.growth_rate_per_s)*LD/(CS*k)
                    self.assertTrue(np.all((z.real > 0) & (z.real < speed/CS)))
                    d = k*k + response(z * np.sqrt(W.electron_mass_kg/(2*W.ion_mass_kg)))
                    for sign in (1, -1):
                        p = z - sign*speed/CS
                        if temperature:
                            theta = temperature/W.electron_temperature_ev
                            d += .5/theta * response(p/np.sqrt(2*theta))
                        else:
                            d -= .5/p**2
                    self.assertLess(np.max(abs(d)/(1+k*k)), 1.e-9)
                    self.assertLess(np.max(r.residual), 1.e-10)

    def test_growth_and_velocity_integral(self):
        k = .73
        beam = 146.22e3/CS
        theta = .25/12
        r = solve_wake_beam_modes(W, N, beam*CS, theta*12, [k])
        z = (r.frequency_rad_s[0]+1j*r.growth_rate_per_s[0])*LD/(CS*k)
        self.assertGreater(z.imag, 0.)

        def integral(p):
            def f(t):
                return np.exp(-t*t)*t/(t-p)/np.sqrt(np.pi)

            def part(fn):
                return quad(lambda t: fn(f(t)), -14., 14., points=[p.real] if abs(p.real) < 14 else [],
                            epsabs=1.e-12, epsrel=1.e-12)[0]
            return part(np.real)+1j*part(np.imag)
        d = k*k + integral(z*np.sqrt(W.electron_mass_kg/(2*W.ion_mass_kg)))
        d += sum(integral((z+speed)/np.sqrt(2*theta)) for speed in (-beam, beam))/(2*theta)
        self.assertLess(abs(d), 1.e-9)
        cold = solve_wake_beam_modes(W, N, beam*CS, 0., [k])
        warm = solve_wake_beam_modes(W, N, beam*CS, .5, [k])
        self.assertGreater(cold.growth_rate_per_s[0], r.growth_rate_per_s[0])
        self.assertLess(warm.growth_rate_per_s[0], 0.)

    def test_density_scaling_and_massless_limit(self):
        k = np.array([.1, .5, 1.])
        v = 4*CS
        a = solve_wake_beam_modes(W, N, v, 0., k)
        b = solve_wake_beam_modes(W, 4*N, v, 0., k)
        np.testing.assert_allclose(b.wavelength_m, a.wavelength_m/2)
        np.testing.assert_allclose(b.frequency_rad_s, a.frequency_rad_s*2)
        np.testing.assert_allclose(b.growth_rate_per_s, a.growth_rate_per_s*2)
        tiny = replace(W, electron_mass_kg=W.electron_mass_kg*1.e-12)
        c = solve_wake_beam_modes(tiny, N, v, 0., k)
        # Cold equal beams and Boltzmann electrons give a quadratic in z**2.
        expected = 16 + (1-np.sqrt(1+128*(1+k*k)))/(2*(1+k*k))
        np.testing.assert_allclose((c.frequency_rad_s*LD/(CS*k))**2, expected, atol=1.e-10)
        self.assertLess(max(abs(c.growth_rate_per_s)), 1.e-4)

    def test_nonpropagating_pair(self):
        # The +/- slow roots coalesce on the imaginary axis. Verify the
        # two purely damped roots independently before checking rejection.
        def value(growth):
            z = 1j*growth
            return (.01 + response(z*np.sqrt(W.electron_mass_kg/(2*W.ion_mass_kg)))
                    + .5*(response((z-2)/np.sqrt(2)) + response((z+2)/np.sqrt(2)))).real
        self.assertGreater(value(-.5), 0.)
        self.assertLess(value(-1.), 0.)
        self.assertGreater(value(-2.5), 0.)
        with self.assertRaises(ArithmeticError):
            solve_wake_beam_modes(W, N, 2.*CS, 12., [.1])

    def test_bad_inputs(self):
        for n, v, temp, k in [(0., 2*CS, 0., [.1]), (N, .9*CS, 0., [.1]), (N, 2*CS, -.1, [.1]),
                              (N, 2*CS, 0., [0.]), (N, 2*CS, np.nan, [1.]), (N, 2*CS, 0., []),
                              (N, 2*CS, 0., [[.1]]), (N, 2*CS, 0., [np.inf])]:
            with self.assertRaises(ValueError):
                solve_wake_beam_modes(W, n, v, temp, k)

    def test_vlasov_zoom_linear_growth_and_trapping_saturation(self):
        speed = 146.22e3
        k = 0.73
        disp = solve_wake_beam_modes(W, N, speed, 0.10, [k])
        vp = solve_wake_beam_vlasov(W, N, speed, 0.10, k, 0.58, seed_amplitude=1.e-4,
                                    cells=64, velocity_nodes=256, snapshots=121)
        self.assertLess(vp.mass_error, 1.e-10)
        self.assertAlmostEqual(vp.wavelength_m, disp.wavelength_m[0], places=9)
        self.assertAlmostEqual(vp.fitted_growth_rate_per_s / disp.growth_rate_per_s[0], 1.0, delta=0.08)
        self.assertAlmostEqual(vp.fitted_frequency_rad_s / disp.frequency_rad_s[0], 1.0, delta=0.05)

        # Without electron Landau resonance (Boltzmann electrons), supersonic beams do not grow.
        boltz = solve_wake_beam_vlasov(W, N, speed, 0.10, k, 0.40, seed_amplitude=1.e-4,
                                       cells=64, velocity_nodes=256, snapshots=81, kinetic_electrons=False)
        self.assertLess(boltz.fitted_growth_rate_per_s, 0.25)

        # Nonlinear run saturates at a finite electrostatic trapping potential span.
        sat = solve_wake_beam_vlasov(W, N, speed, 0.10, k, 1.15, seed_amplitude=6.e-3,
                                     cells=64, velocity_nodes=256, snapshots=141)
        self.assertGreater(sat.max_potential_span_v, 0.5)
        self.assertLess(sat.max_potential_span_v, 18.0)
