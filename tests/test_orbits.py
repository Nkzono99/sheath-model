from sheath_model import SheathSolver, EquilibriumResult, SearchDiagnostics
from sheath_model._zhao_native import local
from tests._zhao_reference import SheathPhysics
import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx

from sheath_model import ZhaoParams
from tests._orbit_moments import electron_density


class OrbitTests(unittest.TestCase):
    def test_density_and_flux_against_adaptive_velocity_integrals(self):
        # A lower/upper, B, C; arbitrary accessible states, independent of root finding.
        for psi, barrier, reflected in [
            (0.25, -0.08, False),
            (-0.03, -0.08, True),
            (0.25, 0.0, False),
            (-0.3, -0.5, True),
        ]:
            for drift in (0.0, 1e-12, 0.2, -0.2, 1.5):
                cutoff = math.sqrt(psi - barrier)

                def vdf(w):
                    return math.exp(
                        -((math.sqrt(max(0, w * w - psi)) - drift) ** 2)
                    ) / math.sqrt(math.pi)

                direct = quad(vdf, cutoff, math.inf, epsabs=2e-12)[0]
                free, bounced = electron_density(psi, barrier, drift)
                self.assertAlmostEqual(float(free), direct, delta=2e-9)
                if reflected:
                    self.assertAlmostEqual(
                        float(bounced),
                        2 * quad(vdf, 0, cutoff, epsabs=2e-12)[0],
                        delta=2e-9,
                    )
                local_flux = quad(lambda w: w * vdf(w), cutoff, math.inf, epsabs=2e-12)[
                    0
                ]
                upstream_flux = quad(
                    lambda a: a * math.exp(-((a - drift) ** 2)) / math.sqrt(math.pi),
                    math.sqrt(-barrier),
                    math.inf,
                    epsabs=2e-12,
                )[0]
                self.assertAlmostEqual(local_flux, upstream_flux, delta=2e-11)

    def test_zero_drift_positive_potential_cutoff(self):
        for psi in (0.0, 1e-8, 0.25, 3.0, 30.0, 1e4):
            free, bounced = electron_density(psi, 0.0, 0.0)
            self.assertAlmostEqual(float(free), 0.5 * erfcx(math.sqrt(psi)), delta=2e-9)
            self.assertEqual(float(bounced), 0.0)

    def test_a_to_b_density_limit(self):
        p = ZhaoParams()
        phi = np.array([0.0, 0.2, 1.0])*p.emission_temperature_ev
        surface, density = 1.5*p.emission_temperature_ev, 0.12*p.density_scale_m3
        b = EquilibriumResult(p, "B", surface, 0., density, 0., SearchDiagnostics()).density(phi)
        a = EquilibriumResult(p, "A", surface, -1e-14*p.emission_temperature_ev, density, 0.,
                              SearchDiagnostics()).density(phi, side="lower")
        for name in vars(b):
            np.testing.assert_allclose(getattr(a, name)/p.density_scale_m3, getattr(b, name)/p.density_scale_m3,
                                       atol=1e-7, rtol=1e-6)

    def test_vdf_support_and_orbit_invariance(self):
        p = ZhaoParams()
        # Follow one incoming orbit from infinity into positive and negative potentials.
        upstream = 0.8
        root = EquilibriumResult(p, "A", 0.3*p.electron_temperature_ev, -0.2*p.electron_temperature_ev,
                                 1., 0., SearchDiagnostics())
        amplitudes = []
        for psi in (0.0, -0.1, 0.25):
            w = math.sqrt(upstream**2 + psi)
            # Choose the grid width so its first velocity is exactly this orbit.
            data = local(root, psi*p.electron_temperature_ev, True, b"e", 201, upstream-p.u)
            self.assertAlmostEqual(data["swe_velocity"][0]/p.v_swe_th_mps, -w, delta=1e-14)
            amplitudes.append(data["swe_g"][0])
            self.assertEqual(data["swe_total"][100], 0.0)
        np.testing.assert_allclose(amplitudes, amplitudes[0], rtol=1e-13)
        self.assertAlmostEqual(amplitudes[0]*p.v_swe_th_mps*math.sqrt(math.pi),
                               math.exp(-(upstream-p.u)**2), delta=1e-13)

    def test_zero_drift_type_a_integral_is_regular(self):
        # Keep ion drift nonzero while electron normal drift tends to zero.
        values = []
        for alpha in (0.0, 1e-12, 1e-8, 1e-4):
            solver = SheathPhysics(ZhaoParams(sun_elevation_deg=alpha, ion_drift_mode='full'))
            value = solver._type_a_upper_e2(3.0/solver.p.emission_temperature_ev,
                                            -1.0/solver.p.emission_temperature_ev,
                                            8e6/solver.p.density_scale_m3)
            self.assertTrue(math.isfinite(value))
            values.append(value)
        np.testing.assert_allclose(values[:3], values[0], atol=1e-9)

    def test_public_fluxes_are_position_independent(self):
        for branch, alpha in [("A", 19.0), ("B", 20.0), ("C", 10.0)]:
            p = ZhaoParams(sun_elevation_deg=alpha, electron_drift_mode='zero')
            profile = SheathSolver().solve_profile(p, branch=branch)
            currents, passing = [], []
            for z in np.linspace(profile.z_hat[0], profile.z_hat[-1], 7):
                flux = profile.fluxes(float(z), unit='hat')
                currents.append(flux["J_net_Apm2"])
                passing.append(flux["Gamma_swe_free_incoming_m2s"])
            np.testing.assert_allclose(passing, passing[0], rtol=1e-13)
            np.testing.assert_allclose(currents, 0.0, atol=1e-14)

    def test_reject_inadmissible_algebraic_roots(self):
        with self.assertRaises(RuntimeError) as caught:
            SheathSolver().solve_equilibrium(ZhaoParams(), branch='A')
        self.assertTrue(caught.exception.diagnostics.excluded[0])
        with self.assertRaises(RuntimeError) as caught:
            SheathSolver().solve_equilibrium(ZhaoParams(sun_elevation_deg=1.0, electron_drift_mode='zero'), branch='C')
        self.assertGreater(caught.exception.diagnostics.rejected[2], 0)
        root = SheathSolver().solve_equilibrium(ZhaoParams(sun_elevation_deg=19.0, electron_drift_mode='zero'), branch='A')
        self.assertLess(root.minimum_potential_v, root.surface_potential_v)
        self.assertLess(root.surface_potential_v, 0.0)

    def test_negative_upstream_field_integral_independent_of_acceptance_guard(self):
        # Fixed algebraic A root at the original 60-degree drift. Integrate its
        # upstream VDF with SciPy quad, without either production quadrature.
        p = ZhaoParams()
        phi0 = 2.6544268139403324 / p.emission_temperature_ev
        phim = -1.1897238115913789 / p.emission_temperature_ev
        density = 7923268.55824609 / p.density_scale_m3

        def rho(phi):
            psi = phi / p.tau
            cutoff = math.sqrt((phi - phim) / p.tau)

            def vdf(w):
                return math.exp(-((math.sqrt(w * w - psi) - p.u) ** 2)) / math.sqrt(
                    math.pi
                )

            electrons = density * (
                quad(vdf, cutoff, math.inf, epsabs=1e-12)[0]
                + 2 * quad(vdf, 0, cutoff, epsabs=1e-12)[0]
            )
            ions = (
                p.ion_density_m3
                / p.density_scale_m3
                / math.sqrt(1 - 2 * phi / (p.tau * p.mach**2))
            )
            photo = (
                0.5
                * math.sin(p.alpha_rad)
                * math.exp(phi - phi0)
                * math.erfc(math.sqrt(phi - phim))
            )
            return ions - electrons - photo

        field_squared = 2 * quad(rho, -0.01, 0, epsabs=1e-13)[0]
        self.assertLess(field_squared, -1e-7)

    def test_b_upstream_obstruction_despite_positive_boundary_integral(self):
        p = ZhaoParams(sun_elevation_deg=60.0, electron_drift_mode="zero")
        solver = SheathPhysics(p)
        phi0 = 10.0 / p.emission_temperature_ev
        # At infinity B has one incoming half-Maxwellian and escaping PE.
        density = 2 * (p.ion_density_m3 - 0.5 * p.emission_density_m3 * math.exp(-phi0)) / p.density_scale_m3
        field_squared = 2 * solver._integrate_rho("B", "monotonic", phi0, 0.0, phi0, 0.0, density)
        self.assertGreater(field_squared, 0.0)
        with self.assertRaisesRegex(RuntimeError, "arbitrarily near upstream infinity"):
            solver._validate_profile_root("B", phi0, 0.0, density)


if __name__ == "__main__":
    unittest.main()
