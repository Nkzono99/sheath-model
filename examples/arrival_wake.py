"""Compare electron closures with exactly the same ion supply above the axis."""

import numpy as np

from sheath_model import (
    FieldLineWind, evolve_arrival_wake, solve_arrival_wake, solve_wake_response,
    trace_wake_electrons, wake_continuity_flux, wake_ion_fans,
)

wind = FieldLineWind(radius_m=1737.4e3, density_m3=8.7e6, electron_temperature_ev=12., speed_mps=468.e3)
faces = np.linspace(0., 2., 401)
weights = np.diff(np.minimum(faces, .1)) / .1
edges = np.linspace(-12.e6, 12.e6, 241)

print("X   Boltzmann (V)   local (V)  weighted (V)    weighted ne/n0   v<0 (%)  from -B (%)")
for x in (1., 1.01, 1.05, 1.25, 2., 4.):
    local = solve_arrival_wake(wind, x, faces)
    a = solve_arrival_wake(wind, x, faces, velocity_edges_mps=edges, potential_weighted=True)
    b = solve_wake_response(wind, faces, a.ion_density_m3)
    n = weights @ a.electron_density_m3
    inward = weights @ a.inward_electron_m3 / n
    opposite = weights @ a.opposite_electron_m3 / n
    print(f"{x:4g} {weights @ b.potential_v:10.2f} {weights @ local.potential_v:12.2f}"
          f" {weights @ a.potential_v:12.2f} {n/wind.density_m3:17.3g}"
          f" {inward*100:10.3f} {opposite*100:10.3f}")
    # Finite velocity windows are not renormalized.
    spectrum = weights @ a.electron_bins_m3
    assert np.isclose(spectrum.sum()/n, 1., atol=1.e-7)

# A separate control. With no field the exact support at X=1, Y>0 is
# v_parallel < U*(Y**2-1)/(2*Y). The circle blocks all other rays.
x = np.linspace(-1., 1., 33)
grid = np.sqrt(np.maximum(1-x*x, 0.))[:, None] + np.array([0., 1., 10.])
velocities = .5*(edges[1:] + edges[:-1])
r = trace_wake_electrons(wind, x, grid, np.zeros_like(grid), [.1], velocities, max_step_r=.05)
cut = wind.speed_mps*(.1**2-1)/.2
np.testing.assert_array_equal(r.origin[0], (velocities < cut).astype(int))
print(f"Zero-field access at X=1, Y=0.1: v_parallel < {cut/1.e3:.1f} km/s")

# The local velocity moment is not constrained by the changing inventory.
# Infer the flux required to refill the central band and compare at Y=0.1.
x = np.array([1.9999, 2., 2.0001])
states = [solve_arrival_wake(wind, xi, faces) for xi in x]
n = np.array([a.electron_density_m3 for a in states])
balance = wake_continuity_flux(wind.speed_mps, x, faces, n)
j = np.searchsorted(faces, .1)
moment = states[1].electron_flux_m2_s[j-1:j+1].mean()
print(f"X=2 flux at Y=0.1, moment {moment:.4g}, continuity {balance[:, j].mean():.4g} m^-2 s^-1")

# Independent simple waves. Positive Y supplies a negative particle flux.
fans = wake_ion_fans(wind, 2., [.1])
print(f"X=2 ion supply at Y=0.1, +B side {fans.plus_flux_m2_s[0]:.4g}, "
      f"-B side {fans.minus_flux_m2_s[0]:.4g} m^-2 s^-1")

# In the overlap region, advance the two streams with a common Poisson field.
# This small grid illustrates the diagnostic, not a convergence setting.
grid = np.linspace(0., 2., 201)
evolved = evolve_arrival_wake(wind, [1., 1.5, 2.], grid, max_step_r=.01, potential_weighted=True)
width = np.diff(np.minimum(grid, .1))
n = (evolved.plus_density_m3+evolved.minus_density_m3)@width
opposite = evolved.minus_density_m3@width/n
speed = (evolved.minus_flux_m2_s-evolved.plus_flux_m2_s)@width/n
assert opposite[0] == 0 < opposite[-1]
print(f"X=2 within Y=0..0.1, opposite supply {opposite[-1]:.1%}, beam speed {speed[-1]/1.e3:.2f} km/s")
print(f"Column error {evolved.max_mass_error:.3g}, minimum stretch {evolved.min_stretch:.3g}")

# Estimate the initial tip from lambda_D = L_n. Follow that same marker.
front = evolve_arrival_wake(wind, [1., 1.2, 1.25, 1.5], grid, max_step_r=.01,
                            potential_weighted=True, front_debye_ratio=1.)
for x, y, v in zip([1., 1.2, 1.25, 1.5], front.front_y_r, front.front_velocity_mps):
    print(f"X={x:g}  upper ion front at Y={y:.4f}  velocity {v/1.e3:.1f} km/s")
