"""Compare electron closures with exactly the same ion supply above the axis."""

import numpy as np

from sheath_model import FieldLineWind, solve_arrival_wake, solve_wake_response, trace_wake_electrons

wind = FieldLineWind(radius_m=1737.4e3, density_m3=8.7e6, electron_temperature_ev=12., speed_mps=468.e3)
faces = np.linspace(0., 2., 401)
weights = np.diff(np.minimum(faces, .1)) / .1
edges = np.linspace(-12.e6, 12.e6, 241)

print("X   Boltzmann (V)  arrival (V)    ne/n0     v<0 (%)  from -B (%)")
for x in (1., 1.01, 1.05, 1.25, 2., 4.):
    a = solve_arrival_wake(wind, x, faces, velocity_edges_mps=edges)
    b = solve_wake_response(wind, faces, a.ion_density_m3)
    n = weights @ a.electron_density_m3
    inward = weights @ a.inward_electron_m3 / n
    opposite = weights @ a.opposite_electron_m3 / n
    print(f"{x:4g} {weights @ b.potential_v:10.2f} {weights @ a.potential_v:12.2f}"
          f" {n/wind.density_m3:11.3g} {inward*100:10.3f} {opposite*100:10.3f}")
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
