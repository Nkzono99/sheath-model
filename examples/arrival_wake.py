"""Compare electron closures with exactly the same ion supply above the axis."""

import numpy as np

from sheath_model import FieldLineWind, solve_arrival_wake, solve_wake_response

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
