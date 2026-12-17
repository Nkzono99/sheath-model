"""Local sensitivity to the parallel width of each counterstreaming proton beam."""

import numpy as np

from sheath_model import FieldLineWind, solve_wake_beam_modes

wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3)
density = .0189 * wind.density_m3
speed = 146.22e3
k = np.arange(1, 201) / 100
cold = solve_wake_beam_modes(wind, density, speed, 0., k)
j = np.argmax(cold.growth_rate_per_s)
print(f"Cold peak on the grid at k lambda_D={k[j]:.2f}, wavelength {cold.wavelength_m[j]:.1f} m")
print("Growth at this fixed wavelength (negative means damping)")
for temperature in (0., .25, .5, 1.):
    mode = solve_wake_beam_modes(wind, density, speed, temperature, [k[j]])
    print(f"{temperature:.2f} eV per beam: {mode.growth_rate_per_s[0]:+.3f} /s")
