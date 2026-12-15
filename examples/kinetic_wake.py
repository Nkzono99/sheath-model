"""Compare a moving kinetic wake to equilibrium electrons at fixed ion density."""

import numpy as np

from sheath_model import FieldLineWind, solve_kinetic_line, solve_wake_response


def main():
    wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3, 1.58822518786716e13)
    # Coarse demonstration grid only. Store a few slices of the full spectra.
    line = solve_kinetic_line(wind, [-1., 0., 1., 2., 4.], half_bins=32,
                              first_height_r=.025, growth=1.12, extent_r=26.)
    print("Max. normalized Gauss residual", line.max_gauss_error)
    print("X/R   kinetic (V)   Boltzmann (V)   opposite ion fraction")
    for j in np.flatnonzero(line.x_r >= 1.):
        faces = line.y_r[j]
        ions = line.ion_density_m3[j]
        equilibrium = solve_wake_response(wind, faces, ions)
        # Same band and averaging convention for both potentials.
        widths = np.diff(np.minimum(faces, .1))
        phi = line.potential_v[j]
        cell_mean = phi[:-1] + .5*np.diff(phi)*widths/np.diff(faces)
        print(f"{line.x_r[j]:3.1f}   {widths @ cell_mean / .1:10.3f}   "
              f"{widths @ equilibrium.potential_v / .1:13.3f}   "
              f"{(widths @ line.opposite_density_m3[j]) / (widths @ ions):10.4f}")


if __name__ == "__main__":
    main()
