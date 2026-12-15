"""Compare a moving kinetic wake to equilibrium electrons at fixed ion density."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from sheath_model import FieldLineWind, evolve_arrival_wake, solve_kinetic_line, solve_wake_response


def opening_profile(line, faces):
    """Conserve the initial ion column while changing to a nodal mesh."""
    j, = np.flatnonzero(line.x_r == 1.)
    y = line.y_r[j]
    assert y[0] == faces[0] == 0. and y[-1] >= faces[-1]
    n = line.ion_density_m3[j]
    column = np.r_[0., np.cumsum(n*np.diff(y))]
    bounds = np.r_[0., .5*(faces[:-1]+faces[1:]), faces[-1]]
    # Interpolate the cumulative column monotonically. A constant density
    # per coarse cell leaves sharp jumps on the finer wake mesh.
    integrated = PchipInterpolator(y, column)(bounds)
    density = np.diff(integrated)/np.diff(bounds)
    assert np.all(density >= 0.)
    # Use one stream. Extend the fastest inward speed into the dilute tail
    # to avoid crossing of low-count markers. Hold the far edge fixed.
    occupied = n > 0.
    centres = .5*(y[1:]+y[:-1])[occupied]
    speed = line.ion_flux_m2_s[j, occupied]/n[occupied]
    first = np.argmin(speed)
    velocity = np.interp(faces, centres[first:], speed[first:])
    velocity[-1] = 0.
    np.testing.assert_allclose(.5*(density[:-1]+density[1:])@np.diff(faces),
                               integrated[-1], rtol=1.e-12)
    return density, velocity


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

    # Supply only the opening state and predict the first part of the wake.
    grid = np.linspace(0., 2., 201)
    n, v = opening_profile(line, grid)
    a = evolve_arrival_wake(wind, [1., 1.25, 1.5, 2.], grid, potential_weighted=True,
                            opening_density_m3=n, opening_velocity_mps=v, allow_folds=True)
    print("Opening profile transfer, maximum relative ion column error", a.max_mass_error)
    print("First fold X", a.first_fold_x_r, "peak fraction in reversed strips", a.max_inverted_fraction)


if __name__ == "__main__":
    main()
