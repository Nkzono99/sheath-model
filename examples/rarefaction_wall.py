"""Rarefaction model on the Moon near and past the terminator (the conditions of the Fortran rarefaction_wall).

The floating wall, the sheath edge and the head of the ion rarefaction wave at a low sun (with
photoelectrons), at the terminator and on the night side; then the sheath above the night-side wall
and the same wall held 20 V above its floating potential.
"""

import math

from scipy.constants import electron_mass, elementary_charge

from sheath_model import (
    KappaElectrons, MaxwellianElectrons, MaxwellianEmission, RarefactionSecondaries, RarefactionWind,
    solve_rarefaction_at_wall, solve_rarefaction_sheath,
)

DENSITY, SPEED = 8.7e6, 468e3


def photoelectrons(sine):
    """2.2 eV half Maxwellian, 64 cm^-3 at normal incidence, or None in the dark."""
    if sine <= 0:
        return None
    return MaxwellianEmission(64e6 * sine * math.sqrt(2 * elementary_charge * 2.2 / electron_mass)
                              / (2 * math.sqrt(math.pi)), 2.2)


def main():
    print(" elevation  Mach   wall [V]   edge [V]  edge n/n0  ion flux [m^-2 s^-1]  wave head [km/s]")
    for elevation in (2.0, 0.0, -10.0, -30.0):
        sine = math.sin(math.radians(elevation))
        # 12 eV electrons without normal drift and cold protons; the normal speed is negative past the terminator.
        wind = RarefactionWind((MaxwellianElectrons(DENSITY, 12.0),), ion_speed_mps=SPEED * sine)
        sheath = solve_rarefaction_sheath(wind, photoelectrons(sine))
        print(f"{elevation:8.1f}{sheath.normal_mach:8.3f}{sheath.wall_potential_v:11.3f}{sheath.edge_potential_v:11.3f}"
              f"{sheath.edge_density_m3 / DENSITY:11.5f}{sheath.ion_flux_m2_s:16.4e}"
              f"{sheath.wave_speed_mps[-1] / 1e3:18.2f}")

    profile = sheath.profile(points=5)
    print(f" sheath over the night-side wall (edge Debye length {sheath.edge_debye_length_m:8.1f} m)")
    print("   height [m]   " + "".join(f"{z:11.1f}" for z in profile.height_m))
    print("   potential [V]" + "".join(f"{v:11.3f}" for v in profile.potential_v))

    held = solve_rarefaction_at_wall(wind, sheath.wall_potential_v + 20)
    print(f" held at {held.wall_potential_v:9.3f} V: edge {held.edge_potential_v:9.3f} V, "
          f"current {held.net_current_a_m2:11.3e} A/m^2")

    # At kappa = 4.5 the 12 eV kinetic temperature corresponds to an 8 eV core.
    wind = RarefactionWind((KappaElectrons(8.7e6, 8.0, 4.5),), ion_speed_mps=-468e3)
    sheath = solve_rarefaction_sheath(wind, secondaries=RarefactionSecondaries(peak_yield=1.2))
    print(f" midnight wall, minimum, edge [V]{sheath.wall_potential_v:10.3f}"
          f"{sheath.minimum_potential_v:10.3f}{sheath.edge_potential_v:10.3f}")
    print(f" emitted and escaping per absorbed electron{sheath.secondary_yield:10.5f}"
          f"{sheath.escaping_flux_m2_s / sheath.electron_flux_m2_s:10.5f}")


if __name__ == "__main__":
    main()
