"""Test two interpretations of a lunar ion spectrum without specifying the exterior.

Freeman & Ibrahim (1975, Figs. 3-4, doi:10.1007/bf00562976), Apollo 14
SIDE. Fenner et al. (1973), Fig. 3, give the time coverage of these data.
https://ntrs.nasa.gov/api/citations/19760004892/downloads/19760004892.pdf#page=90
Use the first solar wind samples of the three-hour interval beginning
1971-11-06 18:02 UT. Channels are grouped by voltage over that interval.
The ground grid is taken at the local surface
potential. The two positive ion channels require at least -bias - energy
volts from the wall to the lowest accessible potential.

Assume ions born outside the instrument's field. This necessary energy
test does not guarantee a path into the detector.

Use independent proton proxies measured elsewhere on the Moon that day:
https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a12sws_solar_wind_28s_1hr/
https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-a15sws_solar_wind_28s_1hr/
The speeds are projected onto the Apollo 14 normal, ignoring local fields.
Electron temperature, one-dimensional flow and emission are assumptions.
Run with python examples/apollo_side.py from an installed checkout.
"""

import numpy as np

from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission,
    estimate_high_mach_valley, valley_density_upper_bound,
)

QE = 1.602176634e-19
MP = 1.67262192369e-27


def main():
    # Spacecraft number, density [m^-3], normal speed [m/s], proton
    # thermal speed [m/s] and cosine of solar zenith angle at Apollo 14.
    samples = [(12, 18.5e6, 222671.9262, 30.e3, .886880568),  # 18:02:16
               (15, 14.7e6, 264728.9383, 35.e3, .886892991)]  # 18:02:05
    for site, n, u, thermal, cosine in samples:
        wind = FixedReservoir((MaxwellianElectrons(n, 12., u),), n, u,
                              ion_temperature_ev=MP * thermal**2 / (2 * QE))
        emission = MaxwellianEmission(4.5e-6 * cosine / QE, 1.47)
        print(f"Proton proxy from Apollo {site}")
        # A stationary minimum requires n_e >= n_i there. Exclusion only
        # applies if the local ions exceed this electron density bound.
        for bias, energy in [(-16.2, 7.), (-27.6, 17.)]:
            drop = -bias - energy
            cap = valley_density_upper_bound(wind, emission, minimum_drop_v=drop)
            print(f"Drop >= {drop:4.1f} V requires n_i/n0 <= {cap/n:9.6f}")
        # Separately estimate the inner solution at high Mach number.
        v = estimate_high_mach_valley(wind, emission)
        print(f"Estimated wall vs wind [V]    {v.wall_potential_v:11.6f}")
        print(f"Estimated wall vs edge [V]    {v.wall_potential_v - v.edge_potential_v:11.6f}")
        print(f"Estimated wall vs minimum [V] {v.wall_potential_v - v.minimum_potential_v:11.6f}")
        # Undisturbed profile at the height of the aperture. The ions
        # need not originate there. The instrument's own field is omitted.
        at_aperture = np.interp(.45, v.z_m, v.potential_v, right=np.nan)
        print(f"Estimated wall vs 45 cm [V]   {v.wall_potential_v - at_aperture:11.6f}")


if __name__ == "__main__":
    main()
