"""Tilt of the solar-wind magnetic field from the local normal across the lunar dayside.

The field direction is the same everywhere on the body, so it is normal to
the surface at one dayside point only. Follow sites on the equator from
morning to evening under a Parker spiral at 45 deg to the radial wind and
print two geometric factors of the steady connection model's normal field:
the share of the wind electron flux that reaches the surface by guiding
centres, and the share of emitted electrons not brought back by their first
gyration. Neither factor solves a sheath or a wall potential.
"""

import math

import numpy as np
from scipy.constants import elementary_charge

from sheath_model import MaxwellianEmission, maxwellian_gyro_escape, trace_magnetic_connection

RADIUS_M = 1737.4e3
WIND_MPS = np.array([-400.e3, 0., 0.])                       # x sunward, y towards dusk
FIELD_T = 5.e-9 * np.array([1., -1., 0.]) / math.sqrt(2.)   # cone angle 45 deg
WIND_TEMPERATURE_EV = 12.
EMISSION = MaxwellianEmission(flux_m2_s=36.e-6 / elementary_charge, temperature_ev=2.2)


def main():
    print("Local time  Tilt [deg]  Electron access  Emitted escape")
    for hour_angle in range(-75, 76, 15):
        angle = math.radians(hour_angle)
        site = RADIUS_M * np.array([math.cos(angle), math.sin(angle), 0.])
        line = trace_magnetic_connection(site, WIND_MPS, FIELD_T, RADIUS_M)
        if line is None:
            print(f"{12 + hour_angle / 15:10.0f}   field tangent to the surface")
            continue
        tilt = math.degrees(math.acos(min(1., float(line.normal @ line.outward))))
        wind = line.project_electrons(1., WIND_TEMPERATURE_EV, WIND_TEMPERATURE_EV)
        access = wind.guiding_center_flux_m2_s / wind.inward_flux_m2_s
        gyro = maxwellian_gyro_escape(line, EMISSION, [0.])
        escape = gyro.outward_flux_m2_s / (gyro.outward_flux_m2_s + gyro.magnetic_return_flux_m2_s)
        print(f"{12 + hour_angle / 15:10.0f} {tilt:11.1f} {access:16.3f} {escape:15.3f}")


if __name__ == "__main__":
    main()
