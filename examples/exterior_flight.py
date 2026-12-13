"""Launch equal-normal-energy electrons into a measured wind and a test field.

Use 1996-07-08 SWE and MFI from the Wind connection example. The location
is the subsolar point. The second run adds an illustrative 1 V drop over
the first 918.5 m at 1 ms. This drop is prescribed, not an observation.
"""

import numpy as np

from sheath_model import PlanarExterior


def main():
    b = np.array([-3.09050417, 4.14390516, -2.03074121])*1.e-9
    u = np.array([-410.39505005, -13.78954220, 2.18496704])*1.e3
    n = np.array([1., 0., 0.])
    tangent = b-(b@n)*n
    tangent /= np.linalg.norm(tangent)
    print("Drop [V]  vt [km/s]  End       Time [ms]  Max z [m]  Lateral [m]  Work [eV]  Conv [eV]")
    for drop in (0., 1.):
        outer = PlanarExterior(n, u, b, [81.5, 1000., 3000.], [0., .001, .0065],
                               [[0., 0., 0.], [drop, 0., 0.]])
        for vt in (-1500, -500, 500):
            v = 1.e3*(500*n+vt*tangent)
            r = outer.trace_electron(v, 0.)
            end = "return" if r.returned else "top" if r.reached_top else "in flight"
            lateral = np.linalg.norm(r.displacement_m[1:])
            print(f"{drop:8.1f}{vt:11d}  {end:9s}{1.e3*r.flight_time_s:10.4f}"
                  f"{r.maximum_height_m:11.3f}{lateral:13.3f}"
                  f"{r.field_work_ev:11.5f}{r.convection_work_ev:11.5f}")


if __name__ == "__main__":
    main()
