"""A weak-field exterior experiment with a known distribution at the edge.

These are synthetic inputs. Try two Gaussian shapes for the total outgoing
population, then a thermal source selected by magnetic escape. All give
the same edge on this axis. The exterior does not ensure the existence
of a Debye layer that would deliver these distributions.
"""

from sheath_model import linear_spherical_response, trace_magnetic_connection


def main():
    radius = 1737.4e3
    wind = [400.e3, 0., -400.e3]
    field = [0., 0., 6.e-9]
    print("Height/R   Cutoff [km/s]  Edge [V]   Footprint [V]  Body [V]     Gyro [V]   Max change/n0")
    for h in (0., .005, 100.e3 / radius, .4, 1., 2., 4., 8., 16.):
        line = trace_magnetic_connection([0., 0., (1 + h) * radius], wind, field, radius)
        moving = linear_spherical_response(line, 3.5, 2.2)
        fixed = linear_spherical_response(line, 3.5, 2.2, outward_center_mps=0.)
        escaping = linear_spherical_response(line, 3.5, 2.2, gyro_emission=True)
        # Cutoff is the grazing phase speed in the wind frame.
        # Check the present footprint and all sampled origins.
        change = max(max(q.edge_mismatch_fraction, q.source_mismatch_fraction.max(initial=0.))
                     for q in (moving, fixed, escaping))
        print(f"{h:9.6f} {moving.minimum_phase_speed_mps * 1.e-3:12.3f}"
              f" {moving.edge_potential_v:11.6f} {moving.potential_v:13.6f} {fixed.potential_v:12.6f}"
              f" {escaping.potential_v:12.6f} {change:14.6f}")


if __name__ == "__main__":
    main()
