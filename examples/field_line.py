"""Moving field-line contacts and a partial launch history in the open wake."""

from sheath_model import FieldLineWind, prepare_field_line, solve_field_line_contacts


def main():
    wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3, 1.58822518786716e13)
    points = solve_field_line_contacts(wind, [-.5, 0., .3, .5], with_profile=True)
    for p in points:
        if p.resolved:
            print(f"X = {p.x_r:5.2f}  {p.branch}  wall {p.profile.potential_v[0]:9.4f} V, edge {p.edge_v:9.4f} V")
        else:
            print(f"X = {p.x_r:5.2f}  unresolved, code {p.status}")

    # Reuse one history for any number of outer slices.
    history = prepare_field_line(wind, 12, allow_partial=True)
    print(f"Omitted day panels {history.missed_day}, night panels {history.missed_night}")
    for x in (0., 4.):
        s = history.sample(x, dy_r=.002, cells=1024)
        print(f"X = {x:.1f}  Y = {s.y_r[0]:.3f}  ion density {s.ion_density_m3[0]:.4e} m^-3")


if __name__ == "__main__":
    main()
