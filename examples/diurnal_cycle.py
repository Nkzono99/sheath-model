"""Independent floating states at five local solar hours, including the same midnight twice."""

from sheath_model import DiurnalWind, RarefactionSecondaries, solve_diurnal_cycle

wind = DiurnalWind(8.7e6, 12., 468e3, 1.58822518786716e13,
                   rarefaction_kappa=4.5, rarefaction_secondaries=RarefactionSecondaries(1.2))
hours = [0., 6., 12., 18., 24.]
points = solve_diurnal_cycle(wind, hours, with_profile=True)
for hour, point in zip(hours, points):
    print(f"{hour:2.0f}  {point.model:11}  {point.branch}  {point.selected.wall_potential_v:8.3f} V")
    if point.exterior is None:
        raise ArithmeticError(f"Exterior unavailable at {hour} h (status {point.exterior_status})")
    print(f"    Wall electron density {point.profile.electron_density_m3[0]:.4g} m^-3, "
          f"{len(point.exterior.speed_mps)} exterior knots")
