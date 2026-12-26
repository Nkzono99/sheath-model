"""One sunlit contact of a field line, with a surface that returns electrons.

Takes one to two minutes on two cores with an OpenMP build: the nonlinear exterior follows every electron until it
leaves for the wind.
"""

from dataclasses import replace

from sheath_model import (CrossflowSecondaries, FieldLineWind, MagneticMirror, SurfaceShadow, WallReflection,
                          solve_field_line_contact)


def main():
    wind = FieldLineWind(1737.4e3, 8.7e6, 12., 468.e3, 1.58822518786716e13)
    nonlinear = replace(wind, exterior="nonlinear")
    surfaces = {
        "absorbing": wind,
        "reflection": replace(wind, reflection=WallReflection(0., .2)),
        "secondaries": replace(wind, secondaries=CrossflowSecondaries(1.4, 350., 3.)),
        "photoelectron tail": replace(wind, photo_kappa=3.),
        "shadow": replace(wind, shadow=SurfaceShadow.smith(20.)),
        "nonlinear exterior": nonlinear,
        "nonlinear, mirror": replace(nonlinear, mirror=MagneticMirror((1., 1.5, 2.))),
    }
    for name, surface in surfaces.items():
        p = solve_field_line_contact(surface, -.342)  # 20 degrees of solar elevation
        print(f"{name:18s} {p.branch}  wall {p.wall_v:6.2f} V, minimum {p.minimum_v:6.2f} V, edge {p.edge_v:6.2f} V",
              flush=True)
        if p.shadow_fraction:
            print(f"{'':18s} unlit {p.shadow_fraction:.2f} of the surface: wall {p.shadow_wall_v:.2f} V, "
                  f"edge {p.shadow_edge_v:.2f} V")


if __name__ == "__main__":
    main()
