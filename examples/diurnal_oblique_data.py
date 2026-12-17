"""Solve the dayside of the day-night page under a fixed 45-degree IMF (docs/model/diurnal.md).

The wind and the photoelectron source are those of examples/diurnal_explorer_data.py. The magnetic
field lies in the equatorial plane at 45 degrees to the radial wind (Parker spiral), so it is normal to
the surface at 9 h only. Every dayside site on the equator keeps a plane inner layer along its normal
(the sheath is much thinner than the electron gyroradius) and takes the tilt psi of the field from the
normal through two changes of its inputs:

- the wind electrons enter with the normal distribution of their guiding centres, a drifting Maxwellian
  of temperature T cos^2 psi and the normal speed of the wind, whose flux is the guiding-centre flux of
  MagneticConnection.project_electrons;
- the photoelectron source is multiplied by the share that maxwellian_gyro_escape lets escape the first
  gyration.

The case "photo" applies only the second change, "radial" neither (the solution of the page at the same
solar elevation). Sites within 15 degrees of tangency (14.5 to 15.5 h) are omitted. The exterior is
the self-similar solution against normal height / elapsed time, which equals distance along the field /
elapsed time scaled by cos psi in the case "oblique" and equals it in the others; examples/plot_diurnal.py
lays it along the field lines with their age. examples/diurnal_oblique_kinetic.py checks the wall potential.
Written to docs/figures/data/diurnal_oblique.json. About two minutes on two cores.

    python examples/diurnal_oblique_data.py [--workers 2] [--hours 9 12 17]
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sheath_model import (FixedReservoir, MaxwellianElectrons, MaxwellianEmission, maxwellian_gyro_escape,
                          solve_crossflow_disk, solve_crossflow_exterior, trace_magnetic_connection)

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "figures" / "data" / "diurnal_oblique.json"
RADIUS_M = 1737.4e3
DENSITY_M3 = 8.7e6
ELECTRON_EV = 12.
SPEED_MPS = 468e3
PHOTO_FLUX_M2_S = 1.58822518786716e13
PHOTO_EV = 2.2
FIELD_NT = 5.
CONE_DEG = 45.
WIND_MPS = np.array([-SPEED_MPS, 0., 0.])  # GSE-like axes: x sunward, y towards dusk
FIELD_T = FIELD_NT * 1e-9 * np.array([math.cos(math.radians(CONE_DEG)), -math.sin(math.radians(CONE_DEG)), 0.])
HOURS = np.r_[np.arange(6.5, 14.26, .25), np.arange(15.75, 17.51, .25)]
CASES = ("radial", "photo", "oblique")


def site(hour):
    angle = math.radians(15. * (hour - 12.))
    return np.array([math.cos(angle), math.sin(angle), 0.])


def geometry(hour):
    normal = site(hour)
    line = trace_magnetic_connection(RADIUS_M * (1 + 1e-9) * normal, WIND_MPS, FIELD_T, RADIUS_M)
    cosine = abs(float(normal @ FIELD_T)) / np.linalg.norm(FIELD_T)
    sine = float(-normal @ WIND_MPS) / SPEED_MPS
    projection = line.project_electrons(DENSITY_M3, ELECTRON_EV, ELECTRON_EV)
    photo = MaxwellianEmission(PHOTO_FLUX_M2_S * sine, PHOTO_EV)
    gyro = maxwellian_gyro_escape(line, photo, [0.])
    escape = float(np.squeeze(gyro.outward_flux_m2_s / (gyro.outward_flux_m2_s + gyro.magnetic_return_flux_m2_s)))
    return {
        "hour": float(hour), "elevation": math.degrees(math.asin(sine)), "tilt": math.degrees(math.acos(cosine)),
        "upstream": bool(normal @ FIELD_T > 0), "access": projection.guiding_center_flux_m2_s
        / projection.inward_flux_m2_s, "escape": escape, "age_s": line.age_s,
        "normal_speed_mps": line.normal_inflow_mps, "cosine": cosine, "sine": sine,
    }


def inputs(g, case):
    """Reservoir and emission of one case. The ions are cold and enter at the normal speed of the wind."""
    temperature = ELECTRON_EV * (g["cosine"] ** 2 if case == "oblique" else 1.)
    share = 1. if case == "radial" else g["escape"]
    speed = SPEED_MPS * g["sine"]
    wind = FixedReservoir((MaxwellianElectrons(DENSITY_M3, temperature, speed),), DENSITY_M3, speed)
    return wind, MaxwellianEmission(PHOTO_FLUX_M2_S * g["sine"] * share, PHOTO_EV)


def rounded(values, digits=4):
    return [float(f"{v:.{digits}g}") for v in values]


def layer_case(layer, exterior_speed, exterior_potential, linear):
    return {
        "type": layer.branch, "linear": linear,
        "wall": round(layer.wall_potential_v, 4), "valley": round(layer.minimum_potential_v, 4),
        "edge": round(layer.edge_potential_v, 4), "escaping": float(f"{layer.escaping_flux_m2_s:.5g}"),
        "s": rounded(exterior_speed), "sv": rounded(exterior_potential),
    }


def solve_case(g, case):
    """Nonlinear layer and exterior, or the linear pair of the page when the nonlinear exterior fails."""
    wind, emission = inputs(g, case)
    try:
        e = solve_crossflow_exterior(wind, emission)
        return layer_case(e.layer, e.speed_mps, e.potential_v, False)
    except ArithmeticError:
        pass
    d = solve_crossflow_disk(wind, emission, exterior="linear")
    v, step = np.asarray(d.outward_speed_mps), np.asarray(d.mode_voltage_v)
    speed = np.r_[0., .5 * (v[:-1] + v[1:]), v[-1]]
    potential = np.r_[np.cumsum(step[::-1])[::-1], 0.]
    potential[0] = d.layer.edge_potential_v
    return layer_case(d.layer, speed, potential, True)


def solve(hour):
    g = geometry(hour)
    out = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items() if k not in ("cosine", "sine")}
    for case in CASES:
        try:
            out[case] = solve_case(g, case)
        except (ArithmeticError, ValueError) as exc:
            out[case] = {"error": str(exc)[:200]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--hours", type=float, nargs="+", help="print these sites instead of writing the data")
    args = parser.parse_args()
    if args.hours:
        for hour in args.hours:
            r = solve(hour)
            print(f"{hour:5.2f} h  alpha {r['elevation']:5.1f}  tilt {r['tilt']:5.1f}  access {r['access']:.3f}  "
                  f"escape {r['escape']:.3f}  age {r['age_s']:.2f} s")
            for case in CASES:
                c = r[case]
                if "error" in c:
                    print(f"   {case:8s} error: {c['error']}")
                else:
                    print(f"   {case:8s} {c['type']} wall {c['wall']:+8.3f} valley {c['valley']:+8.3f} "
                          f"edge {c['edge']:+8.3f}  linear {c['linear']}")
        return
    with ProcessPoolExecutor(args.workers) as pool:
        sites = list(pool.map(solve, HOURS))
    data = {
        "inputs": {"density_cm3": DENSITY_M3 / 1e6, "electron_temperature_ev": ELECTRON_EV, "speed_mps": SPEED_MPS,
                   "zenith_photo_flux_m2_s": PHOTO_FLUX_M2_S, "photo_temperature_ev": PHOTO_EV,
                   "field_nt": FIELD_NT, "cone_deg": CONE_DEG},
        "radius_m": RADIUS_M, "field_direction": FIELD_T.tolist(), "wind_mps": WIND_MPS.tolist(),
        "convection_mps": SPEED_MPS * math.sin(math.radians(CONE_DEG)), "sites": sites,
    }
    TARGET.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    failed = [(s["hour"], c) for s in sites for c in CASES if "error" in s[c]]
    print(f"{len(sites)} sites, failures {failed}, {TARGET.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
