"""Solve the solar-elevation explorer of the day-night page (docs/model/diurnal.md).

The wind and the sources are those of examples/diurnal_cycle.py. Every elevation is an independent plane
solution, 0.25 degrees apart from -5 to 15 degrees and 0.5 degrees apart elsewhere. The sheath (height) and the
exterior (height / elapsed time) are thinned to a piecewise-linear tolerance and written to
docs/figures/data/diurnal_explorer.json, which the interactive figure and examples/plot_diurnal.py read.
About three minutes on two cores.

    python examples/diurnal_explorer_data.py [--workers 2]
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sheath_model import DiurnalWind, RarefactionSecondaries, solve_diurnal_sheath

QE = 1.602176634e-19
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "figures" / "data" / "diurnal_explorer.json"
RADIUS_M = 1737.4e3
WIND = DiurnalWind(8.7e6, 12., 468e3, 1.58822518786716e13,
                   rarefaction_kappa=4.5, rarefaction_secondaries=RarefactionSecondaries(1.2))
ELEVATIONS = np.unique(np.r_[np.arange(-90, 90.1, .5), np.arange(-5, 15.1, .25)])
POTENTIAL_SCALE_V = 1.  # potentials are compared as asinh(phi / scale), densities as logarithms
TOLERANCE = 6e-3


def thin(x, channels, floor):
    """Indices that keep every scaled channel within the tolerance of linear interpolation in x.

    The spacing is also limited to a quarter of a decade above the floor, so that a logarithmic height
    axis shows no chords.
    """
    keep = {0, len(x) - 1}
    stack = [(0, len(x) - 1)]
    position = np.log10(np.maximum(x, floor))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = (x[a + 1:b] - x[a]) / (x[b] - x[a])
        worst, where = 0., None
        for values, scale in channels:
            error = np.abs(scale(values[a] + t * (values[b] - values[a])) - scale(values[a + 1:b]))
            k = int(np.argmax(error))
            if error[k] > worst:
                worst, where = error[k], a + 1 + k
        if worst <= TOLERANCE:
            if position[b] - position[a] <= .25:
                continue
            where = int(np.clip(np.searchsorted(position, (position[a] + position[b]) / 2), a + 1, b - 1))
        keep.add(where)
        stack += [(a, where), (where, b)]
    return sorted(keep)


def rounded(values, digits):
    return [float(f"{v:.{digits}g}") for v in values]


def potential_scale(v):
    return np.arcsinh(v / POTENTIAL_SCALE_V)


def boundary(b):
    """Wall, edge, valley [V], wall field [V/m], then absorbed ion and electron, emitted and escaping fluxes."""
    return None if b is None else rounded((b.wall_potential_v, b.edge_potential_v, b.minimum_potential_v,
                                           b.wall_field_v_m, b.ion_flux_m2_s, b.electron_flux_m2_s,
                                           b.emitted_flux_m2_s, b.escaping_flux_m2_s), 5)


def thickness(profile, edge):
    """Height where 95% of the difference between the lowest and the edge potential has been recovered."""
    k = int(np.argmin(profile.potential_v))
    left = np.abs(profile.potential_v[k:] - edge) / abs(profile.potential_v[k] - edge)
    i = k + int(np.argmax(left <= .05))
    return float(np.interp(.05, [left[i - k], left[i - k - 1]], [profile.height_m[i], profile.height_m[i - 1]]))


def solve(elevation):
    s = solve_diurnal_sheath(WIND, float(elevation), with_profile=True)
    if s.exterior is None:
        raise ArithmeticError(f"No exterior at {elevation} degrees (status {s.exterior_status})")
    p, e = s.profile, s.exterior
    density = np.log
    k = thin(p.height_m, ((p.potential_v, potential_scale), (p.electron_density_m3, density),
                          (p.ion_density_m3, density)), .01)
    case = {
        "a": float(elevation), "model": s.model, "type": s.branch, "mach": round(s.nominal_mach, 4),
        "linear": s.model == "crossflow" and s.linear_exterior, "photo": float(f"{s.photo_flux_m2_s:.5g}"),
        "thickness": float(f"{thickness(p, s.selected.edge_potential_v):.4g}"), "selected": boundary(s.selected),
        "other": boundary(s.rarefaction if s.model == "crossflow" else s.crossflow),
        "z": rounded(p.height_m[k], 4), "v": rounded(p.potential_v[k], 4),
        "ne": rounded(p.electron_density_m3[k] / 1e6, 4), "ni": rounded(p.ion_density_m3[k] / 1e6, 4),
        "s": [], "sv": [], "sn": [],
    }
    if len(e.speed_mps):
        k = thin(e.speed_mps, ((e.potential_v, potential_scale), (e.density_m3, density)), 10.)
        case.update(s=rounded(e.speed_mps[k], 4), sv=rounded(e.potential_v[k], 4),
                    sn=rounded(e.density_m3[k] / 1e6, 4))
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=2)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        cases = list(pool.map(solve, ELEVATIONS, chunksize=4))
    data = {
        "inputs": {
            "density_cm3": WIND.density_m3 / 1e6, "electron_temperature_ev": WIND.electron_temperature_ev,
            "speed_mps": WIND.speed_mps, "zenith_photo_flux_m2_s": WIND.zenith_photo_flux_m2_s,
            "photo_temperature_ev": WIND.photo_temperature_ev, "kappa": WIND.rarefaction_kappa,
            "peak_yield": WIND.rarefaction_secondaries.peak_yield,
        },
        "radius_m": RADIUS_M, "elapsed_s": RADIUS_M / WIND.speed_mps,
        "switch_deg": math.degrees(math.asin(math.sqrt(QE * WIND.electron_temperature_ev / WIND.ion_mass_kg)
                                             / WIND.speed_mps)),
        "cases": cases,
    }
    TARGET.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    points = [len(c["z"]) + len(c["s"]) for c in cases]
    print(f"{len(cases)} elevations, {min(points)}-{max(points)} points each, {TARGET.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
