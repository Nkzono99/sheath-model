"""Check the plane approximations of the 45-degree IMF dayside with the magnetized kinetic plane.

Every site of examples/diurnal_oblique_data.py keeps the same wind, source and field, but here the wind
electrons gyrate in the tilted field and the convection field, and the emitted electrons return by their
own gyration (solve_magnetized_connection). The run lasts two electron gyroperiods and the wall potential
is averaged over its last 40 %. Noon is also solved for one gyroperiod, at the default resolution and with
another random sequence, to show how far the averages have settled. The wall potential is given both from
Gauss's law and from the field used to push the particles; their difference is a measure of the error.
Written to docs/figures/data/diurnal_oblique_kinetic.json. About 40 minutes on 11 cores.

    python examples/diurnal_oblique_kinetic.py [--workers 11]
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.constants import elementary_charge as QE, epsilon_0 as EPS0, m_e as ME

from sheath_model import (GyrotropicElectrons, GyrotropicWind, MagnetizedOptions, MaxwellianEmission,
                          solve_magnetized_connection)

from diurnal_oblique_data import DENSITY_M3, ELECTRON_EV, FIELD_T, PHOTO_EV, PHOTO_FLUX_M2_S, SPEED_MPS, \
    WIND_MPS, site

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "figures" / "data" / "diurnal_oblique_kinetic.json"
GYROPERIOD_PE = 2 * math.pi * math.sqrt(DENSITY_M3 * QE ** 2 / (EPS0 * ME)) * ME / (QE * np.linalg.norm(FIELD_T))
LOW = (4, 32)
DEFAULT = (8, 64)
# (hour, gyroperiods, cells per Debye length, samples per cell, random sequence)
RUNS = ([(h, 2., *LOW, 1) for h in (7., 9., 11., 12., 13., 14., 16., 17.)]
        + [(12., 1., *LOW, 1), (12., 2., *LOW, 2), (12., 1., *DEFAULT, 1)])


def run(spec):
    hour, turns, grid, per_cell, sequence = spec
    normal = site(hour)
    sine = float(-normal @ WIND_MPS) / SPEED_MPS
    field = np.linalg.norm(FIELD_T)
    wind = GyrotropicWind(WIND_MPS, FIELD_T / field, (GyrotropicElectrons(DENSITY_M3, ELECTRON_EV, ELECTRON_EV),))
    debye = math.sqrt(EPS0 * ELECTRON_EV / (DENSITY_M3 * QE))
    options = MagnetizedOptions(cells_per_debye=grid, samples_per_cell=per_cell, sequence=sequence)
    start = time.perf_counter()
    s = solve_magnetized_connection(wind, MaxwellianEmission(PHOTO_FLUX_M2_S * sine, PHOTO_EV), normal, field,
                                    end_omega_pe_t=turns * GYROPERIOD_PE, monitor_height_m=10 * debye,
                                    options=options)
    v = np.asarray(s.force_potential_v)
    k = int(np.argmin(v[:np.searchsorted(s.height_m, 2e3)]))
    return {
        "hour": hour, "gyroperiods": turns, "cells_per_debye": grid, "samples_per_cell": per_cell,
        "sequence": sequence, "seconds": round(time.perf_counter() - start, 1),
        "wall": round(float(s.potential_v[0]), 4), "wall_force": round(float(v[0]), 4),
        "valley": round(float(v[k]), 4), "valley_height_m": round(float(s.height_m[k]), 2),
        "reference_rms": round(float(s.reference_rms_v), 4),
        "returned_share": round(float(s.reabsorbed_m2 / s.emitted_m2), 4),
        "z": [round(float(z), 2) for z in s.height_m[:k * 4 + 2:max(1, k // 40)]],
        "v": [round(float(x), 4) for x in v[:k * 4 + 2:max(1, k // 40)]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=11)
    workers = parser.parse_args().workers
    # Longest first, so that the pool ends together. Write after every run, so that a cut keeps the rest.
    order = sorted(RUNS, key=lambda r: -r[1] ** 2 * r[2] * r[3])
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(run, spec) for spec in order]):
            r = future.result()
            results.append(r)
            print(f"{r['hour']:5.2f} h {r['gyroperiods']:.0f} turns grid {r['cells_per_debye']} x "
                  f"{r['samples_per_cell']} seq {r['sequence']}: wall {r['wall']:+.3f} V ({r['wall_force']:+.3f}), "
                  f"valley {r['valley']:+.3f} V, rms {r['reference_rms']:.3f} V, returned {r['returned_share']:.3f}, "
                  f"{r['seconds']:.0f} s", flush=True)
            results.sort(key=lambda r: (r["hour"], r["gyroperiods"], r["cells_per_debye"], r["sequence"]))
            TARGET.write_text(json.dumps({"gyroperiod_omega_pe_t": GYROPERIOD_PE, "runs": results},
                                         separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
