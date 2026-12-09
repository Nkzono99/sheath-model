"""Solve the type explorers of the documentation site over emission current and electron temperature.

Both explorers use the same normal-incidence wind (400 km/s, 20 cm^-3, protons with an isothermal
pressure of 10 eV) and a 2.2 eV half-Maxwellian emission, for 1-100 eV electrons and 0.1-100 uA/m^2:

- fixed: the fixed-reservoir model with the electron-replacement outer region (``solve_presheath``),
  electrons drifting at 400 km/s;
- zhao: the Zhao model (``SheathSolver``), electrons without drift (a positive drift rejects A and C).

For a half-Maxwellian source every density depends on the current J and the wall potential W only
through J exp(-W/T_em), so one A or B solution at the largest current gives all smaller currents: the
same potential curve with the wall cut T_em ln(J_max/J) lower. Type C is solved at each current.
Writes docs/figures/data/explorer_fixed.json and explorer_zhao.json (fixed took about 6 minutes on 56 workers of a
compute node, zhao about 50 minutes on 5 workers of a desktop PC).

    python examples/branch_explorer_data.py [--workers 8] [--model fixed|zhao|both] [--temps 2,6,30]
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sheath_model import (
    FixedEntryParams, FixedReservoir, MaxwellianElectrons, MaxwellianEmission, SheathSolver, classify_branch,
    solve_presheath,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
ROOT = Path(__file__).resolve().parents[1]
TEMPERATURES = (1, 1.5, 2, 2.5, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.5, 6, 7, 8, 9, 10, 12, 14, 16, 18,
                20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100)
J_MAX = 100.0  # uA/m^2
J_MIN = 0.1
EMISSION_T = 2.2
WIND = {"density_m3": 20e6, "speed_mps": 400e3, "ion_temperature_ev": 10.0, "ion_pressure_factor": 1.0}
FIXED_DRIFT = 400e3
# Replacement time for the plotted heights: a lunar radius over the wind speed. The outer distance tau is in
# replacement lengths l = sqrt(2 e T_e / m_e) * t_conv, so l grows with the electron temperature.
REPLACEMENT_TIME_S = 1.7374e6 / WIND["speed_mps"]
C_SAMPLES = 6
C_BISECTIONS = 5  # the upper end of Type C to about 1/32 of a sample spacing in log current


def reservoir(te):
    return FixedReservoir((MaxwellianElectrons(WIND["density_m3"], te, FIXED_DRIFT),), WIND["density_m3"],
                          WIND["speed_mps"], WIND["ion_temperature_ev"], WIND["ion_pressure_factor"])


def emission(j_ua):
    return MaxwellianEmission(j_ua * 1e-6 / QE, EMISSION_T)


def zhao_inputs(te, j_ua):
    flux = j_ua * 1e-6 / QE
    return FixedEntryParams(
        ion_density_m3=WIND["density_m3"], ion_entry_speed_mps=WIND["speed_mps"],
        ion_temperature_ev=WIND["ion_temperature_ev"], ion_pressure_factor=WIND["ion_pressure_factor"],
        electron_temperature_ev=te, electron_drift_mps=0.0,
        emission_density_m3=flux * 2 * math.sqrt(math.pi) / math.sqrt(2 * QE * EMISSION_T / ME),
        emission_temperature_ev=EMISSION_T,
    )


def rounded(values, digits=6):
    return [float(f"{v:.{digits}g}") for v in np.asarray(values, dtype=float)]


def thin(z, v, count, keep=()):
    """About count points spread evenly along the curve in scaled (z, v), keeping the given indices."""
    z = np.asarray(z, dtype=float)
    v = np.asarray(v, dtype=float)
    if len(z) <= count:
        return z, v
    span_z = np.ptp(np.sqrt(z - z[0])) or 1.0
    span_v = np.ptp(v) or 1.0
    step = np.hypot(np.diff(np.sqrt(z - z[0])) / span_z, np.diff(v) / span_v)
    s = np.r_[0.0, np.cumsum(step)]
    index = np.unique(np.r_[np.searchsorted(s, np.linspace(0, s[-1], count)).clip(0, len(z) - 1), 0, len(z) - 1,
                            list(keep)])
    return z[index], v[index]


def outer_points(tau, phi, count=160):
    tau = np.asarray(tau, dtype=float)
    phi = np.asarray(phi, dtype=float)
    marks = np.r_[0.0, np.geomspace(max(tau[1], 1e-6), tau[-1], count)]
    index = np.unique(np.searchsorted(tau, marks).clip(0, len(tau) - 1))
    return tau[index], phi[index]


def fixed_curve(solution, inner=220, outer=120):
    z, v = thin(solution.sheath_z_m, solution.sheath_potential_v, inner,
                keep=[int(np.argmin(solution.sheath_potential_v))])
    tau, o = outer_points(solution.outer_tau, solution.outer_potential_v, outer)
    return {"wall": solution.wall_potential_v, "band": solution.band_potential_v,
            "valley": solution.minimum_potential_v, "z": rounded(z), "v": rounded(v), "tau": rounded(tau),
            "o": rounded(o)}


def fixed_main(te, branches, seed=None):
    """The first of the given branches solved at the largest current; the row without Type C."""
    res, em = reservoir(te), emission(J_MAX)
    row = {"te": te, "ratio": classify_branch(res, em).ratio, "kind": None}
    for branch in branches:
        try:
            solution = solve_presheath(res, em, branch, seed=seed if branch == "B_out" else None)
        except ArithmeticError as error:
            row.setdefault("errors", []).append(f"{branch}: {error}")
            if branch != "B_out" or seed is None:
                continue
            try:  # a neighbour's seed can fail where the default start converges
                solution = solve_presheath(res, em, branch)
            except ArithmeticError as retry:
                row["errors"].append(f"{branch} without seed: {retry}")
                continue
        row.update(kind=branch, **fixed_curve(solution))
        if branch == "B_out":  # a fold edge comes with a continuation seed, a regular one without
            row["edge"] = "regular" if solution.outer_well_seed is None else "fold"
        # The wall can be lowered until it reaches the valley (A) or the quasi-neutral edge (B).
        row["floor"] = solution.minimum_potential_v if branch == "A" else solution.band_potential_v
        if branch == "B_out":
            row["seed"] = solution.outer_well_seed
        return row
    return row


def fixed_b_out_chain(temps):
    """B_out from the A/B boundary downward, continuing each solution from the previous one."""
    rows, seed = [], None
    for te in sorted(temps, reverse=True):
        row = fixed_main(te, ("B_out",), seed)
        seed = row.pop("seed", None)
        rows.append(row)
    return rows


def fixed_c(te, j_ua):
    try:
        solution = solve_presheath(reservoir(te), emission(j_ua), "C")
    except ArithmeticError as error:
        return {"j": j_ua, "ok": False, "error": str(error)}
    return {"j": j_ua, "ok": True, **fixed_curve(solution, inner=120, outer=60)}


def zhao_c(te, j_ua):
    result = zhao_branch(te, "C", j_ua)
    if not result["ok"]:
        return {"j": j_ua, "ok": False}
    return {"j": j_ua, "ok": True, **{k: result[k] for k in ("wall", "z", "v")}}


def refine_c(solve, te, ok, failed):
    """Bisect in log current between a Type C success and the next failure."""
    samples = []
    for _ in range(C_BISECTIONS):
        middle = float(f"{math.sqrt(ok * failed):.5g}")
        sample = solve(te, middle)
        samples.append(sample)
        if sample["ok"]:
            ok = middle
        else:
            failed = middle
    return samples


def bracket(samples):
    """The last success and first failure above it, when the successes start at the lowest current."""
    ordered = sorted(samples, key=lambda s: s["j"])
    for low, high in zip(ordered, ordered[1:]):
        if not ordered[0]["ok"]:
            return None
        if low["ok"] and not high["ok"]:
            return low["j"], high["j"]
    return None


def with_refined_c(pool, solve, samples_by_te):
    jobs = {te: pool.submit(refine_c, solve, te, *bracket(samples)) for te, samples in samples_by_te.items()
            if bracket(samples)}
    for te, job in jobs.items():
        samples_by_te[te] = sorted(samples_by_te[te] + job.result(), key=lambda s: s["j"])
        print(f"refined Type C at {te:g} eV", flush=True)
    return samples_by_te


def zhao_curve(profile):
    z, v = thin(profile.z_m, profile.potential_v, 200,
                keep=[int(np.argmin(profile.potential_v))])
    eq = profile.equilibrium
    return {"wall": eq.surface_potential_v, "valley": eq.minimum_potential_v,
            "valley_z": profile.turning_height_m if eq.branch == "A" else None,
            "z": rounded(z), "v": rounded(v)}


def zhao_branch(te, branch, j_ua=J_MAX):
    solver = SheathSolver()
    try:
        found = solver.solve_equilibrium_candidates(zhao_inputs(te, j_ua), branch=branch)
    except Exception as error:  # noqa: BLE001  (a failed search is recorded, not fatal)
        return {"te": te, "branch": branch, "j": j_ua, "ok": False, "error": str(error)}
    if not found.candidates:
        return {"te": te, "branch": branch, "j": j_ua, "ok": False}
    root = min(found.candidates, key=lambda c: c.residual_norm)
    try:
        profile = solver.build_profile(root)
    except Exception as error:  # noqa: BLE001
        return {"te": te, "branch": branch, "j": j_ua, "ok": False, "error": str(error)}
    return {"te": te, "branch": branch, "j": j_ua, "ok": True, "roots": len(found.candidates), **zhao_curve(profile)}


def c_currents(edge):
    top = min(edge, J_MAX)
    if top <= J_MIN:
        return []
    return [float(f"{j:.4g}") for j in np.geomspace(J_MIN, 0.97 * top, C_SAMPLES)]


def run_fixed(pool, temps):
    classes = {te: classify_branch(reservoir(te), emission(J_MAX)).outcome for te in temps}
    a_temps = [te for te in temps if classes[te] == "A"]
    b_temps = [te for te in temps if classes[te] != "A"]
    jobs = {te: pool.submit(fixed_main, te, ("A",)) for te in a_temps}
    chain = pool.submit(fixed_b_out_chain, b_temps)
    rows = {te: job.result() for te, job in jobs.items()}
    print(f"solved A at {len(rows)} temperatures", flush=True)
    for row in chain.result():
        rows[row["te"]] = row
    no_well = {te: pool.submit(fixed_main, te, ("B_nw",)) for te in b_temps if rows[te]["kind"] is None}
    for te, job in no_well.items():
        errors = rows[te].get("errors", [])
        rows[te] = job.result()
        rows[te]["errors"] = errors + rows[te].get("errors", [])
    c_jobs = {}
    for te, row in rows.items():
        edge = J_MAX * math.exp(-(row["wall"] - row["floor"]) / EMISSION_T) if row.get("kind") else J_MAX
        row["j_edge"] = edge
        c_jobs[te] = [pool.submit(fixed_c, te, j) for j in c_currents(edge)]
    samples = with_refined_c(pool, fixed_c, {te: [job.result() for job in jobs_c] for te, jobs_c in c_jobs.items()})
    for te in temps:
        rows[te]["c"] = samples[te]
    return [rows[te] for te in temps]


def run_zhao(pool, temps):
    main = {(te, b): pool.submit(zhao_branch, te, b) for te in temps for b in ("A", "B")}
    grid = [float(f"{j:.4g}") for j in np.geomspace(J_MIN, J_MAX, 13)]
    c_jobs = {te: [pool.submit(zhao_c, te, j) for j in grid] for te in temps}
    samples = with_refined_c(pool, zhao_c, {te: [job.result() for job in jobs] for te, jobs in c_jobs.items()})
    rows = []
    for te in temps:
        row = {"te": te}
        for branch in ("A", "B"):
            result = main[(te, branch)].result()
            if result["ok"]:
                floor = result["valley"] if branch == "A" else 0.0
                result["j_edge"] = J_MAX * math.exp(-(result["wall"] - floor) / EMISSION_T)
                row[branch] = {k: result[k] for k in ("wall", "valley", "valley_z", "z", "v", "j_edge", "roots")}
            else:
                row[branch] = None
        row["c"] = samples[te]
        rows.append(row)
    return rows


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", 8)))
    parser.add_argument("--model", choices=("fixed", "zhao", "both"), default="both")
    parser.add_argument("--temps", help="comma-separated electron temperatures [eV] (default: the full grid)")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures/data")
    args = parser.parse_args()
    temps = [float(t) for t in args.temps.split(",")] if args.temps else [float(t) for t in TEMPERATURES]
    common = {"density_m3": WIND["density_m3"], "ion_speed_mps": WIND["speed_mps"],
              "ion_temperature_ev": WIND["ion_temperature_ev"], "ion_pressure_factor": WIND["ion_pressure_factor"],
              "emission_temperature_ev": EMISSION_T, "j_max_ua": J_MAX, "j_min_ua": J_MIN}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.model in ("fixed", "both"):
            rows = run_fixed(pool, temps)
            write(args.output / "explorer_fixed.json", {
                "model": "fixed", "inputs": {**common, "electron_drift_mps": FIXED_DRIFT,
                                             "replacement_time_s": REPLACEMENT_TIME_S}, "rows": rows})
        if args.model in ("zhao", "both"):
            rows = run_zhao(pool, temps)
            write(args.output / "explorer_zhao.json", {
                "model": "zhao", "inputs": {**common, "electron_drift_mps": 0.0}, "rows": rows})


if __name__ == "__main__":
    main()
