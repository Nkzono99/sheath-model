"""Draw the outer region of four solve_presheath branches with the distance and the conserving replacement.

Each column is one zero-current solution whose far reservoir carries no current (electrons drift at the ion speed):
A, C, a fold-edge B_out and B_nw. The rows show the outer potential, the normal current in the outer region over the
ion current, and the two parts of the conserving replacement: the share of the rate that is fixed in time and how far
the amplitude of the replacement targets lies below 1. The script solves the eight cases, stores the profiles in
``docs/figures/data/presheath_conserving.json`` and draws ``docs/figures/presheath_conserving.png``. Pass ``--reuse``
to redraw from the stored JSON. The labels need a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...).
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_presheath

QE = 1.602176634e-19
ME = 9.1093837015e-31
ROOT = Path(__file__).resolve().parents[1]

INK = "#202F3C"
MUTED = "#6B7A88"
GRID = "#D5DCE2"
DISTANCE = "#8A96A1"
CONSERVING = "#C0392B"
SHARE = "#E69F00"
AMPLITUDE = "#0072B2"
JAPANESE_FONTS = ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic")
TAU_TICKS = (0, 0.1, 0.5, 2, 6, 16)


def lunar(elevation_deg):
    """8.7 cm^-3, 12 eV electrons and cold ions at 468 km/s sin(alpha), 64 sin(alpha) cm^-3 of 2.2 eV emission."""
    normal = math.sin(math.radians(elevation_deg))
    return {
        "density_m3": 8.7e6, "electron_temperature_ev": 12.0, "speed_mps": 468e3 * normal, "ion_temperature_ev": 0.0,
        "emission_flux_m2_s": 64e6 * normal * math.sqrt(2 * QE * 2.2 / ME) / (2 * math.sqrt(math.pi)),
    }


def stream(te, current_ua_m2):
    """20 cm^-3, electrons and ions at 400 km/s toward the wall, 10 eV ions, 2.2 eV emission of the given current."""
    return {
        "density_m3": 20e6, "electron_temperature_ev": te, "speed_mps": 400e3, "ion_temperature_ev": 10.0,
        "emission_flux_m2_s": current_ua_m2 * 1e-6 / QE,
    }


# (key, branch, title, conditions, inputs)
CASES = (
    ("a", "A", "A：谷も端も負", "月面の既定・太陽高度 60°", lunar(60.0)),
    ("c", "C", "C：壁が最低", "$T_e$ = 4 eV・0.3 µA/m²", stream(4.0, 0.3)),
    ("b_out", "B_out", "B_out：外側に谷", "$T_e$ = 4 eV・36 µA/m²", stream(4.0, 36.0)),
    ("b_nw", "B_nw", "B_nw：谷なし、端は正", "$T_e$ = 2.75 eV・36 µA/m²", stream(2.75, 36.0)),
)


def solve(case):
    key, branch, _, _, inputs = case
    density, speed = inputs["density_m3"], inputs["speed_mps"]
    electrons = MaxwellianElectrons(density, inputs["electron_temperature_ev"], speed)
    reservoir = FixedReservoir((electrons,), density, speed, inputs["ion_temperature_ev"])
    emission = MaxwellianEmission(inputs["emission_flux_m2_s"], 2.2)
    row = {"key": key, "branch": branch, **inputs}
    for law in ("distance", "conserving"):
        solution = solve_presheath(reservoir, emission, branch, replacement=law)
        row[law] = {
            "wall_potential_v": solution.wall_potential_v, "band_potential_v": solution.band_potential_v,
            "minimum_potential_v": solution.minimum_potential_v,
            "outer_tau": solution.outer_tau.tolist(), "outer_potential_v": solution.outer_potential_v.tolist(),
            "outer_current_over_ion_current": (solution.outer_current_a_m2 / (QE * reservoir.ion_flux_m2_s)).tolist(),
            "outer_time_share": solution.outer_time_share.tolist(),
            "outer_amplitude": solution.outer_amplitude.tolist(),
            "time_share_coefficient": solution.time_share_coefficient,
        }
    return row


def root_axis(axis):
    axis.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0.0)), lambda x: x * x))
    axis.set_xlim(0, 16)
    axis.set_xticks(TAU_TICKS)
    axis.set_xticklabels([f"{t:g}" for t in TAU_TICKS])
    axis.grid(color=GRID, linewidth=0.6)
    axis.tick_params(labelsize=8.5)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def draw(rows, output):
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in JAPANESE_FONTS if name in available), None)
    if family is None:
        raise SystemExit("Install a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...) to draw the labels.")
    plt.rcParams.update({"font.family": family, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.hinting": "no_hinting"})
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.6), sharex="col",
                             gridspec_kw={"left": 0.07, "right": 0.985, "top": 0.815, "bottom": 0.075,
                                          "hspace": 0.2, "wspace": 0.3, "height_ratios": (1.0, 0.85, 0.85)})
    fig.text(0.07, 0.965, "外側領域の置換則：距離に比例する置換と、数を保存する置換", size=16, weight="bold", color=INK)
    fig.text(0.07, 0.935, "遠方で電流を持たない入力（電子のドリフト ＝ イオンの速度）の 4 つの枝。横軸は準中性域の端からの距離 τ（平方根の目盛り）",
             size=10, color=MUTED)
    by_key = {row["key"]: row for row in rows}
    for column, (key, _, title, conditions, _) in enumerate(CASES):
        row = by_key[key]
        plain, kept = row["distance"], row["conserving"]
        top, middle, bottom = axes[:, column]
        for axis in (top, middle, bottom):
            root_axis(axis)
        top.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=20)
        top.text(0.0, 1.05, conditions, transform=top.transAxes, fontsize=9, color=MUTED)
        top.axhline(0.0, color=MUTED, linewidth=0.7)
        top.plot(plain["outer_tau"], plain["outer_potential_v"], color=DISTANCE, linewidth=1.6)
        top.plot(kept["outer_tau"], kept["outer_potential_v"], color=CONSERVING, linewidth=1.8)
        middle.set_yscale("log")
        middle.set_ylim(1e-13, 1e-1)
        middle.set_yticks([1e-12, 1e-9, 1e-6, 1e-3])
        middle.plot(plain["outer_tau"], np.abs(plain["outer_current_over_ion_current"]), color=DISTANCE, linewidth=1.6)
        middle.plot(kept["outer_tau"], np.abs(kept["outer_current_over_ion_current"]), color=CONSERVING,
                    linewidth=1.8)
        tau = np.asarray(kept["outer_tau"])
        mid = np.sqrt(tau[:-1] * tau[1:])
        mid[0] = tau[1] / 4
        bottom.plot(mid, 100 * np.asarray(kept["outer_time_share"]), color=SHARE, linewidth=1.8)
        bottom.plot(mid, 100 * (1 - np.asarray(kept["outer_amplitude"])), color=AMPLITUDE, linewidth=1.8)
        bottom.axhline(0.0, color=MUTED, linewidth=0.7)
        bottom.set_xlabel("τ", fontsize=9.5, color=MUTED, labelpad=1)
        peak = max(np.max(np.abs(plain["outer_current_over_ion_current"])), 1e-13)
        middle.text(0.97, 0.9, f"距離に比例：最大 {100 * peak:.2f}%", transform=middle.transAxes, ha="right",
                    va="top", fontsize=8.5, color=MUTED)
        kept_peak = np.max(np.abs(kept["outer_current_over_ion_current"]))
        digit, power = f"{kept_peak:.0e}".split("e")
        middle.text(0.97, 0.3, f"数を保存：最大 ${digit}\\times10^{{{int(power)}}}$", transform=middle.transAxes,
                    ha="right", va="top", fontsize=8.5, color=CONSERVING)
        share = 100 * np.max(kept["outer_time_share"])
        bottom.text(0.97, 0.93, f"時間則の割合：最大 {share:.1f}%" if share > 0 else "時間則の割合：0（電位が正）",
                    transform=bottom.transAxes, ha="right", va="top", fontsize=8.5, color="#A66F00")
        bottom.text(0.97, 0.8, f"倍率：{min(kept['outer_amplitude']):.4f}〜{max(kept['outer_amplitude']):.4f}",
                    transform=bottom.transAxes, ha="right", va="top", fontsize=8.5, color=AMPLITUDE)
    axes[0, 0].set_ylabel("外側の電位 [V]", fontsize=9.5, color=MUTED)
    axes[1, 0].set_ylabel("外側の電流 |J| / イオン電流", fontsize=9.5, color=MUTED)
    axes[2, 0].set_ylabel("割合 a、1 − 倍率 [%]", fontsize=9.5, color=MUTED)
    fig.text(0.07, 0.9, "━ 距離に比例する置換", size=10, color=DISTANCE, weight="bold")
    fig.text(0.24, 0.9, "━ 数を保存する置換", size=10, color=CONSERVING, weight="bold")
    fig.text(0.41, 0.9, "━ 時間に比例する率の割合 a", size=10, color="#A66F00", weight="bold")
    fig.text(0.62, 0.9, "━ 置換先の倍率を 1 から下げた分（1 − 倍率）", size=10, color=AMPLITUDE, weight="bold")
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--reuse", action="store_true", help="redraw from the stored JSON without solving")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.output / "data" / "presheath_conserving.json"
    if args.reuse:
        rows = json.loads(data.read_text())["cases"]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(solve, CASES))
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(json.dumps({"cases": rows}, indent=1) + "\n")
    for row in rows:
        for law in ("distance", "conserving"):
            part = row[law]
            current = np.max(np.abs(part["outer_current_over_ion_current"]))
            print(f"{row['key']:6s} {law:10s} W={part['wall_potential_v']:+.6f} edge={part['band_potential_v']:+.6f} "
                  f"min={part['minimum_potential_v']} |J|max={current:.2e} "
                  f"phi(1)={np.interp(1.0, part['outer_tau'], part['outer_potential_v']):+.5f} "
                  f"share<={max(part['outer_time_share']):.4f} amplitude=[{min(part['outer_amplitude']):.5f}, "
                  f"{max(part['outer_amplitude']):.5f}] kappa={part['time_share_coefficient']}")
    draw(rows, args.output / "presheath_conserving.png")


if __name__ == "__main__":
    main()
