"""Draw the potential of every solve_presheath branch shape from solved examples.

Each panel is one zero-current solution: the collisionless sheath in metres on the left and the quasi-neutral outer
region in replacement lengths tau on the right. The solid curve replaces electrons in proportion to their residence
time (the default); the dashed curve solves the same inputs with replacement in proportion to distance, on the same
branch or, when that branch has no solution, on the branch the automatic choice finds. The script solves the seven
cases (in parallel), stores the profiles in ``docs/figures/data/presheath_branches.json`` and draws
``docs/figures/presheath_branches.png``. Pass ``--reuse`` to redraw from the stored JSON. The labels need a Japanese
font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...).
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
from matplotlib.lines import Line2D
import numpy as np

from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_presheath

QE = 1.602176634e-19
ME = 9.1093837015e-31
ROOT = Path(__file__).resolve().parents[1]

INK = "#202F3C"
MUTED = "#6B7A88"
GRID = "#D5DCE2"
OUTER = "#EEF5F9"
COLORS = {"A": "#0072B2", "B_out": "#D55E00", "B_nw": "#E69F00", "C": "#009E73"}
JAPANESE_FONTS = ("BIZ UDPGothic", "Noto Sans JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic")
TAU_TICKS = (0, 0.1, 0.5, 2, 6, 16)


def lunar(elevation_deg, drift, te=12.0):
    """ZhaoParams defaults: 8.7 cm^-3, cold ions at 468 km/s sin(alpha), 64 sin(alpha) cm^-3 of 2.2 eV emission."""
    normal = math.sin(math.radians(elevation_deg))
    return {
        "density_m3": 8.7e6, "electron_temperature_ev": te, "electron_drift_mps": 468e3 * normal if drift else 0.0,
        "ion_speed_mps": 468e3 * normal, "ion_temperature_ev": 0.0, "emission_temperature_ev": 2.2,
        "emission_flux_m2_s": 64e6 * normal * math.sqrt(2 * QE * 2.2 / ME) / (2 * math.sqrt(math.pi)),
    }


def stream(te, current_ua_m2):
    """20 cm^-3, electrons and ions at 400 km/s toward the wall, 10 eV ions, 2.2 eV emission of the given current."""
    return {
        "density_m3": 20e6, "electron_temperature_ev": te, "electron_drift_mps": 400e3, "ion_speed_mps": 400e3,
        "ion_temperature_ev": 10.0, "emission_temperature_ev": 2.2, "emission_flux_m2_s": current_ua_m2 * 1e-6 / QE,
    }


# (key, branch, title, conditions, inputs)
CASES = (
    ("a_negative_edge", "A", "A：谷も端も負", "ドリフトあり・太陽高度 60°", lunar(60.0, True)),
    ("a_positive_edge", "A", "A：谷は負、端は正", "ドリフトなし・30°", lunar(30.0, False)),
    ("a_positive_valley", "A", "A：谷も正", "ドリフトなし・60°", lunar(60.0, False)),
    ("b_out_fold", "B_out", "B_out：外側に谷（折り返し端）", "$T_e$ = 4 eV・36 µA/m²", stream(4.0, 36.0)),
    ("b_out_regular", "B_out", "B_out：外側に浅い谷（正則な端）", "$T_e$ = 2.75 eV・36 µA/m²", stream(2.75, 36.0)),
    ("b_nw", "B_nw", "B_nw：谷なし", "ドリフトなし・45°・$T_e$ = 3 eV", lunar(45.0, False, te=3.0)),
    ("c", "C", "C：壁が最低", "$T_e$ = 4 eV・0.3 µA/m²", stream(4.0, 0.3)),
)


def thin(*columns, points=600):
    """At most about `points` samples of each column (keeping the minimum of the second), to 7 digits."""
    n = len(columns[0])
    keep = np.unique(np.r_[np.linspace(0, n - 1, min(n, points)).round().astype(int), np.argmin(columns[1])])
    return [[float(f"{value:.7g}") for value in np.asarray(column)[keep]] for column in columns]


def profile(s):
    sheath_z, sheath_potential = thin(s.sheath_z_m, s.sheath_potential_v)
    outer_tau, outer_potential = thin(s.outer_tau, s.outer_potential_v)
    return {
        "branch": s.branch, "edge": None if s.branch != "B_out" else ("regular" if s.outer_well_seed is None else "fold"),
        "wall_potential_v": s.wall_potential_v, "band_potential_v": s.band_potential_v,
        "minimum_potential_v": s.minimum_potential_v,
        "sheath_z_m": sheath_z, "sheath_potential_v": sheath_potential,
        "outer_tau": outer_tau, "outer_potential_v": outer_potential,
        "replaced_return_flux_m2_s": float(np.sum(s.replaced_return_bin_flux_m2_s)),
        "current_residual_a_m2": s.current_residual_a_m2,
    }


def solve(case):
    key, branch, _, _, values = case
    reservoir = FixedReservoir(
        (MaxwellianElectrons(values["density_m3"], values["electron_temperature_ev"], values["electron_drift_mps"]),),
        values["density_m3"], values["ion_speed_mps"], values["ion_temperature_ev"])
    emission = MaxwellianEmission(values["emission_flux_m2_s"], values["emission_temperature_ev"])
    row = {"key": key, "inputs": values, **profile(solve_presheath(reservoir, emission, branch))}
    try:
        distance = solve_presheath(reservoir, emission, branch, replacement="distance")
    except ArithmeticError:
        distance = solve_presheath(reservoir, emission, None, replacement="distance")
    row["distance"] = profile(distance)
    return row


def volts(v):
    return f"{v:+.2f} V".replace("-", "−") if abs(v) >= 0.1 else f"{v * 1e3:+.0f} mV".replace("-", "−")


def draw(rows, output):
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in JAPANESE_FONTS if name in available), None)
    if family is None:
        raise SystemExit("Install a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...) to draw the labels.")
    # Without hinting the underscore of small branch names does not vanish between pixel rows.
    plt.rcParams.update({"font.family": family, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.hinting": "no_hinting"})
    fig = plt.figure(figsize=(13.2, 12.8))
    outer_grid = fig.add_gridspec(4, 2, left=0.065, right=0.985, top=0.895, bottom=0.05, hspace=0.66, wspace=0.2)
    fig.text(0.065, 0.975, "外側領域付きモデルの電位：枝ごとの形", size=17, weight="bold", color=INK)
    fig.text(0.065, 0.952, "各パネルは solve_presheath の零電流解。左はシース（壁からの高さ m）、"
             "右は準中性の外側領域（端からの距離 τ、平方根の目盛り）", size=10.5, color=MUTED)
    by_key = {row["key"]: row for row in rows}
    for index, (key, branch, title, conditions, _) in enumerate(CASES):
        row = by_key[key]
        cell = outer_grid[index // 2, index % 2].subgridspec(1, 2, width_ratios=(0.38, 0.62), wspace=0.0)
        sheath, outer = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
        color = COLORS[branch]
        z = np.asarray(row["sheath_z_m"])
        phi = np.asarray(row["sheath_potential_v"])
        tau = np.maximum(np.asarray(row["outer_tau"]), 0.0)
        far = np.asarray(row["outer_potential_v"])
        other = row["distance"]
        other_z, other_phi = np.asarray(other["sheath_z_m"]), np.asarray(other["sheath_potential_v"])
        other_tau, other_far = np.maximum(np.asarray(other["outer_tau"]), 0.0), np.asarray(other["outer_potential_v"])
        values = np.r_[phi, far, other_phi, other_far, 0.0]
        span = values.max() - values.min()
        low, high = values.min() - 0.12 * span, values.max() + 0.16 * span
        for axis in (sheath, outer):
            axis.set_ylim(low, high)
            axis.axhline(0.0, color=GRID, ls="--", lw=1.0, zorder=1)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8.5, length=3)
        outer.set_facecolor(OUTER)
        outer.spines["left"].set_color(MUTED)
        outer.tick_params(axis="y", left=False, labelleft=False)
        dashed = COLORS[other["branch"]]
        sheath.plot(other_z, other_phi, color=dashed, lw=1.5, ls=(0, (4, 2.5)), zorder=3)
        outer.plot(np.sqrt(np.minimum(other_tau, tau[-1])), other_far, color=dashed, lw=1.5, ls=(0, (4, 2.5)), zorder=3)
        sheath.plot(z, phi, color=color, lw=2.2)
        outer.plot(np.sqrt(tau), far, color=color, lw=2.2)
        sheath_end = max(z[-1], other_z[-1])
        sheath.set_xlim(0.0, sheath_end)
        # Keep the last sheath tick clear of the outer tau = 0 label.
        sheath.set_xticks([t for t in sheath.get_xticks() if 0.0 <= t <= 0.85 * sheath_end])
        outer.set_xlim(0.0, math.sqrt(tau[-1]))
        outer.set_xticks([math.sqrt(t) for t in TAU_TICKS if t <= tau[-1]])
        outer.set_xticklabels([f"{t:g}" for t in TAU_TICKS if t <= tau[-1]])
        sheath.set_xlabel("z [m]", fontsize=9, color=MUTED, labelpad=1)
        outer.set_xlabel("τ", fontsize=9, color=MUTED, labelpad=1)
        sheath.set_ylabel("電位 [V]", fontsize=9, color=MUTED)
        outer.text(0.98, 0.04, "0 V（遠方）", transform=outer.transAxes, ha="right", fontsize=8, color=MUTED) \
            if far[-1] > low + 0.2 * span else None
        sheath.plot(0.0, row["wall_potential_v"], "o", ms=7, color=color, mec="white", mew=1.2, zorder=5, clip_on=False)
        outer.plot(0.0, row["band_potential_v"], "D", ms=6.5, color="white", mec=color, mew=1.8, zorder=5,
                   clip_on=False)
        minimum = row["minimum_potential_v"]
        if minimum is not None and minimum < row["wall_potential_v"]:
            if abs(phi.min() - minimum) <= abs(far.min() - minimum):
                sheath.plot(z[np.argmin(phi)], minimum, "v", ms=7.5, color=color, mec="white", mew=1.0, zorder=6)
            else:
                outer.plot(math.sqrt(tau[np.argmin(far)]), minimum, "v", ms=7.5, color=color, mec="white", mew=1.0,
                           zorder=6)
        if np.ptp(np.r_[far, 0.0]) < 0.1 * span:
            # The outer region is too shallow to read at the panel scale: zoom into it.
            inset = outer.inset_axes((0.36, 0.38, 0.6, 0.5))
            inset.set_facecolor("white")
            inset.plot(np.sqrt(np.minimum(other_tau, tau[-1])), other_far * 1e3, color=dashed, lw=1.3,
                       ls=(0, (4, 2.5)))
            inset.plot(np.sqrt(tau), far * 1e3, color=color, lw=1.8)
            inset.axhline(0.0, color=GRID, ls="--", lw=0.9)
            inset.plot(0.0, row["band_potential_v"] * 1e3, "D", ms=5, color="white", mec=color, mew=1.5,
                       clip_on=False, zorder=5)
            if minimum is not None and far.min() < min(0.0, row["band_potential_v"]) - 1e-9:
                inset.plot(math.sqrt(tau[np.argmin(far)]), far.min() * 1e3, "v", ms=6, color=color, mec="white",
                           zorder=6)
            inset.set_xlim(0.0, math.sqrt(tau[-1]))
            inset.set_xticks([math.sqrt(t) for t in (0, 0.5, 2, 16) if t <= tau[-1]])
            inset.set_xticklabels([f"{t:g}" for t in (0, 0.5, 2, 16) if t <= tau[-1]])
            inset.tick_params(labelsize=7.5, length=2, colors=MUTED)
            inset.set_title("外側の拡大 [mV]", fontsize=8, color=MUTED, loc="left", pad=2)
            for side in inset.spines.values():
                side.set_color(GRID)
        texts = [f"壁 {volts(row['wall_potential_v'])}", f"端 {volts(row['band_potential_v'])}"]
        if minimum is not None and minimum < min(row["wall_potential_v"], row["band_potential_v"]):
            texts.append(f"谷 {volts(minimum)}")
        peak = far.max()
        if peak > max(row["band_potential_v"], 0.0) + 0.02 * span:
            texts.append(f"外側の山 {volts(peak)}")
        if other["branch"] != branch:
            texts.append(f"破線は {other['branch']}")
        elif max(abs(other["wall_potential_v"] - row["wall_potential_v"]),
                 abs(other["band_potential_v"] - row["band_potential_v"])) < 5e-4:
            texts.append("シースは共通")
        else:
            texts.append(f"破線の壁 {volts(other['wall_potential_v'])}")
        sheath.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=20)
        sheath.text(0.0, 1.04, conditions + "　" + "　".join(texts), transform=sheath.transAxes, fontsize=9,
                    color=MUTED, va="bottom")
    key_axis = fig.add_subplot(outer_grid[3, 1])
    key_axis.axis("off")
    handles = [
        Line2D([], [], marker="o", ls="", ms=7, color=INK, mec="white", label="壁電位 W（零電流で決まる）"),
        Line2D([], [], marker="D", ls="", ms=6.5, color="white", mec=INK, mew=1.8,
               label="シース端（準中性域の端、τ = 0）"),
        Line2D([], [], marker="v", ls="", ms=7.5, color=INK, mec="white", label="谷（壁より低い最低電位）"),
        Line2D([], [], ls="--", color=GRID, label="遠方の電位 0 V"),
        Line2D([], [], lw=2.2, color=INK, label="実線：滞在時間に比例する置換（既定）"),
        Line2D([], [], lw=1.5, ls=(0, (4, 2.5)), color=INK, label="破線：距離に比例する置換"),
    ]
    key_axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.12), frameon=False, fontsize=10,
                    title="記号", alignment="left",
                    title_fontproperties={"weight": "bold", "size": 10.5})
    lines = (
        ("A", "谷がシース内。時間比例では外側に端や 0 V を越える山ができる"),
        ("B_out", "谷が外側領域にある。シースは壁から端へ単調に下がる"),
        ("B_nw", "谷がなく、正の端から 0 V へ単調に下がる"),
        ("C", "壁が最低電位で、放出電子はすべて逃げる"),
    )
    for k, (name, text) in enumerate(lines):
        y = 0.22 - 0.1 * k
        key_axis.text(0.0, y, name, transform=key_axis.transAxes, fontsize=10, weight="bold", color=COLORS[name],
                      va="top")
        key_axis.text(0.13, y, text, transform=key_axis.transAxes, fontsize=9.5, color=INK, va="top")
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--reuse", action="store_true", help="redraw from the stored JSON without solving")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.output / "data" / "presheath_branches.json"
    if args.reuse:
        rows = json.loads(data.read_text())["cases"]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(solve, CASES))
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(json.dumps({"cases": rows}, indent=1) + "\n")
    for row in rows:
        print(f"{row['key']:18s} {row['branch']:5s} {row['edge'] or '':8s} W={row['wall_potential_v']:+.4f} "
              f"edge={row['band_potential_v']:+.4f} min={row['minimum_potential_v']} "
              f"outer=[{min(row['outer_potential_v']):+.4f}, {max(row['outer_potential_v']):+.4f}]")
        other = row["distance"]
        print(f"{'  distance':18s} {other['branch']:5s} {other['edge'] or '':8s} W={other['wall_potential_v']:+.4f} "
              f"edge={other['band_potential_v']:+.4f} min={other['minimum_potential_v']} "
              f"outer=[{min(other['outer_potential_v']):+.4f}, {max(other['outer_potential_v']):+.4f}]")
    draw(rows, args.output / "presheath_branches.png")


if __name__ == "__main__":
    main()
