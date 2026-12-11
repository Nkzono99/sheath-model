#!/usr/bin/env python3
"""Draw the figures of the outer-region pages of the physical model (docs/model/fixed/).

    python examples/plot_model_outer.py                  # solve and draw every figure
    python examples/plot_model_outer.py --reuse          # draw from the stored JSON
    python examples/plot_model_outer.py --only survival  # one figure

structure: sheath and outer region of the A solution of examples/plot_replacement.py (solar elevation 60 deg,
    electron drift 1000 km/s, replacement in time), with the electron density of the outer region split into the
    populations that the replacement distinguishes. The split uses the Replacement class of plot_replacement.py.
survival: fraction exp(-theta) of an outgoing electron that is not yet replaced, against its speed, for the three
    replacement laws at a uniform potential (closed form).
wall_scan: wall current and wall field against a prescribed wall potential, read from
    docs/figures/data/model_outer_wall_scan.json. --wall-scan FILE rewrites that JSON from the output of the Fortran
    example (fpm run --profile release --example presheath_wall_scan > FILE).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_interpretation import use_japanese_font
from plot_replacement import BLUE, GREEN, GRID, INK, MUTED, ORANGE, YELLOW, Replacement, inputs, reservoir_of
from sheath_model import MaxwellianEmission, solve_presheath

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/figures/data"
RED = "#C8401E"
WIDTH = 11.8


def solve_structure(far_tau=32.0):
    values = inputs()
    reservoir = reservoir_of(values)
    emission = MaxwellianEmission(values["emission_flux_m2_s"], values["emission_temperature_ev"])
    solution = solve_presheath(reservoir, emission, "A", far_tau=far_tau, replacement="time")
    step = max(1, len(solution.sheath_z_m)//400)
    data = {
        "inputs": values,
        "branch": solution.branch,
        "wall_potential_v": solution.wall_potential_v,
        "minimum_potential_v": solution.minimum_potential_v,
        "edge_potential_v": solution.band_potential_v,
        "sheath": {"z_m": solution.sheath_z_m[::step].tolist(),
                   "potential_v": solution.sheath_potential_v[::step].tolist()},
        "outer": {"time": {"tau": solution.outer_tau.tolist(), "potential_v": solution.outer_potential_v.tolist()}},
    }
    model = Replacement(data, "time")
    taus = np.r_[0.0, np.geomspace(0.01, 10.0, 60)]
    rows = {"tau": taus.tolist(), "incoming": [], "reflected": [], "emitted": [], "replaced": [], "ions": []}
    for tau in taus:
        psi = model.depth_at(tau)
        cut = math.sqrt(model.depth - psi)
        w = np.r_[-np.geomspace(40, 1e-9, 16000), np.linspace(0, cut, 12000, endpoint=False),
                  cut + np.geomspace(1e-9, 40, 16000)]
        parts = model.parts(tau, w)
        for key, colour in (("incoming", "blue"), ("reflected", "green"), ("emitted", "orange"),
                            ("replaced", "yellow")):
            rows[key].append(float(np.trapezoid(parts[colour], w)))
        rows["ions"].append(float(reservoir.ion_density(-psi)))
    data["densities_m3"] = rows
    total = np.sum([rows[k] for k in ("incoming", "reflected", "emitted", "replaced")], axis=0)
    print(f"structure: electron density / ion density - 1, largest {np.max(abs(total/np.array(rows['ions']) - 1)):.2e}")
    return data


def volts(value, digits=2):
    return f"{value:+.{digits}f} V".replace("-", "−")


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=INK, labelsize=10)
    axis.grid(color=GRID, lw=0.6, alpha=0.7)
    axis.set_axisbelow(True)


def structure(data, output):
    far = data["inputs"]["density_m3"]
    z = np.array(data["sheath"]["z_m"])
    phi = np.array(data["sheath"]["potential_v"])
    tau = np.array(data["outer"]["time"]["tau"])
    outer = np.array(data["outer"]["time"]["potential_v"])
    rows = {key: np.array(value) for key, value in data["densities_m3"].items()}
    wall, valley, edge = data["wall_potential_v"], data["minimum_potential_v"], data["edge_potential_v"]

    fig = plt.figure(figsize=(WIDTH, 7.6), facecolor="white")
    fig.text(0.055, 0.945, "無衝突シースと準中性の外側領域（固定入射モデルの A 解）", size=17, weight="bold", color=INK)
    fig.text(0.055, 0.905, "太陽高度 60°、太陽風 8.7 cm⁻³・12 eV、電子ドリフト 1000 km/s、滞在時間に比例する置換",
             size=10.5, color=MUTED)
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.975, top=0.83, bottom=0.085, width_ratios=[1, 1.55],
                            hspace=0.42, wspace=0.16)
    sheath = fig.add_subplot(grid[0, 0])
    region = fig.add_subplot(grid[0, 1], sharey=sheath)
    key = fig.add_subplot(grid[1, 0])
    density = fig.add_subplot(grid[1, 1])

    sheath.plot(z, phi, color=INK, lw=2.2)
    sheath.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    low = int(np.argmin(phi))
    sheath.plot([0], [wall], "o", color=RED, ms=6)
    sheath.plot([z[low]], [phi[low]], "o", color=BLUE, ms=6)
    sheath.annotate(f"壁 {volts(wall)}", (0, wall), xytext=(z[-1]*0.08, wall), va="center", size=10.5, color=RED)
    sheath.annotate(f"谷 {volts(valley)}", (z[low], phi[low]), xytext=(z[low] + z[-1]*0.05, phi[low] - 1.05),
                    va="center", size=10.5, color=BLUE)
    sheath.text(z[-1], edge + 0.45, f"端へ近づく（{volts(edge)}）", ha="right", size=10.5, color=INK)
    sheath.set(xlim=(-z[-1]*0.02, z[-1]), ylim=(valley - 1.9, 1.3), xlabel="壁からの高さ z [m]", ylabel="電位 φ [V]")
    sheath.set_title("無衝突シース（Poisson 方程式を解く）", loc="left", size=12, weight="bold", color=INK, pad=8)
    style(sheath)

    shown = tau <= 10.0
    region.plot(tau[shown], outer[shown], color=INK, lw=2.2)
    region.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    region.plot([0], [edge], "o", color=INK, ms=6)
    region.annotate(f"準中性域の端 {volts(edge)}", (0, edge), xytext=(0.5, edge), va="center", size=10.5, color=INK)
    for at in (1.0, 2.0):
        value = float(np.interp(at, tau, outer))
        region.plot([at], [value], "o", color=INK, ms=4.5)
        region.annotate(f"τ = {at:g}：{volts(value)}", (at, value), xytext=(at + 0.35, value - 1.2), size=10.5,
                        color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    region.text(9.9, 0.3, "遠方 0 V", ha="right", size=10, color=MUTED)
    region.set(xlim=(-0.15, 10.0), xlabel="準中性域の端からの距離 τ（置換長 ℓ を単位とする）")
    region.set_title("準中性の外側領域（各高さで電子密度 ＝ イオン密度）", loc="left", size=12, weight="bold",
                     color=INK, pad=8)
    plt.setp(region.get_yticklabels(), visible=False)
    style(region)

    x = rows["tau"]
    layers = [("incoming", BLUE, "遠方から入ってくる太陽風電子（置換されない）"),
              ("reflected", GREEN, "シースで跳ね返った太陽風電子（まだ置換されていない）"),
              ("emitted", ORANGE, "谷を越えて抜けた光電子（まだ置換されていない）"),
              ("replaced", YELLOW, "置換されて入った電子（遠方の外向きの分布）")]
    base = np.zeros_like(x)
    for name, colour, _ in layers:
        density.fill_between(x, base/far, (base + rows[name])/far, color=colour, alpha=0.85, lw=0)
        base = base + rows[name]
    density.plot(x, rows["ions"]/far, color=INK, lw=1.8, ls=(0, (5, 2)))
    density.annotate("イオン密度（破線）", (6.0, np.interp(6.0, x, rows["ions"]/far)), xytext=(6.0, 1.11),
                     ha="center", size=10.5, color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    density.set(xlim=(-0.15, 10.0), ylim=(0, 1.22), xlabel="準中性域の端からの距離 τ",
                ylabel="密度 / 遠方の密度")
    density.set_title("外側領域の電子密度の内訳", loc="left", size=12, weight="bold", color=INK, pad=8)
    style(density)

    key.axis("off")
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.text(0.0, 0.97, "電子の集団（右の図の色）", size=11.5, weight="bold", color=INK, va="top")
    for row, (name, colour, label) in enumerate(layers[::-1]):
        y = 0.80 - 0.135*row
        key.add_patch(plt.Rectangle((0.0, y - 0.035), 0.055, 0.07, color=colour, alpha=0.85, lw=0))
        share0, share2 = rows[name][0]/rows["ions"][0], np.interp(2.0, x, rows[name]/rows["ions"])
        key.text(0.085, y, label, size=9.6, color=INK, va="center")
        key.text(0.085, y - 0.055, f"τ = 0 で {100*share0:.0f}%、τ = 2 で {100*share2:.0f}%", size=9.2,
                 color=MUTED, va="center")
    key.text(0.0, 0.19, "置換が進むと、外へ向かう電子は遠方の外向きの分布に置き換わり、\n"
             "電子密度がイオン密度に等しくなる電位が端の値から 0 V へ移る。",
             size=9.6, color=INK, va="top", linespacing=1.5)
    fig.savefig(output / "model_outer_structure.png", dpi=170, facecolor="white")
    plt.close(fig)


def survival(output):
    """exp(-theta) at a uniform potential: theta = tau [(1 - a) + a v_ref / v] for a path of length tau."""
    speed = np.linspace(0.02, 3.0, 600)
    panels = (("滞在時間に比例（a = 1）", 1.0), ("距離に比例（a = 0）", 0.0),
              ("数を保存（a = 5.8%：月面の既定の A の端）", 0.058))
    taus = ((0.25, "#F2B38F"), (0.75, "#E0703A"), (2.0, "#9E3A12"))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.5), facecolor="white", sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.14, wspace=0.08)
    fig.text(0.055, 0.925, "置換則ごとの、まだ置換されていない電子の割合", size=17, weight="bold", color=INK)
    fig.text(0.055, 0.855, "準中性域の端を出て距離 τ だけ進んだ電子が元の分布のまま残る割合 exp(−θ)。"
             r"電位が一様な場合の式 $\theta = \tau\,[(1 - a) + a\,v_{\mathrm{ref}}/v]$ から描いた。", size=10.5, color=MUTED)
    for axis, (title, share) in zip(axes, panels):
        for tau, colour in taus:
            left = np.exp(-tau*((1 - share) + share/speed))
            axis.plot(speed, left, color=colour, lw=2.2)
            at = 2.55
            value = float(np.interp(at, speed, left))
            axis.text(at, value + 0.035, f"τ = {tau:g}", size=10, color=colour, ha="center")
        axis.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        axis.set(xlim=(0, 3), ylim=(0, 1.0), xlabel=r"電子の法線速さ $v / v_{\mathrm{ref}}$")
        axis.set_title(title, loc="left", size=11.5, weight="bold", color=INK, pad=8)
        style(axis)
    axes[0].set_ylabel("残る割合 exp(−θ)")
    axes[0].text(1.04, 0.95, r"$v = v_{\mathrm{ref}}$", size=9.5, color=MUTED)
    axes[0].text(1.5, 0.05, "遅い電子ほど早く置換される", size=10, color=INK)
    axes[1].text(1.1, 0.05, "速さに依らない", size=10, color=INK)
    axes[2].text(1.1, 0.05, "ごく遅い電子だけが早い", size=10, color=INK)
    fig.savefig(output / "model_outer_survival.png", dpi=170, facecolor="white")
    plt.close(fig)


def wall_scan(output):
    data = json.loads((DATA / "model_outer_wall_scan.json").read_text(encoding="utf-8"))
    wall = np.array(data["wall_potential_v"])
    current = np.array(data["current_a_m2"])*1e6
    field = np.array(data["wall_field_v_m"])
    valley = np.array(data["minimum_potential_v"])
    edge = np.array(data["edge_potential_v"])
    root = data["zero_current"]

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.14, wspace=0.3)
    fig.text(0.055, 0.925, "壁電位を指定した外側領域付きの解（A）", size=17, weight="bold", color=INK)
    fig.text(0.055, 0.855, "太陽高度 60°、太陽風 8.7 cm⁻³・12 eV、電子ドリフト ＝ イオンの法線速度 405 km/s、"
             "光電子 55.4 cm⁻³・2.2 eV。縦の破線は零電流の解。", size=10.5, color=MUTED)
    rows = ((axes[0], current, "壁電流 J [µA/m²]", "壁電流（壁へ向かう電子が正）"),
            (axes[1], field, "壁の電場 −dφ/dz [V/m]", "壁の電場"))
    for axis, values, label, title in rows:
        axis.plot(wall, values, color=INK, lw=2.2, marker="o", ms=3.5)
        axis.axvline(root["wall_potential_v"], color=MUTED, lw=0.9, ls=(0, (4, 3)))
        axis.set(xlabel="指定した壁電位 W [V]", ylabel=label)
        axis.set_title(title, loc="left", size=11.5, weight="bold", color=INK, pad=8)
        style(axis)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    low, high = axes[0].get_ylim()
    axes[0].fill_between(wall, 0, current, where=current > 0, color=ORANGE, alpha=0.18, lw=0)
    axes[0].fill_between(wall, 0, current, where=current < 0, color=BLUE, alpha=0.18, lw=0)
    axes[0].annotate(f"J = 0：W = {volts(root['wall_potential_v'], 3)}", (root["wall_potential_v"], 0),
                     xytext=(root["wall_potential_v"] + 0.12, low + 0.16*(high - low)), size=10, color=INK,
                     arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    axes[1].plot([root["wall_potential_v"]], [root["wall_field_v_m"]], "o", color=RED, ms=6)
    axes[1].annotate(f"{root['wall_field_v_m']:.3f} V/m", (root["wall_potential_v"], root["wall_field_v_m"]),
                     xytext=(8, -14), textcoords="offset points", size=10, color=RED)
    axes[2].plot(wall, edge, color=INK, lw=2.2, marker="o", ms=3.5)
    axes[2].plot(wall, valley, color=BLUE, lw=2.2, marker="o", ms=3.5)
    axes[2].axvline(root["wall_potential_v"], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    axes[2].text(1.0, float(np.interp(1.0, wall, edge)) + 0.2, "準中性域の端", ha="right", size=10, color=INK)
    axes[2].text(1.75, float(np.interp(1.75, wall, valley)) - 0.28, "谷", size=10, color=BLUE)
    axes[2].set(xlabel="指定した壁電位 W [V]", ylabel="電位 [V]")
    axes[2].set_title("谷と準中性域の端の電位", loc="left", size=11.5, weight="bold", color=INK, pad=8)
    style(axes[2])
    fig.savefig(output / "model_outer_wall_scan.png", dpi=170, facecolor="white")
    plt.close(fig)


def read_wall_scan(path):
    """Store the output of the Fortran example presheath_wall_scan as the JSON that wall_scan draws."""
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    root = next([float(v) for v in row[1:]] for row in rows if row and row[0] == "root")
    points = np.array([[float(v) for v in row[1:]] for row in rows if row and row[0] == "point"])
    names = ("wall_potential_v", "current_a_m2", "wall_field_v_m", "edge_potential_v", "minimum_potential_v")
    data = {"zero_current": dict(zip(names, root))}
    data.update({name: points[:, column].tolist() for column, name in enumerate(names)})
    (DATA / "model_outer_wall_scan.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--reuse", action="store_true", help="draw the structure from the stored JSON")
    parser.add_argument("--only", choices=("structure", "survival", "wall_scan"))
    parser.add_argument("--wall-scan", type=Path, metavar="FILE",
                        help="output of the Fortran example presheath_wall_scan, stored as the wall_scan JSON")
    args = parser.parse_args()
    if args.wall_scan:
        read_wall_scan(args.wall_scan)
    use_japanese_font()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "structure"):
        stored = DATA / "model_outer_structure.json"
        if args.reuse:
            data = json.loads(stored.read_text(encoding="utf-8"))
        else:
            data = solve_structure()
            stored.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        structure(data, args.output)
    if args.only in (None, "survival"):
        survival(args.output)
    if args.only in (None, "wall_scan"):
        wall_scan(args.output)


if __name__ == "__main__":
    main()
