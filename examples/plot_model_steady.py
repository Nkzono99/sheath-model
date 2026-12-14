"""Draw the computed figures of the steady connected model pages (docs/model/steady/).

Every curve is evaluated with the Python package: the structure of index.md, the edge
distribution of inner-layer.md, and the projected recovery and the similarity profiles of
exterior.md.

    python examples/plot_model_steady.py [--only NAME ...]
"""

import argparse
import math
from pathlib import Path

from plot_model_fixed import GREEN, heading, panel_title, signed, style, use_japanese_font
from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
import numpy as np

from sheath_model import (
    STEADY_DEFAULT_RADIUS_M, STEADY_DEFAULT_TRANSVERSE_SPEED_MPS,
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_steady_disk, solve_steady_exterior,
    solve_steady_sphere,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
R = STEADY_DEFAULT_RADIUS_M
C = STEADY_DEFAULT_TRANSVERSE_SPEED_MPS


def wind(temperature_ev=12.0):
    """20 cm^-3 electrons (12 eV unless given) and 10 eV ions flowing in at 400 km/s (neutral and current free)."""
    return FixedReservoir((MaxwellianElectrons(20e6, temperature_ev, 400e3),), 20e6, 400e3, 10.0)


def emission(current_ua_m2):
    """Half-Maxwellian emission of 2.2 eV with the given current density [uA/m^2]."""
    return MaxwellianEmission(current_ua_m2 * 1e-6 / QE, 2.2)


def structure(output):
    """Inner layers of Type A and C, and the composite profile from the wall to the wind."""
    strong = solve_steady_sphere(wind(), emission(36.0))
    weak = solve_steady_sphere(wind(), emission(0.4))
    fig, (inner, outer) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": (1, 1.25)})
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.14, wspace=0.24)
    heading(fig, "定常接続モデルの電位：内層と外側", y=0.93)

    for sheath, color, label in ((strong, BLUE, "A：36 µA/m²"), (weak, ORANGE, "C：0.4 µA/m²")):
        layer = sheath.layer
        z = np.linspace(0.0, 60.0, 601)
        inner.plot(z, sheath.profile_at(z).potential_v, color=color, lw=2.2, label=label)
        inner.plot(layer.minimum_height_m, layer.minimum_potential_v, "o", ms=6, color=color, mec="white", mew=1)
    a = strong.layer
    inner.annotate(f"壁 {signed(a.wall_potential_v)} V", (0, a.wall_potential_v), xytext=(2.0, a.wall_potential_v),
                   color=INK, size=10.5, va="center")
    inner.annotate(f"谷 {signed(a.minimum_potential_v)} V", (a.minimum_height_m, a.minimum_potential_v),
                   xytext=(a.minimum_height_m + 3.0, a.minimum_potential_v - 0.35), color=INK, size=10.5, va="top")
    inner.axhline(a.edge_potential_v, color=GRID, ls="--", lw=1)
    inner.text(59, a.edge_potential_v + 0.15, f"端 {signed(a.edge_potential_v)} V", color=MUTED, size=10, ha="right")
    c = weak.layer
    inner.annotate(f"壁 {signed(c.wall_potential_v)} V（C の最低点）", (0, c.wall_potential_v),
                   xytext=(2.0, c.wall_potential_v), color=INK, size=10.5, va="center")
    inner.text(59, c.edge_potential_v + 0.15, f"端 {signed(c.edge_potential_v)} V", color=MUTED, size=10, ha="right")
    inner.set(xlim=(0, 60), ylim=(-8.2, 4.6), xlabel="壁からの高さ $z$ [m]", ylabel=r"電位 $\phi$ [V]（遠方の風 0 V）")
    inner.legend(frameon=False, fontsize=10.5, loc="upper right", labelcolor=INK)
    panel_title(inner, "内層（太陽風 12 eV、放出 2.2 eV）")

    disk = solve_steady_disk(wind(), emission(36.0))
    tilted = solve_steady_sphere(wind(), emission(36.0), solar_cosine=0.5)
    z = np.geomspace(0.1, 3e8, 900)
    for sheath, color, line, width, label in ((strong, BLUE, "-", 2.6, "球の昼側、天頂角 0°"),
                                              (tilted, BLUE, "--", 2.0, "球の昼側、天頂角 60°"),
                                              (disk, GREEN, ":", 2.4, "円板")):
        outer.plot(z, sheath.profile_at(z).potential_v, color=color, ls=line, lw=width, label=label)
    outer.axvline(R, color=GRID, lw=1)
    outer.text(R * 1.15, -7.6, "月半径", color=MUTED, size=10)
    outer.axhline(0, color=GRID, ls="--", lw=1)
    outer.set(xscale="log", xlim=(0.1, 3e8), ylim=(-8.2, 4.6), xlabel="壁からの高さ $z$ [m]",
              ylabel=r"電位 $\phi$ [V]")
    outer.legend(frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(0.3, 0.98), labelcolor=INK)
    panel_title(outer, f"壁から遠方まで（A、半径 {R / 1e3:.1f} km、横流れ {C / 1e3:.1f} km/s）")
    for axis in (inner, outer):
        style(axis)
    save(fig, output, "steady_structure")


def edge(output):
    """Edge distribution against the undisturbed wind for the Type A layer."""
    sheath = solve_steady_sphere(wind(), emission(36.0))
    layer = sheath.layer
    plane = sheath.exterior_at(0.0)
    v0 = math.sqrt(12.0 * QE / ME)
    barrier = math.sqrt(2 * QE * (layer.edge_potential_v - layer.minimum_potential_v) / ME)
    inward = -layer.inward_speed_mps
    outward = sheath.outward_speed_mps
    speed = np.linspace(-4.5 * v0, 4.5 * v0, 1201)
    maxwell = 20e6 / math.sqrt(2 * math.pi) / v0 * np.exp(-0.5 * ((speed + 400e3) / v0) ** 2)

    fig, axis = plt.subplots(figsize=(11.8, 4.8))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.80, bottom=0.15)
    heading(fig, "端の電子の法線速度分布（A、36 µA/m²）", y=0.93)
    scale = 1.0   # s/m^4 = m^-3 per (m/s), which equals cm^-3 per (10^3 km/s)
    axis.plot(speed / 1e6, maxwell * scale, color=MUTED, ls="--", lw=1.6, label="未擾乱の風")
    order = np.argsort(inward)
    axis.plot(inward[order] / 1e6, plane.inward_vdf_s_m4[order] * scale, color=BLUE, lw=2.2,
              label="壁へ向かう（外側の応答で決まる）")
    low = outward < barrier
    axis.plot(outward[low] / 1e6, plane.outward_vdf_s_m4[low] * scale, color=ORANGE, lw=2.2,
              label="遠方へ：谷の手前で跳ね返った風")
    axis.plot(outward[~low] / 1e6, plane.outward_vdf_s_m4[~low] * scale, color=GREEN, lw=2.2,
              label="遠方へ：谷を越えた放出電子")
    axis.axvline(barrier / 1e6, color=GRID, lw=1)
    axis.text(barrier / 1e6 + 0.05, 0.93, r"$b\,v_0$", color=MUTED, size=10.5, transform=axis.get_xaxis_transform())
    axis.axvline(0, color=MUTED, lw=0.8)
    axis.set(xlim=(-4.5 * v0 / 1e6, 4.5 * v0 / 1e6), ylim=(0, None),
             xlabel=r"法線速度 $v_z$ [10$^3$ km/s]（＋ は遠方向き）",
             ylabel=r"$f$ [cm$^{-3}$ / (10$^3$ km/s)]")
    axis.legend(frameon=False, fontsize=10.5, loc="upper left", labelcolor=INK)
    style(axis)
    save(fig, output, "steady_edge")


def exterior(output):
    """Projected overlap of single modes and the exterior recovery for the sphere and the disk."""
    sheath = solve_steady_sphere(wind(), emission(36.0))
    tilted = solve_steady_sphere(wind(), emission(36.0), solar_cosine=0.5)
    disk = solve_steady_disk(wind(), emission(36.0))
    fig, (overlap, recovery) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.15, wspace=0.24)
    heading(fig, "日照面の投影と外側の回復", y=0.93)

    h = np.linspace(0.0, 6.0, 601)
    for ratio, color in ((0.3, ORANGE), (1.0, BLUE), (3.0, GREEN)):
        for reach, line in ((R * (math.sqrt(1 + ratio**2) + ratio), "-"), (2 * R * ratio, "--")):
            x = np.minimum(h * R / reach, 1.0)
            overlap.plot(h, (2 / math.pi) * (np.arccos(x) - x * np.sqrt(1 - x * x)), color=color, ls=line, lw=2.0)
    for ratio, color in ((0.3, ORANGE), (1.0, BLUE), (3.0, GREEN)):
        overlap.plot([], [], color=color, lw=2.0, label=f"$s/C$ = {ratio:g}")
    overlap.plot([], [], color=MUTED, lw=2.0, label="球の昼側（天頂角 0°）")
    overlap.plot([], [], color=MUTED, ls="--", lw=2.0, label="円板")
    overlap.set(xlim=(0, 6), ylim=(0, 1.02), xlabel=r"端からの高さ $h/R$", ylabel=r"日照面の上に残る割合 $P_s(h)$")
    overlap.legend(frameon=False, fontsize=10.5, loc="upper right", labelcolor=INK)
    panel_title(overlap, "1 つのモードの投影")

    heights = np.linspace(0.0, 12.0, 601) * R
    for model, color, line, label in ((sheath, BLUE, "-", "球の昼側、天頂角 0°"),
                                      (tilted, BLUE, "--", "球の昼側、天頂角 60°"),
                                      (disk, GREEN, "-", "円板")):
        values = np.array([model.exterior_voltage_at(x) for x in heights])
        recovery.plot(heights / R, values, color=color, ls=line, lw=2.0, label=label)
    recovery.axhline(0, color=GRID, ls="--", lw=1)
    recovery.set(xlim=(0, 12), xlabel=r"端からの高さ $h/R$", ylabel=r"外側の電位 $\phi_o$ [V]")
    recovery.legend(frameon=False, fontsize=10.5, loc="lower right", labelcolor=INK)
    panel_title(recovery, f"外側の電位（端 {signed(sheath.layer.edge_potential_v)} V）")
    for axis in (overlap, recovery):
        style(axis)
    save(fig, output, "steady_exterior")


def similarity(output):
    """Similarity profiles of the exterior above layers without and with returned emitted electrons."""
    fig, (rising, falling) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.15, wspace=0.24)
    heading(fig, "相似な外側の電位：端から風まで", y=0.93)

    def curve(axis, temperature_ev, current_ua_m2, color, line, label):
        result = solve_steady_exterior(wind(temperature_ev), emission(current_ua_m2))
        xi = result.speed_mps / math.sqrt(QE * temperature_ev / ME)
        axis.plot(xi, result.potential_v, color=color, ls=line, lw=2.2,
                  label=f"{result.layer.branch}：{label}（端 {signed(result.layer.edge_potential_v)} V）")
        return result, xi

    for temperature, current, color, line, label in ((12.0, 36.0, BLUE, "-", "風 12 eV"),
                                                     (7.0, 36.0, GREEN, "-", "風 7 eV"),
                                                     (12.0, 0.4, ORANGE, "--", "風 12 eV、放出 0.4 µA/m²")):
        curve(rising, temperature, current, color, line, label)
    rising.axhline(0, color=GRID, ls="--", lw=1)
    rising.set(xlim=(0, 6.5), xlabel=r"高さ ÷ 経過時間 $\xi = h/(v_0 t)$", ylabel=r"電位 $\phi$ [V]（遠方の風 0 V）")
    rising.legend(frameon=False, fontsize=10.5, loc="lower right", labelcolor=INK)
    panel_title(rising, "Type A・C の上：端から単調に上がる")

    for temperature, color in ((4.0, BLUE), (3.5, GREEN), (3.0, ORANGE)):
        result, xi = curve(falling, temperature, 36.0, color, "-", f"風 {temperature:g} eV")
        low = int(np.argmin(result.potential_v))
        falling.plot(xi[low], result.potential_v[low], "o", ms=6, color=color, mec="white", mew=1)
    falling.axhline(0, color=GRID, ls="--", lw=1)
    falling.set(xlim=(0, 6.5), xlabel=r"高さ ÷ 経過時間 $\xi = h/(v_0 t)$", ylabel=r"電位 $\phi$ [V]")
    falling.legend(frameon=False, fontsize=10.5, loc="lower right", labelcolor=INK)
    panel_title(falling, "Type B の上：いったん下がって風の電位へ戻る")
    for axis in (rising, falling):
        style(axis)
    save(fig, output, "steady_similarity")


FIGURES = {
    "structure": structure,
    "edge": edge,
    "exterior": exterior,
    "similarity": similarity,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "docs/figures")
    parser.add_argument("--only", choices=sorted(FIGURES), nargs="+", help="draw only these figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_japanese_font()
    for name in args.only or FIGURES:
        FIGURES[name](args.output)


if __name__ == "__main__":
    main()
