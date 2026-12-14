"""Draw the figures of the cross-flow model pages (docs/model/steady/).

The model overview, connection schematic and branch comparison are diagrams.
The other figures use the Python package or the equations on those pages.

    python examples/plot_model_steady.py [--only NAME ...]
"""

import argparse
import math
from pathlib import Path

from plot_model_fixed import GREEN, heading, panel_title, signed, style, use_japanese_font
from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, OUTER, save, smooth_curve

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from sheath_model import (
    CROSSFLOW_DEFAULT_RADIUS_M, CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS,
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, disk_projection_weights,
    solve_crossflow_at_wall, solve_crossflow_disk, solve_crossflow_exterior, solve_crossflow_layer,
    solve_crossflow_sphere, steady_density_lower_bound, trace_magnetic_connection,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
R = CROSSFLOW_DEFAULT_RADIUS_M
C = CROSSFLOW_DEFAULT_TRANSVERSE_SPEED_MPS


def wind(temperature_ev=12.0):
    """20 cm^-3 electrons (12 eV unless given) and 10 eV ions flowing in at 400 km/s (neutral and current free)."""
    return FixedReservoir((MaxwellianElectrons(20e6, temperature_ev, 400e3),), 20e6, 400e3, 10.0)


def emission(current_ua_m2):
    """Half-Maxwellian emission of 2.2 eV with the given current density [uA/m^2]."""
    return MaxwellianEmission(current_ua_m2 * 1e-6 / QE, 2.2)


def schematic(output):
    """Geometry of the model and the potential along one field line (not computed)."""
    fig, (plane, line) = plt.subplots(1, 2, figsize=(11.8, 5.5), gridspec_kw={"width_ratios": (1.18, 1)})
    fig.subplots_adjust(left=0.035, right=0.975, top=0.80, bottom=0.12, wspace=0.10)
    heading(fig, "横流れモデル：日照面の上のシースを太陽風へつなぐ", y=0.93)
    fig.text(0.975, 0.94, "模式図", ha="right", size=10, color=MUTED)
    for axis in (plane, line):
        axis.set(xticks=[], yticks=[])
        axis.spines[:].set_visible(False)

    # Left: the plane of the transverse flow (to the right) and the field (up).
    panel_title(plane, "横流れと磁力線の面")
    plane.set(xlim=(0, 10), ylim=(-1.25, 6.2))
    start, end, top = 2.6, 7.4, 4.7
    plane.vlines(np.arange(0.8, 9.7, 1.2), 0, 5.35, color=GRID, lw=1, zorder=1)
    plane.text(9.2, 5.48, "磁力線", ha="center", size=10, color=MUTED)
    # Lines of equal height / elapsed time leave the upwind end of the sunlit surface.
    shades = ("#9CC7E4", "#BBD9EC", "#D6E8F3", OUTER)
    levels = np.linspace(0, top, len(shades) + 1)
    for low, high, shade in zip(levels[:-1], levels[1:], shades):
        plane.fill([start, end, end], [0, low, high], color=shade, lw=0, zorder=2)
        plane.plot([start, end], [0, high], color="white", lw=1, zorder=3)
    plane.fill([end, 9.3, 9.3, end], [0, 0, top, top], color=OUTER, alpha=0.45, lw=0, zorder=2)
    plane.annotate("", (9.25, 3.0), (7.75, 3.0), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3}, zorder=4)
    plane.text(8.45, 3.18, "日照面の外へ", ha="center", size=9.5, color=MUTED, zorder=4)
    plane.text(end - 0.12, 0.62, "端の電位", ha="right", va="center", size=10, color=INK, zorder=4)
    plane.text(end - 0.12, 4.0, "0 V へ", ha="right", va="center", size=10, color=INK, zorder=4)
    plane.fill_between([start, end], 0, 0.2, color=BLUE, lw=0, zorder=4)
    plane.plot([0.3, 9.7], [0, 0], color=INK, lw=1.2, zorder=5)
    plane.plot([start, end], [0, 0], color=ORANGE, lw=4.5, solid_capstyle="butt", zorder=6)
    plane.text(0.5 * (start + end), -0.34, "日照面（半径 R の球の昼側または円板）", ha="center", va="top",
               size=10.5, color=INK)
    for x in (3.0, 3.5):
        plane.annotate("", (x, 0.95), (x, 0.24), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.5}, zorder=6)
    plane.text(2.45, 0.62, "放出電子", ha="right", va="center", size=10, color=INK, zorder=6,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    plane.annotate("", (3.6, 5.8), (0.5, 5.8), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.6})
    plane.text(0.5, 5.92, "太陽風の横流れ（速さ C）", size=10.5, color=MUTED)
    for x in (1.1, 1.7):
        plane.annotate("", (x, 2.5), (x, 4.2), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3})
    plane.text(1.4, 2.32, "風の電子とイオン\n（磁力線に沿って入る）", ha="center", va="top", size=9.5, color=MUTED,
               linespacing=1.4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    plane.text(1.4, 4.75, "未擾乱の風 0 V", ha="center", size=10, color=INK,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    # One column of plasma: elapsed time since it came above the sunlit surface, and a height.
    column, height = 5.3, top * (5.3 - start) / (end - start) * 0.5
    plane.annotate("", (column, -0.92), (start, -0.92), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1.1})
    plane.text(0.5 * (start + column), -1.06, "経過時間 t ＝ 距離 ÷ C", ha="center", va="top", size=10, color=INK)
    plane.annotate("", (column, height), (column, 0.22), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.1},
                   zorder=6)
    plane.text(column + 0.12, 0.6 * height, "高さ h", size=10, color=INK, va="center", zorder=6)
    plane.annotate("外側（準中性、電子は磁化）\n電位は h ÷ t だけで決まる", (5.45, 2.05), (2.75, 4.75), size=10.5,
                   color=INK, va="center", linespacing=1.5, zorder=7,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
                   arrowprops={"arrowstyle": "-", "color": MUTED, "shrinkB": 2})
    plane.annotate("内層\n（デバイ長の程度）", (end - 0.25, 0.1), (7.75, 1.25), size=10.5, color=INK, zorder=7,
                   linespacing=1.45, va="center",
                   arrowprops={"arrowstyle": "-", "color": MUTED, "shrinkB": 1})

    # Right: the potential along one field line, wall to wind (Type A).
    panel_title(line, "磁力線に沿った電位（谷のある Type A）")
    line.set(xlim=(-0.05, 1.04), ylim=(-1.08, 1.06))
    edge, far = 0.40, 0.88
    wall, valley, plateau = (0.0, 0.62), (0.15, -0.66), -0.46
    line.axvspan(edge, 1.04, color=OUTER, zorder=0)
    line.axvline(0, color=INK, lw=1.2)
    line.axvline(edge, color=GRID, lw=1)
    line.axhline(0, color=GRID, ls="--", lw=1)
    smooth_curve(line, wall, valley, BLUE, power=0.5)
    smooth_curve(line, valley, (edge, plateau), BLUE)
    line.plot([edge, 0.56], [plateau, plateau], color=BLUE, lw=2.4)
    smooth_curve(line, (0.56, plateau), (far, 0.0), BLUE)
    line.plot([far, 1.0], [0, 0], color=BLUE, lw=2.4)
    for point in (wall, valley, (edge, plateau), (0.97, 0.0)):
        line.plot(*point, "o", ms=6.5, color=BLUE, mec="white", mew=1, zorder=5, clip_on=False)
    notes = (
        (wall, (0.045, 0.66), "壁の電位 W", "壁の零電流で決まる"),
        (valley, (0.035, -0.86), "谷", "電場 0。遅い放出\n電子を壁へ戻す"),
        ((edge, plateau), (0.43, -0.66), "端の電位", "中性で電場 0。入ってくる電子は\n軌道を風までたどって決める"),
        ((0.97, 0.0), (0.66, 0.20), "遠方の風 0 V", "中性・電流 0 の入力"),
    )
    for point, (x, y), name, condition in notes:
        line.text(x, y, name, size=11, weight="bold", color=INK, va="bottom")
        line.text(x, y - 0.025, condition, size=9.5, color=MUTED, va="top", linespacing=1.45)
    line.text(0.5 * edge, 0.93, "内層", ha="center", size=11, weight="bold", color=INK)
    line.text(0.5 * edge, 0.83, "Poisson 方程式", ha="center", size=9.5, color=MUTED)
    line.text(0.5 * (edge + 1.04), 0.93, "外側", ha="center", size=11, weight="bold", color=INK)
    line.text(0.5 * (edge + 1.04), 0.83, "準中性。高さの尺度は R × 電子の熱速度 ÷ C", ha="center", size=9.5,
              color=MUTED)
    for x, label, align in ((0.0, "壁", "left"), (edge, "端", "center"), (1.0, "風", "right")):
        line.text(x, -0.03, label, transform=line.get_xaxis_transform(), ha=align, va="top", size=10.5, color=MUTED)

    fig.text(0.975, 0.03, "距離と電位差は模式的。内層は月面で約 10 m、外側は月半径の程度", ha="right", size=9.5,
             color=MUTED)
    save(fig, output, "steady_connection_schematic")


def arrow(axis, start, end, color, *, double=False):
    axis.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "<->" if double else "-|>", "color": color, "lw": 1.8,
        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 13,
    })


def overview(output):
    """The overlap is an asymptotic state shared by both length scales, not a grid face."""
    fig, ax = plt.subplots(figsize=(9, 4.55))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.03, top=0.97)
    ax.set(xlim=(-0.07, 1.02), ylim=(-0.43, 1.05))
    ax.axis("off")
    ax.axvspan(0.48, 1, ymin=0.13, ymax=0.98, color=OUTER)
    ax.text(0.23, 0.91, "内層", ha="center", size=17, weight="bold", color=INK)
    ax.text(0.74, 0.91, "外側", ha="center", size=17, weight="bold", color=INK)
    ax.vlines(0, -0.24, 0.86, lw=3, color=INK)
    ax.vlines(0.48, -0.035, 0.84, ls="--", color=MUTED)
    ax.hlines(0.55, 0, 1, ls=":", color=GRID)
    wall, valley, edge = (0, 0.78), (0.22, 0.13), (0.48, 0.31)
    smooth_curve(ax, wall, valley, BLUE, power=0.5)
    smooth_curve(ax, valley, edge, BLUE)
    smooth_curve(ax, edge, (1, 0.55), ORANGE)
    for point in (wall, valley, edge):
        ax.plot(*point, "o", color=INK, ms=7, mec="white")
    ax.text(0.016, 0.76, r"壁 $W$（電流 0）", size=14, color=INK)
    ax.text(0.22, 0.015, r"谷 $\phi_m$", size=14, ha="center", color=INK)
    ax.text(0.47, 0.383, r"端 $\phi_d$", ha="right", size=14, color=INK)
    ax.text(0.99, 0.62, "遠方の風  0 V", ha="right", size=14, color=INK)
    ax.text(-0.035, 0.43, "電\n位", ha="center", size=14, color=MUTED)
    arrow(ax, (0.88, 0.17), (0.33, 0.17), BLUE)
    ax.text(0.71, 0.21, "端に入る風の電子", ha="center", size=13, color=BLUE)
    arrow(ax, (0.02, -0.185), (0.88, -0.185), GREEN)
    ax.text(0.52, -0.133, "谷を越えた放出電子", ha="center", size=13, color=INK)
    ax.text(0, -0.365, "壁からの高さ", color=MUTED, size=12)
    arrow(ax, (0.195, -0.34), (0.6, -0.34), MUTED)
    ax.text(1, -0.365, "Type A の模式図", size=12, color=MUTED, ha="right")
    save(fig, output, "steady_overview")


def branches(output):
    """Where is the inner minimum, and where can an emitted electron turn around?"""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.05))
    fig.subplots_adjust(left=0.035, right=0.98, top=0.84, bottom=0.06, wspace=0.16)
    for ax, branch, label in zip(axes, "ABC", ("内層に谷", "端まで下がる", "壁が最低")):
        ax.set(xlim=(-0.055, 1.04), ylim=(-0.61, 1))
        ax.axis("off")
        ax.set_title(f"Type {branch}   {label}", size=14, weight="bold", color=INK, pad=6)
        ax.axvspan(0.63, 1.03, color=OUTER, zorder=0)
        ax.vlines(0, -0.58, 0.97, color=INK, lw=2)
        ax.vlines(0.63, -0.38, 0.97, color=MUTED, ls="--", lw=1)
        ax.text(0.3, 0.85, "内層", ha="center", color=MUTED, size=12)
        ax.text(0.83, 0.85, "外側", ha="center", color=MUTED, size=12)
        if branch == "A":
            low = (0.32, 0.06)
            smooth_curve(ax, (0, 0.75), low, BLUE, power=0.5)
            smooth_curve(ax, low, (0.63, 0.31), BLUE)
            smooth_curve(ax, (0.63, 0.31), (1, 0.54), ORANGE)
        elif branch == "B":
            low = (0.63, 0.27)
            smooth_curve(ax, (0, 0.75), low, BLUE, power=0.5)
            smooth_curve(ax, low, (0.86, 0.06), ORANGE)
            smooth_curve(ax, (0.86, 0.06), (1, 0.32), ORANGE)
        else:
            low = (0, 0.06)
            smooth_curve(ax, low, (0.63, 0.41), BLUE, power=0.5)
            smooth_curve(ax, (0.63, 0.41), (1, 0.73), ORANGE)
        ax.plot(*low, "o", ms=8, color=INK, mec="white")
        ax.hlines(-0.045, 0, 1.03, color=GRID, lw=1)
        if branch == "C":
            arrow(ax, (0.01, -0.24), (0.97, -0.24), GREEN)
            text = "全て抜ける"
        else:
            turn = 0.26 if branch == "A" else 0.79
            theta = np.linspace(np.pi/2, -np.pi/2)
            ax.plot(np.r_[0, turn - 0.08 + 0.08*np.cos(theta), 0.015],
                    np.r_[-0.14, -0.23 + 0.09*np.sin(theta), -0.32], color=GREEN, lw=1.8)
            arrow(ax, (turn - 0.07, -0.32), (0.015, -0.32), GREEN)
            text = "谷の手前で戻る" if branch == "A" else "端を出て戻る"
        ax.text(0.5, -0.54, text, ha="center", size=12, color=INK)
    save(fig, output, "steady_branches")


def projection(output):
    """A single front translated by one disk radius, seen edge-on and along the field."""
    fraction = disk_projection_weights([C], R, radius_m=R, transverse_speed_mps=C).mean[0]
    fig, (side, top) = plt.subplots(1, 2, figsize=(9, 3.8))
    fig.subplots_adjust(left=0.05, right=0.96, top=0.83, bottom=0.06, wspace=0.13)
    for ax in (side, top):
        ax.set(xlim=(-1.4, 2.4), ylim=(-1.43, 1.23), aspect="equal")
        ax.axis("off")
    panel_title(side, "横から見ると、高さとともにずれる")
    side.fill_between([-1, 1], -0.65, 1, color=OUTER)
    side.plot([-1, 1], [-0.65]*2, lw=5, color=BLUE, solid_capstyle="butt")
    side.plot([0, 2], [0.35]*2, lw=4, color=ORANGE, solid_capstyle="butt")
    for x in (-1, 0, 1):
        arrow(side, (x, -0.61), (x+0.94, 0.31), ORANGE)
    arrow(side, (-1.18, -0.65), (-1.18, 0.35), MUTED, double=True)
    side.text(-1.24, -0.17, r"$h$", ha="right", va="center", color=INK, size=14)
    side.text(0, -1.05, r"日照面（直径 $2R$）", ha="center", size=12, color=BLUE)
    side.text(1, 0.73, "移動後の擾乱", ha="center", size=12, color=ORANGE)
    panel_title(top, "上から見ると、重なった分だけ残る")
    disk = top.add_patch(Circle((0, 0), 1, fc=OUTER, ec=BLUE, lw=2))
    lens = top.add_patch(Circle((1, 0), 1, fc=GREEN, alpha=0.68))
    lens.set_clip_path(disk)
    top.add_patch(Circle((1, 0), 1, fill=False, ec=ORANGE, lw=2))
    arrow(top, (0, 0), (1, 0), INK)
    top.text(0.5, 0.15, r"$R$", ha="center", size=14, color=INK)
    top.text(0.5, -1.37, rf"重なり $P_s(h)$ = {fraction:.1%}", ha="center", size=13, color=INK)
    save(fig, output, "steady_projection")


def structure(output):
    """Inner layers of Type A and C, and the composite profile from the wall to the wind."""
    strong = solve_crossflow_sphere(wind(), emission(36.0))
    weak = solve_crossflow_sphere(wind(), emission(0.4))
    fig, (inner, outer) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": (1, 1.25)})
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.14, wspace=0.24)
    heading(fig, "横流れモデルの電位：内層と外側", y=0.93)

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

    disk = solve_crossflow_disk(wind(), emission(36.0))
    overhead = solve_crossflow_sphere(wind(), emission(36.0), solar_cosine=1.0)
    z = np.geomspace(0.1, 3e8, 900)
    for sheath, color, line, width, label in ((strong, BLUE, "-", 2.6, "球の昼側、天頂角 45°（既定）"),
                                              (overhead, BLUE, "--", 2.0, "球の昼側、天頂角 0°"),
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
    sheath = solve_crossflow_sphere(wind(), emission(36.0))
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
    sheath = solve_crossflow_sphere(wind(), emission(36.0))
    overhead = solve_crossflow_sphere(wind(), emission(36.0), solar_cosine=1.0)
    disk = solve_crossflow_disk(wind(), emission(36.0))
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
    panel_title(overlap, "1 つの前線の投影")

    heights = np.linspace(0.0, 12.0, 601) * R
    for model, color, line, label in ((sheath, BLUE, "-", "球の昼側、天頂角 45°（既定）"),
                                      (overhead, BLUE, "--", "球の昼側、天頂角 0°"),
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


def spread(output):
    """Local similarity profile above a disk, before averaging over the sunlit area."""
    result = solve_crossflow_exterior(wind(), emission(36.0))
    thermal = math.sqrt(12*QE/ME)/1e3  # km/s
    flow = C/1e3
    # Sample cell centres. The upstream rim itself has zero exposure time.
    x = np.linspace(0., 1200., 901)
    h = np.linspace(0., 5000., 501)
    height = (h[1:] + h[:-1])/2
    elapsed = (x[1:] + x[:-1])/(2*flow)
    speed = height[:, None] / elapsed
    phi = np.interp(speed*1e3, result.speed_mps, result.potential_v)
    fig, ax = plt.subplots(figsize=(9, 4.9))
    fig.subplots_adjust(left=0.125, right=0.93, top=0.85, bottom=0.17)
    panel_title(ax, "同じ電位を示す高さは、風上の縁からの距離に比例する")
    mesh = ax.pcolormesh(x, h, phi, cmap="Blues_r", vmax=0., rasterized=True)
    bar = fig.colorbar(mesh, ax=ax, pad=0.035, aspect=18)
    bar.set_label("電位 [V]", color=INK, size=12)
    bar.outline.set_visible(False)
    ax.set(xlim=(0, x[-1]), ylim=(0, h[-1]), xlabel=r"風上の縁からの距離 $x$ [km]",
           ylabel=r"端からの高さ $h$ [km]")
    t = np.array([1., 2.])
    ax.plot([0, 3*flow], [0, 3*thermal], color=INK, lw=1.6, ls="--")
    ax.vlines(t*flow, 0, t*thermal, colors="white", lw=1.5, ls=":")
    ax.scatter(t*flow, t*thermal, color=ORANGE, ec="white", s=85, zorder=4)
    for time in t:
        ax.text(time*flow - 24, time*thermal + 235, rf"$t={time:g}$ s", ha="right", color=INK, size=13)
    value = np.interp(thermal*1e3, result.speed_mps, result.potential_v)
    ax.text(915, 4410, rf"$\xi = 1$（{signed(value)} V）", color=INK, size=12, ha="right")
    ax.text(145, 4340, "横流れ", size=13, color=INK, ha="center")
    arrow(ax, (58, 4080), (232, 4080), INK)
    save(fig, output, "steady_spread")


def similarity(output):
    """Similarity profiles of the exterior above layers without and with returned emitted electrons."""
    fig, (rising, falling) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.15, wspace=0.24)
    heading(fig, "非線形の外側の電位：端から風まで", y=0.93)

    def curve(axis, temperature_ev, current_ua_m2, color, line, label):
        result = solve_crossflow_exterior(wind(temperature_ev), emission(current_ua_m2))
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


def orbits(output):
    """Representative Type A trajectories; v^2/2 - phi/T is conserved in the inner layer."""
    layer = solve_crossflow_layer(wind(), emission(36.0), exterior="linear")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.11, right=0.71, top=0.84, bottom=0.17)
    panel_title(ax, "端で見た速度の違いを、内層の軌道で読む")
    z, phi = layer.z_m, layer.potential_v
    valley = layer.minimum_height_m
    ax.axvline(valley, color=MUTED, ls="--", lw=1.2)
    ax.text(valley + 1, 1.02, "電位の谷", size=12, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    b = math.sqrt(2*(layer.edge_potential_v - layer.minimum_potential_v)/12)

    def path(height, v, color, x):
        ax.plot(height, v, color=color, lw=2.3)
        start, end = (x, x+3) if v[-1] > 0 else (x+3, x)
        arrow(ax, (start, np.interp(start, height, v)), (end, np.interp(end, height, v)), color)

    # Two passing trajectories with equal and opposite velocities at the minimum.
    passing = np.sqrt(0.5**2 + 2*(phi - layer.minimum_potential_v)/12)
    path(z, passing, GREEN, 26)
    path(z, -passing, BLUE, 26)
    # The reflected wind has just half the threshold kinetic energy at the edge.
    turn = (layer.edge_potential_v + layer.minimum_potential_v)/2
    outer = z >= valley
    z_turn = np.interp(turn, phi[outer], z[outer])
    keep = (phi > turn) & outer
    h = np.r_[z_turn, z[keep]]
    speed = np.sqrt(2*np.r_[0., phi[keep] - turn]/12)
    path(h, -speed, BLUE, 37)
    path(h, speed, ORANGE, 37)
    ax.plot(z_turn, 0, "o", ms=6, color=INK)
    ax.text(z_turn - 1, 0.065, "反射", ha="right", size=11, color=INK)
    ax.hlines(b, 43, z[-1], color=MUTED, ls="--", lw=1)
    ax.text(44, b + 0.03, r"$b$", color=MUTED, size=12)
    for y, label, color in ((0.68, "谷を越えた放出電子", "#007858"),
                            (0.16, "反射した風の電子", ORANGE),
                            (-0.4, "入ってくる風の電子", BLUE)):
        ax.text(1.035, y, label, transform=ax.get_yaxis_transform(), va="center", size=12, color=color)
    ax.set(xlim=(0, z[-1]), ylim=(-1.4, 1.4), xlabel=r"壁からの高さ $z$ [m]",
           ylabel=r"規格化した法線速度 $v$")
    style(ax)
    save(fig, output, "steady_orbits")


def wall(output):
    """The two top conditions and the current, for the voltage offsets in at-wall.md."""
    plasma, source = wind(), emission(36.0)
    layer = solve_crossflow_layer(plasma, source)
    offset = np.array([-2., -1., 0., 0.25, 0.5, 1.])
    states = []
    for delta in offset:
        state, = solve_crossflow_at_wall(plasma, source, layer.wall_potential_v + delta, layer=layer)
        states.append(state)
    fig, (top, current) = plt.subplots(1, 2, figsize=(9.6, 4.1))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.84, bottom=0.2, wspace=0.34)
    for ax in (top, current):
        style(ax)
        ax.axvline(0, color=MUTED, lw=1.2, ls="--")
        ax.set(xlim=(-2.18, 1.18), xticks=[-2, -1, 0, 1], xlabel=r"零電流の壁電位からの差 [V]")
    panel_title(top, "内層の上端と谷")
    top.axhline(layer.edge_potential_v, color=MUTED, lw=1.3, ls=":")
    top.plot(offset, [s.top_potential_v for s in states], "o-", color=BLUE, lw=2)
    top.plot(offset, [s.minimum_potential_v for s in states], "s-", color=ORANGE, lw=2)
    top.text(-2.1, -3.46, r"外側の端 $\phi_{d0}$（固定）", color=MUTED, size=11)
    top.text(-2, -4.33, r"上端 $\phi_p$", color=BLUE, size=12)
    top.text(-0.97, -5.65, r"谷 $\phi_m$", color=ORANGE, size=12)
    top.set(ylim=(-6.18, -3.05), ylabel="電位 [V]")
    panel_title(current, "壁を流れる電流")
    current.axhline(0, color=MUTED, lw=1.1)
    current.plot(offset, [s.net_current_a_m2*1e6 for s in states], "o-", color=BLUE, lw=2)
    current.text(-2.05, 0.125, "外向きを正とする", color=MUTED, size=11)
    current.set(ylim=(-0.44, 0.28), ylabel="壁の電流 [µA/m²]")
    save(fig, output, "steady_wall")


def bound(output):
    """A necessary test only, in the absence of transverse transport."""
    temperatures = np.array([2.5, 2.75, 3., 3.5, 4., 5., 6., 7., 8., 9., 10., 11., 12.])
    values = []
    for t in temperatures:
        plasma = wind(t)
        values.append(steady_density_lower_bound(plasma, emission(36.0)) / plasma.ion_density_m3)
    fig, ax = plt.subplots(figsize=(8.8, 4.15))
    fig.subplots_adjust(left=0.125, right=0.96, top=0.84, bottom=0.19)
    panel_title(ax, "横流れのない定常平面で、遠方を中性にできるか")
    style(ax)
    ax.set(xlim=(2, 12.5), ylim=(0.94, 1.09), xlabel="風の電子温度 [eV]",
           ylabel=r"遠方の電子密度の下限 $/\,n_i$")
    ax.axhspan(1, 1.09, color="#fff0e4", zorder=-1)
    ax.axhline(1, color=INK, lw=1.4, ls="--")
    for t, ratio in zip(temperatures, values):
        marker, color = ("o", ORANGE) if ratio > 1 else ("s", BLUE)
        ax.plot(t, ratio, marker, ms=7, color=color, mec="white")
    ax.text(6, 1.018, "下限でも電子が過剰", color=ORANGE, size=13, weight="bold")
    ax.text(6, 0.96, "この検査だけでは判定できない", color=BLUE, size=13, weight="bold")
    ax.text(12, 1.006, "中性", color=INK, size=11, ha="right")
    save(fig, output, "steady_bound")


def geometry(output):
    """The present field line and the earlier source, both in the x-z plane."""
    observer = np.array([0.5, 0., 1.65])
    line = trace_magnetic_connection(observer*R, [200e3, 0., -400e3], [0., 0., 5e-9], R)
    foot = line.footpoint_m[[0, 2]]/R
    source = line.ballistic_source(200e3).position_m[[0, 2]]/R
    point = observer[[0, 2]]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.035, top=0.98)
    ax.set(xlim=(-1.75, 1.95), ylim=(0, 2.06), aspect="equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, ec=MUTED, fc=OUTER, lw=1.8))
    ax.plot(*zip(foot, point), color=BLUE, lw=2.4)
    ax.plot(*zip(source, point), color=ORANGE, lw=2.4)
    arrow(ax, foot, 1.53*foot, MUTED)
    arrow(ax, source + 0.34*(point-source), source + 0.65*(point-source), ORANGE)
    arrow(ax, (-1.54, 1.65), (-0.6, 1.65), INK)
    ax.text(-1.07, 1.75, r"横流れ $C$", size=14, ha="center", color=INK)
    for (x, z), color in ((foot, BLUE), (source, ORANGE), (point, INK)):
        ax.plot(x, z, "o", color=color, ms=9, mec="white")
    ax.text(0.5, 1.77, "観測点", size=15, ha="center", color=INK, weight="bold")
    ax.text(0.57, 1.48, "現在の磁力線", color=BLUE, size=13)
    ax.text(0.83, 1.21, "表面の法線", color=MUTED, size=12)
    ax.text(0.52, 0.61, "現在の足元", color=BLUE, size=13, ha="center", weight="bold")
    ax.text(-0.26, 0.76, "出発点", color=ORANGE, size=13, ha="center", weight="bold")
    ax.text(-0.81, 1.29, "案内中心の経路", color=ORANGE, size=13)
    ax.text(-0.05, 0.21, "天体の断面", color=MUTED, size=13, ha="center")
    save(fig, output, "steady_geometry")


FIGURES = {
    "schematic": schematic,
    "overview": overview,
    "branches": branches,
    "projection": projection,
    "orbits": orbits,
    "wall": wall,
    "bound": bound,
    "geometry": geometry,
    "structure": structure,
    "edge": edge,
    "exterior": exterior,
    "similarity": similarity,
    "spread": spread,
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
