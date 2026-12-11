"""Draw the qualitative diagrams for docs/interpretation.md and the replacement diagram of docs/model.md."""

import argparse
from pathlib import Path

from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, OUTER, save, smooth_curve

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
import numpy as np


TOP_LAYER = "#F7EDE3"


def heading(fig, title):
    fig.text(0.065, 0.91, title, size=20, weight="bold", color=INK)
    fig.text(0.97, 0.92, "模式図", ha="right", size=10, color=MUTED)


def panel_title(axis, title):
    axis.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=12)


def potential_axis(axis):
    axis.set(xlim=(-0.02, 1.02), ylim=(-0.78, 1.00), xticks=[], yticks=[])
    axis.spines[:].set_visible(False)
    axis.axvline(0, color=INK, lw=1)
    axis.axhline(0, color=GRID, ls="--", lw=1, zorder=1)
    axis.text(0, -0.07, "壁", transform=axis.get_xaxis_transform(), va="top", color=MUTED, size=11)


def mark_minimum(axis, point, color):
    axis.plot(*point, "o", ms=6.5, color=color, mec="white", mew=1, zorder=5)
    axis.annotate("谷", point, xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                  fontsize=11, color=INK)


def model_families(output):
    fig, (zhao, fixed) = plt.subplots(1, 2, figsize=(11.8, 4.0), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.73, bottom=0.18, wspace=0.22)
    heading(fig, "Type A で比べる二つのモデルの未知数")

    for axis, title in ((zhao, "Zhao モデル"), (fixed, "固定入射モデル（外側領域付きの例）")):
        potential_axis(axis)
        panel_title(axis, title)
        axis.text(1, -0.07, "遠方", transform=axis.get_xaxis_transform(), ha="right", va="top",
                  size=11, color=MUTED)
    zhao.set_ylabel(r"電位 $\phi$", color=MUTED, labelpad=10)

    minimum = (0.27, -0.51)
    smooth_curve(zhao, (0, 0.30), minimum, BLUE, power=0.5)
    smooth_curve(zhao, minimum, (0.82, 0), BLUE)
    zhao.plot([0.82, 1], [0, 0], ls=":", color=BLUE, lw=2.4)
    mark_minimum(zhao, minimum, BLUE)
    zhao.text(0.5, 0.82, r"背景電子の規格化 $N_e$ を解く", ha="center", size=12, color=INK)
    zhao.text(0.98, 0.08, r"半無限の上流  $\phi=0\ \mathrm{V}$、$E=0$", ha="right", size=11, color=MUTED)

    edge = (0.52, -0.23)
    fixed.axvspan(edge[0], 1.02, color=OUTER, zorder=0)
    fixed.axvline(edge[0], color=GRID, lw=1)
    minimum = (0.23, -0.58)
    smooth_curve(fixed, (0, 0.18), minimum, BLUE, power=0.5)
    smooth_curve(fixed, minimum, edge, BLUE)
    smooth_curve(fixed, edge, (1, 0), BLUE)
    mark_minimum(fixed, minimum, BLUE)
    fixed.plot(*edge, "o", ms=6.5, color=BLUE, mec="white", mew=1, zorder=5)
    fixed.annotate(r"準中性域の電位 $\phi_d$ を解く", edge, xytext=(0.46, 0.42),
                   ha="right", size=12, color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})
    fixed.text(0.98, 0.82, "遠方の電子分布を固定", ha="right", size=12, color=INK)
    fixed.text(0.98, 0.08, r"$\phi=0\ \mathrm{V}$", ha="right", size=11, color=MUTED)
    fixed.text(0.77, -0.52, "準中性の外側領域", ha="center", size=11, color=MUTED)

    fig.text(0.97, 0.035, "壁 → 遠方　　距離と電位差は模式的", ha="right", color=MUTED, size=10)
    save(fig, output, "interpretation_model_families")


def branch_ratio(output):
    fig, (valley, branches) = plt.subplots(1, 2, figsize=(11.8, 4.05),
                                          gridspec_kw={"width_ratios": (1.1, 1)})
    fig.subplots_adjust(left=0.065, right=0.95, top=0.75, bottom=0.15, wspace=0.20)
    heading(fig, r"谷底の $R$ で分かれる $A$ と $B_{\mathrm{out}}$")
    for axis in (valley, branches):
        axis.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        axis.spines[:].set_visible(False)

    panel_title(valley, "仮の中性谷底で比べる量")
    valley.set_ylabel(r"電位 $\phi$", color=MUTED, labelpad=10)
    bottom = (0.50, 0.21)
    smooth_curve(valley, (0.025, 0.57), bottom, INK, power=0.5)
    smooth_curve(valley, bottom, (0.975, 0.57), INK)
    valley.plot(*bottom, "o", ms=7, color=INK, mec="white", mew=1, zorder=5)
    valley.annotate(r"谷底で $v_z=0$", bottom, xytext=(0, -10), textcoords="offset points",
                    ha="center", va="top", size=11, color=INK)
    for x, start, end, color, label in (
        (0.24, 0.12, 0.37, ORANGE, r"放出電子 $g_{\mathrm{em}}(0)$"),
        (0.76, 0.85, 0.63, BLUE, r"背景電子 $g_{\mathrm{bg}}(0)$"),
    ):
        valley.text(x, 0.61, label, ha="center", size=12, color=color)
        valley.annotate("", (end, 0.53), (start, 0.53),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6})
    valley.text(0.5, 0.87, r"$R = g_{\mathrm{em}}(0) / g_{\mathrm{bg}}(0)$", ha="center", size=16, color=INK)
    valley.text(0.025, 0, "壁側", size=11, color=MUTED)
    valley.text(0.975, 0, "遠方側", ha="right", size=11, color=MUTED)

    panel_title(branches, "境目付近の枝")
    branches.axhspan(0.62, 0.96, color=OUTER, zorder=0)
    branches.axhspan(0.05, 0.39, color=TOP_LAYER, zorder=0)
    for y, inequality, branch, caption, color in (
        (0.79, r"$R>1$", r"$A$", "準中性域は谷の遠方側", BLUE),
        (0.22, r"$R<1$", r"$B_{\mathrm{out}}$", "準中性域は谷の壁側", ORANGE),
    ):
        branches.text(0.06, y, inequality, va="center", size=16, color=color)
        branches.annotate("", (0.36, y), (0.26, y), arrowprops={"arrowstyle": "->", "color": color})
        branches.text(0.39, y, branch + "  " + caption, va="center", size=12, color=INK)
    branches.text(0.06, 0.50, r"$R=1$  境目", va="center", size=12, color=MUTED)
    fig.text(0.065, 0.035, "左図の矢印は谷に近づく電子の向き", size=10, color=MUTED)
    save(fig, output, "interpretation_branch_ratio")


def finite_column_layers(output):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.85), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.72, bottom=0.21, wspace=0.29)
    heading(fig, "十分高い有限箱の三つの電位プロファイル")
    plateau_start, top_start = 0.38, 0.84
    cases = (
        (r"$R>1$  ($A$)", BLUE, -0.24, (0.21, -0.56)),
        (r"$R<1$  ($B_{\mathrm{out}}$ 相当)", ORANGE, -0.20, (0.91, -0.37)),
        (r"谷なし  ($B_{\mathrm{nw}}$ 相当)", ORANGE, 0.23, None),
    )
    for axis, (title, color, band, minimum) in zip(axes, cases):
        potential_axis(axis)
        panel_title(axis, title)
        axis.axvspan(plateau_start, top_start, color=OUTER, zorder=0)
        axis.axvspan(top_start, 1, color=TOP_LAYER, zorder=0)
        axis.axvline(1, color=INK, lw=1)
        axis.text(1, -0.07, r"上端 $z=H$", transform=axis.get_xaxis_transform(), ha="right", va="top",
                  size=11, color=MUTED)
        offset, alignment = (-7, "top") if band > 0 else (5, "bottom")
        axis.annotate("0 V", (1, 0), xytext=(-3, offset), textcoords="offset points", ha="right",
                      va=alignment, color=MUTED, size=10)

        wall, band_start, band_end = (0, 0.71), (plateau_start, band), (top_start, band)
        if minimum and minimum[0] < plateau_start:
            smooth_curve(axis, wall, minimum, color, power=0.5)
            smooth_curve(axis, minimum, band_start, color)
        else:
            smooth_curve(axis, wall, band_start, color, power=0.5)
        axis.plot([plateau_start, top_start], [band, band], color=color, lw=2.4)
        layer_start = band_end
        if minimum and minimum[0] > top_start:
            smooth_curve(axis, band_end, minimum, color)
            layer_start = minimum
        # The top potential is fixed, but the top electric field is free.
        x = np.linspace(layer_start[0], 1, 60)
        t = (x - x[0]) / (1 - x[0])
        axis.plot(x, layer_start[1] * (1 - t**2), color=color, lw=2.4)
        axis.plot(1, 0, "o", ms=4.5, color=color)
        if minimum:
            mark_minimum(axis, minimum, color)

    axes[0].set_ylabel(r"電位 $\phi$", color=MUTED, labelpad=10)
    fig.legend(handles=[Patch(facecolor=OUTER, edgecolor=GRID, label="平らな準中性域"),
                        Patch(facecolor=TOP_LAYER, edgecolor=GRID, label="上端付近の非中性層")],
               loc="lower left", bbox_to_anchor=(0.065, 0.012), ncols=2, frameon=False, fontsize=11)
    fig.text(0.97, 0.038, "距離と電位差は模式的", ha="right", size=10, color=MUTED)
    save(fig, output, "interpretation_finite_column")


def lunar_connection(output):
    fig, axis = plt.subplots(figsize=(11.8, 4.2))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.82, bottom=0.10)
    heading(fig, "月の昼側につながった磁束管として読む")
    axis.set(xlim=(0, 11), ylim=(0, 3.13), aspect="equal", xticks=[], yticks=[])
    axis.spines[:].set_visible(False)

    moon = (2.17, 0.70)
    # The wind comes from the left, so the dayside is the left half of the disc.
    left, right = 1.60, moon[0]
    axis.fill_betweenx([moon[1], 2.70], left, right, color=OUTER, zorder=0)
    axis.vlines([0.58, 1.12, 2.74, 3.28, 3.82, 4.36], 0.14, 2.70, color=GRID, lw=1)
    axis.vlines([left, right], moon[1], 2.70, color=BLUE, linestyles="--", lw=1)
    axis.annotate("", (1.88, 2.60), (1.88, 1.22), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 2})
    axis.add_patch(Circle(moon, 0.57, facecolor="#E6EBEF", edgecolor=INK, lw=1.2, zorder=3))
    axis.text(*moon, "月", ha="center", va="center", size=13, color=INK, zorder=4)
    axis.annotate("昼側表面", (1.68, 0.98), (0.0, 1.18), va="center", size=11, color=INK,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                  arrowprops={"arrowstyle": "-", "color": MUTED}, zorder=5)
    axis.annotate("", (4.40, 2.92), (0.48, 2.92), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.5})
    axis.text(0.55, 3.01, "太陽風の流れ", size=11, color=MUTED)

    for point, label_y, label, color in (
        ((2.02, 2.42), 2.55, "月につながった磁束管", BLUE),
        ((right, 1.50), 1.53, "磁束管の境目", BLUE),
        ((3.82, 0.56), 0.51, "月につながっていない太陽風", MUTED),
    ):
        axis.annotate(label, point, (5.08, label_y), size=13, weight="bold", va="center", color=color,
                      arrowprops={"arrowstyle": "-", "color": GRID, "shrinkB": 3})
    axis.text(5.08, 2.15, "表面由来の電子が磁力線に沿って広がる", size=11, color=INK, va="center")
    axis.text(5.08, 1.13, "準中性域と遠方の電位差を担う候補", size=11, color=INK, va="center")
    axis.text(5.08, 0.11, "遠方の入射分布に対応", size=11, color=INK, va="center")

    fig.text(0.97, 0.035, "磁力線と太陽風の流れの向きは模式的", ha="right", size=10, color=MUTED)
    save(fig, output, "interpretation_lunar_connection")


def far_electrons(energy, inward, temperature, drift):
    """Far Maxwellian drifting toward the wall, by far normal energy [eV]; peak 1, speeds in sqrt(eV)."""
    speed = np.sqrt(np.maximum(energy, 0.0))
    return np.exp(-((speed - drift if inward else speed + drift) ** 2) / temperature)


def area(values, grid):
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(grid)))


def velocity_axis(axis, limit, top, note):
    """One height of the outer region: v_z < 0 moves toward the wall, v_z > 0 away from it."""
    axis.set(xlim=(-limit, limit), ylim=(0, top), xticks=[], yticks=[])
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(INK)
    axis.axvline(0, color=GRID, lw=1, zorder=0)
    axis.set_title(note, loc="left", color=INK, fontsize=10, pad=6, linespacing=1.35)


def shade(axis, speed, actual, target):
    """Blue where the replacement removes electrons (above the target), orange where it adds them."""
    axis.fill_between(speed, target, actual, where=actual >= target, color=BLUE, alpha=0.32, lw=0)
    axis.fill_between(speed, target, actual, where=actual <= target, color=ORANGE, alpha=0.32, lw=0)


def conserving_replacement(output):
    electron, charge = 9.1093837e-31, 1.602176634e-19
    emitted = 2.2  # photoelectron temperature [eV]
    energies = np.linspace(0.0, 400.0, 400_001)

    fig = plt.figure(figsize=(11.8, 6.5))
    fig.text(0.045, 0.94, "数を保存する置換：率の割合と置換先の倍率", size=20, weight="bold", color=INK)
    fig.text(0.985, 0.947, "模式図", ha="right", size=10, color=MUTED)
    side = fig.add_gridspec(2, 1, left=0.045, right=0.25, top=0.795, bottom=0.36, hspace=0.5,
                            height_ratios=(1.0, 0.62))
    panels = fig.add_gridspec(2, 2, left=0.315, right=0.985, top=0.765, bottom=0.215, wspace=0.13, hspace=0.42)
    place, current = fig.add_subplot(side[0]), fig.add_subplot(side[1])
    below = (fig.add_subplot(panels[0, 0]), fig.add_subplot(panels[1, 0]))
    above = (fig.add_subplot(panels[0, 1]), fig.add_subplot(panels[1, 1]))
    fig.text(0.045, 0.845, "外側領域のどの高さでも", size=13, weight="bold", color=INK)
    fig.text(0.315, 0.845, r"電位が負の高さ：2 つの率を割合 $a$ で混ぜる", size=13, weight="bold", color=INK)
    fig.text(0.662, 0.845, r"電位が正の高さ：置換先に倍率 $\gamma$ を掛ける", size=13, weight="bold", color=INK)

    # One height of the outer region: the replacement removes and supplies electrons; ions pass through.
    place.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    place.spines[:].set_visible(False)
    place.axvspan(0.22, 1.0, color=OUTER, zorder=0)
    place.axvline(0, color=INK, lw=1)
    place.axvline(0.22, color=GRID, lw=1)
    place.add_patch(Rectangle((0.52, 0.2), 0.14, 0.6, facecolor="white", edgecolor=MUTED, lw=1.0, zorder=1))
    place.text(0.11, 0.08, "シース", ha="center", va="center", size=9.5, color=MUTED)
    place.text(0.985, 0.93, "外側領域", ha="right", va="center", size=9.5, color=MUTED)
    place.annotate("", (0.59, 0.99), (0.59, 0.66), arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 2.2})
    place.annotate("", (0.59, 0.36), (0.59, 0.02), arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 2.2})
    place.text(0.5, 0.86, "消える電子", ha="right", va="center", size=10.5, color=BLUE)
    place.text(0.7, 0.12, "入る電子", ha="left", va="center", size=10.5, color=ORANGE)
    place.text(0.59, 0.51, "＝", ha="center", va="center", size=13, color=INK, zorder=3)
    place.annotate("", (0.03, 0.4), (0.47, 0.4), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.4})
    place.text(0.03, 0.47, "イオン\n（置き換えない）", va="bottom", size=9.5, color=MUTED, linespacing=1.3)
    place.text(0, -0.05, "壁", transform=place.get_xaxis_transform(), va="top", color=MUTED, size=10)
    place.text(1, -0.05, "遠方", transform=place.get_xaxis_transform(), ha="right", va="top", color=MUTED, size=10)

    current.set(xlim=(0, 1), ylim=(-0.55, 1.75), xticks=[], yticks=[])
    current.set_title("外側を流れる電流", loc="left", color=INK, fontsize=10.5, pad=6)
    current.spines[:].set_visible(False)
    current.axvline(0, color=INK, lw=1)
    current.axvline(0.22, color=GRID, lw=1)
    height = np.linspace(0.22, 1.0, 120)
    step = (height - 0.22) / 0.78
    current.plot(height, 4.2 * step * np.exp(-4.2 * step) / np.exp(-1.0), color=MUTED, lw=2.0)
    current.plot([0.0, 1.0], [0, 0], color=ORANGE, lw=2.4)
    current.text(0.985, 1.38, "距離に比例する置換\nイオン電流の 1% まで", ha="right", va="center", size=9.5,
                 color=MUTED, linespacing=1.3)
    current.text(0.985, -0.33, "数を保存する置換：0", ha="right", va="center", size=9.5, color=ORANGE)

    fig.legend(handles=[Line2D([], [], color=INK, lw=2.2, label="準中性域の端での電子の分布"),
                        Line2D([], [], color=MUTED, lw=1.6, ls="--", label=r"置換先 $f_R$"),
                        Line2D([], [], color=INK, lw=1.1, ls=":", label=r"$\gamma f_R$（見やすく $\gamma$ = 0.85）"),
                        Patch(facecolor=BLUE, alpha=0.32, label="置換先より多い：置換が消す"),
                        Patch(facecolor=ORANGE, alpha=0.32, label="置換先より少ない：置換が足す")],
               loc="lower left", bbox_to_anchor=(0.036, 0.06), frameon=False, fontsize=10, handlelength=1.8,
               labelspacing=0.5)

    # Below 0 V (A, lunar defaults at 60 degrees): the edge at -psi, the valley as the barrier.
    temperature, depth, barrier = 12.0, 1.912, 2.762
    drift = np.sqrt(0.5 * electron * (468e3 * np.sin(np.radians(60.0))) ** 2 / charge)
    reflected = energies[energies <= barrier]
    # Zero current at the wall fixes the escaping emitted electrons: their value at the barrier energy.
    escaping = (area(far_electrons(energies, False, temperature, drift), energies)
                - area(far_electrons(reflected, True, temperature, drift), reflected)) / emitted
    speed = np.linspace(0.0, 30.0, 60_001)
    energy = speed * speed + depth
    actual = np.where(energy < barrier, far_electrons(energy, True, temperature, drift),
                      escaping * np.exp(-(energy - barrier) / emitted))
    target = far_electrons(energy, False, temperature, drift)
    incoming = far_electrons(energy, True, temperature, drift)
    more = area(actual - target, speed) / area(target, speed)
    less = -area(speed * (actual - target), speed) / area(speed * target, speed)
    for axis, weight, top, note in (
        (below[0], np.ones_like(speed), 2.95,
         "時間に比例する率は $f$ の差に働く\n" + f"置換先より {100 * more:.0f}% 多い → 電子を消す"),
        (below[1], speed, 3.1,
         "距離に比例する率は $|v_z|\\,f$ の差に働く\n" + f"置換先より {100 * less:.0f}% 少ない → 電子を足す"),
    ):
        velocity_axis(axis, 9.0, top, note)
        axis.plot(-speed, weight * incoming, color=INK, lw=2.2)
        axis.plot(speed, weight * target, color=MUTED, lw=1.6, ls="--")
        axis.plot(speed, weight * actual, color=INK, lw=2.2)
        shade(axis, speed, weight * actual, weight * target)
    below[0].text(-8.7, 1.22, "入ってくる電子\n（遠方の分布のまま）", size=9.5, color=INK, linespacing=1.3)
    below[0].annotate("跳ね返った遠方の電子", (0.45, 0.93), (-8.7, 2.5), size=9.5, color=INK,
                      arrowprops={"arrowstyle": "-", "color": MUTED})
    below[0].annotate("谷を越えた放出電子", (1.45, 1.6), (3.0, 2.45), size=9.5, color=INK,
                      arrowprops={"arrowstyle": "-", "color": MUTED})
    below[0].annotate("壁に入って戻らない\n速い電子の分", (4.2, 0.1), (3.1, 1.0), size=9.5, color=INK, linespacing=1.3,
                      arrowprops={"arrowstyle": "-", "color": MUTED})
    below[0].set_ylabel("$f$", color=MUTED, rotation=0, labelpad=9, va="center")
    below[1].set_ylabel("$|v_z|\\,f$", color=MUTED, labelpad=4)

    # Above 0 V (B_nw, uniform flow at 2.75 eV): the wall absorbs every far electron.
    temperature, band = 2.75, 0.330
    drift = np.sqrt(0.5 * electron * 400e3 ** 2 / charge)
    rest = float(far_electrons(np.array(0.0), True, temperature, drift))
    escaping = area(far_electrons(energies, False, temperature, drift), energies) / emitted
    edge = np.sqrt(band)
    speed = np.linspace(edge, 30.0, 60_001)
    energy = speed * speed - band
    actual = escaping * np.exp(-energy / emitted)
    target = far_electrons(energy, False, temperature, drift)
    incoming = far_electrons(energy, True, temperature, drift)
    closed = np.linspace(-edge, edge, 401)
    bound = escaping * np.exp(-(closed * closed - band) / emitted)
    filled = area(np.abs(closed) * (rest - bound), closed) / area(speed * target, speed)
    lowered = 0.85
    for axis, weight, inner, top, note in (
        (above[0], np.ones_like(speed), np.ones_like(closed), 1.6,
         "閉じた軌道（$E < 0$）の放出電子は\n置換先（遠方の速度 0 の値）より少ない"),
        (above[1], speed, np.abs(closed), 1.42,
         "$\\gamma = 1$：外へ向かう電子は足す分 ＝ 消す分\n" + f"閉じた軌道を埋める分（外向き流束の {100 * filled:.0f}%）が余る"),
    ):
        velocity_axis(axis, 5.0, top, note)
        axis.axvspan(-edge, edge, color="#F1F3F5", zorder=0, lw=0)
        axis.plot(-speed, weight * incoming, color=INK, lw=2.2)
        axis.plot(closed, inner * rest, color=MUTED, lw=1.6, ls="--")
        axis.plot(speed, weight * target, color=MUTED, lw=1.6, ls="--")
        axis.plot(closed, inner * lowered * rest, color=INK, lw=1.1, ls=":")
        axis.plot(speed, weight * lowered * target, color=INK, lw=1.1, ls=":")
        axis.plot(closed, inner * bound, color=INK, lw=2.2)
        axis.plot(speed, weight * actual, color=INK, lw=2.2)
        shade(axis, closed, inner * bound, inner * rest)
        shade(axis, speed, weight * actual, weight * target)
    above[0].text(0, 1.46, "閉じた軌道", ha="center", va="center", size=9.5, color=MUTED)
    above[0].text(-4.9, 1.12, "入ってくる電子\n（遠方の分布のまま）", size=9.5, color=INK, linespacing=1.3)
    above[0].annotate("壁から来た放出電子", (1.6, float(np.interp(1.6, speed, actual))), (1.75, 0.9), size=9.5,
                      color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})

    for axis in (below[1], above[1]):
        axis.text(0, -0.06, "← 壁へ", transform=axis.transAxes, va="top", size=9.5, color=MUTED)
        axis.text(0.5, -0.06, "法線速度 $v_z$", transform=axis.transAxes, ha="center", va="top", size=9.5,
                  color=MUTED)
        axis.text(1, -0.06, "遠方へ →", transform=axis.transAxes, ha="right", va="top", size=9.5, color=MUTED)

    fig.text(0.315, 0.118, "割合 $a$ で混ぜると、足す分と消す分が釣り合う", size=11, weight="bold", color=INK)
    fig.text(0.315, 0.078, r"$a/(1-a) = \beta\sqrt{-\phi}$　　この例の端では $a$ = 5.8%", size=10.5, color=INK)
    fig.text(0.662, 0.118, r"置換先を $\gamma$ 倍に下げると釣り合う", size=11, weight="bold", color=INK)
    fig.text(0.662, 0.078, r"この例の端の区間では $\gamma$ = 0.969", size=10.5, color=INK)
    fig.text(0.985, 0.022,
             "分布は置換が進む前の準中性域の端の値。中央：A（月面の既定・太陽高度 60°、端 −1.91 V）、"
             "右：B_nw（一様な流れ・$T_e$ = 2.75 eV、端 +0.33 V）", ha="right", size=9.5, color=MUTED)
    save(fig, output, "interpretation_conserving_replacement")


def use_japanese_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic"):
        if font in available:
            plt.rcParams["font.family"] = [font, "DejaVu Sans"]
            return
    raise RuntimeError("Install a Japanese font such as BIZ UDPGothic, Noto Sans JP, or Yu Gothic.")


FIGURES = {
    "model_families": model_families,
    "branch_ratio": branch_ratio,
    "finite_column": finite_column_layers,
    "lunar_connection": lunar_connection,
    "conserving_replacement": conserving_replacement,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "docs/figures")
    parser.add_argument("--only", choices=sorted(FIGURES), nargs="+", help="draw only these diagrams")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_japanese_font()
    for name in args.only or FIGURES:
        FIGURES[name](args.output)


if __name__ == "__main__":
    main()
