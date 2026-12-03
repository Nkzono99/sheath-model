"""Draw the qualitative diagrams for docs/interpretation.md."""

import argparse
from pathlib import Path

from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, OUTER, save, smooth_curve

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Patch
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "docs/figures")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ("BIZ UDPGothic", "Noto Sans JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic"):
        if font in available:
            plt.rcParams["font.family"] = [font, "DejaVu Sans"]
            break
    else:
        raise RuntimeError("Install a Japanese font such as BIZ UDPGothic, Noto Sans JP, or Yu Gothic.")

    model_families(output)
    branch_ratio(output)
    finite_column_layers(output)
    lunar_connection(output)


if __name__ == "__main__":
    main()
