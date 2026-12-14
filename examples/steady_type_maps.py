"""Map the type of the cross-flow model over solar elevation, emission strength and electron temperature.

Every grid point is solved by ``solve_crossflow_layer`` with both edge conditions (nonlinear, the default, and
linear), and by ``solve_crossflow_exterior`` for the nonlinear exterior above the nonlinear layer. The grids and
inputs are those of ``presheath_type_maps.py`` with the electron drift equal to the normal ion speed (the cross-flow
model needs a wind without current): 8.7 cm^-3, cold ions at 468 km/s sin(alpha), 2.2 eV emission of density r n_i sin(alpha).
The results go to ``docs/figures/data/steady_type_maps.csv`` and the figure to ``docs/figures/steady_type_maps.png``.
Pass ``--reuse`` to redraw from the stored CSV. The labels need a Japanese font (BIZ UDPGothic, Noto Sans JP, ...).
"""

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from sheath_model import (
    FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_crossflow_exterior, solve_crossflow_layer,
)

ROOT = Path(__file__).resolve().parents[1]
QE, ME = 1.602176634e-19, 9.1093837015e-31
NI, WIND, TEM = 8.7e6, 468e3, 2.2
ALPHA = np.linspace(10.0, 90.0, 17)
RATIO = np.geomspace(0.5, 16.0, 16)
TE = np.geomspace(2.0, 32.0, 17)
DEFAULT_RATIO = 64e6 / NI
FAMILIES = ("alpha_ratio", "alpha_te", "ratio_te")
AXES = {
    "alpha_ratio": (ALPHA, RATIO, "太陽高度 α [°]", "放出の強さ r", False, "$T_e$ = 12 eV"),
    "alpha_te": (ALPHA, TE, "太陽高度 α [°]", "$T_e$ [eV]", False, f"r = {DEFAULT_RATIO:.2f}"),
    "ratio_te": (RATIO, TE, "放出の強さ r", "$T_e$ [eV]", True, "α = 45°"),
}
COLORS = {"C": "#009E73", "A": "#0072B2", "B": "#D55E00", "B_marginal": "#F2A57E", "none": "#E3E8EC"}
NAMES = {
    "C": "C（壁が最低）",
    "A": "A（内層に谷）",
    "B": "B（端まで下がる。戻ってきた放出電子あり）",
    "B_marginal": "B（境界の層。戻ってきた放出電子なし）",
    "none": "解が返らない",
}
SHORT = {"B_marginal": "B", "none": "なし"}
INK, MUTED = "#202F3C", "#6B7A88"
JAPANESE_FONTS = ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic")
COLUMNS = ("family", "x", "y", "nonlinear", "returned", "wall_v", "minimum_v", "edge_v", "ion_density_change",
           "nonlinear_error", "exterior", "density_error", "pressure_error_v", "exterior_minimum_v", "exterior_error",
           "linear", "linear_wall_v", "linear_minimum_v", "linear_edge_v", "linear_error")


def inputs(alpha, ratio=DEFAULT_RATIO, te=12.0):
    """Wind and emission of one grid point."""
    normal = math.sin(math.radians(alpha))
    speed = WIND * normal
    wind = FixedReservoir((MaxwellianElectrons(NI, te, speed),), NI, speed, 0.0)
    flux = ratio * NI * normal * math.sqrt(2 * QE * TEM / ME) / (2 * math.sqrt(math.pi))
    return wind, MaxwellianEmission(flux, TEM)


def grid(family):
    """(x, y, arguments of inputs) of every point of one map."""
    if family == "alpha_ratio":
        return [(a, r, dict(alpha=a, ratio=r)) for r in RATIO for a in ALPHA]
    if family == "alpha_te":
        return [(a, t, dict(alpha=a, te=t)) for t in TE for a in ALPHA]
    return [(r, t, dict(alpha=45.0, ratio=r, te=t)) for t in TE for r in RATIO]


def solve_point(task):
    """One CSV row: the layer with both edge conditions and the similarity exterior above the nonlinear layer."""
    family, x, y, arguments = task
    wind, emission = inputs(**arguments)
    row = dict.fromkeys(COLUMNS, "")
    row.update(family=family, x=f"{x:.10g}", y=f"{y:.10g}")
    try:
        layer = solve_crossflow_layer(wind, emission)
        row.update(nonlinear=layer.branch, returned=int(layer.returned_flux_m2_s > 0),
                   wall_v=f"{layer.wall_potential_v:.6g}", minimum_v=f"{layer.minimum_potential_v:.6g}",
                   edge_v=f"{layer.edge_potential_v:.6g}", ion_density_change=f"{layer.ion_density_change:.3g}")
    except ArithmeticError as error:
        row["nonlinear_error"] = str(error)
    if row["nonlinear"]:
        try:
            exterior = solve_crossflow_exterior(wind, emission)
            row.update(exterior=1, density_error=f"{exterior.density_error:.3g}",
                       pressure_error_v=f"{exterior.pressure_error_v:.3g}",
                       exterior_minimum_v=f"{exterior.minimum_potential_v:.6g}")
        except ArithmeticError as error:
            row.update(exterior=0, exterior_error=str(error))
    try:
        layer = solve_crossflow_layer(wind, emission, exterior="linear")
        row.update(linear=layer.branch, linear_wall_v=f"{layer.wall_potential_v:.6g}",
                   linear_minimum_v=f"{layer.minimum_potential_v:.6g}", linear_edge_v=f"{layer.edge_potential_v:.6g}")
    except ArithmeticError as error:
        row["linear_error"] = str(error)
    return row


def solve_maps(workers):
    tasks = [(family, x, y, arguments) for family in FAMILIES for x, y, arguments in grid(family)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for count, row in enumerate(pool.map(solve_point, tasks), 1):
            rows.append(row)
            if count % 100 == 0:
                print(f"{count}/{len(tasks)} solved", flush=True)
    return rows


def category(row, condition):
    branch = row[condition]
    if not branch:
        return "none"
    return "B_marginal" if condition == "nonlinear" and branch == "B" and not int(row["returned"]) else branch


def edges(values, log):
    v = np.log(values) if log else np.asarray(values, float)
    middle = 0.5 * (v[1:] + v[:-1])
    e = np.r_[2 * v[0] - middle[0], middle, 2 * v[-1] - middle[-1]]
    return np.exp(e) if log else e


def draw(rows, output):
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in JAPANESE_FONTS if name in available), None)
    if family is None:
        raise SystemExit("Install a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...) to draw the labels.")
    plt.rcParams.update({"font.family": family, "xtick.color": MUTED, "ytick.color": MUTED})
    table = {(row["family"], float(row["x"]), float(row["y"])): row for row in rows}
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 14.2))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.125, hspace=0.34, wspace=0.16)
    fig.text(0.07, 0.968, "横流れモデル：内層の零電流解の形", size=17, weight="bold", color=INK)
    fig.text(0.07, 0.932, "各格子点で solve_crossflow_layer が返した解（受理された最初の解）。"
             "× は非線形の外側（solve_crossflow_exterior）が返らない点\n"
             "$n_i$ = 8.7 cm$^{-3}$、冷たいイオン、468 km/s の太陽風（法線成分 sin α、電子も同じ速さ）、"
             "2.2 eV の放出（密度 $r\\,n_i \\sin\\alpha$）", size=10.5, color=MUTED, linespacing=1.5)
    seen = Counter()
    refused = False
    for row_axes, name in zip(axes, FAMILIES):
        for axis, condition in zip(row_axes, ("nonlinear", "linear")):
            xs, ys, xlabel, ylabel, xlog, fixed = AXES[name]
            ex, ey = edges(xs, xlog), edges(ys, True)
            cells = np.full((len(ys), len(xs)), "", dtype=object)
            marked = np.zeros(cells.shape, bool)
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    row = table[(name, float(f"{x:.10g}"), float(f"{y:.10g}"))]
                    cells[j, i] = category(row, condition)
                    seen[cells[j, i]] += 1
                    axis.fill_between([ex[i], ex[i + 1]], ey[j], ey[j + 1], color=COLORS[cells[j, i]], linewidth=0)
                    if condition == "nonlinear" and row["exterior"] == "0":
                        refused = marked[j, i] = True
                        axis.scatter(x, y, s=22, marker="x", c=INK, linewidths=1.1, zorder=4)
            for e in ex:
                axis.axvline(e, color="white", linewidth=0.6)
            for e in ey:
                axis.axhline(e, color="white", linewidth=0.6)
            for key in set(cells.ravel()):
                jj, ii = np.nonzero((cells == key) & ~marked)
                if len(ii) < 4:
                    continue
                k = np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2)
                axis.text(xs[ii[k]], ys[jj[k]], SHORT.get(key, key), ha="center", va="center", fontsize=9,
                          weight="bold", color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
            axis.set_xscale("log" if xlog else "linear")
            axis.set_yscale("log")
            axis.set_xlim(ex[0], ex[-1])
            axis.set_ylim(ey[0], ey[-1])
            axis.set_xlabel(xlabel, color=MUTED)
            axis.set_ylabel(ylabel, color=MUTED)
            for scale in (axis.xaxis, axis.yaxis):
                scale.set_major_formatter(matplotlib.ticker.ScalarFormatter())
                scale.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axis.set_yticks([v for v in (0.5, 1, 2, 4, 8, 16, 32) if ey[0] <= v <= ey[-1]])
            if xlog:
                axis.set_xticks([v for v in (0.5, 1, 2, 4, 8, 16) if ex[0] <= v <= ex[-1]])
            for side in axis.spines.values():
                side.set_visible(False)
            title = "非線形の端の条件（内層の既定）" if condition == "nonlinear" else "線形の端の条件"
            axis.set_title(f"{title}　{fixed}", loc="left", fontsize=11.5, weight="bold", color=INK)
    handles = [Patch(facecolor=COLORS[k], label=NAMES[k]) for k in NAMES if k in seen]
    if refused:
        handles.append(Line2D([], [], marker="x", linestyle="none", color=INK, markersize=6,
                              label="非線形の外側が返らない（左列）"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.01), ncol=3, frameon=False, fontsize=10,
               title="返った解の形", title_fontproperties={"weight": "bold", "size": 10.5})
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)
    return dict(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--reuse", action="store_true", help="redraw from the stored CSV without solving")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    data = args.output / "data" / "steady_type_maps.csv"
    if not args.reuse:
        rows = solve_maps(args.workers)
        data.parent.mkdir(parents=True, exist_ok=True)
        with data.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    with data.open() as stream:
        rows = list(csv.DictReader(stream))
    print(draw(rows, args.output / "steady_type_maps.png"))


if __name__ == "__main__":
    main()
