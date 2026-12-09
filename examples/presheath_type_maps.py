"""Map which solve_presheath branches exist over solar elevation, emission strength and electron temperature.

Every grid point is solved for each branch (C, A, B_out, B_nw) independently and without an initial guess by the
Fortran example ``presheath_point`` (built here in release mode), together with the branch criterion R. Inputs follow
ZhaoParams: 8.7 cm^-3, cold ions at 468 km/s sin(alpha), 2.2 eV emission of density r n_i sin(alpha); the electron
drift is zero or the normal ion speed. ``--replacement`` chooses the replacement law of the outer region (time, the
default, or distance). The results go to ``docs/figures/data/presheath_type_maps.csv`` and the figure to
``docs/figures/presheath_type_maps.png`` (``presheath_type_maps_distance.*`` for distance). Pass ``--reuse`` to redraw
from the stored CSV. The labels need a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...).
"""

import argparse
import csv
import math
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QE, ME = 1.602176634e-19, 9.1093837015e-31
NI, WIND, TEM = 8.7e6, 468e3, 2.2
ALPHA = np.linspace(10.0, 90.0, 17)
RATIO = np.geomspace(0.5, 16.0, 16)
TE = np.geomspace(2.0, 32.0, 17)
DEFAULT_RATIO = 64e6 / NI
BRANCHES = ("C", "A", "B_out", "B_nw")
# (axes, drift): x and y grids, x label, y label, log x, fixed input
PANELS = (
    (("alpha_ratio", "zero"), ("alpha_ratio", "normal")),
    (("alpha_te", "zero"), ("alpha_te", "normal")),
    (("ratio_te", "zero"), ("ratio_te", "normal")),
)
AXES = {
    "alpha_ratio": (ALPHA, RATIO, "太陽高度 α [°]", "放出の強さ r", False, "$T_e$ = 12 eV"),
    "alpha_te": (ALPHA, TE, "太陽高度 α [°]", "$T_e$ [eV]", False, f"r = {DEFAULT_RATIO:.2f}"),
    "ratio_te": (RATIO, TE, "放出の強さ r", "$T_e$ [eV]", True, "α = 45°"),
}
COLORS = {
    "C": "#009E73",
    "A": "#0072B2",
    "A_positive": "#7FB4DE",
    "B_out": "#D55E00",
    "B_out_regular": "#F2A57E",
    "B_nw": "#E69F00",
    "A+B_nw": "#8A65B5",
    "rejected": "#8D969E",
    "unresolved": "#E3E8EC",
}
NAMES = {
    "C": "C",
    "A": "A（谷が 0 V 以下）",
    "A_positive": "A（谷も正）",
    "B_out": "B_out（折り返し端）",
    "B_out_regular": "B_out（正則な端）",
    "B_nw": "B_nw",
    "A+B_nw": "A と B_nw が共存",
    "rejected": "解なし：全枝が物理条件で棄却",
    "unresolved": "解なし：収束しない枝がある",
}
SHORT = {"A_positive": "A", "B_out_regular": "B_out", "rejected": "なし", "unresolved": "なし?"}
INK, MUTED = "#202F3C", "#6B7A88"
JAPANESE_FONTS = ("BIZ UDPGothic", "Noto Sans JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic")
COLUMNS = ("family", "x", "y", "outcome", "ratio", "C", "A", "B_out", "B_nw", "a_minimum_v", "b_out_fold")


def inputs(alpha, ratio=DEFAULT_RATIO, te=12.0, drift="zero"):
    """presheath_point arguments: n_i, T_e, drift, ion speed, T_i, emission density, emission temperature."""
    normal = math.sin(math.radians(alpha))
    speed = WIND * normal
    return (NI, te, speed if drift == "normal" else 0.0, speed, 0.0, ratio * NI * normal, TEM)


def grid(axes, drift):
    """(x, y, arguments) of every point of one map."""
    if axes == "alpha_ratio":
        return [(a, r, inputs(a, ratio=r, drift=drift)) for r in RATIO for a in ALPHA]
    if axes == "alpha_te":
        return [(a, t, inputs(a, te=t, drift=drift)) for t in TE for a in ALPHA]
    return [(r, t, inputs(45.0, ratio=r, te=t, drift=drift)) for t in TE for r in RATIO]


def parse(line):
    """key=value pairs of one presheath_point line."""
    values = {}
    for key, value in re.findall(r'(\w+)=\s*("[^"]*"|\S+)', line):
        value = value.strip('"')
        try:
            values[key] = int(value) if key == "status" else float(value)
        except ValueError:
            values[key] = {"T": True, "F": False}.get(value, value)
    return values


def solve_maps(workers, timeout, replacement):
    build = ["fpm", "run", "--example", "presheath_point", "--profile", "release", "--runner", "echo"]
    program = subprocess.run(build, cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()[-1]
    tasks = [(f"{axes}_{drift}", x, y, args, branch)
             for row in PANELS for axes, drift in row for x, y, args in grid(axes, drift)
             for branch in ("R", *BRANCHES)]

    def run(task):
        name, x, y, args, branch = task
        try:
            done = subprocess.run([str(ROOT / program), *(f"{a:.17g}" for a in args), branch, replacement],
                                  capture_output=True, text=True, timeout=timeout)
            lines = done.stdout.strip().splitlines()
            result = parse(lines[-1]) if lines else {"status": 3}
        except subprocess.TimeoutExpired:
            result = {"status": 3}
        return (name, x, y), branch, result

    points = {}
    with ThreadPoolExecutor(workers) as pool:
        for count, (key, branch, result) in enumerate(pool.map(run, tasks), 1):
            points.setdefault(key, {})[branch] = result
            if count % 500 == 0:
                print(f"{count}/{len(tasks)} solved", flush=True)
    return points


def rows_of(points):
    """CSV rows: R outcome and ratio, each branch's status (0 solved, 2 rejected, 3 not converged), A's valley."""
    rows = []
    for (name, x, y), branch in points.items():
        criterion = branch["R"]
        a, b_out = branch["A"], branch["B_out"]
        rows.append({
            "family": name, "x": f"{x:.10g}", "y": f"{y:.10g}",
            "outcome": criterion.get("outcome", "failed") if criterion["status"] == 0 else "failed",
            "ratio": f"{criterion.get('ratio', float('nan')):.6g}",
            **{b: branch[b]["status"] if branch[b]["status"] in (0, 2) else 3 for b in BRANCHES},
            "a_minimum_v": f"{a['minimum']:.6g}" if a["status"] == 0 else "",
            "b_out_fold": int(bool(b_out.get("fold"))) if b_out["status"] == 0 else "",
        })
    return rows


def category(row):
    found = [b for b in BRANCHES if int(row[b]) == 0]
    if not found:
        return "unresolved" if any(int(row[b]) == 3 for b in BRANCHES) else "rejected"
    if found == ["A"]:
        return "A_positive" if float(row["a_minimum_v"]) > 0 else "A"
    if found == ["B_out"]:
        return "B_out" if int(row["b_out_fold"]) else "B_out_regular"
    return "+".join(found)


def edges(values, log):
    v = np.log(values) if log else np.asarray(values, float)
    middle = 0.5 * (v[1:] + v[:-1])
    e = np.r_[2 * v[0] - middle[0], middle, 2 * v[-1] - middle[-1]]
    return np.exp(e) if log else e


def draw(rows, output, replacement):
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in JAPANESE_FONTS if name in available), None)
    if family is None:
        raise SystemExit("Install a Japanese font (BIZ UDPGothic, Noto Sans JP, Yu Gothic, ...) to draw the labels.")
    plt.rcParams.update({"font.family": family, "xtick.color": MUTED, "ytick.color": MUTED})
    table = {(row["family"], float(row["x"]), float(row["y"])): row for row in rows}
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 14.2))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.125, hspace=0.34, wspace=0.16)
    law = "滞在時間に比例する置換" if replacement == "time" else "距離に比例する置換"
    fig.text(0.07, 0.968, f"外側領域付きモデル（{law}）：どの枝の零電流解があるか", size=17, weight="bold", color=INK)
    fig.text(0.07, 0.932, "各格子点で C・A・B_out・B_nw を初期値なしで独立に解いた結果。☆ は ZhaoParams の既定値\n"
             "$n_i$ = 8.7 cm$^{-3}$、冷たいイオン、468 km/s の太陽風（法線成分 sin α）、"
             "2.2 eV の放出（密度 $r\\,n_i \\sin\\alpha$）", size=10.5, color=MUTED, linespacing=1.5)
    seen = Counter()
    for row_axes, panels in zip(axes, PANELS):
        for axis, (name, drift) in zip(row_axes, panels):
            xs, ys, xlabel, ylabel, xlog, fixed = AXES[name]
            ex, ey = edges(xs, xlog), edges(ys, True)
            cells = np.full((len(ys), len(xs)), "", dtype=object)
            ratio = np.full((len(ys), len(xs)), np.nan)
            for j, y in enumerate(ys):
                for i, x in enumerate(xs):
                    row = table[(f"{name}_{drift}", float(f"{x:.10g}"), float(f"{y:.10g}"))]
                    cells[j, i] = category(row)
                    seen[cells[j, i]] += 1
                    if row["outcome"] in ("A", "B", "marginal"):
                        ratio[j, i] = float(row["ratio"])
                    axis.fill_between([ex[i], ex[i + 1]], ey[j], ey[j + 1], color=COLORS.get(cells[j, i], INK),
                                      linewidth=0)
            for e in ex:
                axis.axvline(e, color="white", linewidth=0.6)
            for e in ey:
                axis.axhline(e, color="white", linewidth=0.6)
            if np.isfinite(ratio).sum() > 3:
                X, Y = np.meshgrid(xs, ys)
                line = axis.contour(X, Y, np.ma.masked_invalid(ratio), levels=[1.0], colors=INK, linewidths=1.6,
                                    linestyles="--")
                axis.clabel(line, fmt={1.0: "R = 1"}, fontsize=9)
            for key in set(cells.ravel()):
                jj, ii = np.nonzero(cells == key)
                if len(ii) < 4:
                    continue
                k = np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2)
                axis.text(xs[ii[k]], ys[jj[k]], SHORT.get(key, key), ha="center", va="center", fontsize=9,
                          weight="bold", color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
            star = {"alpha_ratio": (60.0, DEFAULT_RATIO), "alpha_te": (60.0, 12.0), "ratio_te": (DEFAULT_RATIO, 12.0)}
            axis.scatter(*star[name], s=90, marker="*", c="white", edgecolors=INK, zorder=5)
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
            title = "電子ドリフトなし" if drift == "zero" else "電子ドリフト ＝ イオンの法線速度"
            axis.set_title(f"{title}　{fixed}", loc="left", fontsize=11.5, weight="bold", color=INK)
    order = [k for k in NAMES if k in seen] + sorted(set(seen) - set(NAMES))
    handles = [Patch(facecolor=COLORS.get(k, INK), label=NAMES.get(k, k)) for k in order]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.01), ncol=3, frameon=False, fontsize=10,
               title="見つかった解（破線は分岐判定の R = 1）", title_fontproperties={"weight": "bold", "size": 10.5})
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)
    return dict(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--reuse", action="store_true", help="redraw from the stored CSV without solving")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=400.0, help="seconds per branch solve before giving up")
    parser.add_argument("--replacement", choices=("time", "distance"), default="time")
    args = parser.parse_args()
    name = "presheath_type_maps" + ("" if args.replacement == "time" else "_distance")
    data = args.output / "data" / f"{name}.csv"
    if not args.reuse:
        rows = rows_of(solve_maps(args.workers, args.timeout, args.replacement))
        data.parent.mkdir(parents=True, exist_ok=True)
        with data.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    with data.open() as stream:
        rows = list(csv.DictReader(stream))
    print(draw(rows, args.output / f"{name}.png", args.replacement))


if __name__ == "__main__":
    main()
