"""Draw the figures of the day-night page from docs/figures/data/diurnal_explorer.json.

- elevation: wall, edge and valley potentials, and the fluxes at the wall, against the solar elevation;
- map: how independent one-dimensional solutions are laid around the Moon (a 16:9 figure, also for slides).

    python examples/plot_diurnal.py [--only elevation|map]
"""

import argparse
import json
import math
from pathlib import Path

from plot_model_fixed import GREEN, RED, heading, panel_title, signed, style, use_japanese_font
from plot_schematics import BLUE, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Wedge

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
DATA = json.loads((FIGURES / "data" / "diurnal_explorer.json").read_text())
CASES = DATA["cases"]
ELEVATIONS = np.array([c["a"] for c in CASES])
RADIUS_KM = DATA["radius_m"] / 1e3
ELAPSED_S = DATA["elapsed_s"]
PURPLE = "#7A4FA3"
# The same scale as the interactive map: white for the undisturbed wind, darker blue for lower potential.
POTENTIAL = LinearSegmentedColormap.from_list(
    "potential", ["#0B1F4B", "#1B4B8F", "#3D7FC1", "#86B6DF", "#CFE2F2", "#FFFFFF"], N=512)
NORM = AsinhNorm(linear_width=3., vmin=-490., vmax=0.)
CONTOURS_V = [-300, -100, -30, -10]  # drawn on the night side and marked on the colour bar
EXTENT = (-3700, 4200, -3350, 3350)


def case(elevation):
    return CASES[int(np.argmin(np.abs(ELEVATIONS - elevation)))]


def potential(c, height_m, elapsed_s=ELAPSED_S):
    """Exterior at height / elapsed time plus the sheath's departure from the edge potential."""
    height_m = np.asarray(height_m, dtype=float)
    edge = c["sv"][0] if c["s"] else 0.
    outer = np.interp(height_m / elapsed_s, c["s"], c["sv"]) if c["s"] else np.zeros_like(height_m)
    return outer + np.interp(height_m, c["z"], np.array(c["v"]) - edge, right=0.)


def selected(index):
    """One boundary value against elevation, broken where the model changes."""
    values = np.array([c["selected"][index] for c in CASES])
    k = next(i for i, c in enumerate(CASES) if c["model"] == "crossflow")
    return np.insert(ELEVATIONS, k, DATA["switch_deg"]), np.insert(values, k, np.nan)


def elevation():
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    fig.subplots_adjust(left=.065, right=.985, top=.80, bottom=.14, wspace=.27)
    heading(fig, "太陽高度ごとの電位と、壁での流束のつり合い", y=.92)
    for axis, limits, ticks, bottom in ((axes[0], (-90, 90), np.arange(-90, 91, 30), None),
                                        (axes[1], (-2, 20), np.arange(0, 21, 4), -60)):
        for index, color, label, dash in ((0, INK, "壁", "-"), (2, ORANGE, "最低電位", (0, (2, 1.6))),
                                          (1, GREEN, "シースの端", "-")):
            axis.plot(*selected(index), color=color, lw=2.1, ls=dash, label=label)
        axis.axvline(DATA["switch_deg"], color=MUTED, lw=1, ls=":")
        axis.set_yscale("asinh", linear_width=3.)
        axis.set_yticks([-300, -100, -30, -10, -3, 0], ["−300", "−100", "−30", "−10", "−3", "0"])
        axis.minorticks_off()
        axis.set(xlim=limits, xticks=ticks, ylim=(bottom or -1100, 1.5), xlabel="太陽高度 α [度]", ylabel="電位 [V]")
        axis.set_xticks(ticks, [f"{t:g}".replace("-", "−") for t in ticks])
        style(axis)
    panel_title(axes[0], "全体")
    panel_title(axes[1], f"切り替え（{DATA['switch_deg']:.2f}°）の付近")
    for a in (-90, 0, 90):
        wall = case(a)["selected"][0]
        axes[0].plot(a, wall, "o", color=INK, ms=5, clip_on=False, zorder=4)
        axes[0].annotate(f"{signed(wall, 1)} V", (a, wall), color=INK, fontsize=10.5, weight="bold",
                         xytext={-90: (4, -16), 0: (9, -9), 90: (0, 9)}[a], textcoords="offset points",
                         ha="right" if a == 90 else "left")
    axes[0].legend(frameon=False, fontsize=10.5, loc="lower right")
    for a, offset in ((4, (8, 16)), (4.25, (9, -11))):
        wall = case(a)["selected"][0]
        axes[1].plot(a, wall, "o", color=INK, ms=5, zorder=4)
        axes[1].annotate(f"{signed(wall, 1)} V（{a:g}°）", (a, wall), color=INK, fontsize=10.5, weight="bold",
                         xytext=offset, textcoords="offset points", va="center")
    axes[1].text(3.7, -45, "希薄波", ha="right", color=MUTED, fontsize=11)
    axes[1].text(4.7, -45, "横流れ", ha="left", color=MUTED, fontsize=11)
    for index, color, label, dash in ((5, BLUE, "入射する風の電子", "-"), (7, ORANGE, "逃げる放出電子", "-"),
                                      (4, PURPLE, "入射するイオン", "-")):
        axes[2].plot(*selected(index), color=color, lw=2.1, ls=dash, label=label)
    axes[2].axvline(DATA["switch_deg"], color=MUTED, lw=1, ls=":")
    axes[2].set_yscale("log")
    axes[2].set_xticks(np.arange(-90, 91, 30), [f"{t:g}".replace("-", "−") for t in np.arange(-90, 91, 30)])
    axes[2].set(xlim=(-90, 90), ylim=(2e7, 2e13), xlabel="太陽高度 α [度]", ylabel="流束 [m$^{-2}$ s$^{-1}$]")
    style(axes[2])
    panel_title(axes[2], "風の電子 ＝ イオン ＋ 逃げる放出電子")
    axes[2].legend(frameon=False, fontsize=10.5, loc="lower right")
    save(fig, FIGURES, "diurnal_elevation")


SAMPLES = ((45., "A", ORANGE), (0., "B", PURPLE), (-45., "C", BLUE))


def moon(axis):
    axis.add_patch(Circle((0, 0), RADIUS_KM, facecolor="#3C4853", edgecolor="none", zorder=3))
    axis.add_patch(Wedge((0, 0), RADIUS_KM, 90, 270, facecolor="#DDE2E6", edgecolor="none", zorder=3))
    axis.add_patch(Circle((0, 0), RADIUS_KM, facecolor="none", edgecolor="#5F6D79", lw=.9, zorder=5))


def geometry(axis):
    """The Moon, the wind and three sample directions with their normals."""
    axis.set(xlim=(-4300, 3400), ylim=(-2300, 3250), aspect="equal")
    axis.axis("off")
    moon(axis)
    for y in (-1500, -500, 500, 1500):
        end = -math.sqrt(RADIUS_KM ** 2 - y ** 2) - 120
        axis.add_patch(FancyArrowPatch((-4200, y), (end, y), arrowstyle="-|>", mutation_scale=13, lw=1.7,
                                       color="#C98A00", shrinkA=0, shrinkB=0))
    axis.text(-4250, -2080, "太陽光・太陽風", color="#8A5F00", fontsize=13, weight="bold")
    axis.text(-800, -250, "昼", color=INK, fontsize=15, weight="bold", ha="center", zorder=6)
    axis.text(800, -250, "夜", color="white", fontsize=15, weight="bold", ha="center", zorder=6)
    for angle, name, color in SAMPLES:
        n = np.array([-math.sin(math.radians(angle)), math.cos(math.radians(angle))])
        base = n * RADIUS_KM
        axis.add_patch(FancyArrowPatch(base, n * 2650, arrowstyle="-|>", mutation_scale=15, lw=2.6, color=color,
                                       shrinkA=0, shrinkB=0, zorder=6))
        axis.plot(*base, "o", color=color, ms=8, mec="white", zorder=7)
        x, y = n * 2850
        text = f"{name}  α = {angle:g}°".replace("-", "−")
        axis.text(x + (0 if angle else 130), y, text, color=color, fontsize=13.5, weight="bold",
                  ha={45.: "center", 0.: "left", -45.: "center"}[angle], va="bottom" if angle else "center", zorder=7)
    # The elevation of A: from the local horizon to the direction of the Sun.
    base = np.array([-1, 1]) / math.sqrt(2) * RADIUS_KM
    axis.plot([base[0], base[0] - 800], [base[1], base[1] - 800], color=INK, lw=1.2, zorder=6)
    axis.plot([base[0], base[0] - 1130], [base[1], base[1]], color=INK, lw=1.2, ls=(0, (4, 2)), zorder=6)
    axis.add_patch(Arc(base, 1300, 1300, theta1=180, theta2=225, color=INK, lw=1.5, zorder=6))
    axis.text(base[0] - 780, base[1] - 330, "α", fontsize=15, color=INK, ha="center", va="center", zorder=6)


def number(v):
    return f"{v:g}".replace("-", "−")


def columns(fig, left, width, bottom, height):
    """Potential against height for the three directions: sheath below, exterior above."""
    gap = .018
    w = (width - 2 * gap) / 3
    low = height * .40
    for i, (angle, name, color) in enumerate(SAMPLES):
        c = case(angle)
        wall, edge = c["selected"][:2]
        x = left + i * (w + gap)
        inner = fig.add_axes([x, bottom, w, low])
        outer = fig.add_axes([x, bottom + low + .012, w, height - low - .012])
        z, v = np.array(c["z"]), np.array(c["v"])
        thick = c["thickness"]
        unit, scale = ("km", 1e3) if thick > 2e3 else ("m", 1.)
        top = 1.6 * thick
        zs = np.linspace(0, top, 400)
        inner.plot(np.interp(zs, z, v), zs / scale, color=color, lw=2.6)
        speeds = np.linspace(0, 800e3, 800)
        outer.plot(np.interp(speeds, c["s"], c["sv"]), speeds / 1e3, color=color, lw=2.6)
        lo, hi = min(v.min(), edge), max(0., wall)
        pad = .14 * (hi - lo)
        for axis in (inner, outer):
            style(axis)
            axis.set_xlim(lo - pad, hi + (3.2 * pad if i else pad))
            axis.locator_params(axis="x", nbins=3)
            axis.tick_params(labelsize=10.5)
            axis.axvline(0, color=MUTED, lw=.9, ls=":")
        inner.axhspan(0, top / scale, color="#F2F4F6", zorder=0)
        inner.set_ylim(0, top / scale)
        outer.set_ylim(0, 800)
        outer.tick_params(labelbottom=False)
        inner.xaxis.set_major_formatter(lambda t, _: number(t))
        inner.locator_params(axis="y", nbins=3)
        inner.set_xlabel("電位 [V]", fontsize=11.5, labelpad=2)
        if i:
            outer.tick_params(labelleft=False)
        outer.set_title(f"{name}  {number(angle)}°", color=color, fontsize=13.5, weight="bold", pad=5, loc="left")
        outer.set_title("横流れ" if c["model"] == "crossflow" else "希薄波", color=MUTED, fontsize=12, pad=5, loc="right")
        inner.plot(wall, 0, "o", color=color, ms=7, mec="white", clip_on=False, zorder=5)
        inner.text(.97, .27 if i == 0 else .06, f"壁 {signed(wall, 1)} V", transform=inner.transAxes, ha="right",
                   fontsize=11, color=color, weight="bold")
        for axis, text in ((outer, "外側 [km/s]"), (inner, f"シース [{unit}]")):
            axis.text(.95 if i == 0 else .07, .94, text, transform=axis.transAxes, ha="right" if i == 0 else "left",
                      va="top", fontsize=12, color=INK,
                      bbox={"facecolor": axis.get_facecolor() if axis is outer else "#F2F4F6", "edgecolor": "none",
                            "pad": 1.5})
    fig.text(left - .04, bottom + height * .7, "高さ ÷ 経過時間", fontsize=12, color=INK, rotation=90, ha="center",
             va="center")
    fig.text(left - .04, bottom + low / 2, "高さ", fontsize=12, color=INK, rotation=90, ha="center", va="center")


def strips(fig, left, width, bottom, height):
    """The same three solutions as colour against the height in kilometres."""
    axis = fig.add_axes([left, bottom, width, height])
    top = 3000
    h = np.linspace(0, top, 900)
    for i, (angle, name, color) in enumerate(SAMPLES):
        axis.imshow(potential(case(angle), h * 1e3)[:, None], origin="lower", extent=(i + .12, i + .88, 0, top),
                    cmap=POTENTIAL, norm=NORM, aspect="auto", interpolation="nearest")
        axis.add_patch(plt.Rectangle((i + .12, 0), .76, top, facecolor="none", edgecolor=color, lw=2))
        axis.text(i + .5, top * 1.025, name, ha="center", color=color, fontsize=13.5, weight="bold")
    style(axis)
    axis.grid(False)
    axis.set(xlim=(0, 3), ylim=(0, top), xticks=[], yticks=[0, 1000, 2000, 3000])
    axis.tick_params(labelsize=10.5)
    axis.set_ylabel("高さ [km]", fontsize=11.5, labelpad=2)


def planar_map(axis, directions, half_width, cmap=POTENTIAL, norm=NORM, extent=EXTENT, ticks=(-3000, 0, 3000)):
    """Colour every pixel with the solution of its direction, within half_width degrees of the directions."""
    x, y = np.meshgrid(np.linspace(*extent[:2], 1185), np.linspace(*extent[2:], 1005))
    height = np.hypot(x, y) - RADIUS_KM
    angle = np.degrees(np.arctan2(-x, np.abs(y)))
    values = np.full(x.shape, np.nan)
    nearest = np.abs(angle[..., None] - directions[None, None]).argmin(-1) if len(directions) < 50 else \
        np.searchsorted((directions[1:] + directions[:-1]) / 2, angle)
    inside = (height >= 0) & (np.abs(angle - directions[nearest]) <= half_width)
    for k, direction in enumerate(directions):
        pick = inside & (nearest == k)
        values[pick] = potential(case(direction), height[pick] * 1e3)
    axis.set_facecolor("#ECEEF0")
    axis.imshow(values, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    moon(axis)
    style(axis)
    axis.grid(False)
    axis.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    axis.set_xticks(ticks, [number(t) for t in ticks])
    axis.set_yticks(ticks, [number(t) for t in ticks])
    axis.tick_params(labelsize=10.5)
    return values


def step(fig, x, y, mark, text, sub=None):
    fig.text(x, y, mark, fontsize=17, weight="bold", color="white", ha="center", va="center",
             bbox={"boxstyle": "circle,pad=.22", "facecolor": INK, "edgecolor": "none"})
    fig.text(x + .019, y, text, fontsize=15.5, weight="bold", color=INK, va="center")
    if sub:
        fig.text(x + .019, y - .037, sub, fontsize=12.5, color=MUTED, va="center")


def around_the_moon():
    fig = plt.figure(figsize=(13.333, 7.5))
    step(fig, .022, .962, "1", "地点ごとに太陽高度 α を決める", "風速 V sin α と光電子 Γ$_0$ sin α（夜は 0）")
    geometry(fig.add_axes([.005, .49, .285, .40]))
    step(fig, .335, .962, "2", "その方向だけで一次元の解を求める", "隣の方向の解は使わない")
    columns(fig, .363, .335, .535, .325)
    step(fig, .735, .962, "3", "経過時間を掛けて高さに直す", f"月半径 ÷ 風速 ＝ {ELAPSED_S:.2f} 秒と置く")
    strips(fig, .785, .20, .515, .345)
    step(fig, .022, .438, "4", "月の周りに放射状に並べる")
    for i, (directions, half, title) in enumerate((
            (np.array([-45., 0., 45.]), 5., "A・B・C の 3 方向"),
            (np.arange(-90., 91., 15.), 2.6, "15° ごと"),
            (ELEVATIONS, 90., "0.5° ごと"))):
        axis = fig.add_axes([.045 + i * .262, .055, .235, .305])
        values = planar_map(axis, directions, half)
        axis.set_title(title, fontsize=13, color=INK, loc="left", pad=5)
        if i == 2:
            x = np.linspace(*EXTENT[:2], values.shape[1])
            axis.contour(x, np.linspace(*EXTENT[2:], values.shape[0]), np.where(x > 0, values, np.nan),
                         levels=CONTOURS_V, colors="white", linewidths=.7, linestyles="solid")
            axis.annotate("", (-2350, 2500), (-3500, 2500), arrowprops={"arrowstyle": "-|>", "color": "#C98A00", "lw": 1.8})
            axis.text(-3500, 2640, "太陽風", color="#8A5F00", fontsize=11)
        if i:
            axis.tick_params(labelleft=False)
        else:
            axis.set_ylabel("[km]", fontsize=11.5, labelpad=-6)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=POTENTIAL), cax=fig.add_axes([.822, .075, .011, .265]))
    ticks = [-490, *CONTOURS_V, -3, 0]
    bar.ax.hlines(CONTOURS_V, 0, 1, transform=bar.ax.get_yaxis_transform(), color="white", lw=1)
    bar.set_ticks(ticks, labels=[number(t) for t in ticks])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=10.5, colors=MUTED)
    bar.ax.set_title("電位 [V]", fontsize=11.5, color=INK, pad=7, loc="left")
    fig.text(.888, .335, "含まれないもの", fontsize=12.5, weight="bold", color=INK, va="center")
    for k, line in enumerate(("隣の方向との\n粒子のやりとり", "夜側へ両側から\n回り込む流れ", "表面電荷の履歴")):
        fig.text(.888, .292 - .077 * k, line, fontsize=12, color=MUTED, va="top", linespacing=1.35)
    save(fig, FIGURES, "diurnal_map")


# The dayside under a fixed 45-degree IMF (examples/diurnal_oblique_data.py and diurnal_oblique_kinetic.py).
# Positions are drawn in the equatorial plane seen from the north, Sun on the left: page = -(GSE x, GSE y),
# so dawn is up and dusk is down.
OBLIQUE_FILE = FIGURES / "data" / "diurnal_oblique.json"
KINETIC_FILE = FIGURES / "data" / "diurnal_oblique_kinetic.json"
OBLIQUE_CASES = (("radial", "磁場が法線（今の頁）", MUTED, (0, (4, 2))),
                 ("photo", "近似 1：放出だけ減らす", ORANGE, "-"),
                 ("oblique", "近似 2：風の電子も補正", BLUE, "-"))
MAPPED = "radial"  # closest to the kinetic check; the maps then differ only in how the solutions are laid
# Blue below the undisturbed wind, white at 0 V, orange above.
DAYSIDE = LinearSegmentedColormap.from_list(
    "dayside", [(0., "#0B1F4B"), (.12, "#1B4B8F"), (.25, "#3D7FC1"), (.37, "#86B6DF"), (.46, "#CFE2F2"),
                (.5, "#FFFFFF"), (.62, "#F7D8C2"), (.8, "#E7955B"), (1., "#B54D00")], N=512).with_extremes(bad="#ECEEF0")
DAY_NORM = TwoSlopeNorm(vmin=-4., vcenter=0., vmax=1.)
DAY_CONTOURS_V = [-3, -2, -1, -.3]
SPEEDS = np.geomspace(2e3, 4e7, 500)  # speeds along the field [m/s] of the exterior's components


def page(gse):
    return -np.asarray(gse)


def site_xy(hour, radius):
    angle = math.radians(15. * (hour - 12.))
    return page([radius * math.cos(angle), radius * math.sin(angle)])


def oblique_inputs():
    data = json.loads(OBLIQUE_FILE.read_text())
    kinetic = json.loads(KINETIC_FILE.read_text()) if KINETIC_FILE.exists() else None
    return data, kinetic


def components(sites, case):
    """Hours and the exterior's voltage steps between neighbouring SPEEDS along the field, one row per site.

    Distance along the field s and normal height h are related by h = s cos(psi) when the wind electrons
    enter with their guiding-centre temperature T cos^2(psi); the other cases are solved as if the field
    were normal and are laid along the field unchanged. The rows sum to the edge potential.
    """
    hours, rows = [], []
    for s in sites:
        c = s[case]
        if "error" in c:
            continue
        scale = math.cos(math.radians(s["tilt"])) if case == "oblique" else 1.
        level = np.interp(SPEEDS * scale, c["s"], c["sv"], right=0.)
        level[0] = c["edge"]
        hours.append(s["hour"])
        rows.append(level - np.r_[level[1:], 0.])
    return np.array(hours), np.array(rows)


def oblique_map(data, case, extent, shape):
    """Potential of the exterior along the field lines that end on the solved dayside sites.

    Each straight field line moves across the field at the convection speed C and first touches the Moon at
    15 h. Its two feet then move apart, one through noon to dawn and one to dusk. The component of speed u
    seen at distance s and line age t left the foot at the age t - s/u, and takes the voltage of the site where
    the foot was then. A constant foot gives back the self-similar exterior at s/t.
    """
    radius = data["radius_m"]
    b = np.array(data["field_direction"][:2]) / np.linalg.norm(data["field_direction"][:2])
    wind = np.array(data["wind_mps"][:2])
    perp = wind - (wind @ b) * b
    speed = np.linalg.norm(perp)
    e = perp / speed
    sweep = math.degrees(math.atan2(e[1], e[0]))
    px, py = np.meshgrid(np.linspace(*extent[:2], shape[1]) * 1e3, np.linspace(*extent[2:], shape[0]) * 1e3)
    x, y = -px, -py
    along = x * b[0] + y * b[1]
    disc = along ** 2 - (x ** 2 + y ** 2) + radius ** 2
    root = np.sqrt(np.maximum(disc, 0.))
    near = np.where(np.abs(-along - root) < np.abs(-along + root), -along - root, -along + root)
    distance = np.abs(near)
    offset = x * e[0] + y * e[1]
    age = (offset + radius) / speed
    foot = (12. + np.degrees(np.arctan2(y + near * b[1], x + near * b[0])) / 15.) % 24.
    outside = x ** 2 + y ** 2 > radius ** 2
    values = np.full(x.shape, np.nan)
    values[outside & (disc <= 0) & (offset < 0)] = 0.  # not yet touched: undisturbed wind
    every, table = components(data["sites"], case)
    for sign in (1, -1):
        # The foot through noon to dawn has hours below 15, the one to dusk above.
        keep = every < 15. if sign > 0 else every > 15.
        hours, rows = every[keep], table[keep]
        low, high = (hours.min(), 15.) if sign > 0 else (15., hours.max())
        pick = outside & (disc > 0) & (foot >= low) & (foot <= high)
        s, t = distance[pick], age[pick]
        total = np.zeros(s.shape)
        for k, u in enumerate(SPEEDS):
            left = t - s / u
            arrived = left >= 0
            if not arrived.any():
                continue
            c = np.clip(-1. + speed * left[arrived] / radius, -1., 1.)
            theta = sweep + sign * np.degrees(np.arccos(c))
            hour = 12. + ((theta + 180.) % 360. - 180.) / 15.
            total[arrived] += np.interp(hour, hours, rows[:, k])  # clamped at the ends of the solved band
        values[pick] = total
    return values


def oblique_geometry(axis, data):
    """The Moon seen from the north, the tilted field lines, their motion and four sites."""
    radius = data["radius_m"] / 1e3
    axis.set(xlim=(-4400, 3300), ylim=(-3100, 3300), aspect="equal")
    axis.axis("off")
    moon(axis)
    b = np.array(data["field_direction"][:2]) / np.linalg.norm(data["field_direction"][:2])
    wind = np.array(data["wind_mps"][:2])
    e = page(wind - (wind @ b) * b)
    e, b = e / np.linalg.norm(e), page(b)
    for offset in np.arange(-4, 4.1, 1.) * 900:
        middle = offset * e
        line = np.array([middle - 6000 * b, middle + 6000 * b])
        axis.plot(*line.T, color="#8E9AA5", lw=.9, zorder=2)
    start = np.array([1500., 1650.])
    axis.add_patch(FancyArrowPatch(start, start + 1000 * e, arrowstyle="-|>", mutation_scale=14, lw=2.,
                                   color=INK, zorder=6))
    axis.text(2250, 1150, f"磁力線の動き\n{data['convection_mps'] / 1e3:.0f} km/s", fontsize=11.5, color=INK,
              ha="left", va="top", zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    for y in (-1200, 0, 1200):
        end = -math.sqrt(radius ** 2 - y ** 2) - 150
        axis.add_patch(FancyArrowPatch((-4300, y), (end, y), arrowstyle="-|>", mutation_scale=12, lw=1.5,
                                       color="#C98A00", shrinkA=0, shrinkB=0, zorder=4))
    axis.text(-4350, -1750, "太陽光・太陽風", color="#8A5F00", fontsize=12.5, weight="bold")
    axis.text(0, radius + 330, "明け方", color=INK, fontsize=12, ha="center")
    axis.text(0, -radius - 520, "夕方", color=INK, fontsize=12, ha="center")
    for hour, text, color, where in ((9., "9 時 ψ = 0°\n磁場が法線", BLUE, (-1700, 2350)),
                                     (12., "正午 45°", INK, (-2950, 380)),
                                     (15., "15 時 90°\n最初に接する", RED, (-2650, -2350)),
                                     (17., "17 時 60°\n磁力線の下流側", ORANGE, (950, -2650))):
        point = site_xy(hour, radius)
        axis.plot(*point, "o", color=color, ms=8, mec="white", zorder=7)
        axis.text(*where, text, color=color, fontsize=11.5, weight="bold", ha="center", va="center", zorder=7,
                  linespacing=1.25)


def factor_panel(axis, data):
    sites = data["sites"]
    hours = np.array([s["hour"] for s in sites])
    for key, color, label in (("access", BLUE, "面に届く風の電子"), ("escape", ORANGE, "旋回で戻らない放出")):
        values = np.array([s[key] for s in sites])
        values = np.insert(values, np.searchsorted(hours, 15.), np.nan)
        axis.plot(np.insert(hours, np.searchsorted(hours, 15.), 15.), values, color=color, lw=2.2, label=label)
    axis.axvspan(14.25, 15.75, color="#ECEEF0", zorder=0)
    axis.text(15., .52, "接線の\n近く", ha="center", va="center", fontsize=10.5, color=MUTED)
    style(axis)
    axis.set(xlim=(6, 18), ylim=(0, 1.05), xticks=range(6, 19, 3), xlabel="地方時 [時]", ylabel="磁場が法線の場合との比")
    top = axis.secondary_xaxis("top")
    top.set_xticks([9, 12, 15, 17], ["0°", "45°", "90°", "60°"])
    top.tick_params(colors=MUTED, labelsize=10)
    top.set_xlabel("磁場と法線の傾き ψ", color=INK, fontsize=10.5)
    axis.legend(frameon=False, fontsize=10.5, loc="lower left")


def wall_panel(axis, data, kinetic):
    sites = data["sites"]
    for case, label, color, dash in OBLIQUE_CASES:
        hours, walls = [], []
        for s in sites:
            if hours and s["hour"] - hours[-1] > .3:
                hours.append(np.nan)
                walls.append(np.nan)
            hours.append(s["hour"])
            walls.append(s[case].get("wall", np.nan))
        axis.plot(hours, walls, color=color, lw=2.1, ls=dash, label=label)
    if kinetic:
        runs = [r for r in kinetic["runs"] if r["gyroperiods"] == 2 and r["cells_per_debye"] == 4 and r["sequence"] == 1]
        for r in runs:  # from Gauss's law to the field that pushes the particles
            axis.plot([r["hour"]] * 2, [r["wall"], r["wall_force"]], color=INK, lw=1.6, zorder=5)
        axis.plot([r["hour"] for r in runs], [r["wall"] for r in runs], "o", color=INK, ms=6.5, mec="white", zorder=6,
                  label="旋回を解いた運動論")
    axis.axvspan(14.25, 15.75, color="#ECEEF0", zorder=0)
    axis.axhline(0, color=MUTED, lw=.8, ls=":")
    style(axis)
    axis.set(xlim=(6, 18), xticks=range(6, 19, 3), ylim=(-21, 4), xlabel="地方時 [時]", ylabel="壁の電位 [V]")
    axis.yaxis.set_major_formatter(lambda t, _: number(t))
    axis.legend(frameon=False, fontsize=9.8, loc="lower left", handlelength=2.2)


def field_line_panel(axis, data, extent, ticks, shape=(700, 760)):
    values = oblique_map(data, MAPPED, extent, shape)
    axis.imshow(values, origin="lower", extent=extent, cmap=DAYSIDE, norm=DAY_NORM, interpolation="nearest")
    x = np.linspace(*extent[:2], shape[1])
    axis.contour(x, np.linspace(*extent[2:], shape[0]), values, levels=DAY_CONTOURS_V, colors="white",
                 linewidths=.7, linestyles="solid")
    moon(axis)
    style(axis)
    axis.grid(False)
    axis.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    axis.set_xticks(ticks, [number(t) for t in ticks])
    axis.set_yticks(ticks, [number(t) for t in ticks])
    axis.tick_params(labelsize=10.5)
    return values


def oblique():
    data, kinetic = oblique_inputs()
    fig = plt.figure(figsize=(13.333, 7.5))
    step(fig, .022, .962, "1", "磁場の向きを 45° に固定する", "太陽風と 45° の IMF、北から見た赤道面")
    oblique_geometry(fig.add_axes([.0, .47, .31, .43]), data)
    step(fig, .345, .962, "2", "傾きで変わる 2 つの量", "シースの外、旋回半径（約 1 km）の尺度で効く")
    factor_panel(fig.add_axes([.375, .55, .27, .27]), data)
    step(fig, .69, .962, "3", "壁の電位", "平面の近似を、旋回を解く運動論と比べる")
    wall_panel(fig.add_axes([.725, .55, .26, .30]), data, kinetic)
    step(fig, .022, .438, "4", "外側を磁力線に沿って並べる")
    near = (-5200, 3800, -3800, 3800)
    axis = fig.add_axes([.045, .055, .235, .305])
    planar_map(axis, ELEVATIONS[ELEVATIONS >= 7.5], .25, cmap=DAYSIDE, norm=DAY_NORM, extent=near,
               ticks=(-3000, 0, 3000))
    axis.set_title(f"今の頁の並べ方（法線、{ELAPSED_S:.2f} 秒）", fontsize=12.5, color=INK, loc="left", pad=5)
    axis.set_ylabel("[km]", fontsize=11.5, labelpad=-6)
    axis = fig.add_axes([.307, .055, .235, .305])
    field_line_panel(axis, data, near, (-3000, 0, 3000))
    axis.set_title("同じ解を磁力線に沿って", fontsize=12.5, color=INK, loc="left", pad=5)
    axis.tick_params(labelleft=False)
    axis = fig.add_axes([.569, .055, .235, .305])
    wide = (-14500, 7500, -9400, 9400)
    field_line_panel(axis, data, wide, (-10000, 0, 5000))
    axis.set_title("広く（時間は接してから）", fontsize=12.5, color=INK, loc="left", pad=5)
    axis.tick_params(labelleft=False)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=DAY_NORM, cmap=DAYSIDE), cax=fig.add_axes([.822, .075, .011, .265]))
    ticks = [-4, -3, -2, -1, 0, 1]
    bar.ax.hlines(DAY_CONTOURS_V, 0, 1, transform=bar.ax.get_yaxis_transform(), color="white", lw=1)
    bar.set_ticks(ticks, labels=[number(t) for t in ticks])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=10.5, colors=MUTED)
    bar.ax.set_title("電位 [V]", fontsize=11.5, color=INK, pad=7, loc="left")
    fig.text(.872, .345, "灰色は解いていない所", fontsize=12, weight="bold", color=INK, va="center")
    fig.text(.872, .318, "夜側と太陽高度 7.5°\n未満の足元、月を\n通り過ぎた磁力線", fontsize=11, color=MUTED,
             va="top", linespacing=1.3)
    fig.text(.872, .185, "含まれないもの", fontsize=12, weight="bold", color=INK, va="center")
    fig.text(.872, .158, "地点の間の\n粒子のやりとり、\n表面電荷の履歴", fontsize=11, color=MUTED, va="top",
             linespacing=1.3)
    save(fig, FIGURES, "diurnal_oblique")


PLOTS = {"elevation": elevation, "map": around_the_moon, "oblique": oblique}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(PLOTS), nargs="+", help="draw only these figures")
    use_japanese_font()
    for name in parser.parse_args().only or PLOTS:
        PLOTS[name]()


if __name__ == "__main__":
    main()
