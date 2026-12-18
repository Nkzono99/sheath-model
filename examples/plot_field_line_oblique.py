"""Draw the 45-degree oblique IMF lunar environment figure for docs/model/field-line.md.

Computes the full-circle wall/valley/edge potentials and the 2D equatorial potential,
ion-density wake, and convected photoelectron cloud using sheath-model's oblique
field-line advection solver (cone_angle_deg=45, transition="poisson", wall_coupled=True)
under the same standard lunar solar wind as docs/model/diurnal.md.

    python examples/plot_field_line_oblique.py
"""

from __future__ import annotations

import math
from pathlib import Path

from plot_diurnal import POTENTIAL, PURPLE, moon, number, site_xy, step
from plot_model_fixed import GREEN, RED, signed, style, use_japanese_font
from plot_schematics import BLUE, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch

from sheath_model import FieldLineWind, prepare_field_line, solve_field_line_contacts

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"

# Same standard lunar wind and photoelectron source as examples/diurnal_explorer_data.py
RADIUS_M = 1737.4e3
RADIUS_KM = RADIUS_M / 1e3
DENSITY_M3 = 8.7e6
ELECTRON_EV = 12.0
SPEED_MPS = 468e3
PHOTO_FLUX_M2_S = 1.58822518786716e13
PHOTO_EV = 2.2
CONE_DEG = 45.0

WIND = FieldLineWind(
    radius_m=RADIUS_M,
    density_m3=DENSITY_M3,
    electron_temperature_ev=ELECTRON_EV,
    speed_mps=SPEED_MPS,
    zenith_photo_flux_m2_s=PHOTO_FLUX_M2_S,
    photo_temperature_ev=PHOTO_EV,
)

# Equatorial plane seen from the north, Sun on the left (matching diurnal_oblique.png):
#   solar wind: +x_page
#   IMF unit vector b_page = (+cos(theta_B), -sin(theta_B))  (9 h top-left -> 21 h bottom-right)
#   convection unit vector e_page = (+sin(theta_B), +cos(theta_B))  (15 h bottom-left -> 3 h top-right)
THETA_RAD = math.radians(CONE_DEG)
B_PAGE = np.array([math.cos(THETA_RAD), -math.sin(THETA_RAD)])
E_PAGE = np.array([math.sin(THETA_RAD), math.cos(THETA_RAD)])
CONVECTION_KM_S = SPEED_MPS * math.sin(THETA_RAD) / 1e3

# 2D map extent [km]: shows upstream untouched wind, dayside plume, nightside, and tilted wake to ~3.4 R
MAP_EXTENT = (-3600.0, 6200.0, -4100.0, 4100.0)
POT_NORM = AsinhNorm(linear_width=3.0, vmin=-250.0, vmax=0.0)
POT_CONTOURS = [-200.0, -100.0, -30.0, -10.0, -3.0]

DENS_CMAP = LinearSegmentedColormap.from_list(
    "wake_density",
    ["#0D2438", "#184E77", "#1E7898", "#5FA8B8", "#B7DCE0", "#FFFFFF"],
    N=512,
)
DENS_NORM = Normalize(vmin=-5.0, vmax=0.0)


def contact_local_time(x_r: float, side: int) -> float:
    """Equatorial local time [hours, 0..24) of contact (X_perp, side) in North view."""
    y_r = side * math.sqrt(max(0.0, 1.0 - x_r * x_r))
    p = x_r * E_PAGE + y_r * B_PAGE  # (px, py) / R
    # Sunward is (-1, 0) = 12 h; dusk is (0, -1) = 18 h; dawn is (0, +1) = 6 h.
    phi_h = math.atan2(-p[1], -p[0])  # hour angle [rad], 0 at noon, +pi/2 at 18 h
    return (12.0 + math.degrees(phi_h) / 15.0) % 24.0


def local_time_to_contact(hour: float) -> tuple[float, int]:
    """Convert equatorial local time [hours] in North view to (X_perp, side)."""
    phi_h = math.radians((hour - 12.0) * 15.0)
    p = np.array([-math.cos(phi_h), -math.sin(phi_h)])
    x_r = float(np.dot(p, E_PAGE))
    y_r = float(np.dot(p, B_PAGE))
    side = 1 if y_r >= 0.0 else -1
    return x_r, side


def compute_exact_anchors(hours=(0.0, 6.0, 9.0, 12.0, 18.0, 21.0)):
    """Evaluate exact anchor local-time contacts directly."""
    anchors = {}
    for hour in hours:
        x_r, side = local_time_to_contact(hour)
        res = solve_field_line_contacts(
            WIND, [x_r], bins=32, transition="poisson", cone_angle_deg=CONE_DEG, side=side
        )[0]
        assert res.resolved, f"Anchor hour {hour} did not resolve"
        anchors[hour] = {
            "lt": hour,
            "x_r": res.x_r,
            "side": side,
            "elev": res.solar_elevation_deg,
            "tilt_deg": math.degrees(res.magnetic_tilt_rad),
            "wall": res.wall_v,
            "minimum": res.minimum_v,
            "edge": res.edge_v,
            "branch": res.branch,
            "thin": res.thin,
        }
    return anchors


def compute_full_circle():
    """Solve full 24 h local-time contact profile on both sides (transition='poisson')."""
    # Avoid exact |X_perp| = 1 tangent singularities (15 h and 3 h).
    ang = np.linspace(math.radians(1.5), math.radians(178.5), 140)
    x_grid = -np.cos(ang)  # -0.9997 to +0.9997
    c_minus = solve_field_line_contacts(WIND, x_grid, bins=32, transition="poisson", cone_angle_deg=CONE_DEG, side=-1)
    c_plus = solve_field_line_contacts(WIND, x_grid, bins=32, transition="poisson", cone_angle_deg=CONE_DEG, side=1)

    records = []
    for side, contacts in ((-1, c_minus), (1, c_plus)):
        for c in contacts:
            if not c.resolved:
                continue
            lt = contact_local_time(c.x_r, side)
            records.append(
                {
                    "lt": lt,
                    "x_r": c.x_r,
                    "side": side,
                    "elev": c.solar_elevation_deg,
                    "tilt_deg": math.degrees(c.magnetic_tilt_rad),
                    "wall": c.wall_v,
                    "minimum": c.minimum_v,
                    "edge": c.edge_v,
                    "branch": c.branch,
                    "thin": c.thin,
                }
            )
    records.sort(key=lambda r: r["lt"])
    return records


def compute_2d_fields(shape=(520, 620)):
    """Sample prepare_field_line(transition='poisson', cone_angle_deg=45) onto equatorial (px, py)."""
    history = prepare_field_line(WIND, 32, bins=32, transition="poisson", cone_angle_deg=CONE_DEG)
    assert history.missed_day == 0 and history.missed_night == 0
    assert history.minus_missed_day == 0 and history.minus_missed_night == 0

    # Determine bounding (X_perp, Y_para) range covering MAP_EXTENT
    px_vals = np.linspace(MAP_EXTENT[0], MAP_EXTENT[1], shape[1]) / RADIUS_KM
    py_vals = np.linspace(MAP_EXTENT[2], MAP_EXTENT[3], shape[0]) / RADIUS_KM
    px, py = np.meshgrid(px_vals, py_vals)
    x_perp = px * E_PAGE[0] + py * E_PAGE[1]
    y_para = px * B_PAGE[0] + py * B_PAGE[1]
    outside = (px * px + py * py) > 1.0

    # Sample slices densely in X_perp
    x_contact = np.linspace(-0.995, 0.995, 130)
    x_wake_max = float(np.max(x_perp)) + 0.1
    x_wake = np.linspace(1.005, x_wake_max, 120)

    dy_r = 0.03
    y_span = float(max(abs(np.min(y_para)), abs(np.max(y_para)))) + 2.5
    cells_half = int(math.ceil(y_span / dy_r)) + 4
    y_min_wake = -(y_span + 1.5)
    cells_wake = int(math.ceil((2.0 * y_span + 4.0) / dy_r)) + 4

    def pack_slices(xs, side):
        y_len = cells_wake if side == 0 else cells_half
        y_coords = np.empty((len(xs), y_len), dtype=float)
        phi_arr = np.empty((len(xs), y_len), dtype=float)
        ni_arr = np.empty((len(xs), y_len), dtype=float)
        nph_arr = np.empty((len(xs), y_len), dtype=float)
        for i, xv in enumerate(xs):
            sl = history.sample(
                float(xv),
                dy_r=dy_r,
                cells=y_len,
                wall_coupled=True,
                side=side,
                y_min_r=y_min_wake if side == 0 else None,
            )
            y_coords[i] = sl.y_r
            phi_arr[i] = sl.background_v + sl.mode_v
            ni_arr[i] = (sl.ion_density_m3 + sl.opposite_density_m3) / DENSITY_M3
            nph_arr[i] = sl.photo_density_m3 / DENSITY_M3
        return y_coords, phi_arr, ni_arr, nph_arr

    ym, phim, nim, nphm = pack_slices(x_contact, side=-1)
    yp, phip, nip, nphp = pack_slices(x_contact, side=1)
    yw, phiw, niw, nphw = pack_slices(x_wake, side=0)

    # Interpolate onto the 2D equatorial grid
    phi_grid = np.zeros_like(px)
    ni_grid = np.ones_like(px)
    nph_grid = np.zeros_like(px)

    def interp_region(mask, xs, y_table, phi_t, ni_t, nph_t, flip_y=False):
        if not np.any(mask):
            return
        xq = x_perp[mask]
        yq = y_para[mask]
        idx = np.clip(np.searchsorted(xs, xq) - 1, 0, len(xs) - 2)
        wx = np.clip((xq - xs[idx]) / (xs[idx + 1] - xs[idx]), 0.0, 1.0)
        # Evaluate along y on slice idx and idx+1
        out_phi = np.empty_like(xq)
        out_ni = np.empty_like(xq)
        out_nph = np.empty_like(xq)
        for slot in range(len(xs) - 1):
            sel = idx == slot
            if not np.any(sel):
                continue
            ys = yq[sel]
            w = wx[sel]
            if flip_y:
                # y_table is descending (side=-1 goes from -s down to -y_max)
                y0 = y_table[slot][::-1]
                y1 = y_table[slot + 1][::-1]
                p0 = np.interp(ys, y0, phi_t[slot][::-1], left=0.0, right=phi_t[slot][0])
                p1 = np.interp(ys, y1, phi_t[slot + 1][::-1], left=0.0, right=phi_t[slot + 1][0])
                d0 = np.interp(ys, y0, ni_t[slot][::-1], left=1.0, right=ni_t[slot][0])
                d1 = np.interp(ys, y1, ni_t[slot + 1][::-1], left=1.0, right=ni_t[slot + 1][0])
                f0 = np.interp(ys, y0, nph_t[slot][::-1], left=0.0, right=nph_t[slot][0])
                f1 = np.interp(ys, y1, nph_t[slot + 1][::-1], left=0.0, right=nph_t[slot + 1][0])
            else:
                y0 = y_table[slot]
                y1 = y_table[slot + 1]
                p0 = np.interp(ys, y0, phi_t[slot], left=phi_t[slot][0], right=0.0)
                p1 = np.interp(ys, y1, phi_t[slot + 1], left=phi_t[slot + 1][0], right=0.0)
                d0 = np.interp(ys, y0, ni_t[slot], left=ni_t[slot][0], right=1.0)
                d1 = np.interp(ys, y1, ni_t[slot + 1], left=ni_t[slot + 1][0], right=1.0)
                f0 = np.interp(ys, y0, nph_t[slot], left=nph_t[slot][0], right=0.0)
                f1 = np.interp(ys, y1, nph_t[slot + 1], left=nph_t[slot + 1][0], right=0.0)
            out_phi[sel] = (1.0 - w) * p0 + w * p1
            out_ni[sel] = (1.0 - w) * d0 + w * d1
            out_nph[sel] = (1.0 - w) * f0 + w * f1
        phi_grid[mask] = out_phi
        ni_grid[mask] = out_ni
        nph_grid[mask] = out_nph

    # Region 1: X_perp in [-1, 1] and Y_para < 0 (side = -1: morning/dayside half-line)
    mask_minus = outside & (x_perp >= -1.0) & (x_perp <= 1.0) & (y_para < 0.0)
    interp_region(mask_minus, x_contact, ym, phim, nim, nphm, flip_y=True)

    # Region 2: X_perp in [-1, 1] and Y_para >= 0 (side = +1: evening/nightside half-line)
    mask_plus = outside & (x_perp >= -1.0) & (x_perp <= 1.0) & (y_para >= 0.0)
    interp_region(mask_plus, x_contact, yp, phip, nip, nphp, flip_y=False)

    # Region 3: X_perp > 1 (open asymmetric wake, side = 0)
    mask_wake = outside & (x_perp > 1.0)
    interp_region(mask_wake, x_wake, yw, phiw, niw, nphw, flip_y=False)

    # Mask Moon interior
    phi_grid = np.where(outside, phi_grid, np.nan)
    ni_grid = np.where(outside, np.maximum(ni_grid, 1e-6), np.nan)
    nph_grid = np.where(outside, nph_grid, np.nan)

    # Also return wake diagnostics at X_perp = 2.0
    sl_w2 = history.sample(2.0, dy_r=0.015, cells=900, wall_coupled=True, side=0, y_min_r=-6.0)
    w2_phi = sl_w2.background_v + sl_w2.mode_v
    i_min = int(np.argmin(w2_phi))
    wake_info = {
        "x_r": 2.0,
        "y_min_r": float(sl_w2.y_r[i_min]),
        "phi_min_v": float(w2_phi[i_min]),
        "ni_min_ratio": float((sl_w2.ion_density_m3[i_min] + sl_w2.opposite_density_m3[i_min]) / DENSITY_M3),
    }
    return px_vals * RADIUS_KM, py_vals * RADIUS_KM, phi_grid, ni_grid, nph_grid, wake_info


def draw_geometry(axis):
    """Panel 1: 45-degree IMF geometry, convection vector, and four anchor local times."""
    axis.set(xlim=(-4500, 3900), ylim=(-3300, 3300), aspect="equal")
    axis.axis("off")
    moon(axis)
    for offset in np.arange(-4, 5, 1.0) * 950.0:
        mid = offset * E_PAGE
        seg = np.array([mid - 6200.0 * B_PAGE, mid + 6200.0 * B_PAGE])
        axis.plot(*seg.T, color="#9BA6B0", lw=0.85, zorder=2)

    # First-contact (X=-1) and wake-entry (X=+1) tangent lines highlighted subtly
    for x_tan, col in ((-1.0, RED), (1.0, ORANGE)):
        mid = x_tan * RADIUS_KM * E_PAGE
        seg = np.array([mid - 4200.0 * B_PAGE, mid + 4200.0 * B_PAGE])
        axis.plot(*seg.T, color=col, lw=1.1, ls="--", alpha=0.65, zorder=2.5)

    # Convection arrow (C = U sin 45°)
    start = np.array([1500.0, 1550.0])
    axis.add_patch(
        FancyArrowPatch(start, start + 1150.0 * E_PAGE, arrowstyle="-|>", mutation_scale=14, lw=2.1, color=INK, zorder=6)
    )
    axis.text(
        2150.0,
        1250.0,
        f"磁力線の動き\nC = {CONVECTION_KM_S:.0f} km/s",
        fontsize=10.5,
        color=INK,
        ha="left",
        va="top",
        zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
    )

    # Solar wind arrows
    for y in (-1150, 0, 1150):
        end = -math.sqrt(RADIUS_KM**2 - y**2) - 160
        axis.add_patch(
            FancyArrowPatch(
                (-4350, y), (end, y), arrowstyle="-|>", mutation_scale=12, lw=1.6, color="#C98A00", shrinkA=0, shrinkB=0, zorder=4
            )
        )
    axis.text(-4400, -1720, "太陽光・太陽風", color="#8A5F00", fontsize=11.5, weight="bold")
    axis.text(-700, 0, "昼", color=INK, fontsize=12.5, weight="bold", ha="center", va="center", zorder=6)
    axis.text(700, 0, "夜", color="white", fontsize=12.5, weight="bold", ha="center", va="center", zorder=6)

    anchors = (
        (9.0, "9 時（昼）\nX⊥=0, ψ=0°", BLUE, (-1950, 2380)),
        (15.0, "15 時\nX⊥=−1 開始", RED, (-2550, -2520)),
        (21.0, "21 時（夜）\nX⊥=0, ψ=0°", PURPLE, (2200, -2250)),
        (3.0, "3 時\nX⊥=+1 後流へ", ORANGE, (150, 2620)),
    )
    for hour, label, color, pos in anchors:
        pt = site_xy(hour, RADIUS_KM)
        axis.plot(*pt, "o", color=color, ms=7.5, mec="white", mew=1.1, zorder=7)
        axis.text(
            *pos,
            label,
            color=color,
            fontsize=10.2,
            weight="bold",
            ha="center",
            va="center",
            linespacing=1.2,
            zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85},
        )


def draw_full_circle(axis, records, anchors):
    """Panel 2: Full 24 h local-time wall/valley/edge potential curve."""
    lt = np.array([r["lt"] for r in records])
    wall = np.array([r["wall"] for r in records])
    minimum = np.array([r["minimum"] for r in records])
    edge = np.array([r["edge"] for r in records])

    # Break lines cleanly across the two tangent singularities (3 h and 15 h)
    def split_gaps(x, y):
        out_x, out_y = [], []
        for i in range(len(x)):
            if i > 0 and x[i] - x[i - 1] > 0.6:
                out_x.append(np.nan)
                out_y.append(np.nan)
            out_x.append(x[i])
            out_y.append(y[i])
        return np.array(out_x), np.array(out_y)

    # Shade night hours (0..6, 18..24)
    axis.axvspan(0.0, 6.0, color="#F2F4F7", zorder=0)
    axis.axvspan(18.0, 24.0, color="#F2F4F7", zorder=0)
    for h_tan, col, txt in ((3.0, ORANGE, "3 時"), (15.0, RED, "15 時")):
        axis.axvline(h_tan, color=col, lw=1.0, ls=":", alpha=0.8, zorder=1)
        axis.text(
            h_tan,
            3.3,
            txt,
            color=col,
            fontsize=9.2,
            ha="center",
            va="top",
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85},
        )

    axis.plot(*split_gaps(lt, edge), color=GREEN, lw=1.9, label="シースの端", zorder=3)
    axis.plot(*split_gaps(lt, minimum), color=ORANGE, lw=1.9, ls=(0, (2.5, 1.6)), label="最低電位（谷）", zorder=4)
    axis.plot(*split_gaps(lt, wall), color=INK, lw=2.2, label="壁電位", zorder=5)

    axis.set_yscale("asinh", linear_width=3.0)
    yticks = [-250, -100, -30, -10, -3, 0]
    axis.set_yticks(yticks, [number(t) for t in yticks])
    axis.minorticks_off()
    axis.set(xlim=(0, 24), ylim=(-340, 4.2), xticks=range(0, 25, 3), xlabel="地方太陽時 [時]", ylabel="電位 [V]")
    style(axis)

    # Annotate exact anchor points cleanly with zero curve/axis overlap
    callouts = (
        (0.0, (12, 24), "left", "0 時", True),
        (9.0, (-6, 15), "center", "9 時", False),
        (12.0, (4, 15), "center", "正午", False),
        (21.0, (-6, 26), "center", "21 時", True),
    )
    for hour, offset, ha, tag, use_arrow in callouts:
        rec = anchors[hour]
        axis.plot(hour, rec["wall"], "o", color=INK, ms=5.0, mec="white", mew=0.8, zorder=6)
        arrow_kw = {"arrowprops": {"arrowstyle": "-", "color": MUTED, "lw": 0.85}} if use_arrow else {}
        axis.annotate(
            f"{tag} {signed(rec['wall'], 1)} V",
            (hour, rec["wall"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9.3,
            weight="bold",
            color=INK,
            ha=ha,
            va="center",
            zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.9},
            **arrow_kw,
        )

    axis.text(1.3, -15, "夜", color=MUTED, fontsize=10, weight="bold")
    axis.text(10.5, -28, "昼（朝夕非対称）", color=MUTED, fontsize=10, weight="bold", ha="center")
    axis.text(22.6, -15, "夜", color=MUTED, fontsize=10, weight="bold", ha="right")
    axis.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=9.6,
        loc="lower center",
        bbox_to_anchor=(0.48, 0.02),
        ncol=3,
    )


def draw_map_guides(axis):
    """Subtle tilted 45-degree IMF guide lines and solar wind arrow on 2D maps."""
    for offset in np.arange(-2, 6, 1.0) * 1737.4:
        mid = offset * E_PAGE
        seg = np.array([mid - 8500.0 * B_PAGE, mid + 8500.0 * B_PAGE])
        axis.plot(*seg.T, color="#7A8691", lw=0.55, ls=":", alpha=0.45, zorder=2.2)
    axis.annotate(
        "",
        (-1900, 3250),
        (-3350, 3250),
        arrowprops={"arrowstyle": "-|>", "color": "#C98A00", "lw": 1.8},
        zorder=6,
    )
    axis.text(-3350, 3450, "太陽風", color="#8A5F00", fontsize=10.5, weight="bold", zorder=6)


def draw_potential_map(axis, x_km, y_km, phi_grid):
    """Panel 3: 2D equatorial potential map (background + mode)."""
    axis.set_facecolor("#FFFFFF")
    axis.imshow(phi_grid, origin="lower", extent=MAP_EXTENT, cmap=POTENTIAL, norm=POT_NORM, interpolation="bilinear")
    axis.contour(x_km, y_km, phi_grid, levels=POT_CONTOURS, colors="white", linewidths=0.75, linestyles="solid", zorder=2.5)
    draw_map_guides(axis)
    moon(axis)
    style(axis)
    axis.grid(False)
    axis.set(xlim=MAP_EXTENT[:2], ylim=MAP_EXTENT[2:], aspect="equal")
    axis.set_xticks([-3000, 0, 3000, 6000], [number(t) for t in (-3000, 0, 3000, 6000)])
    axis.set_yticks([-3000, 0, 3000], [number(t) for t in (-3000, 0, 3000)])
    axis.set_xlabel("[km]", fontsize=10.5, labelpad=2)
    axis.set_ylabel("[km]", fontsize=10.5, labelpad=-4)
    axis.tick_params(labelsize=10.0)
    axis.text(
        -3350,
        -3550,
        "未擾乱の風",
        color=MUTED,
        fontsize=9.5,
        zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85},
    )


def draw_density_map(axis, x_km, y_km, ni_grid, nph_grid):
    """Panel 4: 2D equatorial ion density (log10 ni/n0) + convected photoelectron cloud contours."""
    axis.set_facecolor("#FFFFFF")
    log_ni = np.log10(ni_grid)
    axis.imshow(log_ni, origin="lower", extent=MAP_EXTENT, cmap=DENS_CMAP, norm=DENS_NORM, interpolation="bilinear")
    axis.contour(x_km, y_km, log_ni, levels=[-4, -3, -2, -1], colors="white", linewidths=0.7, linestyles="solid", zorder=2.5)
    # Convected photoelectron cloud contours (n_ph / n_0)
    nph_levels = [1e-3, 1e-2, 1e-1]
    if np.nanmax(nph_grid) > nph_levels[0]:
        axis.contour(
            x_km,
            y_km,
            nph_grid,
            levels=nph_levels,
            colors=[ORANGE],
            linewidths=[1.05, 1.45, 1.85],
            linestyles=["--", "-", "-"],
            zorder=4.2,
        )
    draw_map_guides(axis)
    moon(axis)
    style(axis)
    axis.grid(False)
    axis.set(xlim=MAP_EXTENT[:2], ylim=MAP_EXTENT[2:], aspect="equal")
    axis.set_xticks([-3000, 0, 3000, 6000], [number(t) for t in (-3000, 0, 3000, 6000)])
    axis.set_yticks([-3000, 0, 3000], [number(t) for t in (-3000, 0, 3000)])
    axis.set_xlabel("[km]", fontsize=10.5, labelpad=2)
    axis.tick_params(labelsize=10.0, labelleft=False)
    axis.text(
        5950,
        3800,
        "橙線：光電子雲 n_ph / n_0\n実線 10⁻¹, 10⁻²・破線 10⁻³",
        color=ORANGE,
        fontsize=9.2,
        weight="bold",
        ha="right",
        va="top",
        linespacing=1.3,
        zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4, "alpha": 0.92},
    )


def main():
    use_japanese_font()
    anchors = compute_exact_anchors()
    records = compute_full_circle()
    x_km, y_km, phi_grid, ni_grid, nph_grid, wake_info = compute_2d_fields()

    fig = plt.figure(figsize=(13.333, 7.5))
    fig.patch.set_facecolor("white")

    # Top row: Panel 1 (geometry) and Panel 2 (full-circle 24 h potential)
    step(fig, 0.022, 0.962, "1", "45° IMF の磁力線移流", "468 km/s・8.7 cm⁻³・12 eV、赤道面（北視）")
    draw_geometry(fig.add_axes([0.005, 0.475, 0.305, 0.42]))

    step(fig, 0.365, 0.962, "2", "全周の壁・谷・端の電位（transition=\"poisson\"）", "昼側〜明暗境界〜深夜側を単一の移流モデルで連続に解く")
    draw_full_circle(fig.add_axes([0.398, 0.545, 0.572, 0.335]), records, anchors)

    # Bottom row: Panel 3 (2D potential) and Panel 4 (2D ion density + photoelectron plume)
    step(fig, 0.022, 0.445, "3", "月面周囲の電位分布（背景＋モード）")
    draw_potential_map(fig.add_axes([0.052, 0.068, 0.345, 0.335]), x_km, y_km, phi_grid)
    bar_phi = fig.colorbar(
        plt.cm.ScalarMappable(norm=POT_NORM, cmap=POTENTIAL),
        cax=fig.add_axes([0.405, 0.088, 0.011, 0.295]),
    )
    bar_phi.ax.hlines(POT_CONTOURS, 0, 1, transform=bar_phi.ax.get_yaxis_transform(), color="white", lw=1.0)
    bar_phi.set_ticks([-250, -100, -30, -10, -3, 0], labels=[number(t) for t in (-250, -100, -30, -10, -3, 0)])
    bar_phi.ax.minorticks_off()
    bar_phi.ax.tick_params(labelsize=9.5, colors=MUTED)
    bar_phi.ax.set_title("電位 [V]", fontsize=10.5, color=INK, pad=6, loc="left")

    step(fig, 0.465, 0.445, "4", "非対称な後流密度と光電子雲")
    draw_density_map(fig.add_axes([0.470, 0.068, 0.345, 0.335]), x_km, y_km, ni_grid, nph_grid)
    bar_ni = fig.colorbar(
        plt.cm.ScalarMappable(norm=DENS_NORM, cmap=DENS_CMAP),
        cax=fig.add_axes([0.823, 0.088, 0.011, 0.295]),
    )
    bar_ni.ax.hlines([-4, -3, -2, -1], 0, 1, transform=bar_ni.ax.get_yaxis_transform(), color="white", lw=1.0)
    bar_ni.set_ticks([-5, -4, -3, -2, -1, 0], labels=["10⁻⁵", "10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"])
    bar_ni.ax.tick_params(labelsize=9.5, colors=MUTED)
    bar_ni.ax.set_title("n_i / n_0", fontsize=10.5, color=INK, pad=6, loc="left")

    # Right margin concise scope note (same style as diurnal_map / diurnal_oblique)
    fig.text(0.878, 0.365, "含まれないもの", fontsize=11.5, weight="bold", color=INK, va="center")
    for k, note in enumerate(
        (
            "κ 電子・二次電子・\n温かいイオン（Ti=0）",
            "両側イオン流の\n相互作用・不安定\n（後流の運動論へ）",
            "表面電荷の履歴・\n接線点（3・15 時）",
        )
    ):
        fig.text(0.878, 0.325 - 0.088 * k, note, fontsize=10.2, color=MUTED, va="top", linespacing=1.28)

    save(fig, FIGURES, "field_line_oblique_45deg")

    # Print exact summary numbers for docs/model/field-line.md
    print("Exact anchor local-time contacts (theta_B = 45 deg, transition = poisson):")
    for hour in (0.0, 6.0, 9.0, 12.0, 18.0, 21.0):
        r = anchors[hour]
        print(
            f"  LT={hour:5.2f}h side={r['side']:+d} x_r={r['x_r']:+.4f} "
            f"elev={r['elev']:+6.2f}deg psi={r['tilt_deg']:5.2f}deg branch={r['branch']} thin={r['thin']} "
            f"wall={r['wall']:+.2f}V min={r['minimum']:+.2f}V edge={r['edge']:+.2f}V"
        )
    print(f"Wake slice X_perp=2.0: y_min_r={wake_info['y_min_r']:+.3f} R, phi_min={wake_info['phi_min_v']:+.2f} V, ni/n0={wake_info['ni_min_ratio']:.3e}")


if __name__ == "__main__":
    main()
