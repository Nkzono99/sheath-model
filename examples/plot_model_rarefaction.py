"""Draw the figures of the rarefaction model pages.

The plasma is the default lunar wind of the documentation (8.7 cm^-3, 12 eV electrons, 468 km/s, cold
protons) and the emission a 2.2 eV half Maxwellian of 64 cm^-3 at normal incidence, scaled by the sine
of the solar elevation. The normal ion speed is the wind speed times that sine, negative past the
terminator.

- structure: the sheath and the wave at a solar elevation of 2 degrees (with photoemission) and
  30 degrees past the terminator (no emission);
- elevation: the wall potential against the solar elevation from the monotone rarefaction sheath and from the
  cross-flow layer (about half a minute; the points are also written to
  docs/figures/data/rarefaction_elevation.csv);
- night: the potential drop and the secondary flux that escapes on the night side.

    python examples/plot_model_rarefaction.py [--only structure|elevation|night] [--reuse]
"""

import argparse
import csv
import math
from pathlib import Path

from plot_model_fixed import heading, panel_title, signed, style, use_japanese_font
from plot_schematics import BLUE, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
import numpy as np

from sheath_model import (
    FixedReservoir, KappaElectrons, MaxwellianElectrons, MaxwellianEmission, RarefactionSecondaries, RarefactionWind,
    solve_crossflow_layer, solve_rarefaction_sheath,
)

QE, ME, MP = 1.602176634e-19, 9.1093837015e-31, 1.67262192369e-27
ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
TABLE = FIGURES / "data" / "rarefaction_elevation.csv"
DENSITY, SPEED, TE, T_EMIT, EMITTED_DENSITY = 8.7e6, 468e3, 12.0, 2.2, 64e6
SOUND = math.sqrt(QE * TE / MP)
SONIC_ELEVATION = math.degrees(math.asin(SOUND / SPEED))


def photoemission(elevation_deg):
    """Photoelectron source at a solar elevation, or None in the dark."""
    sine = math.sin(math.radians(elevation_deg))
    if sine <= 0:
        return None
    return MaxwellianEmission(EMITTED_DENSITY * sine * math.sqrt(2 * QE * T_EMIT / ME) / (2 * math.sqrt(math.pi)),
                              T_EMIT)


def rarefaction(elevation_deg):
    wind = RarefactionWind((MaxwellianElectrons(DENSITY, TE),), SPEED * math.sin(math.radians(elevation_deg)))
    return solve_rarefaction_sheath(wind, photoemission(elevation_deg), monotone=True)


def structure():
    cases = ((2.0, "太陽高度 2°、光電子あり", ORANGE), (-30.0, "明暗境界から 30° 夜側、放出なし", BLUE))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.83, bottom=0.08, hspace=0.42, wspace=0.26)
    heading(fig, "希薄波で閉じる外側：シースと、その上の波", y=0.95)
    fig.text(0.065, 0.905, "月の太陽風 8.7 cm⁻³・12 eV・468 km/s、冷たいイオン。波の右端より上は未擾乱の太陽風（0 V）",
             color=MUTED, fontsize=10.5)
    sheath, potential, density, speed = axes.ravel()
    for elevation, label, color in cases:
        s = rarefaction(elevation)
        p = s.profile(points=400, closest=1.e-3)
        scaled = p.height_m / s.edge_debye_length_m
        sheath.plot(scaled, p.potential_v, color=color, lw=2.2)
        sheath.annotate(f"壁 {signed(s.wall_potential_v, 1)} V", (0, s.wall_potential_v), xytext=(10, 0),
                        textcoords="offset points", color=color, fontsize=10.5, va="center")
        sheath.annotate(f"端 {signed(s.edge_potential_v, 1)} V（Debye 長 {s.edge_debye_length_m:.0f} m）",
                        (scaled[-1], s.edge_potential_v), xytext=(0, 6), textcoords="offset points", color=color,
                        fontsize=10.5, ha="right")
        xi = s.wave_speed_mps / 1e3
        potential.plot(xi, s.wave_potential_v, color=color, lw=2.2,
                       label=f"{label}（法線マッハ数 {signed(s.normal_mach, 2)}）")
        potential.plot(xi[0], s.wave_potential_v[0], "o", color=color, ms=6)
        density.semilogy(xi, s.wave_density_m3 / DENSITY, color=color, lw=2.2)
        density.plot(xi[0], s.wave_density_m3[0] / DENSITY, "o", color=color, ms=6)
        density.annotate(f"端 {s.edge_density_m3 / DENSITY:.2g}", (xi[0], s.wave_density_m3[0] / DENSITY),
                         xytext=(9, 3), textcoords="offset points", color=color, fontsize=10.5)
        speed.plot(xi, s.wave_ion_speed_mps / 1e3, color=color, lw=2.2)
        speed.plot(xi[0], s.wave_ion_speed_mps[0] / 1e3, "o", color=color, ms=6)
        speed.annotate(f"端 {signed(s.edge_speed_mps / 1e3, 1)} km/s", (xi[0], s.wave_ion_speed_mps[0] / 1e3),
                       xytext=(10, 8 if elevation > 0 else -16), textcoords="offset points", color=color,
                       fontsize=10.5)
    sheath.set_xlabel("壁からの高さ ÷ 端の Debye 長")
    sheath.set_ylabel("電位 [V]")
    panel_title(sheath, "シース（Poisson 方程式）")
    potential.set_ylabel("電位 [V]")
    potential.legend(frameon=False, fontsize=10.5, loc="lower right")
    panel_title(potential, "波の電位（丸がシースの端）")
    density.set_ylabel("密度 ÷ 未擾乱の密度")
    panel_title(density, "波の密度")
    speed.set_ylabel("イオンの法線速さ [km/s]（壁向きが正）")
    speed.axhline(0, color=MUTED, lw=0.8)
    speed.set_ylim(top=85)
    panel_title(speed, "波のイオンの速さ（端で音速）")
    for axis in (potential, density, speed):
        axis.set_xlabel("高さ ÷ 経過時間 [km/s]")
        axis.set_xlim(left=-6)
    for axis in axes.ravel():
        style(axis)
    save(fig, FIGURES, "rarefaction_structure")


def crossflow_wall(elevation_deg):
    speed = SPEED * math.sin(math.radians(elevation_deg))
    wind = FixedReservoir((MaxwellianElectrons(DENSITY, TE, speed),), DENSITY, speed, 0.0)
    try:
        return solve_crossflow_layer(wind, photoemission(elevation_deg)).wall_potential_v
    except (ValueError, ArithmeticError):
        return math.nan


def elevation_table():
    rows = []
    for elevation in (-60., -50., -40., -30., -20., -15., -10., -7.5, -5., -3., -2., -1., 0., .25, .5, 1., 1.5, 2.,
                      2.5, 3., 3.5, 4., SONIC_ELEVATION, 4.5, 5., 6., 7., 8., 10., 12., 15., 20., 30.):
        try:
            wave = rarefaction(elevation).wall_potential_v
        except ArithmeticError:
            wave = math.nan
        rows.append((elevation, SPEED * math.sin(math.radians(elevation)) / SOUND, wave,
                     crossflow_wall(elevation) if elevation > 0 else math.nan))
        print("%8.3f %8.3f %10.3f %10.3f" % rows[-1], flush=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with open(TABLE, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("solar_elevation_deg", "normal_mach", "rarefaction_wall_v", "crossflow_wall_v"))
        writer.writerows((f"{e:.4f}", f"{m:.5f}", f"{w:.4f}", f"{c:.4f}") for e, m, w, c in rows)


def elevation(reuse):
    if not (reuse and TABLE.exists()):
        elevation_table()
    table = np.genfromtxt(TABLE, delimiter=",", names=True)
    angle, wave, layer = table["solar_elevation_deg"], table["rarefaction_wall_v"], table["crossflow_wall_v"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.76, bottom=0.13, wspace=0.24)
    heading(fig, "太陽高度と壁電位：横流れモデルと希薄波で閉じる外側", y=0.925)
    fig.text(0.065, 0.855, "月の太陽風 8.7 cm⁻³・12 eV・468 km/s、冷たいイオン、2.2 eV の光電子（太陽高度の正弦に比例）",
             color=MUTED, fontsize=10.5)
    for axis, (low, high), (bottom, top) in zip(axes, ((-60, 30), (-3, 12)), ((-210, 20), (-60, 5))):
        axis.axvspan(0, SONIC_ELEVATION, color="#EEF1F3", lw=0)
        axis.axvline(0, color=MUTED, lw=0.8)
        axis.plot(angle, layer, "-o", ms=3.8, lw=2.0, color=ORANGE, label="横流れモデルの内層")
        axis.plot(angle, wave, "-o", ms=3.8, lw=2.0, color=BLUE, label="希薄波で閉じる外側")
        axis.set_xlim(low, high)
        axis.set_ylim(bottom, top)
        axis.set_xlabel("太陽高度 [°]（負は明暗境界より夜側）")
        axis.set_ylabel("壁電位 [V]")
        style(axis)
    wide, near = axes
    panel_title(wide, "夜側 60° から太陽高度 30° まで")
    panel_title(near, "明暗境界の近く")
    wide.legend(frameon=False, fontsize=10.5, loc="lower right")
    wide.text(-58, 8, "夜側（放出なし）", color=INK, fontsize=10.5)
    near.text(SONIC_ELEVATION / 2, -56, "法線マッハ数\n1 未満", color=INK, fontsize=10.5, ha="center")
    near.text(SONIC_ELEVATION + 0.3, 3.5, f"{SONIC_ELEVATION:.2f}°：マッハ数 1", color=INK, fontsize=10.5, va="top")
    at = lambda values, target: float(values[np.argmin(np.abs(angle - target))])
    for target, values, color, offset in ((0., wave, BLUE, (10, -4)), (SONIC_ELEVATION, wave, BLUE, (-8, 9)),
                                          (SONIC_ELEVATION, layer, ORANGE, (10, -15))):
        near.annotate(f"{signed(at(values, target), 1)} V", (target, at(values, target)), xytext=offset,
                      textcoords="offset points", color=color, fontsize=10.5,
                      ha="right" if offset[0] < 0 else "left")
    save(fig, FIGURES, "rarefaction_elevation")


def night():
    """Compare the same upstream kinetic temperature with and without a high-energy tail."""
    angles = np.arange(91)
    kappa = 4.5
    tail = KappaElectrons(DENSITY, TE * (kappa - 1.5) / kappa, kappa)
    source = RarefactionSecondaries(peak_yield=1.2)

    def solve(electrons, secondaries):
        return [solve_rarefaction_sheath(
            RarefactionWind((electrons,), -SPEED * math.sin(math.radians(angle))), secondaries=secondaries)
            for angle in angles]

    states = solve(tail, source)
    fig, (drop, flux) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.76, bottom=0.14, wspace=0.26)
    heading(fig, "夜側のシースと二次電子", y=0.925)
    fig.text(0.065, 0.855, "上流の運動温度 12 eV、8.7 cm⁻³、468 km/s、冷たい陽子。二次電子はピーク収率 1.2、350 eV、温度 3 eV",
             color=MUTED, fontsize=10.5)
    panel_title(drop, "シースの端を基準にした壁電位")
    for series, color, label in ((solve(tail, None), MUTED, "κ = 4.5、放出なし"),
                                 (states, BLUE, "κ = 4.5、二次電子あり"),
                                 (solve(MaxwellianElectrons(DENSITY, TE), source), ORANGE, "Maxwell、二次電子あり")):
        drop.plot(angles, [s.wall_potential_v - s.edge_potential_v for s in series], color=color, lw=2, label=label)
    drop.set_ylabel("壁 − シース端 [V]")
    drop.legend(frameon=False, loc="lower left")
    panel_title(flux, "入射電子 1 個あたりの二次電子数（κ = 4.5）")
    emitted = [s.secondary_yield for s in states]
    escaped = [s.escaping_flux_m2_s / s.electron_flux_m2_s for s in states]
    flux.fill_between(angles, escaped, emitted, color="#F9DAC6", label="壁に戻る")
    flux.plot(angles, emitted, color=ORANGE, lw=2.3, label="放出")
    flux.plot(angles, escaped, "--", color=BLUE, lw=2.0, label="脱出")
    flux.legend(frameon=False, loc="lower right")
    for axis in (drop, flux):
        axis.set(xlim=(0, 90), xticks=np.arange(0, 91, 15), xlabel="明暗境界から夜側への角度 [°]")
        style(axis)
    save(fig, FIGURES, "rarefaction_night")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("structure", "elevation", "night"))
    parser.add_argument("--reuse", action="store_true", help="draw the elevation figure from the saved table")
    args = parser.parse_args()
    use_japanese_font()
    if args.only in (None, "structure"):
        structure()
    if args.only in (None, "elevation"):
        elevation(args.reuse)
    if args.only in (None, "night"):
        night()


if __name__ == "__main__":
    main()
