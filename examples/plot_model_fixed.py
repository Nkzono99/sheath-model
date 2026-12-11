"""Draw the computed figures of the fixed-reservoir model pages (docs/model/fixed/).

Every curve is evaluated with the Python package: the far distributions and orbit classes of
populations.md, the local criterion of branch-criterion.md, the reconstructed spectrum of
binned-emission.md and the finite columns of finite-column.md.

    python examples/plot_model_fixed.py [--only NAME ...]
"""

import argparse
import math
from pathlib import Path
import warnings

from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq

from sheath_model import (
    BinnedEmission, FixedReservoir, KappaElectrons, MaxwellianElectrons, MaxwellianEmission,
    classify_branch, solve_finite_column, turning_field_difference,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
EPS0 = 8.8541878128e-12
SPEED = math.sqrt(2 * QE / ME)  # m/s per sqrt(eV)
GREEN = "#009E73"
LIGHT_BLUE = "#A9CFE8"
LIGHT_ORANGE = "#F0C3A0"
RED = "#C1272D"


def signed(value, digits=2):
    """A signed number with a typographic minus."""
    return f"{value:+.{digits}f}".replace("-", "−")


def heading(fig, title, y=0.93):
    fig.text(0.065, y, title, size=18, weight="bold", color=INK)


def panel_title(axis, title):
    axis.set_title(title, loc="left", color=INK, fontsize=12.5, weight="bold", pad=9)


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=10)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    axis.grid(color=GRID, lw=0.6, alpha=0.6)
    axis.set_axisbelow(True)


def lunar(elevation_deg, drift=True, temperature=12.0):
    """Default lunar input (8.7 cm^-3, 12 eV, 468 km/s; 64 cm^-3, 2.2 eV photoemission) at a solar elevation."""
    normal = math.sin(math.radians(elevation_deg))
    electrons = MaxwellianElectrons(8.7e6, temperature, 468e3 * normal if drift else 0.0)
    flux = 64e6 * normal * math.sqrt(2 * QE * 2.2 / ME) / (2 * math.sqrt(math.pi))
    return FixedReservoir((electrons,), 8.7e6, 468e3 * normal), MaxwellianEmission(flux, 2.2)


def uniform_flow(temperature):
    """20 cm^-3 electrons and warm ions (10 eV) flowing at 400 km/s, with 36 uA/m^2, 2.2 eV emission."""
    reservoir = FixedReservoir((MaxwellianElectrons(20e6, temperature, 400e3),), 20e6, 400e3, 10.0)
    return reservoir, MaxwellianEmission(36e-6 / QE, 2.2)


def far_distributions(output):
    """Far distributions at 0 V and their wall-directed differential flux."""
    normal_speed = 468e3 * math.sin(math.radians(60.0))
    cases = (
        ("Maxwell 12 eV、ドリフトなし", MUTED, "--", (MaxwellianElectrons(8.7e6, 12.0),)),
        ("Maxwell 12 eV、壁向き 405 km/s", BLUE, "-", (MaxwellianElectrons(8.7e6, 12.0, normal_speed),)),
        (r"和：10 eV の 8.0 cm$^{-3}$ ＋ 60 eV の 0.7 cm$^{-3}$（ともに 405 km/s）", ORANGE, "-",
         (MaxwellianElectrons(8.0e6, 10.0, normal_speed), MaxwellianElectrons(0.7e6, 60.0, normal_speed))),
        ("κ 分布：κ = 3、核の温度 12 eV", GREEN, "-", (KappaElectrons(8.7e6, 12.0, 3.0),)),
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.3))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.30, wspace=0.24)
    heading(fig, "遠方（0 V）の電子分布と壁向きの微分数流束", y=0.925)
    speed = np.linspace(-7.5e6, 7.5e6, 1201)          # v_z [m/s], positive away from the wall
    energy = np.linspace(0.0, 150.0, 601)
    handles = []
    for label, color, line, electrons in cases:
        reservoir = FixedReservoir(electrons, 8.7e6, normal_speed)
        # reservoir.phase takes the wall-directed velocity in sqrt(eV) and returns m^-3 per sqrt(eV).
        left.plot(speed / 1e6, reservoir.phase(-speed / SPEED) / SPEED, color=color, ls=line, lw=2.0)
        flux = SPEED * reservoir.phase(np.sqrt(energy)) / 2
        right.plot(energy, flux, color=color, ls=line, lw=2.0)
        total = reservoir.inward_flux(0.0)
        handles.append(Line2D([], [], color=color, ls=line, lw=2.0,
                              label=f"{label}　$\\Gamma_{{e,\\mathrm{{in}}}}(0)$ = {total / 1e12:.2f}"
                                    r"×10$^{12}$ m$^{-2}$ s$^{-1}$"))
    left.axvspan(-7.5, 0, color=LIGHT_BLUE, alpha=0.22, lw=0)
    left.axvline(0, color=MUTED, lw=0.8)
    left.text(-7.2, 2.62, "壁へ向かう（入射）", color=BLUE, size=10.5, va="top")
    left.text(7.2, 2.62, "遠方へ向かう", color=MUTED, size=10.5, va="top", ha="right")
    left.set(xlim=(-7.5, 7.5), ylim=(0, 2.75), xlabel=r"法線速度 $v_z$ [10$^3$ km/s]（＋ は遠方向き）",
             ylabel=r"$f_\infty$ [cm$^{-3}$ / (10$^3$ km/s)]")
    panel_title(left, "法線速度分布（全密度 8.7 cm⁻³）")
    right.set(xlim=(0, 150), ylim=(1e6, 1e12), yscale="log", xlabel=r"遠方の法線エネルギー $E$ [eV]",
              ylabel=r"$h(E)$ [m$^{-2}$ s$^{-1}$ eV$^{-1}$]")
    panel_title(right, r"壁向きの微分数流束 $h(E) = (e/m_e)\,f_\infty$")
    for axis in (left, right):
        style(axis)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.005), frameon=False, fontsize=10,
               ncols=1, labelcolor=INK)
    save(fig, output, "model_fixed_far_distributions")


def orbit_classes(output):
    """Electron classes in the phase space of a solved finite column with a valley."""
    reservoir, emission = lunar(60.0)
    column = solve_finite_column(reservoir, emission, 60.0, points=1025)
    z, potential = column.z_m, column.potential_v
    low = int(np.argmin(potential))
    depth, wall = -potential[low], potential[0]
    separatrix = SPEED * np.sqrt(np.maximum(depth + potential, 0.0)) / 1e6   # |v_z| at far energy E = depth

    fig, (top, phase) = plt.subplots(2, 1, figsize=(11.8, 7.2), sharex=True,
                                     gridspec_kw={"height_ratios": (1, 1.9)})
    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.085, hspace=0.24)
    heading(fig, "遠方の法線エネルギーと向きによる電子の分類", y=0.945)

    top.plot(z, potential, color=INK, lw=2.2)
    top.axhline(0, color=GRID, ls="--", lw=1)
    top.plot(z[low], potential[low], "o", ms=6.5, color=INK, mec="white", mew=1)
    top.annotate(f"谷 $\\phi_m$ = {signed(-depth)} V（$z$ = {z[low]:.1f} m）", (z[low], potential[low]),
                 xytext=(z[low] + 3.0, potential[low] - 0.15), color=INK, size=10.5, va="top")
    top.annotate(f"壁 $W$ = {signed(wall)} V", (0, wall), xytext=(1.5, wall + 0.1), color=INK, size=10.5)
    top.annotate("上端 0 V", (z[-1], 0), xytext=(z[-1] - 1.0, 0.35), color=INK, size=10.5, ha="right")
    top.set(ylabel=r"電位 $\phi$ [V]", ylim=(-3.6, 2.0))
    panel_title(top, "電位（月面の既定の入力・太陽高度 60°、高さ 60 m の有限箱の解）")

    limit = 2.6
    inner, outer = z <= z[low], z >= z[low]
    phase.fill_between(z, -limit, -separatrix, color=BLUE, alpha=0.85, lw=0)
    phase.fill_between(z, separatrix, limit, color=ORANGE, alpha=0.85, lw=0)
    phase.fill_between(z[outer], -separatrix[outer], separatrix[outer], color=LIGHT_BLUE, lw=0)
    phase.fill_between(z[inner], -separatrix[inner], separatrix[inner], color=LIGHT_ORANGE, lw=0)
    # Orbits: contours of the far energy E = (v_z / v_*)^2 - phi.
    grid_v = np.linspace(-limit, limit, 261)
    far_energy = (grid_v[:, None] * 1e6 / SPEED) ** 2 - potential[None, :]
    phase.contour(z, grid_v, far_energy, levels=[0.6, 1.5, 5.0, 9.0, 14.0], colors="white", linewidths=0.7,
                  alpha=0.75)
    phase.plot(z, separatrix, color=INK, lw=1.6)
    phase.plot(z, -separatrix, color=INK, lw=1.6)
    phase.axhline(0, color=MUTED, lw=0.6)
    phase.axvline(z[low], color=MUTED, lw=0.8, ls=":")
    phase.text(34, -1.95, r"壁へ届く遠方の電子（壁向き、$E \geq -\phi_m$）", color="white", size=11.5, ha="center",
               weight="bold")
    phase.text(34, 1.85, r"遠方へ抜ける放出電子（遠方向き、$E \geq -\phi_m$）", color="white", size=11.5, ha="center",
               weight="bold")
    phase.text(36, 0.08, "谷で跳ね返る遠方の電子\n" + r"（$E < -\phi_m$、両方の向き）", color=INK, size=11,
               ha="center", va="center", linespacing=1.4)
    phase.annotate("壁へ戻る放出電子\n" + r"（$E < -\phi_m$、両方の向き）", (3.2, 0.1), xytext=(13.0, 1.22),
                   color=INK, size=11, ha="left", va="center", linespacing=1.4,
                   bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "none", "alpha": 0.92},
                   arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.2})
    phase.annotate(r"$E = -\phi_m$（谷をちょうど越える軌道）", (50.0, -float(np.interp(50.0, z, separatrix))),
                   xytext=(50.0, -1.25), color=INK, size=10.5, ha="center",
                   arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
    phase.set(xlim=(0, z[-1]), ylim=(-limit, limit), xlabel=r"壁からの高さ $z$ [m]",
              ylabel=r"法線速度 $v_z$ [10$^3$ km/s]（＋ は遠方向き）")
    panel_title(phase, r"位相空間（白線は軌道 $E = m_e v_z^2/2e - \phi$ = 一定）")
    for axis in (top, phase):
        style(axis)
        axis.grid(False)
    save(fig, output, "model_fixed_orbit_classes")


def _criterion(reservoir, emission):
    result = classify_branch(reservoir, emission)
    if result.ratio is None:
        return math.nan, math.nan, math.nan, math.nan
    depth = result.neutral_depth_v
    inward = reservoir.inward_flux(depth)
    threshold = SPEED * float(reservoir.phase(math.sqrt(depth))) / 2
    return float(result.ratio), depth, 1 - reservoir.ion_flux_m2_s / inward, inward / threshold


def criterion_scan(output):
    """R and the neutral valley depth d against the electron temperature and the solar elevation."""
    temperatures = np.linspace(2.0, 6.0, 81)
    flow = np.array([_criterion(*uniform_flow(t)) for t in temperatures])
    no_valley = brentq(lambda t: 0.5 - np.isnan(_criterion(*uniform_flow(t))[0]), 3.0, 4.0, xtol=1e-4)
    marginal = brentq(lambda t: classify_branch(*uniform_flow(t)).ratio - 1, 4.0, 5.0)
    elevations = np.linspace(10.0, 90.0, 81)
    drifting = np.array([_criterion(*lunar(a)) for a in elevations])
    still = np.array([_criterion(*lunar(a, drift=False)) for a in elevations])
    last = brentq(lambda a: 0.5 - np.isnan(_criterion(*lunar(a, drift=False))[0]), 40.0, 60.0, xtol=1e-3)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.085, wspace=0.22, hspace=0.42)
    heading(fig, r"位相空間密度比 $R$ と中性谷底の深さ $d$（`classify_branch` の値）".replace("`", ""), y=0.945)
    (ratio_t, depth_t), (ratio_a, depth_a) = axes

    for axis in (ratio_t, depth_t):
        axis.axvspan(2.0, no_valley, color=GRID, alpha=0.45, lw=0)
        axis.axvline(marginal, ymax=0.6 if axis is ratio_t else 1.0, color=MUTED, lw=0.9, ls=":")
    ratio_t.plot(temperatures, flow[:, 0], color=INK, lw=2.4, label=r"$R$")
    ratio_t.plot(temperatures, flow[:, 2], color=BLUE, lw=1.6,
                 label=r"流束の因子 $1 - \Gamma_i/\Gamma_{e,\mathrm{in}}(d)$")
    ratio_t.plot(temperatures, flow[:, 3] / 2.2, color=ORANGE, lw=1.6,
                 label=r"温度の因子 $T_{\mathrm{bg,eff}}/T_{\mathrm{em}}$")
    ratio_t.axhline(1, color=MUTED, lw=0.9, ls="--")
    ratio_t.text(2.72, 2.3, "中性の谷底なし\n(no_minimum)", color=MUTED, size=10, ha="center", linespacing=1.3)
    ratio_t.text(0.5 * (no_valley + marginal), 1.5, "B 側\n" + r"$R < 1$", color=INK, size=10.5, ha="center",
                 linespacing=1.3)
    ratio_t.text(5.3, 1.65, "A 側\n" + r"$R > 1$", color=INK, size=10.5, ha="center", linespacing=1.3)
    ratio_t.annotate(f"$R = 1$：$T_e$ = {marginal:.2f} eV", (marginal, 1.0), xytext=(4.85, 0.55), color=INK, size=10,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ratio_t.set(xlim=(2, 6), ylim=(0, 5.6), xlabel=r"遠方の電子温度 $T_e$ [eV]", ylabel="比")
    ratio_t.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK)
    panel_title(ratio_t, r"一様な流れ（20 cm$^{-3}$、400 km/s、放出 36 µA/m$^2$・2.2 eV）")

    depth_t.plot(temperatures, flow[:, 1], color=INK, lw=2.4)
    depth_t.text(2.72, 0.36, "中性の谷底なし", color=MUTED, size=10, ha="center")
    depth_t.annotate(f"$T_e$ = {no_valley:.2f} eV で $d \\to 0$", (no_valley, 0.0), xytext=(2.12, 0.085), color=INK,
                     size=10, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    depth_t.text(marginal + 0.05, 0.72, r"$R = 1$", color=MUTED, size=10)
    depth_t.set(xlim=(2, 6), ylim=(0, 0.8), xlabel=r"遠方の電子温度 $T_e$ [eV]", ylabel=r"$d$ [V]")
    panel_title(depth_t, r"同じ条件の中性谷底の深さ $d$")

    for axis, column, label in ((ratio_a, 0, r"$R$"), (depth_a, 1, r"$d$ [V]")):
        axis.plot(elevations, drifting[:, column], color=BLUE, lw=2.2, label="電子ドリフト ＝ イオンの法線速度")
        axis.plot(elevations, still[:, column], color=ORANGE, lw=2.2, label="電子ドリフトなし")
        axis.axvline(last, color=ORANGE, lw=0.9, ls=":")
        axis.set(xlim=(10, 90), xlabel="太陽高度 [°]", ylabel=label)
    ratio_a.axhline(1, color=MUTED, lw=0.9, ls="--")
    ratio_a.set(ylim=(0, 5))
    ratio_a.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK)
    ratio_a.text(last + 1.5, 3.6, f"ドリフトなしは {last:.1f}° より上で\n中性の谷底なし", color=ORANGE, size=10,
                 linespacing=1.3)
    depth_a.set(ylim=(0, 7))
    panel_title(ratio_a, r"月面の既定の入力（8.7 cm$^{-3}$、12 eV、468 km/s × sin 高度）")
    panel_title(depth_a, r"同じ条件の中性谷底の深さ $d$")
    for axis in axes.flat:
        style(axis)
    save(fig, output, "model_fixed_criterion_scan")


def turning_field(output):
    """Difference of the squared fields on the two sides of the neutral valley."""
    marginal = brentq(lambda t: classify_branch(*uniform_flow(t)).ratio - 1, 4.0, 5.0)
    cases = ((4.0, BLUE, "-"), (4.4, LIGHT_BLUE, "-"), (marginal, INK, "--"), (5.0, ORANGE, "-"), (5.5, RED, "-"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.4))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.82, bottom=0.25, wspace=0.26)
    heading(fig, "中性谷底の両側の電場の二乗の差（turning_field_difference）", y=0.93)
    for temperature, color, line in cases:
        reservoir, emission = uniform_flow(temperature)
        result = classify_branch(reservoir, emission)
        depth, barrier = result.neutral_depth_v, result.emission_barrier_ev
        offsets = depth * np.geomspace(1e-4, 1.0, 70)
        values = np.array([turning_field_difference(reservoir, emission, depth, barrier, x) for x in offsets])
        label = f"$T_e$ = {temperature:.2f} eV　$R$ = {result.ratio:.3f}　$d$ = {depth:.3f} V"
        left.plot(offsets, values * 1e3, color=color, ls=line, lw=2.0, label=label)
        right.plot(offsets, values / offsets**1.5 * 1e3, color=color, ls=line, lw=2.0)
        leading = 8 * QE / (3 * EPS0) * float(reservoir.phase(math.sqrt(depth))) * (result.ratio - 1)
        right.plot([offsets[0]], [leading * 1e3], marker="o", ms=5, color=color, mec="white", mew=0.8, clip_on=False,
                   zorder=5)
    left.axhline(0, color=MUTED, lw=0.9)
    left.set(xlim=(0, 0.45), ylim=(-2.2, 12), xlabel=r"谷底からの電位差 $\Delta\phi$ [V]",
             ylabel=r"$E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2$ [10$^{-3}$ V$^2$/m$^2$]")
    fig.legend(*left.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.075, 0.0), frameon=False,
               fontsize=10, ncols=3, labelcolor=INK)
    panel_title(left, r"$\Delta\phi$ を谷の深さ $d$ まで（0 付近の拡大）")
    right.axhline(0, color=MUTED, lw=0.9)
    right.set(xscale="log", xlim=(1.2e-5, 1.0), xlabel=r"谷底からの電位差 $\Delta\phi$ [V]",
              ylabel=r"$(E_{\mathrm{wall}}^2 - E_{\mathrm{up}}^2)/\Delta\phi^{3/2}$ [10$^{-3}$ V$^{1/2}$/m$^2$]")
    right.text(0.03, 0.93, r"● は $\Delta\phi \to 0$ の極限（$R - 1$ に比例する先頭の項）",
               transform=right.transAxes, color=INK, size=10)
    panel_title(right, r"$\Delta\phi^{3/2}$ で割った値")
    for axis in (left, right):
        style(axis)
    save(fig, output, "model_fixed_turning_field")


# Example spectrum of binned-emission.md: 70% of the flux at 2.2 eV and 30% at 8 eV, tabulated on coarse bins.
BIN_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0])


def _two_temperature_above(energy):
    return 0.7 * np.exp(-np.asarray(energy) / 2.2) + 0.3 * np.exp(-np.asarray(energy) / 8.0)


def _two_temperature(energy):
    return 0.7 / 2.2 * np.exp(-np.asarray(energy) / 2.2) + 0.3 / 8.0 * np.exp(-np.asarray(energy) / 8.0)


class _Continuous:
    """The spectrum the bins were tabulated from (an EmissionSpectrum)."""

    def __init__(self, total):
        self.total = total

    def flux_above(self, barrier_ev):
        return float(self.total * _two_temperature_above(barrier_ev))

    def differential_flux(self, energy_ev):
        return self.total * _two_temperature(energy_ev)


class _PiecewiseConstant:
    """Bins used as they are: constant differential flux inside each bin (an EmissionSpectrum)."""

    def __init__(self, edges, bins):
        self.edges, self.bins = np.asarray(edges, float), np.asarray(bins, float)
        self.tails = np.r_[np.cumsum(self.bins[::-1])[::-1], 0.0]

    def flux_above(self, barrier_ev):
        return float(np.interp(barrier_ev, self.edges, self.tails, left=self.tails[0], right=0.0))

    def differential_flux(self, energy_ev):
        energy = np.asarray(energy_ev, float)
        k = np.clip(np.searchsorted(self.edges, energy, side="right") - 1, 0, len(self.bins) - 1)
        inside = (energy >= self.edges[0]) & (energy < self.edges[-1])
        return np.where(inside, (self.bins / np.diff(self.edges))[k], 0.0)


def _example_bins(total):
    return total * -np.diff(_two_temperature_above(BIN_EDGES))


def binned_reconstruction(output):
    """Piecewise-constant bins against the continuous reconstruction."""
    total = 10e-6 / QE
    bins = _example_bins(total)
    binned = BinnedEmission(BIN_EDGES, bins)
    steps = _PiecewiseConstant(BIN_EDGES, bins)
    energy = np.linspace(0.0, 50.0, 2001)[:-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.80, bottom=0.21, wspace=0.26)
    heading(fig, "bin スペクトルの区分一定の形と連続な再構成", y=0.925)
    left.plot(energy, total * _two_temperature(energy), color=INK, lw=1.0, ls="--")
    left.step(BIN_EDGES, np.r_[bins / np.diff(BIN_EDGES), 0.0], where="post", color=BLUE, lw=1.8)
    left.plot(energy, binned.differential_flux(energy), color=ORANGE, lw=2.2)
    left.set(yscale="log", xlim=(0, 50), ylim=(2e8, 4e13), xlabel=r"壁での法線エネルギー $K$ [eV]",
             ylabel=r"$g(K)$ [m$^{-2}$ s$^{-1}$ eV$^{-1}$]")
    panel_title(left, r"微分数流束 $g(K) = -dG/dK$")
    right.plot(energy, total * _two_temperature_above(energy), color=INK, lw=1.0, ls="--")
    right.plot(energy, [steps.flux_above(k) for k in energy], color=BLUE, lw=1.8)
    right.plot(energy, [binned.flux_above(k) for k in energy], color=ORANGE, lw=2.2)
    tails = np.r_[np.cumsum(bins[::-1])[::-1], 0.0]
    right.plot(BIN_EDGES[:-1], tails[:-1], "o", ms=5.5, color=INK, mec="white", mew=0.8, zorder=5)
    right.set(yscale="log", xlim=(0, 50), ylim=(2e9, 1.2e14), xlabel=r"壁での法線エネルギー $K$ [eV]",
              ylabel=r"$G(K)$ [m$^{-2}$ s$^{-1}$]")
    right.text(40, 2.5e13, "最後の非零 bin\n" + r"$G$ を 3 次式で 0 へ", color=MUTED, size=10, ha="center",
               linespacing=1.3)
    panel_title(right, r"$K$ より上の外向き流束 $G(K)$")
    for axis in (left, right):
        for edge in BIN_EDGES[1:-1]:
            axis.axvline(edge, color=GRID, lw=0.6, zorder=0)
        style(axis)
        axis.grid(False)
    handles = [Line2D([], [], color=BLUE, lw=1.8, label="bin 内で $g$ を一定とした形（Zhao モデルの bin 源）"),
               Line2D([], [], color=ORANGE, lw=2.2, label="連続な再構成（固定入射モデル、BinnedEmission）"),
               Line2D([], [], color=INK, lw=1.0, ls="--", label="bin を作った元のスペクトル（2.2 eV が 70%、8 eV が 30%）"),
               Line2D([], [], color=INK, marker="o", ls="", ms=5.5, mec="white", label="bin 端での $G$（入力から決まる値）")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.0), frameon=False, fontsize=10, ncols=2,
               labelcolor=INK)
    save(fig, output, "model_fixed_binned_reconstruction")


def binned_ratio(output):
    """Effective emission temperature and R with the three forms of the example spectrum."""
    reservoir, _ = lunar(60.0)
    shape = _example_bins(1.0)
    barrier = np.linspace(0.0, 28.0, 1401)
    binned = BinnedEmission(BIN_EDGES, shape)
    steps = _PiecewiseConstant(BIN_EDGES, shape)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.21, wspace=0.22)
    heading(fig, "再構成の有無による放出電子の実効温度と $R$ の違い", y=0.925)
    left.plot(barrier, [steps.flux_above(k) / steps.differential_flux(k) for k in barrier], color=BLUE, lw=1.6)
    left.plot(barrier, [binned.flux_above(k) / binned.differential_flux(k) for k in barrier], color=ORANGE, lw=2.2)
    left.plot(barrier, _two_temperature_above(barrier) / _two_temperature(barrier), color=INK, lw=1.0, ls="--")
    left.set(xlim=(0, 28), ylim=(0, 20), xlabel=r"壁〜谷の障壁 $B$ [V]",
             ylabel=r"$T_{\mathrm{em,eff}} = G(B)/g(B)$ [eV]")
    panel_title(left, "放出電子の実効温度")

    currents = np.geomspace(1.0e-6, 30.0e-6, 61)
    curves = {"steps": [], "binned": [], "continuous": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # quadrature warnings at the steps of the piecewise-constant form
        for current in currents:
            total = current / QE
            for name, source in (("steps", _PiecewiseConstant(BIN_EDGES, total * shape)),
                                 ("binned", BinnedEmission(BIN_EDGES, total * shape)),
                                 ("continuous", _Continuous(total))):
                result = classify_branch(reservoir, source)
                curves[name].append(math.nan if result.ratio is None else float(result.ratio))
    right.plot(currents * 1e6, curves["steps"], color=BLUE, lw=1.6)
    right.plot(currents * 1e6, curves["binned"], color=ORANGE, lw=2.2)
    right.plot(currents * 1e6, curves["continuous"], color=INK, lw=1.0, ls="--")
    right.axhline(1, color=MUTED, lw=0.9, ls="--")
    right.set(xscale="log", xlim=(1, 30), ylim=(0.6, 2.8), xlabel="放出電流 [µA/m²]", ylabel=r"$R$")
    right.set_xticks([1, 2, 5, 10, 20, 30], labels=["1", "2", "5", "10", "20", "30"])
    panel_title(right, "月面の既定の入力（太陽高度 60°）での $R$")
    for axis in (left, right):
        style(axis)
    for edge in BIN_EDGES[1:-2]:
        left.axvline(edge, color=GRID, lw=0.6, zorder=0)
    handles = [Line2D([], [], color=BLUE, lw=1.6, label="bin 内で $g$ を一定とした形"),
               Line2D([], [], color=ORANGE, lw=2.2, label="連続な再構成（BinnedEmission）"),
               Line2D([], [], color=INK, lw=1.0, ls="--", label="bin を作った元のスペクトル")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.02), frameon=False, fontsize=10, ncols=3,
               labelcolor=INK)
    save(fig, output, "model_fixed_binned_ratio")


def _draw_columns(axis, reservoir, emission, heights):
    """Profiles of the given heights: monotone solutions in blue, solutions with a valley in orange.

    Each height comes with the lift of its label above the top point; None leaves the label to the panel text.
    """
    for height, lift in heights:
        column = solve_finite_column(reservoir, emission, height)
        color = BLUE if column.branch == "B" else ORANGE
        axis.plot(column.z_m, column.potential_v, color=color, lw=2.0)
        axis.plot(height, 0.0, "o", ms=4.5, color=color, mec="white", mew=0.8, zorder=5, clip_on=False)
        if column.branch == "A":
            k = int(np.argmin(column.potential_v))
            axis.plot(column.z_m[k], column.potential_v[k], "v", ms=5.5, color=color, mec="white", mew=0.8, zorder=5)
        if lift is not None:
            axis.annotate(f"{height:.3g} m", (height, 0.0), xytext=(0, lift), textcoords="offset points",
                          ha="center", color=color, size=9.5)


def column_profiles(output):
    """Potential profiles of finite columns of increasing height."""
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(11.8, 8.0))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.86, bottom=0.075, hspace=0.42)
    heading(fig, "箱の高さ $H$ を変えたときの有限箱の電位", y=0.945)

    reservoir, emission = lunar(60.0)
    limit = solve_finite_column(reservoir, emission, 3.0).monotone_max_height_m
    _draw_columns(upper, reservoir, emission, ((3.0, None), (limit, None), (10.0, 6), (20.0, 6), (50.0, 6), (100.0, 6)))
    tall = solve_finite_column(reservoir, emission, 100.0)
    upper.axhline(0, color=GRID, ls="--", lw=1)
    upper.text(40, 2.35, f"単調解 B（青、$H$ = 3 m と {limit:.2f} m）：壁電位 "
               f"{signed(solve_finite_column(reservoir, emission, 3.0).potential_v[0])} V は $H$ に依らない",
               color=BLUE, size=10.5)
    upper.text(40, 1.55, f"谷のある解 A（橙）：$H$ = 100 m で壁 {signed(tall.potential_v[0])} V、"
               f"谷 {signed(tall.potential_v.min())} V（▼ は谷）", color=ORANGE, size=10.5)
    upper.set(xlim=(0, 104), ylim=(-3.3, 3.4), xlabel=r"壁からの高さ $z$ [m]", ylabel=r"電位 $\phi$ [V]")
    panel_title(upper, r"月面の既定の入力・太陽高度 60°（$R$ = 2.56）：谷は壁のシースの側にできる")

    reservoir, emission = uniform_flow(4.0)
    limit = solve_finite_column(reservoir, emission, 5.0).monotone_max_height_m
    _draw_columns(lower, reservoir, emission,
                  ((10.5, None), (limit, None), (20.0, 6), (30.0, 6), (56.5, 6), (100.0, 6)))
    tall = solve_finite_column(reservoir, emission, 100.0)
    lower.axhline(0, color=GRID, ls="--", lw=1)
    lower.text(40, 0.33, f"単調解 B（青、$H$ = 10.5 m と {limit:.2f} m）：壁電位 "
               f"{signed(solve_finite_column(reservoir, emission, 5.0).potential_v[0], 3)} V（図の範囲の外）",
               color=BLUE, size=10.5)
    lower.text(40, 0.25, f"谷のある解 A（橙）：$H$ = 100 m で壁 {signed(tall.potential_v[0], 3)} V、"
               f"谷 {signed(tall.potential_v.min(), 3)} V は上端の {100.0 - tall.minimum_height_m:.1f} m 下",
               color=ORANGE, size=10.5)
    lower.set(xlim=(0, 104), ylim=(-0.2, 0.42), xlabel=r"壁からの高さ $z$ [m]", ylabel=r"電位 $\phi$ [V]")
    panel_title(lower, r"一様な流れ・$T_e$ = 4 eV（$R$ = 0.885）：谷は上端の側にできる（縦軸は 0 V 付近の拡大）")
    for axis in (upper, lower):
        style(axis)
    save(fig, output, "model_fixed_column_profiles")


def column_height(output):
    """Wall and valley potentials against the height, and the logarithmic growth of the height."""
    cases = (("月面の既定・60°・ドリフトあり", BLUE, lunar(60.0)),
             ("月面の既定・20°・ドリフトなし", GREEN, lunar(20.0, drift=False)),
             ("月面の既定・30°・ドリフトなし", ORANGE, lunar(30.0, drift=False)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.4))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.25, wspace=0.24)
    heading(fig, "箱の高さに対する壁と谷の電位、谷の電位と高さの関係", y=0.925)
    heights = np.geomspace(1.5, 400.0, 70)
    handles = []
    for label, color, (reservoir, emission) in cases:
        wall, valley, used = [], [], []
        for height in heights:
            try:
                column = solve_finite_column(reservoir, emission, float(height), points=513)
            except ArithmeticError:
                break
            used.append(height)
            wall.append(column.potential_v[0])
            valley.append(column.potential_v.min() if column.branch == "A" else math.nan)
        left.plot(used, wall, color=color, lw=2.2)
        left.plot(used, valley, color=color, lw=2.2, ls="--")
        if len(used) < len(heights):
            # The tallest column of this input: bisect the height at which the solution is lost.
            low, high = used[-1], heights[len(used)]
            for _ in range(30):
                middle = 0.5 * (low + high)
                try:
                    column = solve_finite_column(reservoir, emission, middle, points=513)
                    low = middle
                except ArithmeticError:
                    high = middle
            left.plot([low, low], [column.potential_v[0], column.potential_v.min()], "x", color=color, ms=7, mew=2)
            left.annotate(f"{low:.1f} m より高い箱には\n解がない", (low, column.potential_v[0]),
                          xytext=(low * 1.35, column.potential_v[0] + 0.75), color=color, size=10, linespacing=1.3,
                          arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8})
        handles.append(Line2D([], [], color=color, lw=2.2, label=label))
        if len(used) == len(heights):
            # Depth of the valley against the height: the height grows by one screening length per e-fold.
            limit = -solve_finite_column(reservoir, emission, 2000.0, points=513).potential_v.min()
            tall = np.linspace(30.0, 170.0, 15)
            gaps = np.array([limit + solve_finite_column(reservoir, emission, float(h)).potential_v.min()
                             for h in tall])
            right.plot(gaps, tall, color=color, lw=2.2, marker="o", ms=4, mec="white", mew=0.6)
            slope = -(tall[-1] - tall[-6]) / math.log(gaps[-1] / gaps[-6])
            where = {BLUE: (gaps[8], tall[8] + 8, "right"), GREEN: (gaps[5], tall[5] - 12, "left")}[color]
            right.text(where[0], where[1], f"1/e ごとに {slope:.1f} m", color=color, size=10.5, ha=where[2])
    left.axhline(0, color=GRID, ls="--", lw=1)
    left.set(xscale="log", xlim=(1.5, 400), ylim=(-4.2, 3.6), xlabel=r"箱の高さ $H$ [m]", ylabel="電位 [V]")
    left.set_xticks([2, 5, 10, 20, 50, 100, 200, 400], labels=["2", "5", "10", "20", "50", "100", "200", "400"])
    panel_title(left, "壁電位（実線）と谷の電位（破線）")
    right.set(xscale="log", xlim=(3e-1, 1e-6), ylim=(20, 190),
              xlabel=r"高い箱の極限との谷の電位の差 $\phi_m - \phi_{m,\infty}$ [V]", ylabel=r"箱の高さ $H$ [m]")
    right.text(0.97, 0.05, r"数字は、$\phi_m - \phi_{m,\infty}$ が 1/e になるごとに増える高さ", transform=right.transAxes,
               ha="right", color=INK, size=10)
    panel_title(right, "谷の電位と箱の高さ（準中性の高さができる 2 条件）")
    for axis in (left, right):
        style(axis)
    handles += [Line2D([], [], color=MUTED, lw=2.2, label="壁電位"),
                Line2D([], [], color=MUTED, lw=2.2, ls="--", label="谷の電位（単調解には谷がない）")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.0), frameon=False, fontsize=10, ncols=3,
               labelcolor=INK)
    save(fig, output, "model_fixed_column_height")


def use_japanese_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic"):
        if font in available:
            plt.rcParams["font.family"] = [font, "DejaVu Sans"]
            return
    raise RuntimeError("Install a Japanese font such as BIZ UDPGothic, Noto Sans JP, or Yu Gothic.")


FIGURES = {
    "far_distributions": far_distributions,
    "orbit_classes": orbit_classes,
    "criterion_scan": criterion_scan,
    "turning_field": turning_field,
    "binned_reconstruction": binned_reconstruction,
    "binned_ratio": binned_ratio,
    "column_profiles": column_profiles,
    "column_height": column_height,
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
