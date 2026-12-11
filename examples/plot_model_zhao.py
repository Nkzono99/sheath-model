"""Draw the computed figures of the Zhao model pages (docs/model/zhao/).

Every curve is evaluated with the Python package at the default lunar input (``ZhaoParams()``: 8.7 cm^-3, 12 eV,
468 km/s, photoelectrons 64 cm^-3 and 2.2 eV at normal incidence) unless a panel says otherwise. Roots with an
electron drift are accepted with ``upstream_band_tolerance = 0.5``; "no drift" is ``electron_drift_mode = "zero"``.
Charge densities come from ``EquilibriumResult.density`` and E^2 from a quadrature of Poisson's first integral
written in this file, so the field curves do not depend on the profile grid.

    python examples/plot_model_zhao.py [--only NAME ...]
"""

import argparse
import math
from pathlib import Path

from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfc

from sheath_model import (
    EquilibriumResult, SearchDiagnostics, SearchOptions, SheathSolver, ZhaoParams,
    ion_critical_potential, ion_density_ratio,
)

QE = 1.602176634e-19
ME = 9.1093837015e-31
EPS0 = 8.8541878128e-12
SQRT_PI = math.sqrt(math.pi)
SPEED = math.sqrt(2 * QE / ME)  # m/s per sqrt(eV)
GREEN = "#009E73"
RED = "#C1272D"
LIGHT_BLUE = "#A9CFE8"
LIGHT_GREEN = "#A6DBC9"
LIGHT_ORANGE = "#F0C3A0"

STRICT = SheathSolver()
BAND = SheathSolver(search=SearchOptions(upstream_band_tolerance=0.5))


# ------------------------------------------------------------------ drawing helpers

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


def signed(value, digits=2):
    return f"{value:+.{digits}f}".replace("-", "−")


# ------------------------------------------------------------------ model helpers

def lunar(elevation_deg=60.0, drift=True, **changes):
    """Default lunar input at a solar elevation, with the normal electron drift or none."""
    return ZhaoParams(sun_elevation_deg=elevation_deg, electron_drift_mode="normal" if drift else "zero", **changes)


def solve(params, branch):
    """Zero-current root; drifting A/C roots are accepted with their upstream band."""
    return (BAND if params.u > 0 else STRICT).solve_equilibrium(params, branch=branch)


def state(params, branch, surface_potential, minimum_potential, electron_density):
    """A potential structure that is not required to be an accepted root (for residuals and rejected roots)."""
    return EquilibriumResult(inputs=params, branch=branch, surface_potential_v=float(surface_potential),
                             minimum_potential_v=float(minimum_potential),
                             ambient_electron_density_m3=float(electron_density), residual_norm=0.0,
                             diagnostics=SearchDiagnostics())


def integral(function, lower, upper, order=200):
    """Gauss-Legendre quadrature after a sin^2 map, which removes square-root end-point behaviour."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = 0.5 * (nodes + 1)
    x = lower + (upper - lower) * np.sin(0.5 * np.pi * t) ** 2
    return float(np.sum(0.5 * weights * function(x) * (upper - lower) * 0.5 * np.pi * np.sin(np.pi * t)))


def field_squared(result, potential, side="upper", from_upstream=False, order=200):
    """E^2 [V^2/m^2] at each potential from d(E^2)/dphi = -2 rho/eps0.

    A is integrated from the minimum (E = 0 there); B and C, and A with ``from_upstream``, from 0 V (E = 0 there).
    """
    def charge(phi):
        return result.density(phi, side=side).charge_c_m3

    values = []
    for phi in np.atleast_1d(np.asarray(potential, dtype=float)):
        if result.branch == "A" and not from_upstream:
            values.append(-2 / EPS0 * integral(charge, result.minimum_potential_v, phi, order))
        else:
            values.append(2 / EPS0 * integral(charge, phi, 0.0, order))
    return np.array(values)


UPPER_SHARE = 0.4  # part of an unfolded potential axis given to the upstream side of an A root


def unfolded(result, count=240):
    """Potentials of an A root in the order boundary -> minimum -> upstream.

    Returns a path coordinate and the potentials of the two sides. The boundary side (phi_H to phi_m) fills
    [-(1 - UPPER_SHARE), 0] and the upstream side (phi_m to 0 V) fills [0, UPPER_SHARE], so the two sides have
    different potential scales. Samples cluster at the minimum, where the trapped densities start as a square root.
    """
    t = np.linspace(0.0, 1.0, count) ** 2
    lower = result.minimum_potential_v + (result.surface_potential_v - result.minimum_potential_v) * t
    upper = result.minimum_potential_v * (1.0 - t)
    return -(1 - UPPER_SHARE) * t, lower, UPPER_SHARE * t, upper


def unfolded_axis(axis, result, lower_ticks=(), upper_ticks=()):
    """Label the path coordinate of ``unfolded`` with the potential itself."""
    surface, minimum = result.surface_potential_v, result.minimum_potential_v
    # Ticks that would touch the label of the minimum are left out.
    lower_ticks = [value for value in lower_ticks if (value - minimum) / (surface - minimum) > 0.12]
    places = [-(1 - UPPER_SHARE)] + [-(1 - UPPER_SHARE) * (value - minimum) / (surface - minimum) for value in lower_ticks]
    labels = [signed(surface)] + [f"{value:+g}".replace("-", "−").replace("+0", "0") for value in lower_ticks]
    places += [0.0] + [UPPER_SHARE * (value - minimum) / -minimum for value in upper_ticks] + [UPPER_SHARE]
    labels += [signed(minimum)] + [f"{value:+g}".replace("-", "−") for value in upper_ticks] + ["0"]
    axis.set_xticks(places, labels)
    axis.set_xlim(-(1 - UPPER_SHARE), UPPER_SHARE)
    axis.axvline(0.0, color=MUTED, lw=0.8, ls=":")
    axis.set_xlabel(r"電位 $\phi$ [V]　境界 → 極小 → 上流（極小の左右で縮尺が違う）")


def below(axis, handles, offset=-0.2, **options):
    """Legend under an axis, clear of the curves."""
    axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, offset), frameon=False, fontsize=10,
                labelcolor=INK, borderaxespad=0.0, **options)


def power(value, digits=1):
    """Mathtext for a number in scientific notation."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"${mantissa.replace('-', '−')}\\times10^{{{int(exponent)}}}$"


def electron_vdf(w, psi, psi_min, u, reflected, form="orbit"):
    """Background electron distribution g v_th / N_e over w = v_z / v_th (+ away from the boundary).

    Returns the free part (moving to the boundary faster than the local cutoff) and the reflected part.
    """
    cutoff = math.sqrt(max(psi - psi_min, 0.0))
    if form == "orbit":
        upstream = w**2 - psi
        value = np.where(upstream >= 0.0, np.exp(-(np.sqrt(np.maximum(upstream, 0.0)) - u) ** 2), 0.0) / SQRT_PI
    else:
        value = np.exp(psi - (np.abs(w) - u) ** 2) / SQRT_PI
    free = np.where(w <= -cutoff, value, 0.0)
    trapped = np.where((np.abs(w) < cutoff) & reflected, value, 0.0)
    return free, trapped


def zero_current_density(params, surface_potential, minimum_potential):
    """N_e [m^-3] that makes J = 0 for a Maxwellian source, from the flux formulas of closures.md."""
    b = math.sqrt(max(-minimum_potential, 0.0) / params.electron_temperature_ev)
    inward = params.v_swe_th_mps / (2 * SQRT_PI) * (math.exp(-(b - params.u) ** 2)
                                                   + SQRT_PI * params.u * erfc(b - params.u))
    escape = (params.emission_density_m3 * params.v_emission_th_mps / (2 * SQRT_PI)
              * math.exp(-(surface_potential - minimum_potential) / params.emission_temperature_ev))
    return (params.ion_density_m3 * params.ion_entry_speed_mps + escape) / inward


def neutrality_residual(params, branch, surface_potential, minimum_potential, electron_density):
    """Upstream quasi-neutrality (n_e,total(0) - n_i) / n_i for a Maxwellian source."""
    u = params.u
    b = math.sqrt(max(-minimum_potential, 0.0) / params.electron_temperature_ev)
    share = 0.5 * (1 + erf(u)) if branch == "B" else 0.5 * erfc(b - u) + erf(b - u) + erf(u)
    emitted = (0.5 * params.emission_density_m3 * math.exp(-surface_potential / params.emission_temperature_ev)
               * erfc(math.sqrt(max(-minimum_potential, 0.0) / params.emission_temperature_ev)))
    return (electron_density * share + emitted) / params.ion_density_m3 - 1.0


def scalar_residual(params, surface_potential):
    """B (phi_H > 0) or C (phi_H < 0): upstream neutrality after N_e is eliminated with J = 0."""
    branch, minimum = ("B", 0.0) if surface_potential > 0 else ("C", surface_potential)
    density = zero_current_density(params, surface_potential, minimum)
    return neutrality_residual(params, branch, surface_potential, minimum, density), density


def upstream_coefficient(params, surface_potential, electron_density):
    """Type B: rho / e -> C sqrt(phi) next to upstream [m^-3 V^-1/2]; admissible roots have C <= 0."""
    return (electron_density * math.exp(-params.u**2) / math.sqrt(math.pi * params.electron_temperature_ev)
            - params.emission_density_m3 * math.exp(-surface_potential / params.emission_temperature_ev)
            / math.sqrt(math.pi * params.emission_temperature_ev))


def binned_densities(edges, flux, surface_potential, minimum_potential, potential):
    """Free and captured densities [m^-3] of a binned source (constant dGamma/dK inside each bin)."""
    q, barrier = surface_potential - potential, surface_potential - minimum_potential
    free = captured = 0.0
    for lower, upper, bin_flux in zip(edges[:-1], edges[1:], flux):
        g = bin_flux / (upper - lower)
        start = max(lower, barrier, q)
        if upper > start:
            free += 2 * g / SPEED * (math.sqrt(upper - q) - math.sqrt(start - q))
        start, stop = max(lower, q), min(upper, barrier)
        if stop > start:
            captured += 4 * g / SPEED * (math.sqrt(stop - q) - math.sqrt(start - q))
    return free, captured


# ------------------------------------------------------------------ figures

def populations(output):
    """index.md: potential and the five population densities of the default A root without drift."""
    profile = STRICT.solve_profile(lunar(drift=False), branch="A")
    root = profile.equilibrium
    z, turning = profile.z_m, profile.turning_height_m
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.135, wspace=0.22)
    heading(fig, "Type A の電位と 5 つの粒子集団の密度（月面の既定、太陽高度 60°、無ドリフト）", y=0.925)

    left.plot(z, profile.potential_v, color=INK, lw=2.2)
    left.axhline(0, color=MUTED, lw=0.8)
    left.plot([turning, turning], [-0.7, root.minimum_potential_v], color=MUTED, lw=0.8, ls=":")
    left.plot([0, turning], [root.surface_potential_v, root.minimum_potential_v], "o", color=INK, ms=6, mec="white",
              clip_on=False, zorder=5)
    left.annotate(f"境界 $\\phi_H$ = {signed(root.surface_potential_v)} V", (0, root.surface_potential_v),
                  xytext=(9, -3), textcoords="offset points", color=INK, size=11, va="center")
    left.annotate(f"極小 $\\phi_m$ = {signed(root.minimum_potential_v)} V\n高さ $z_m$ = {turning:.1f} m",
                  (turning, root.minimum_potential_v), xytext=(10, 22), textcoords="offset points", color=INK, size=11)
    left.text(59, 0.14, r"上流 $\phi \to 0$、$E \to 0$", ha="right", color=MUTED, size=10.5)
    left.set(xlim=(0, 60), ylim=(-0.7, 4.2), xlabel="高さ $z$ [m]", ylabel=r"電位 $\phi$ [V]")
    panel_title(left, "電位")

    density = profile.density
    curves = (
        ("イオン", density.ion_m3, ORANGE, "-", (27, 10.8)),
        ("背景電子・自由（境界へ入る）", density.electron_free_m3, BLUE, "-", (27, 5.75)),
        ("背景電子・反射", density.electron_reflected_m3, BLUE, "--", (33, 0.95)),
        ("放出電子・自由（上流へ脱出）", density.emitted_free_m3, GREEN, "-", (27, 2.3)),
        ("放出電子・捕捉（境界へ戻る）", density.emitted_captured_m3, GREEN, "--", (2.6, 30)),
    )
    for label, values, color, line, place in curves:
        shown = np.where(values > 0, values, np.nan) / 1e6
        right.plot(z, shown, color=color, ls=line, lw=2.0)
        right.text(*place, label, color=color, size=10.5, va="center")
    right.axvline(turning, color=MUTED, lw=0.8, ls=":")
    right.text(turning + 0.7, 68, f"極小（$z_m$ = {turning:.1f} m）", color=MUTED, size=10, va="center")
    right.set(xlim=(0, 60), ylim=(0.2, 100), yscale="log", xlabel="高さ $z$ [m]", ylabel=r"密度 [cm$^{-3}$]")
    panel_title(right, f"密度（$N_e$ = {root.ambient_electron_density_m3 / 1e6:.2f} cm$^{{-3}}$）")
    for axis in (left, right):
        style(axis)
    save(fig, output, "model_zhao_populations")
    plt.close(fig)


def electron_vdf_figure(output):
    """background-electrons.md: normal velocity distribution at the boundary, the minimum and upstream."""
    params = lunar()
    root = solve(params, "A")
    te, u = params.electron_temperature_ev, params.u
    psi_min = root.minimum_potential_v / te
    places = (
        ("境界", root.surface_potential_v, "lower", False),
        ("極小", root.minimum_potential_v, "upper", False),
        ("上流", 0.0, "upper", True),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.1), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.30, wspace=0.07)
    heading(fig, "背景電子の法線速度分布（月面の既定、太陽高度 60°、$u$ = %.3f の Type A）" % u, y=0.93)
    w = np.linspace(-2.6, 2.6, 2081)
    for axis, (name, potential, side, reflected) in zip(axes, places):
        psi = potential / te
        cutoff = math.sqrt(max(psi - psi_min, 0.0))
        free, trapped = electron_vdf(w, psi, psi_min, u, reflected)
        axis.fill_between(w, free, color=BLUE, alpha=0.85, lw=0)
        axis.fill_between(w, trapped, color=LIGHT_BLUE, lw=0)
        axis.plot(w, np.where(trapped > 0, trapped, np.nan), color=BLUE, lw=1.0)
        separable = sum(electron_vdf(w, psi, psi_min, u, reflected, form="separable"))
        axis.plot(w, np.where(separable > 0, separable, np.nan), color=RED, lw=1.5, ls="--")
        axis.axvline(0, color=MUTED, lw=0.8)
        for edge in {-cutoff, cutoff if reflected else -cutoff}:
            axis.axvline(edge, color=MUTED, lw=0.8, ls=":")
        local = root.density(potential, side=side)
        note = f"自由 {float(local.electron_free_m3) / 1e6:.2f} cm$^{{-3}}$"
        if reflected:
            note += f"\n反射 {float(local.electron_reflected_m3) / 1e6:.2f} cm$^{{-3}}$"
        axis.text(0.97, 0.96, note, transform=axis.transAxes, ha="right", va="top", size=10.5, color=INK)
        axis.text(0.03, 0.96, f"切れ目 $s$ = {cutoff:.3f}", transform=axis.transAxes, va="top", size=10.5,
                  color=MUTED)
        axis.set(xlim=(-2.6, 2.6), ylim=(0, 0.69), xlabel=r"$v_z / v_{\mathrm{th}}$（＋ は上流向き）")
        panel_title(axis, f"{name}　$\\phi$ = {signed(potential)} V".replace("+0.00", "0"))
        style(axis)
    axes[0].set_ylabel(r"$g\,v_{\mathrm{th}} / N_e$")
    handles = [
        Patch(color=BLUE, alpha=0.85, label="自由（境界へ入る）：上流の分布をエネルギー保存で運んだ形"),
        Patch(facecolor=LIGHT_BLUE, edgecolor=BLUE, label="反射（極小で折り返す。極小より上流側だけ）"),
        Line2D([], [], color=RED, ls="--", lw=1.5, label="分離形（Zhao et al. 2021 の式 (5)）を同じ電位で評価"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.0), frameon=False, fontsize=10.5,
               labelcolor=INK)
    fig.text(0.975, 0.03, f"$N_e$ = {root.ambient_electron_density_m3 / 1e6:.2f} cm$^{{-3}}$、"
             f"$v_{{\\mathrm{{th}}}}$ = {params.v_swe_th_mps / 1e3:.0f} km/s", ha="right", size=10.5, color=MUTED)
    save(fig, output, "model_zhao_electron_vdf")
    plt.close(fig)


def electron_density_figure(output):
    """background-electrons.md: free and reflected densities along the potential of the A roots."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.25, wspace=0.07)
    heading(fig, "電位に沿った背景電子の密度（月面の既定、太陽高度 60° の Type A）", y=0.925)
    for axis, drift in zip(axes, (False, True)):
        params = lunar(drift=drift)
        root = solve(params, "A")
        scale = root.ambient_electron_density_m3
        x_lower, lower, x_upper, upper = unfolded(root)
        near = root.density(lower, side="lower")
        far = root.density(upper, side="upper")
        axis.plot(x_lower, near.electron_free_m3 / scale, color=BLUE, lw=2.2)
        axis.plot(x_upper, far.electron_free_m3 / scale, color=BLUE, lw=2.2)
        axis.plot(x_upper, far.electron_reflected_m3 / scale, color=BLUE, lw=2.0, ls="--")
        axis.plot(x_upper, (far.electron_free_m3 + far.electron_reflected_m3) / scale, color=INK, lw=1.4)
        if drift:
            other = state(lunar(electron_distribution="separable"), "A", root.surface_potential_v,
                          root.minimum_potential_v, scale)
            near, far = other.density(lower, side="lower"), other.density(upper, side="upper")
            axis.plot(x_lower, near.electron_free_m3 / scale, color=RED, lw=1.4, ls=":")
            axis.plot(x_upper, far.electron_free_m3 / scale, color=RED, lw=1.4, ls=":")
            axis.plot(x_upper, far.electron_reflected_m3 / scale, color=RED, lw=1.4, ls=":")
        unfolded_axis(axis, root, (2.0, 1.0, 0.0))
        axis.set(ylim=(0, 0.85))
        axis.text(0.02, 0.05, "境界側（自由だけ）", transform=axis.transAxes, color=MUTED, size=10.5)
        axis.text(0.985, 0.05, "上流側", transform=axis.transAxes, color=MUTED, size=10.5, ha="right")
        title = f"ドリフトあり（$u$ = {params.u:.3f}）" if drift else "無ドリフト（$u$ = 0）"
        panel_title(axis, f"{title}　$N_e$ = {scale / 1e6:.2f} cm$^{{-3}}$")
        style(axis)
    axes[0].set_ylabel(r"密度 / $N_e$")
    handles = [
        Line2D([], [], color=BLUE, lw=2.2, label="自由（境界へ入る）"),
        Line2D([], [], color=BLUE, lw=2.0, ls="--", label="反射"),
        Line2D([], [], color=INK, lw=1.4, label="自由 ＋ 反射"),
        Line2D([], [], color=RED, lw=1.4, ls=":", label="分離形を同じ電位構造で評価（自由、反射）"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.0), frameon=False, fontsize=10.5,
               labelcolor=INK, ncols=4, columnspacing=1.6)
    save(fig, output, "model_zhao_electron_density")
    plt.close(fig)


def ions(output):
    """ions.md: density ratio of the fluid ions, the critical potential, and the size of the change on the Moon."""
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(11.8, 5.2))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.79, bottom=0.265, wspace=0.30)
    heading(fig, "流体イオンの密度比 $r = n_i / n_{i\\infty}$ と臨界電位", y=0.93)

    cases = ((0.0, INK, "冷たい極限 $\\alpha_i$ = 0"), (0.2, ORANGE, "$\\alpha_i / 2K_i$ = 0.2"),
             (0.5, RED, "$\\alpha_i / 2K_i$ = 0.5"))
    handles = []
    for ratio, color, label in cases:
        pressure = 2 * ratio  # alpha_i in units of K_i = 1
        critical = ion_critical_potential(1.0, pressure)
        potential = np.concatenate((np.linspace(-1.0, 0.0, 120), critical * (1 - np.linspace(1, 0, 200) ** 2)))
        if pressure == 0:
            potential = potential[potential < 0.985]
        left.plot(potential, ion_density_ratio(potential, 1.0, pressure), color=color, lw=2.2)
        handles.append(Line2D([], [], color=color, lw=2.2, label=label))
        if pressure > 0:
            sonic = math.sqrt(1 / ratio)
            other = np.linspace(sonic, 4.2, 200)  # the root that does not connect to r = 1 at 0 V
            left.plot(-(1 / other**2 - 1) - pressure * np.log(other), other, color=color, lw=1.3, ls="--")
            left.plot(critical, sonic, "o", color=color, ms=6, mec="white")
    handles.append(Line2D([], [], color=MUTED, lw=1.3, ls="--", label="採らない解（亜音速側）"))
    handles.append(Line2D([], [], color=MUTED, marker="o", ms=6, mec="white", ls="",
                          label=r"音速点（$r = r_s$、$\phi = \phi_{\mathrm{crit}}$）"))
    left.axvline(0, color=MUTED, lw=0.8)
    left.set(xlim=(-1, 1.02), ylim=(0.6, 4.2), xlabel=r"$\phi / K_i$", ylabel="$r$")
    below(left, handles, offset=-0.19, ncols=2, columnspacing=1.2, handlelength=1.6)
    panel_title(left, r"$r(\phi)$：上流の $r$ = 1 につながる解")

    x = np.linspace(1e-4, 1.0, 400)
    middle.plot(x, 1 - x + x * np.log(x), color=INK, lw=2.2)
    params = lunar()
    entry = 0.5 * params.ion_mass_kg * params.ion_entry_speed_mps**2 / QE
    marks = (("冷たいイオン（既定）", 0.0, INK, (12, 2)), ("$T_i$ = 10 eV、係数 3", 30.0, ORANGE, (14, -14)),
             ("$T_i$ = 100 eV、係数 3", 300.0, RED, (12, 4)))
    for label, pressure, color, offset in marks:
        critical = ion_critical_potential(entry, pressure)
        middle.plot(pressure / (2 * entry), critical / entry, "o", color=color, ms=7, mec="white", clip_on=False,
                    zorder=5)
        middle.annotate(f"{label}　$\\phi_{{\\mathrm{{crit}}}}$ = {critical:.0f} V", (pressure / (2 * entry), critical / entry),
                        xytext=offset, textcoords="offset points", color=color, size=10, va="center")
    middle.set(xlim=(0, 1), ylim=(0, 1.05), xlabel=r"$\alpha_i / 2K_i$（1 で流入が音速）",
               ylabel=r"$\phi_{\mathrm{crit}} / K_i$")
    middle.text(0.97, 0.36, f"印は月面の既定の流入\n（太陽高度 60°、$K_i$ = {entry:.0f} eV）", ha="right", va="top",
                color=MUTED, size=10)
    panel_title(middle, "臨界電位")

    potential = np.linspace(-15.0, 5.0, 201)
    handles = []
    for elevation, color in ((90.0, INK), (60.0, ORANGE), (20.0, RED), (10.0, BLUE)):
        params = lunar(elevation)
        entry = 0.5 * params.ion_mass_kg * params.ion_entry_speed_mps**2 / QE
        pressure = params.ion_pressure_factor * params.ion_temperature_ev
        right.plot(potential, 100 * (ion_density_ratio(potential, entry, pressure) - 1), color=color, lw=2.0)
        handles.append(Line2D([], [], color=color, lw=2.0, label=f"{elevation:.0f}°　$K_i$ = {entry:.0f} eV"))
    right.axhline(0, color=MUTED, lw=0.8)
    right.axvline(0, color=MUTED, lw=0.8)
    right.set(xlim=(-15, 5), xlabel=r"電位 $\phi$ [V]", ylabel=r"$r - 1$ [%]")
    below(right, handles, offset=-0.19, ncols=2, columnspacing=1.2, handlelength=1.6, title="太陽高度（冷たいイオン）",
          title_fontsize=10, alignment="left")
    panel_title(right, "月面の既定での密度の変化")
    for axis in (left, middle, right):
        style(axis)
    save(fig, output, "model_zhao_ions")
    plt.close(fig)


def emission(output):
    """emission.md: the emitted flux split by the barrier, and the densities along the potential."""
    params = lunar(drift=False)
    root = solve(params, "A")
    temperature = params.emission_temperature_ev
    outward = params.emission_density_m3 * params.v_emission_th_mps / (2 * SQRT_PI)
    barrier = root.surface_potential_v - root.minimum_potential_v
    edges = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 5.5, 9.0, 20.0])
    bin_flux = outward * (np.exp(-edges[:-1] / temperature) - np.exp(-edges[1:] / temperature))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.1))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.79, bottom=0.26, wspace=0.22)
    heading(fig, "放出電子の流束の分かれ方と電位に沿った密度（月面の既定、太陽高度 60°、無ドリフト）", y=0.93)
    fig.texts[-1].set_size(17)

    energy = np.linspace(0, 12, 601)
    g = outward / temperature * np.exp(-energy / temperature)
    left.fill_between(energy, g / 1e12, where=energy <= barrier, color=LIGHT_GREEN, lw=0)
    left.fill_between(energy, g / 1e12, where=energy >= barrier, color=GREEN, alpha=0.85, lw=0)
    left.plot(energy, g / 1e12, color=GREEN, lw=1.6)
    left.stairs(bin_flux / np.diff(edges) / 1e12, edges, color=INK, lw=1.3, ls="--")
    left.axvline(barrier, color=MUTED, lw=1.0, ls=":")
    escape = outward * math.exp(-barrier / temperature)
    left.text(barrier + 0.2, 4.3, f"障壁 $B = \\phi_H - \\phi_m$ = {barrier:.2f} V", color=INK, size=10.5)
    left.text(1.05, 1.0, f"境界へ戻る\n{(outward - escape) / 1e12:.2f}", ha="center", color=INK, size=10.5)
    left.annotate(f"上流へ脱出 {escape / 1e12:.2f}（{100 * escape / outward:.1f}%）", (5.4, 0.25), xytext=(5.6, 2.1),
                  color=INK, size=10.5, arrowprops={"arrowstyle": "-", "color": MUTED})
    left.text(11.8, 5.6, f"全放出 $\\Gamma_{{\\mathrm{{out}}}}$ = {outward / 1e12:.2f}\n"
              r"（単位 10$^{12}$ m$^{-2}$ s$^{-1}$）", ha="right", color=MUTED, size=10.5)
    left.set(xlim=(0, 12), ylim=(0, 6.6), xlabel="放出時の法線エネルギー $K$ [eV]",
             ylabel=r"$g(K)$ [10$^{12}$ m$^{-2}$ s$^{-1}$ eV$^{-1}$]")
    panel_title(left, r"微分数流束 $g(K) = \mathrm{d}\Gamma / \mathrm{d}K$")

    x_lower, lower, x_upper, upper = unfolded(root)
    near, far = root.density(lower, side="lower"), root.density(upper, side="upper")
    right.plot(x_lower, near.emitted_captured_m3 / 1e6, color=GREEN, lw=2.0, ls="--")
    right.plot(x_lower, near.emitted_free_m3 / 1e6, color=GREEN, lw=2.2)
    right.plot(x_upper, far.emitted_free_m3 / 1e6, color=GREEN, lw=2.2)
    for x, potential in ((x_lower, lower), (x_upper, upper)):
        binned = np.array([binned_densities(edges, bin_flux, root.surface_potential_v, root.minimum_potential_v, value)
                           for value in potential])
        right.plot(x, binned[:, 0] / 1e6, color=INK, lw=1.2, ls="--")
        if potential is lower:
            right.plot(x, np.where(binned[:, 1] > 0, binned[:, 1], np.nan) / 1e6, color=INK, lw=1.2, ls="--")
    unfolded_axis(right, root, (3.0, 2.0, 1.0, 0.0))
    wall = root.density(root.surface_potential_v, side="lower")
    right.text(0.035, 0.52, f"捕捉（往復）\n境界 {float(wall.emitted_captured_m3) / 1e6:.1f} cm$^{{-3}}$",
               transform=right.transAxes, color=GREEN, size=10.5, va="top")
    right.text(0.035, 0.04, f"自由（脱出）\n境界 {float(wall.emitted_free_m3) / 1e6:.2f}、極小 "
               f"{float(near.emitted_free_m3[0]) / 1e6:.2f}、上流 {float(far.emitted_free_m3[-1]) / 1e6:.2f} cm$^{{-3}}$",
               transform=right.transAxes, color=GREEN, size=10.5)
    right.set(ylim=(0.4, 90), yscale="log", ylabel=r"密度 [cm$^{-3}$]")
    panel_title(right, f"密度（$N_{{\\mathrm{{em}}}}$ = {params.emission_density_m3 / 1e6:.1f} cm$^{{-3}}$）")
    for axis in (left, right):
        style(axis)
    handles = [
        Patch(color=LIGHT_GREEN, label="$K < B$：極小の手前で折り返し、境界へ戻る"),
        Patch(color=GREEN, alpha=0.85, label="$K \\geq B$：極小を越えて上流へ脱出する"),
        Line2D([], [], color=GREEN, lw=2.2, label="Maxwell 放出源（2.2 eV）の密度：実線が自由、破線が捕捉"),
        Line2D([], [], color=INK, lw=1.2, ls="--", label="同じ流束を 8 個のビンに分けたビン放出源（ビン内で $g$ が一定）"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.0), frameon=False, fontsize=10.5,
               labelcolor=INK, ncols=2, columnspacing=2.0)
    save(fig, output, "model_zhao_emission")
    plt.close(fig)


def charge_field(output):
    """potential-types.md: charge density and E^2 along the potential for A (two sides), B and C."""
    type_a = solve(lunar(60.0, drift=False), "A")
    type_b = solve(lunar(60.0, drift=False), "B")
    type_c = solve(lunar(10.0, drift=False), "C")
    t = np.linspace(0.0, 1.0, 240) ** 2
    columns = (
        ("Type A 境界側（60°）", type_a, "lower",
         type_a.minimum_potential_v + (type_a.surface_potential_v - type_a.minimum_potential_v) * (1 - t)),
        ("Type A 上流側（60°）", type_a, "upper", type_a.minimum_potential_v * (1 - t)),
        ("Type B（60°）", type_b, "upper", type_b.surface_potential_v * (1 - t)),
        ("Type C（10°）", type_c, "upper", type_c.surface_potential_v * (1 - t)),
    )
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.4), sharex="col")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.10, wspace=0.36, hspace=0.14)
    heading(fig, "電位に沿った電荷密度と $E^2$（月面の既定、無ドリフト）", y=0.94)
    for (title, root, side, potential), top, bottom in zip(columns, axes[0], axes[1]):
        charge = root.density(potential, side=side).charge_c_m3 / QE / 1e6
        squared = field_squared(root, potential, side)
        top.fill_between(potential, charge, where=charge >= 0, color=LIGHT_ORANGE, lw=0, interpolate=True)
        top.fill_between(potential, charge, where=charge <= 0, color=LIGHT_BLUE, lw=0, interpolate=True)
        top.plot(potential, charge, color=INK, lw=1.8)
        bottom.plot(potential, squared, color=INK, lw=2.0)
        top.axhline(0, color=MUTED, lw=0.8)
        bottom.axhline(0, color=MUTED, lw=0.8)
        top.set_xlim(potential[0], potential[-1])
        ends = [potential[0], potential[-1]]
        top.set_xticks(ends + [value for value in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
                               if min(ends) + 0.45 < value < max(ends) - 0.45],
                       [signed(value).replace("+0.00", "0").replace("−0.00", "0") for value in ends]
                       + [f"{value:+g}".replace("-", "−") for value in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
                          if min(ends) + 0.45 < value < max(ends) - 0.45])
        left_name = "極小" if side == "upper" and root.branch == "A" else "境界"
        right_name = "極小" if side == "lower" else "上流"
        bottom.set_xlabel(f"電位 $\\phi$ [V]（{left_name} → {right_name}）")
        if side == "lower" or root.branch != "A":
            sign = "−" if root.branch == "C" else "+"
            bottom.text(0.96, 0.92, f"境界 $E_H$ =\n{sign}{math.sqrt(squared[0]):.3f} V/m", transform=bottom.transAxes,
                        ha="right", va="top", color=INK, size=10)
        else:
            bottom.text(0.96, 0.92, f"最大 $|E|$ =\n{1e3 * math.sqrt(squared.max()):.1f} mV/m", transform=bottom.transAxes,
                        ha="right", va="top", color=INK, size=10)
            bottom.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
            bottom.yaxis.get_offset_text().set(color=MUTED, size=10)
        panel_title(top, title)
        style(top)
        style(bottom)
    axes[0, 0].set_ylabel(r"電荷密度 $\rho / e$ [cm$^{-3}$]")
    axes[1, 0].set_ylabel(r"$E^2$ [V$^2$/m$^2$]")
    handles = [Patch(color=LIGHT_ORANGE, label=r"正の空間電荷：$\phi$ が上がる向きに $E^2$ が減る"),
               Patch(color=LIGHT_BLUE, label=r"負の空間電荷：$\phi$ が上がる向きに $E^2$ が増える")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.915), frameon=False, fontsize=10.5,
               labelcolor=INK, ncols=2, columnspacing=2.0)
    save(fig, output, "model_zhao_charge_field")
    plt.close(fig)


def closures(output):
    """closures.md: the residuals whose zeros are the roots (one equation for B/C, two for A)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.135, wspace=0.24)
    heading(fig, "閉じ方の残差と根（月面の既定、無ドリフト。$N_e$ は零電流で消去）", y=0.925)

    potential = np.concatenate((np.linspace(-16, -0.01, 400), np.linspace(0.01, 10.0, 400)))
    labels = {(60.0, "B"): (10, 12, "left"), (20.0, "B"): (-8, 14, "right"), (10.0, "C"): (-6, -20, "right")}
    for elevation, color in ((60.0, ORANGE), (20.0, RED), (10.0, BLUE)):
        params = lunar(elevation, drift=False)
        left.plot(potential, [scalar_residual(params, value)[0] for value in potential], color=color, lw=2.0)
        for lower, upper, branch in ((-16.0, -1e-6, "C"), (1e-6, 12.0, "B")):
            if scalar_residual(params, lower)[0] * scalar_residual(params, upper)[0] < 0:
                found = brentq(lambda value: scalar_residual(params, value)[0], lower, upper, xtol=1e-12)
                left.plot(found, 0, "o", color=color, ms=7, mec="white", zorder=5)
                dx, dy, align = labels[elevation, branch]
                left.annotate(f"{elevation:.0f}°：{branch}  {signed(found)} V", (found, 0), xytext=(dx, dy),
                              textcoords="offset points", ha=align, color=color, size=10.5)
    left.axhline(0, color=INK, lw=0.9)
    left.axvline(0, color=MUTED, lw=0.8, ls=":")
    left.text(-15.6, -0.36, r"C（$\phi_H < 0$）", color=MUTED, size=10.5)
    left.text(-0.4, -0.36, r"B（$\phi_H > 0$）→", color=MUTED, size=10.5, ha="right")
    left.set(xlim=(-16, 10), ylim=(-0.4, 0.42), xlabel=r"境界電位 $\phi_H$ [V]",
             ylabel=r"上流準中性の残差 $n_{e,\mathrm{total}}(0)/n_{i\infty} - 1$")
    panel_title(left, "B / C：未知数 1 個、方程式 1 本")

    params = lunar(60.0, drift=False)
    surface = np.linspace(2.0, 5.5, 57)
    minimum = np.linspace(-1.0, -0.005, 45)
    neutral = np.empty((minimum.size, surface.size))
    connection = np.empty_like(neutral)
    scale = QE * params.density_scale_m3 * params.emission_temperature_ev / EPS0  # E_s^2 = (V_s / lambda_s)^2
    for i, low in enumerate(minimum):
        for j, high in enumerate(surface):
            density = zero_current_density(params, high, low)
            neutral[i, j] = neutrality_residual(params, "A", high, low, density)
            connection[i, j] = field_squared(state(params, "A", high, low, density), 0.0, order=80)[0] / scale
    right.contourf(surface, minimum, connection, levels=[-10, 0, 10], colors=[LIGHT_BLUE, LIGHT_ORANGE], alpha=0.55)
    right.contour(surface, minimum, neutral, levels=[0], colors=[INK], linewidths=2.0)
    right.contour(surface, minimum, connection, levels=[0], colors=[RED], linewidths=2.0)
    root = solve(params, "A")
    right.plot(root.surface_potential_v, root.minimum_potential_v, "o", color=INK, ms=8, mec="white", zorder=5)
    right.annotate(f"根 $\\phi_H$ = {signed(root.surface_potential_v)} V\n　 $\\phi_m$ = {signed(root.minimum_potential_v)} V",
                   (root.surface_potential_v, root.minimum_potential_v), xytext=(16, -4), textcoords="offset points",
                   color=INK, size=10.5, va="center")
    right.text(2.08, -0.07, "$E^2(0) > 0$：0 V に着いても電場が残る", color=ORANGE, size=10.5, va="top")
    right.text(5.42, -0.93, "$E^2(0) < 0$：0 V に着く前に $E^2$ が負になる", color=BLUE, size=10.5, ha="right")
    right.set(xlim=(2.0, 5.5), ylim=(-1.0, 0.0), xlabel=r"境界電位 $\phi_H$ [V]", ylabel=r"極小電位 $\phi_m$ [V]")
    right.legend(handles=[Line2D([], [], color=INK, lw=2.0, label="上流準中性の残差 = 0"),
                          Line2D([], [], color=RED, lw=2.0, label="A の接続条件 $E^2(0)$ = 0")],
                 frameon=False, fontsize=10.5, labelcolor=INK, loc="center left", bbox_to_anchor=(0.0, 0.42))
    panel_title(right, "A（太陽高度 60°）：未知数 2 個、方程式 2 本")
    for axis in (left, right):
        style(axis)
    save(fig, output, "model_zhao_closures")
    plt.close(fig)


def admissibility(output):
    """admissibility.md: E^2 along the potential for accepted roots and for states that are rejected."""
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(11.8, 5.3))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.79, bottom=0.30, wspace=0.31)
    heading(fig, "受理する根と棄却する状態の $E^2(\\phi)$（月面の既定、太陽高度 60°）", y=0.93)

    potential = np.concatenate((np.geomspace(1e-4, 0.05, 30), np.linspace(0.05, 1.2, 140)[1:]))
    handles = []
    for temperature, color, accepted in ((12.0, INK, True), (5.0, RED, False)):
        params = lunar(drift=False, electron_temperature_ev=temperature)
        found = brentq(lambda value: scalar_residual(params, value)[0], 1.0, 12.0, xtol=1e-13)
        density = scalar_residual(params, found)[1]
        coefficient = upstream_coefficient(params, found, density)
        left.plot(potential, 1e3 * field_squared(state(params, "B", found, 0.0, density), potential), color=color, lw=2.0)
        handles.append(Line2D([], [], color=color, lw=2.0, label=(
            f"$T_e$ = {temperature:.0f} eV、$\\phi_H$ = {signed(found)} V：$C$ = {signed(coefficient / 1e6)} で"
            f"{'受理' if accepted else '棄却'}")))
    left.axhline(0, color=MUTED, lw=0.8)
    left.set(xlim=(0, 1.2), ylim=(-2.5, 14), xlabel=r"電位 $\phi$ [V]（0 が上流）",
             ylabel=r"$E^2$ [10$^{-3}$ V$^2$/m$^2$]")
    below(left, handles, title=r"$C$ の単位は cm$^{-3}$ V$^{-1/2}$", title_fontsize=9.5, alignment="left")
    panel_title(left, "Type B の上流漸近（無ドリフト）")

    params = lunar(drift=False)
    root = solve(params, "A")
    scale = QE * params.density_scale_m3 * params.emission_temperature_ev / EPS0
    upper = root.minimum_potential_v * (1 - np.linspace(0, 1, 160) ** 2)
    handles = []
    for shift, color in ((0.0, INK), (-0.02, ORANGE), (+0.02, BLUE)):
        surface = root.surface_potential_v + shift
        item = state(params, "A", surface, root.minimum_potential_v,
                     zero_current_density(params, surface, root.minimum_potential_v)) if shift else root
        values = field_squared(item, upper)
        middle.plot(upper, 1e4 * values, color=color, lw=2.0)
        middle.plot(0, 1e4 * values[-1], "o", color=color, ms=6, mec="white", zorder=5, clip_on=False)
        if shift:
            label = f"$\\phi_H$ を {signed(shift)} V ずらす：$E^2(0)/E_s^2$ = {power(values[-1] / scale)}"
        else:
            label = f"根（$\\phi_H$ = {signed(surface)} V）：$E^2(0)$ = 0"
        handles.append(Line2D([], [], color=color, lw=2.0, label=label))
    middle.axhline(0, color=MUTED, lw=0.8)
    middle.set(xlim=(root.minimum_potential_v, 0.0), ylim=(-7, 9), xlabel=r"電位 $\phi$ [V]（極小 → 上流）",
               ylabel=r"$E^2$ [10$^{-4}$ V$^2$/m$^2$]")
    below(middle, handles)
    panel_title(middle, "Type A の接続（無ドリフト）")

    depth = np.concatenate((np.geomspace(1e-5, 2e-3, 30), np.linspace(2e-3, 0.13, 180)[1:]))
    handles = []
    for drift, color in ((False, INK), (True, RED)):
        item = solve(lunar(drift=drift), "A")
        values = field_squared(item, -depth, from_upstream=True)
        right.plot(1e3 * depth, 1e6 * values, color=color, lw=2.0)
        if drift:
            right.fill_between(1e3 * depth, 1e6 * values, where=values < 0, color=LIGHT_BLUE, lw=0)
            right.annotate(f"$E^2 < 0$ の帯 {1e3 * item.upstream_negative_band_v:.1f} mV", (26, -0.4), xytext=(40, -1.25),
                           color=INK, size=10, arrowprops={"arrowstyle": "-", "color": MUTED})
            label = "ドリフトあり：既定の設定では棄却"
        else:
            label = "無ドリフト：受理"
        handles.append(Line2D([], [], color=color, lw=2.0, label=label))
    right.axhline(0, color=MUTED, lw=0.8)
    right.set(xlim=(0, 130), ylim=(-1.8, 12), xlabel=r"上流からの深さ $-\phi$ [mV]",
              ylabel=r"$E^2$ [10$^{-6}$ V$^2$/m$^2$]")
    below(right, handles)
    panel_title(right, "Type A の上流のすぐ内側")
    for axis in (left, middle, right):
        style(axis)
    save(fig, output, "model_zhao_admissibility")
    plt.close(fig)


def upstream_band(output):
    """upstream-band.md: the logarithmic term of the charge density next to upstream and the band of E^2 < 0."""
    cases = (
        ("ドリフトあり・軌道に沿った写像", solve(lunar(), "A"), RED, "-"),
        ("無ドリフト", solve(lunar(drift=False), "A"), INK, "-"),
        ("ドリフトあり・分離形", STRICT.solve_equilibrium(lunar(electron_distribution="separable"), branch="A"), BLUE, "--"),
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.235, wspace=0.22)
    heading(fig, "上流のすぐ内側の電荷密度と $E^2$（月面の既定、太陽高度 60° の Type A）", y=0.925)

    h = np.geomspace(1e-7, 0.09, 240)
    for label, root, color, line in cases:
        params = root.inputs
        inside = h[h * params.electron_temperature_ev < -0.98 * root.minimum_potential_v]
        charge = root.density(-inside * params.electron_temperature_ev, side="upper").charge_c_m3 / QE
        left.plot(inside, charge / inside / 1e6, color=color, ls=line, lw=2.0)
        depth = np.concatenate((np.geomspace(1e-5, 2e-3, 30), np.linspace(2e-3, 0.11, 200)[1:]))
        right.plot(1e3 * depth, 1e6 * field_squared(root, -depth, from_upstream=True), color=color, ls=line, lw=2.0)
    drifting = cases[0][1]
    params = drifting.inputs
    log_coefficient = drifting.ambient_electron_density_m3 * params.u * math.exp(-params.u**2) / SQRT_PI
    charge = drifting.density(-h[0] * params.electron_temperature_ev, side="upper").charge_c_m3 / QE
    linear = charge / h[0] + log_coefficient * math.log(1 / h[0])
    left.plot(h, (linear - log_coefficient * np.log(1 / h)) / 1e6, color=MUTED, lw=1.1, ls=":")
    left.axhline(0, color=MUTED, lw=0.8)
    crossing = math.exp(-linear / log_coefficient)
    left.annotate(f"$\\rho$ = 0 となる深さ\n{1e3 * crossing * params.electron_temperature_ev:.1f} mV", (crossing, 0),
                  xytext=(-78, 26), textcoords="offset points", color=RED, size=10,
                  arrowprops={"arrowstyle": "-", "color": MUTED})
    left.text(1.5e-7, 1.4, f"点線：$c - A \\ln(1/h)$\n$A = N_e u e^{{-u^2}} / \\sqrt{{\\pi}}$ = {log_coefficient / 1e6:.3f} cm$^{{-3}}$\n"
              f"$c$ = {linear / 1e6:.2f} cm$^{{-3}}$", color=MUTED, size=10, va="center")
    left.set(xscale="log", xlim=(1e-7, 0.09), xlabel=r"上流からの深さ $h = -\phi / T_e$",
             ylabel=r"$\rho / (e\,h)$ [cm$^{-3}$]")
    panel_title(left, r"電荷密度を深さで割った量")

    right.axhline(0, color=MUTED, lw=0.8)
    band, deficit = drifting.upstream_negative_band_v, drifting.upstream_field_deficit_v_m
    depth = np.linspace(1e-5, band, 120)
    right.fill_between(1e3 * depth, 1e6 * field_squared(drifting, -depth, from_upstream=True), color=LIGHT_BLUE, lw=0)
    right.annotate("", (0, -1.0), (1e3 * band, -1.0), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.0})
    right.text(1e3 * band / 2, -1.2, f"帯の幅 {1e3 * band:.1f} mV", ha="center", va="top", color=INK, size=10)
    right.text(1e3 * band + 3, -0.42, f"最小 $E^2 = -({1e3 * deficit:.2f}$ mV/m$)^2$".replace("-", "−"), color=INK,
               size=10, va="center")
    right.set(xlim=(0, 110), ylim=(-2.1, 9), xlabel=r"上流からの深さ $-\phi$ [mV]",
              ylabel=r"$E^2$ [10$^{-6}$ V$^2$/m$^2$ = (mV/m)$^2$]")
    panel_title(right, r"$E^2$（上流の 0 V から積分）")
    for axis in (left, right):
        style(axis)
    handles = [Line2D([], [], color=color, ls=line, lw=2.0,
                      label=f"{label}（$\\phi_H$ = {signed(root.surface_potential_v)} V、$\\phi_m$ = "
                            f"{signed(root.minimum_potential_v)} V）") for label, root, color, line in cases]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.065, 0.0), frameon=False, fontsize=10.5,
               labelcolor=INK, ncols=2, columnspacing=2.0)
    save(fig, output, "model_zhao_upstream_band")
    plt.close(fig)


def band_elevation(output):
    """upstream-band.md: band width and field deficit of the drifting A root against solar elevation."""
    elevations = np.array([20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    band, deficit, minimum, estimate, boundary_field = [], [], [], [], []
    for elevation in elevations:
        params = lunar(elevation)
        root = solve(params, "A")
        band.append(root.upstream_negative_band_v)
        deficit.append(root.upstream_field_deficit_v_m)
        minimum.append(root.minimum_potential_v)
        boundary_field.append(math.sqrt(field_squared(root, root.surface_potential_v, "lower")[0]))
        # rho / e = h [c - A ln(1/h)] next to upstream gives E^2 < 0 for h < exp(1/2 - c/A).
        te, h = params.electron_temperature_ev, 1e-7
        log_coefficient = root.ambient_electron_density_m3 * params.u * math.exp(-params.u**2) / SQRT_PI
        linear = float(root.density(-h * te, side="upper").charge_c_m3) / QE / h + log_coefficient * math.log(1 / h)
        estimate.append(te * math.exp(0.5 - linear / log_coefficient))
    band, deficit, minimum = np.array(band), np.array(deficit), np.array(minimum)
    marked = {30.0: (30, -14, "left"), 60.0: (0, -34, "center"), 90.0: (4, -34, "right")}

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.8))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.14, wspace=0.24)
    heading(fig, "太陽高度と上流の帯（月面の既定、ドリフトありの Type A）", y=0.925)
    left.plot(elevations, 1e3 * band, "o-", color=RED, lw=2.0, ms=5, label="帯の幅（ソルバーの出力）")
    left.plot(elevations, 1e3 * np.array(estimate), color=MUTED, lw=1.3, ls="--",
              label=r"見積もり $T_e \exp(1/2 - c/A)$")
    for index, elevation in enumerate(elevations):
        if elevation in marked:
            dx, dy, align = marked[elevation]
            left.annotate(f"{1e3 * band[index]:.1f} mV\n（$|\\phi_m|$ の {100 * band[index] / abs(minimum[index]):.1f}%）",
                          (elevation, 1e3 * band[index]), xytext=(dx, dy), textcoords="offset points", ha=align,
                          color=INK, size=10)
    left.set(yscale="log", xlim=(15, 93), ylim=(1e-2, 300), xlabel="太陽高度 [°]", ylabel="帯の幅 [mV]")
    left.legend(frameon=False, fontsize=10.5, labelcolor=INK, loc="upper left")
    panel_title(left, r"$E^2 < 0$ の帯の幅")

    # At 20 degrees the deficit is as small as the residual of the connection condition, so it is not drawn.
    right.plot(elevations[1:], 1e3 * deficit[1:], "o-", color=RED, lw=2.0, ms=5, label="帯の中の電場不足")
    right.plot(elevations, 1e3 * np.array(boundary_field), "s-", color=INK, lw=1.6, ms=4, label="境界の電場 $E_H$")
    for index, elevation in enumerate(elevations):
        if elevation in marked:
            right.annotate(f"{1e3 * deficit[index]:.2g}", (elevation, 1e3 * deficit[index]), xytext=(4, -16),
                           textcoords="offset points", ha="center", color=RED, size=10)
            right.annotate(f"{1e3 * boundary_field[index]:.0f}", (elevation, 1e3 * boundary_field[index]),
                           xytext=(0, -16), textcoords="offset points", ha="center", color=INK, size=10)
    right.set(yscale="log", xlim=(15, 93), ylim=(1e-3, 1e4), xlabel="太陽高度 [°]", ylabel="電場 [mV/m]")
    right.legend(frameon=False, fontsize=10.5, labelcolor=INK, loc="center", bbox_to_anchor=(0.5, 0.62))
    panel_title(right, "電場不足と境界の電場")
    for axis in (left, right):
        style(axis)
    save(fig, output, "model_zhao_band_elevation")
    plt.close(fig)


def use_japanese_font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic"):
        if font in available:
            plt.rcParams["font.family"] = [font, "DejaVu Sans"]
            return
    raise RuntimeError("Install a Japanese font such as BIZ UDPGothic, Noto Sans JP, or Yu Gothic.")


FIGURES = {
    "populations": populations,
    "electron_vdf": electron_vdf_figure,
    "electron_density": electron_density_figure,
    "ions": ions,
    "emission": emission,
    "charge_field": charge_field,
    "closures": closures,
    "admissibility": admissibility,
    "upstream_band": upstream_band,
    "band_elevation": band_elevation,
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
