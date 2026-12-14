"""Draw how the outer region of a fixed-reservoir A solution replaces outgoing electrons.

The script solves one ``solve_presheath`` A branch with both replacement laws (in time and in distance), stores the
outer potentials and inputs in ``docs/figures/data/presheath_replacement.json`` and draws the normal velocity
distribution at several distances tau from the quasi-neutral edge (tau in replacement lengths), in
``presheath_replacement.png`` for the replacement in time and ``presheath_replacement_distance.png`` for the
replacement in distance. The valley is below 0 V, so the sheath is the same for both laws. Pass ``--reuse`` to redraw
from the stored JSON without solving again.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_presheath

QE = 1.602176634e-19
ME = 9.1093837015e-31
ROOT = Path(__file__).resolve().parents[1]

INK = "#202F3C"
MUTED = "#6B7A88"
GRID = "#D5DCE2"
BLUE = "#2F80D8"
GREEN = "#14B396"
YELLOW = "#F0A50A"
ORANGE = "#F26A30"
JAPANESE_FONTS = ("BIZ UDPGothic", "Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans", "IPAexGothic")
SAMPLE_TAU = (0.0, 0.25, 0.75, 2.0, 10.0)
MARKS = "①②③④⑤"


def inputs():
    """Solar elevation 60 deg, 468 km/s wind, 64 cm^-3 photoelectron reference and a 1000 km/s electron drift."""
    elevation = math.radians(60.0)
    emission_density = 64e6 * math.sin(elevation)
    return {
        "sun_elevation_deg": 60.0,
        "density_m3": 8.7e6,
        "electron_temperature_ev": 12.0,
        "electron_drift_mps": 1.0e6,
        "ion_speed_mps": 468e3 * math.sin(elevation),
        "ion_temperature_ev": 12.0,
        "ion_pressure_factor": 3.0,
        "emission_temperature_ev": 2.2,
        "emission_flux_m2_s": emission_density * math.sqrt(2 * QE * 2.2 / ME) / (2 * math.sqrt(math.pi)),
    }


def reservoir_of(values):
    return FixedReservoir(
        (MaxwellianElectrons(values["density_m3"], values["electron_temperature_ev"], values["electron_drift_mps"]),),
        values["density_m3"], values["ion_speed_mps"],
        ion_temperature_ev=values["ion_temperature_ev"], ion_pressure_factor=values["ion_pressure_factor"],
    )


def solve(values, far_tau):
    reservoir = reservoir_of(values)
    emission = MaxwellianEmission(values["emission_flux_m2_s"], values["emission_temperature_ev"])
    solutions = {law: solve_presheath(reservoir, emission, "A", far_tau=far_tau, replacement=law)
                 for law in ("time", "distance")}
    solution = solutions["time"]
    for other in solutions.values():
        # The sheath does not see the outer region when the valley is below 0 V.
        if abs(other.wall_potential_v - solution.wall_potential_v) > 1e-9 * abs(solution.wall_potential_v):
            raise RuntimeError("the replacement laws give different sheaths")
    return {
        "inputs": values,
        "branch": solution.branch,
        "wall_potential_v": solution.wall_potential_v,
        "minimum_potential_v": solution.minimum_potential_v,
        "edge_potential_v": solution.band_potential_v,
        "outer": {law: {"tau": s.outer_tau.tolist(), "potential_v": s.outer_potential_v.tolist()}
                  for law, s in solutions.items()},
    }


class Replacement:
    """Normal velocity distribution in the outer region of an A solution.

    Speeds are in sqrt(eV) (v = w * sqrt(2e/m_e)) and distributions are per sqrt(eV).
    Outgoing far-wind electrons that turned at tau_turn and emitted electrons that left
    the edge at tau = 0 relax toward the far outgoing distribution as exp(-theta). In time, theta =
    int sqrt(T_e) dtau / w is the time spent on the way and slow electrons are replaced first; in distance, theta is
    the path length in tau for every speed. Orbits below the far 0 V are closed and hold the far zero-speed value.
    """

    def __init__(self, data, law="time"):
        values = data["inputs"]
        self.unit = math.sqrt(2 * QE / ME)
        self.density = values["density_m3"]
        self.temperature = values["electron_temperature_ev"]
        self.drift = values["electron_drift_mps"] / self.unit
        self.emission_temperature = values["emission_temperature_ev"]
        self.emission_flux = values["emission_flux_m2_s"]
        self.wall = data["wall_potential_v"]
        self.depth = -data["minimum_potential_v"]
        self.law = law
        self.tau = np.asarray(data["outer"][law]["tau"])
        self.psi = -np.asarray(data["outer"][law]["potential_v"])
        self.clock = math.sqrt(self.temperature)

    def wind(self, speed):
        """Far reservoir per sqrt(eV); positive speed moves toward the wall."""
        return (self.density / math.sqrt(math.pi * self.temperature)
                * np.exp(-(speed - self.drift) ** 2 / self.temperature))

    def photo(self, wall_energy):
        """Emitted half Maxwellian at the wall normal energy K [eV], per sqrt(eV)."""
        t = self.emission_temperature
        return np.where(wall_energy >= 0, 2 * self.emission_flux / (t * self.unit) * np.exp(-wall_energy / t), 0.0)

    def depth_at(self, tau):
        return float(np.interp(tau, self.tau, self.psi, right=0.0))

    def residence(self, energy, start, end):
        """Replacement exponent between distances start and end at far energies E.

        The potential is linear between nodes, where the time over a piece is its length over the mean speed.
        """
        energy = np.asarray(energy, dtype=float)[..., None]
        start = np.asarray(start, dtype=float)[..., None]
        if self.law == "distance":
            # Every speed is replaced over the same path length.
            return np.maximum(end - start, 0.0)[..., 0] * np.ones_like(energy[..., 0])
        knots = np.r_[self.tau[self.tau < end], end]
        low, high = np.clip(knots[:-1], start, end), np.clip(knots[1:], start, end)
        speed_low = np.sqrt(np.maximum(energy - np.interp(low, self.tau, self.psi, right=0.0), 0.0))
        speed_high = np.sqrt(np.maximum(energy - np.interp(high, self.tau, self.psi, right=0.0), 0.0))
        return np.sum(2*self.clock*(high - low)/np.maximum(speed_low + speed_high, 1e-150), axis=-1)

    def parts(self, tau, w):
        """Components at signed speed w (positive away from the wall)."""
        psi = self.depth_at(tau)
        energy = psi + w * w
        far = np.sqrt(np.maximum(energy, 0.0))
        closed = energy < 0
        inward = np.where(w < 0, self.wind(far), 0.0)
        target_out = self.wind(-far)
        out = w >= 0
        turn = np.interp(energy, self.psi[::-1], self.tau[::-1])
        reflected = out & ~closed & (energy < self.depth)
        emitted = out & (energy >= self.depth)
        keep_reflected = np.exp(-self.residence(energy, np.minimum(turn, tau), tau))
        keep_emitted = np.exp(-self.residence(energy, 0.0, tau))
        green = np.where(reflected, self.wind(far) * keep_reflected, 0.0)
        orange = np.where(emitted, self.photo(energy + self.wall) * keep_emitted, 0.0)
        yellow = np.where(reflected, target_out * (1 - keep_reflected), 0.0)
        yellow = yellow + np.where(emitted, target_out * (1 - keep_emitted), 0.0)
        yellow = yellow + np.where(out & closed, target_out, 0.0)
        target = np.where(out, target_out, self.wind(far))
        return {"psi": psi, "blue": inward, "green": green, "yellow": yellow, "orange": orange, "target": target}

    def emission_left(self, tau):
        """Fraction of the escaping emitted flux not yet replaced at tau (the flux is conserved along an orbit)."""
        psi = self.depth_at(tau)
        cut = math.sqrt(self.depth - psi)
        w = cut + np.r_[0.0, np.geomspace(1e-9, 40, 20000)]
        energy = psi + w * w
        flux = w * self.photo(energy + self.wall)
        left = flux * np.exp(-self.residence(energy, 0.0, tau))
        return float(np.trapezoid(left, w) / np.trapezoid(flux, w))


def check_neutrality(model, data):
    """The reconstructed outer distribution must carry the ion density of the solver at its nodes."""
    reservoir = reservoir_of(data["inputs"])
    worst = 0.0
    for sample in (0.0, 0.3, 1.0, 3.0, 8.0):
        tau = model.tau[np.argmin(abs(model.tau - sample))]
        psi = model.depth_at(tau)
        cut = math.sqrt(model.depth - psi)
        w = np.r_[-np.geomspace(40, 1e-9, 16000), np.linspace(0, cut, 12000, endpoint=False),
                  cut + np.geomspace(1e-9, 40, 16000)]
        parts = model.parts(tau, w)
        total = np.trapezoid(parts["blue"] + parts["green"] + parts["yellow"] + parts["orange"], w)
        ions = reservoir.ion_density(-psi)
        worst = max(worst, abs(total / ions - 1))
    return worst


def draw(data, output, law):
    available = {font.name for font in font_manager.fontManager.ttflist}
    japanese = [name for name in JAPANESE_FONTS if name in available]
    if not japanese:
        raise RuntimeError(f"install one of the Japanese fonts {JAPANESE_FONTS}")
    plt.rcParams["font.family"] = japanese[:1] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = True
    model = Replacement(data, law)
    other = Replacement(data, "distance" if law == "time" else "time")
    values = data["inputs"]
    scale = model.unit / 1e6  # sqrt(eV) -> 10^3 km/s
    per = 1e6 / model.unit / values["density_m3"]  # per sqrt(eV) -> n_i per 10^3 km/s

    fig = plt.figure(figsize=(14.4, 7.0))
    headline = ("外へ向かう電子だけが、とどまった時間に応じて太陽風の分布へ入れ替わる（遅い電子ほど早い）" if law == "time"
                else "外へ向かう電子だけが、進んだ距離に応じて太陽風の分布へ入れ替わる（速さに依らない）")
    fig.text(0.065, 0.955, headline, size=17, color=INK)
    fig.text(0.065, 0.912, (
        f"遠方固定モデル A（{'滞在時間' if law == 'time' else '距離'}に比例する置換）、太陽高度 {values['sun_elevation_deg']:.0f}°、"
        f"電子ドリフト {values['electron_drift_mps'] / 1e3:.0f} km/s"
        f"（{values['density_m3'] / 1e6:.1f} cm⁻³、Tₑ {values['electron_temperature_ev']:.0f} eV、"
        f"光電子 {values['emission_temperature_ev']:.1f} eV）。"
        f"壁 {data['wall_potential_v']:.2f} V、谷 {data['minimum_potential_v']:.2f} V、"
        f"準中性域の端 {data['edge_potential_v']:.2f} V"
    ).replace("-", "−"), size=10.5, color=MUTED)

    top = fig.add_axes((0.065, 0.62, 0.92, 0.22))
    tau = np.r_[model.tau, max(SAMPLE_TAU) + 2.5]
    phi = np.r_[-model.psi, 0.0]
    top.axhline(0, color=GRID, lw=1)
    top.plot(np.r_[other.tau, max(SAMPLE_TAU) + 2.5], np.r_[-other.psi, 0.0], color=MUTED, lw=1.2,
             ls=(0, (4, 2.5)))
    top.plot(tau, phi, color=INK, lw=2)
    for mark, t in zip(MARKS, SAMPLE_TAU):
        p = -model.depth_at(t)
        top.plot(t, p, "o", ms=9, mfc="white", mec=INK, mew=2, zorder=3)
        top.annotate(mark, (t, p), xytext=(-7 if t < 1 else 0, 11), textcoords="offset points",
                     ha="center", va="bottom", size=13, color=INK)
    top.text(0.4, data["edge_potential_v"] - 0.3, "準中性域の端（シース側）", size=10, color=MUTED, va="top")
    top.text(max(SAMPLE_TAU) + 2, -0.6, "遠方の太陽風 0 V", size=10, color=MUTED, ha="right", va="top")
    top.text(max(SAMPLE_TAU) - 0.5, data["edge_potential_v"] + 0.4, f"破線：{'距離' if law == 'time' else '滞在時間'}に比例する"
             "置換での電位", size=10, color=MUTED, ha="right", va="bottom")
    top.set(xlim=(-0.8, max(SAMPLE_TAU) + 2.5), ylim=(data["edge_potential_v"] - 1.6, 2.2))
    top.set_title("外側の領域の電位", loc="left", size=12, color=INK, pad=6)
    top.set_ylabel("電位 [V]", color=MUTED)
    top.set_xlabel("準中性域の端からの距離 τ（置換長 ℓ を 1 とする）", color=MUTED)
    style(top)

    width, gap, left = 0.168, 0.0215, 0.065
    peak = 0.0
    panels = []
    for k, t in enumerate(SAMPLE_TAU):
        axis = fig.add_axes((left + k * (width + gap), 0.17, width, 0.30))
        psi = model.depth_at(t)
        cut = math.sqrt(model.depth - psi)
        w = np.unique(np.r_[np.linspace(-5.2 / scale, 0, 500), np.linspace(0, cut, 300),
                            cut + np.geomspace(1e-6, 5.2 / scale, 500)])
        parts = model.parts(t, w)
        v = w * scale
        stack = [("yellow", YELLOW), ("green", GREEN), ("orange", ORANGE)]
        axis.fill_between(v, 0, parts["blue"] * per, color=BLUE, lw=0)
        base = np.zeros_like(w)
        for key, color in stack:
            upper = base + parts[key] * per
            axis.fill_between(v, base, upper, where=w >= 0, color=color, lw=0, interpolate=True)
            base = upper
        axis.plot(v, parts["target"] * per, color=INK, lw=1.3, ls=(0, (4, 2.5)))
        axis.axvline(0, color="#B9C2CA", lw=1)
        axis.text(-4.9, 0.775, "← 表面へ", size=9.5, color=MUTED, va="top")
        axis.text(4.9, 0.775, "遠方へ →", size=9.5, color=MUTED, va="top", ha="right")
        axis.text(4.9, 0.66, f"光電子流束の\n残り {100 * model.emission_left(t):.0f}%", size=10.5, color=INK,
                  va="top", ha="right", linespacing=1.6)
        axis.set_title(f"{MARKS[k]}  τ = {t:g}   電位 {potential_label(-psi)} V".replace("-", "−"), loc="left", size=11.5,
                       color=INK, pad=6)
        axis.set(xlim=(-5.2, 5.2), ylim=(0, 0.82), xticks=(-5, 0, 5))
        if k:
            axis.set_yticklabels([])
        else:
            axis.set_ylabel("速度分布 f [nᵢ/(10³ km/s)]", color=MUTED)
        style(axis)
        peak = max(peak, float(np.max(base + parts["blue"])) * per)
        panels.append(axis)
    fig.text(0.53, 0.095, "法線方向の速度 $v_z$ [10³ km/s]", ha="center", color=MUTED, size=11)
    # Legend columns fill top to bottom.
    handles = [
        Patch(color=BLUE, label="入ってくる太陽風電子（変わらない）"),
        Patch(color=YELLOW, label="置き換わって入った太陽風電子"),
        Patch(color=GREEN, label="坂で跳ね返った太陽風電子（残り）"),
        Patch(color=ORANGE, label="光電子（残り）"),
        Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 2.5)), label="置き換え先（遠方の太陽風をこの電位へ運んだ分布）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(0.53, -0.005),
               fontsize=10.5, handlelength=1.8, columnspacing=2.2)
    if peak > 0.82:
        raise ValueError(f"distribution peak {peak:.3f} exceeds the fixed axis")
    fig.savefig(output / f"presheath_replacement{'' if law == 'time' else '_distance'}.png", dpi=150, facecolor="white")
    plt.close(fig)


def potential_label(value):
    return f"{0.0 if abs(value) < 0.005 else value:.2f}".replace("-", "−")


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#B9C2CA")
    axis.tick_params(colors=MUTED, labelsize=10)
    axis.grid(axis="y", color="#EEF1F4", lw=0.8)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--data", type=Path, default=ROOT / "docs/figures/data/presheath_replacement.json")
    parser.add_argument("--reuse", action="store_true", help="draw from the stored JSON without solving")
    parser.add_argument("--far-tau", type=float, default=32.0)
    args = parser.parse_args()
    if args.reuse:
        data = json.loads(args.data.read_text(encoding="utf-8"))
    else:
        data = solve(inputs(), args.far_tau)
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)
    for law in ("time", "distance"):
        error = check_neutrality(Replacement(data, law), data)
        print(f"{law}: outer neutrality of the reconstructed distribution: max relative error {error:.2e}")
        draw(data, args.output, law)


if __name__ == "__main__":
    main()
