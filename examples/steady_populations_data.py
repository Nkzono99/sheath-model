"""Solve and draw the three inner layers that the home page shows for the steady connected model.

The wind is the one of the documentation examples (20 cm^-3, 400 km/s, protons of 10 eV) and the emission
a 2.2 eV half Maxwellian:

- A: 12 eV electrons, 36 uA/m^2, linear edge condition (the layer of the default sphere and disk);
- C: 12 eV electrons, 0.4 uA/m^2, linear edge condition;
- B: 3 eV electrons, 36 uA/m^2, nonlinear edge condition (the only one with Type B).

For each layer the file holds the potential and the field from the wall, the electron densities used to
check the page against this package, and the distribution of the electrons that enter at the edge. Every
other electron in the layer follows from the wall source and this distribution by conservation of the
normal energy. Writes docs/figures/data/steady_populations.json, which the particle view of the site
reads, and draws docs/figures/steady_layer_types.png from it (a few seconds).

    python examples/steady_populations_data.py [--reuse]
"""

import argparse
import json
from pathlib import Path

from plot_model_fixed import heading, signed, style, use_japanese_font
from plot_schematics import BLUE, GRID, INK, MUTED, ORANGE, save

import matplotlib.pyplot as plt
import numpy as np

from sheath_model import FixedReservoir, MaxwellianElectrons, MaxwellianEmission, solve_steady_layer

QE = 1.602176634e-19
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "figures" / "data" / "steady_populations.json"
WIND = {"density_m3": 20e6, "speed_mps": 400e3, "ion_temperature_ev": 10.0}
EMISSION_T = 2.2
CASES = (("A", 12.0, 36.0, "linear"), ("B", 3.0, 36.0, "nonlinear"), ("C", 12.0, 0.4, "linear"))


def rounded(values, digits=7):
    return [float(f"{value:.{digits}g}") for value in np.asarray(values, dtype=float)]


def solve(branch, electron_ev, current_ua, exterior):
    wind = FixedReservoir((MaxwellianElectrons(WIND["density_m3"], electron_ev, WIND["speed_mps"]),),
                          WIND["density_m3"], WIND["speed_mps"], WIND["ion_temperature_ev"])
    flux = current_ua * 1e-6 / QE
    layer = solve_steady_layer(wind, MaxwellianEmission(flux, EMISSION_T), exterior=exterior)
    if layer.branch != branch:
        raise RuntimeError(f"expected Type {branch}, found {layer.branch}")
    returned = np.isnan(layer.wind_inward_speed_mps)
    if np.any(layer.inward_speed_mps[returned] > layer.returned_speed_mps):
        raise RuntimeError("returned emitted electrons above the returned speed")
    return {
        "type": branch, "exterior": exterior, "electron_temperature_ev": electron_ev,
        "emission_current_ua_m2": current_ua, "emission_flux_m2_s": flux,
        "wall_potential_v": layer.wall_potential_v, "minimum_potential_v": layer.minimum_potential_v,
        "edge_potential_v": layer.edge_potential_v, "minimum_height_m": layer.minimum_height_m,
        "escaping_flux_m2_s": layer.escaping_flux_m2_s, "returned_flux_m2_s": layer.returned_flux_m2_s,
        "returned_speed_mps": layer.returned_speed_mps,
        "z_m": rounded(layer.z_m), "potential_v": rounded(layer.potential_v),
        "electric_field_v_m": rounded(layer.electric_field_v_m),
        "electron_density_m3": rounded(layer.electron_density_m3),
        "emitted_electron_density_m3": rounded(layer.emitted_electron_density_m3),
        "inward_speed_mps": rounded(layer.inward_speed_mps), "speed_weights_mps": rounded(layer.speed_weights_mps),
        "inward_vdf_s_m4": rounded(layer.inward_vdf_s_m4),
        "returned_nodes": int(np.count_nonzero(returned)),
    }


NOTES = {"A": "内層の中に谷", "B": "壁が最高", "C": "壁が最低"}
HEIGHT_M = 40.0


def draw(payload, directory):
    """Potential and densities of the three layers against the height above the wall."""
    use_japanese_font()
    density = payload["wind"]["density_m3"]
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.6), sharex=True, gridspec_kw={"height_ratios": (1.25, 1)})
    fig.subplots_adjust(left=0.07, right=0.975, top=0.81, bottom=0.10, wspace=0.24, hspace=0.14)
    heading(fig, "定常接続モデルの内層：Type A / B / C", y=0.94)
    for (upper, lower), layer in zip(axes.T, payload["layers"]):
        z = np.array(layer["z_m"])
        wall, low, edge = layer["wall_potential_v"], layer["minimum_potential_v"], layer["edge_potential_v"]
        span = max(wall, 0.0) - min(low, 0.0)
        upper.axhline(0, color=GRID, ls="--", lw=1)
        upper.axhline(edge, color=GRID, lw=1)
        upper.plot(z, layer["potential_v"], color=INK, lw=2.2)
        upper.plot(0, wall, "o", ms=6.5, color="white", mec=INK, mew=1.4, clip_on=False, zorder=4)
        upper.text(1.6, wall, f"壁 {signed(wall)} V", color=INK, size=10.5, va="top" if layer["type"] == "C" else "center")
        if layer["type"] == "A":
            upper.plot(layer["minimum_height_m"], low, "o", ms=6, color=INK, mec="white", mew=1, zorder=4)
            upper.text(layer["minimum_height_m"] + 1.2, low - 0.04 * span, f"谷 {signed(low)} V", color=INK, size=10.5,
                       va="top")
        upper.text(HEIGHT_M - 0.6, edge + 0.025 * span, f"端 {signed(edge)} V", color=MUTED, size=10, ha="right")
        upper.text(HEIGHT_M - 0.6, -0.03 * span, "遠方の風 0 V", color=MUTED, size=10, ha="right", va="top")
        upper.set(xlim=(0, HEIGHT_M), ylim=(min(low, 0.0) - 0.16 * span, max(wall, 0.0) + 0.12 * span))
        upper.set_title(f"Type {layer['type']}：{NOTES[layer['type']]}", loc="left", color=INK, fontsize=12.5,
                        weight="bold", pad=27)
        upper.text(0, 1.035, f"風の電子 {layer['electron_temperature_ev']:g} eV、放出 {layer['emission_current_ua_m2']:g} µA/m²",
                   transform=upper.transAxes, color=MUTED, size=10.5)

        electrons = np.array(layer["electron_density_m3"]) / density
        emitted = np.array(layer["emitted_electron_density_m3"]) / density
        lower.axhline(1, color=MUTED, ls="--", lw=1.2, label="イオン（一定）")
        lower.plot(z, electrons, color=INK, lw=2.2, label="電子の合計")
        lower.plot(z, electrons - emitted, color=BLUE, lw=1.8, label="風の電子")
        lower.plot(z, emitted, color=ORANGE, lw=1.8, label="放出電子")
        lower.set(yscale="log", ylim=(0.05, 80), xlabel="壁からの高さ $z$ [m]")
    axes[0, 0].set_ylabel(r"電位 $\phi$ [V]")
    axes[1, 0].set_ylabel(r"密度 $n / n_0$")
    axes[1, 2].legend(frameon=False, fontsize=10, loc="upper right", labelcolor=INK, ncols=2)
    for axis in axes.flat:
        style(axis)
    save(fig, directory, "steady_layer_types")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reuse", action="store_true", help="draw from the saved JSON without solving")
    args = parser.parse_args()
    if args.reuse:
        payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        payload = {"wind": WIND, "emission_temperature_ev": EMISSION_T, "layers": [solve(*case) for case in CASES]}
        OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size / 1e3:.0f} kB)")
    for layer in payload["layers"]:
        print(f"Type {layer['type']} ({layer['exterior']}): wall {layer['wall_potential_v']:.3f} V, "
              f"lowest {layer['minimum_potential_v']:.3f} V at {layer['minimum_height_m']:.2f} m, "
              f"edge {layer['edge_potential_v']:.3f} V, profile to {layer['z_m'][-1]:.1f} m")
    draw(payload, OUTPUT.parents[1])


if __name__ == "__main__":
    main()
