"""Collisionless orbit moments shared by the fixed-inlet sheath solvers.

Densities are in units of the far ion density and velocities in sqrt(eV). An emitted
electron with normal energy K at a wall of potential W has the far energy E = K - W;
at local potential phi its normal kinetic energy is E + phi.
"""

import math

import numpy as np
from scipy.special import erfcx

from .branch import BinnedEmission, MaxwellianEmission
from ._ions import ion_critical_potential
from ._orbits import unit_gauss


class NormalizedEmission:
    """Half-Maxwellian or binned emission in units of the ion density and speed unit."""

    def __init__(self, emission, flux_unit):
        if isinstance(emission, MaxwellianEmission):
            self.temperature = emission.temperature_ev
            self.edges = None
        elif isinstance(emission, BinnedEmission):
            self.temperature = None
            self.edges = np.asarray(emission.energy_edges_ev, dtype=float)
        else:
            raise ValueError("use MaxwellianEmission or BinnedEmission")
        self.source = emission
        self.unit = flux_unit
        self.total = emission.flux_above(0.0) / flux_unit

    def phase(self, energy):
        """Phase-space density at the wall normal energy K [eV]; zero below K = 0."""
        energy = np.asarray(energy, dtype=float)
        if self.edges is None:
            t = self.temperature
            return np.where(energy >= 0, 2 * self.total / t * np.exp(-np.maximum(energy, 0) / t), 0.0)
        return 2 * self.source.differential_flux(energy) / self.unit

    def flux_above(self, energy):
        """Outward flux with wall normal energy above K."""
        if self.edges is None:
            return self.total * math.exp(-max(energy, 0.0) / self.temperature)
        return self.source.flux_above(energy) / self.unit

    def barrier(self, flux):
        """Smallest wall normal energy above which the outward flux is at most flux."""
        if not 0 < flux:
            raise ArithmeticError("the escaping emission flux must be positive")
        if flux >= self.total:
            return 0.0
        if self.edges is None:
            return self.temperature * math.log(self.total / flux)
        return self.source.barrier(flux * self.unit)

    def density(self, wall, potential, low=-math.inf, high=math.inf):
        """One-direction density at the local potential for far energies in [low, high]."""
        potential = np.asarray(potential, dtype=float)
        a = np.maximum(np.maximum(low, -potential), -wall)
        b = np.broadcast_to(np.asarray(high, dtype=float), a.shape)
        if self.edges is None:
            t = self.temperature

            def tail(e):
                finite = np.isfinite(e)
                e = np.where(finite, e, 0.0)
                value = np.exp(-(wall + e) / t) * erfcx(np.sqrt(np.maximum(e + potential, 0) / t))
                return np.where(finite, value, 0.0)

            value = 2 * self.total / t * math.sqrt(math.pi * t) / 2 * (tail(a) - tail(b))
            return np.where(b > a, value, 0.0)
        low_speed = np.sqrt(np.maximum(a + potential, 0))
        high_speed = np.sqrt(np.maximum(b + potential, 0))
        value = self.source.speed_integral(wall - potential, low_speed, np.maximum(high_speed, low_speed))
        return 2 * value / self.unit

    def breaks(self, wall, low, high):
        """Far energies of bin edges strictly inside (low, high)."""
        if self.edges is None:
            return np.empty(0)
        energies = self.edges - wall
        return energies[(energies > low) & (energies < high)]


class FixedReservoirOrbits:
    def __init__(self, reservoir, emission, order):
        self.reservoir = reservoir
        self.speed = reservoir.speed_unit
        self.density = reservoir.ion_density_m3
        self.emission = NormalizedEmission(emission, self.speed * self.density)
        self.source = self.emission.total
        self.ion_flux = reservoir.ion_flux_m2_s / (self.speed * self.density)
        self.ion_limit = ion_critical_potential(reservoir.ion_energy_ev, reservoir.ion_pressure_ev)
        self.x, self.w = unit_gauss(order)
        q, weights = unit_gauss(max(160, 2 * order))
        scale = math.sqrt(max(component.temperature_ev if hasattr(component, "temperature_ev")
                              else component.core_temperature_ev for component in reservoir.electrons))
        self.q, self.weights = scale*q/(1-q), scale*weights/(1-q)**2

    def wind(self, energy, direction):
        return self.reservoir.phase(direction * np.sqrt(np.maximum(energy, 0.0))) / self.density

    def ions(self, potential):
        return self.reservoir.ion_density(potential) / self.density

    def influx(self, depth):
        return self.reservoir.inward_flux(depth) / (self.speed * self.density)

    def escape_for_zero_current(self, depth):
        """Required escaping emission for a collisionless return path."""
        return self.influx(depth) - self.ion_flux

    def barrier(self, depth):
        """Wall-to-valley barrier that lets the zero-current escaping flux out."""
        return self.emission.barrier(self.escape_for_zero_current(depth))

    def passing(self, depth, cutoff, direction):
        low = np.sqrt(np.maximum(cutoff - depth, 0.0))[..., None]
        energy = depth[..., None] + low**2 + self.q*(2*low + self.q)
        return self.wind(energy, direction) @ self.weights

    def panel(self, function, low, high):
        # The sine map removes the square-root cusp at the cutoff.
        a = np.pi * self.x / 2
        widths = (np.asarray(high) - low)[..., None]
        points = np.asarray(low)[..., None] + widths * np.sin(a)**2
        return np.sum(function(points) * widths * np.pi * np.sin(a) * np.cos(a) * self.w, axis=-1)

    def split_panel(self, function, low, high, offset, wall):
        """Panel integral over a speed v with far energy v*v - offset, split at emission bin edges."""
        low, high, offset = np.broadcast_arrays(np.asarray(low, float), np.asarray(high, float),
                                                np.asarray(offset, float))
        if self.emission.edges is None:
            return self.panel(function, low, high)
        energies = self.emission.breaks(wall, float(np.min(low*low - offset)), float(np.max(high*high - offset)))
        if not energies.size:
            return self.panel(function, low, high)
        cuts = np.sqrt(np.maximum(energies + offset[..., None], 0.0))
        cuts = np.sort(np.clip(cuts, low[..., None], high[..., None]), axis=-1)
        nodes = np.concatenate([low[..., None], cuts, high[..., None]], axis=-1)
        total = 0.0
        for k in range(nodes.shape[-1] - 1):
            total = total + self.panel(function, nodes[..., k], nodes[..., k + 1])
        return total

    def photo(self, energy, wall):
        return self.emission.phase(np.asarray(energy) + wall)

    def photo_density(self, wall, potential, low=-math.inf, high=math.inf):
        return self.emission.density(wall, potential, low, high)

    def trapped_density(self, potential):
        """Both directions of the far energies -phi <= E < 0 at a positive potential.

        These orbits turn on both sides of the potential hill, so any replacement fills them with the
        zero-speed far value.
        """
        return 2 * self.wind(0.0, 1) * np.sqrt(np.maximum(potential, 0.0))

    def upstream_edge_excess(self, h, depth, wall):
        psi = depth - h
        # Far electrons with 0 <= E < depth reflect at the valley; the panel adds their outward half.
        reflected = self.panel(lambda v: self.wind(psi[..., None] + v*v, 1), np.sqrt(np.maximum(-psi, 0.0)),
                               np.sqrt(np.maximum(h, 0.0)))
        return (self.passing(psi, 0.0, 1) + reflected + self.trapped_density(-psi)
                + self.photo_density(wall, -psi, depth) - self.ions(-psi))

    def surface_excess(self, h, depth, wall):
        potential = h - depth
        photo = self.photo_density(wall, potential) + self.photo_density(wall, potential, high=depth)
        return self.passing(depth-h, depth, 1) + photo - self.ions(h-depth)
