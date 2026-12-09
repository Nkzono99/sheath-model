"""Electron moments on a quasi-neutral outer profile with electron replacement.

The outer potential is linear in the distance tau between nodes, starting at the sheath edge (tau = 0), and returns
linearly to the far 0 V over a tail. Along an orbit the phase density relaxes toward its replacement target as
exp(-theta). With residence-time replacement the rate is fixed in time, theta = int sqrt(T_ref) dtau / sqrt(E + phi),
so a slow orbit is replaced over a shorter distance than a fast one; with distance replacement the rate is fixed per
length, theta = int dtau along the path, the same for every orbit. The targets are the far outward and inward
distributions for a far normal energy E >= 0 and the far zero-speed value below.

Every orbit is classified on the profile. Its accessible interval around a node ends at a turning point or, toward
the wall, at the sheath edge, and away from the wall at a turning point or the far reservoir. At the edge an orbit
with E >= -floor (floor: the lowest sheath potential) comes from and goes to the wall, so it leaves with the wall
emission; a lower one turns inside the collisionless sheath and comes back unchanged. An orbit closed on both sides
carries the periodic solution of the two replacement legs.

Units follow FixedReservoirOrbits: densities per far ion density, speeds in sqrt(eV), energies in eV.
"""

import math

import numpy as np

from ._orbits import unit_gauss


def segment_exponents(energy, low, high, dtau, clock, distance):
    """Replacement exponent on linear segments and whether an orbit crosses each.

    low and high are the segment end potentials. With residence-time replacement (distance false) a crossed segment
    contributes 2 c dtau / (sqrt(E+low)+sqrt(E+high)) and one with a turning point the time from it to the high end,
    2 c dtau sqrt(E+high) / (high-low); with distance replacement they contribute dtau and the length from the
    turning point, dtau (E+high) / (high-low). An inaccessible segment contributes nothing.
    """
    k0 = energy + low
    k1 = energy + high
    crossed = k0 >= 0
    if distance:
        full = np.broadcast_to(dtau, np.broadcast(k0, dtau).shape)
        part = dtau*np.maximum(k1, 0.0)/np.maximum(high - low, 1e-150)
    else:
        v0 = np.sqrt(np.maximum(k0, 0.0))
        v1 = np.sqrt(np.maximum(k1, 0.0))
        # An orbit at rest on a flat segment stays there: the floors make its exponent huge but finite.
        full = 2*clock*dtau/np.maximum(v0 + v1, 1e-150)
        part = 2*clock*dtau*v1/np.maximum(high - low, 1e-150)
    return np.where(crossed, full, np.where(k1 > 0, part, 0.0)), crossed


def since_turn(energy, low, high, dtau, clock, distance):
    """Replacement exponent from the last turning point (or the start) to the end of a run of segments."""
    times, crossed = segment_exponents(np.asarray(energy)[..., None], low, high, dtau, clock, distance)
    index = np.arange(times.shape[-1])
    last = np.max(np.where(crossed, -1, index), axis=-1)
    return np.sum(np.where(index >= last[..., None], times, 0.0), axis=-1)


class _EdgeReturn:
    """Moments of a return law: edge_return(E) is the inward phase density entering the sheath at its edge.

    Orbits with E < -floor turn inside the sheath; above top every far inward electron reaches the sheath unchanged.
    Subclasses set orbits, wall, floor, top and cuts (energies where the return law has a kink, at most top).
    """

    def _panels(self, energies):
        """Sine-mapped Gauss points and weights between consecutive energies (removes square-root endpoint cusps)."""
        lo, width = np.asarray(energies[:-1])[:, None], np.diff(energies)[:, None]
        angle = np.pi*self.px/2
        return ((lo + width*np.sin(angle)**2).ravel(),
                (width*np.pi*np.sin(angle)*np.cos(angle)*self.pw).ravel())

    def _speed_panels(self, potential, low_energy):
        """Gauss points (as far energies) and weights in local speed between the cuts above low_energy."""
        energies = np.r_[low_energy, self.cuts[self.cuts > low_energy]]
        speed, weight = self._panels(np.sqrt(np.maximum(energies + potential, 0.0)))
        return speed*speed - potential, weight

    def returning_density(self, potential, low_energy, double_below):
        """Density at sheath potentials of the edge return for E >= low_energy, counted twice below double_below."""
        potential = np.atleast_1d(np.asarray(potential, dtype=float))
        low = np.maximum(low_energy, -potential)[:, None]
        # Cuts below the lowest energy of a potential give empty panels.
        energies = np.maximum(np.concatenate([low, np.broadcast_to(self.cuts, (potential.size, self.cuts.size))],
                                             axis=1), low)
        speeds = np.sqrt(np.maximum(energies + potential[:, None], 0.0))
        lo, width = speeds[:, :-1, None], np.diff(speeds, axis=1)[..., None]
        angle = np.pi*self.px/2
        speed = lo + width*np.sin(angle)**2
        weight = width*np.pi*np.sin(angle)*np.cos(angle)*self.pw
        energy = (speed*speed - potential[:, None, None]).reshape(potential.size, -1)
        weight = weight.reshape(potential.size, -1)
        weight = np.where(energy < double_below, 2*weight, weight)
        flat = energy.ravel()
        values = np.zeros_like(flat)
        used = np.flatnonzero(weight.ravel() > 0)
        chunk = max(1, 400000 // max(1, self.segments))
        for a in range(0, used.size, chunk):
            index = used[a:a + chunk]
            values[index] = self.edge_return(flat[index])
        total = np.sum(weight*values.reshape(energy.shape), axis=1)
        return total + self.orbits.passing(-potential, self.top, 1)

    def wall_flux(self):
        """Electron flux reaching the wall, per far ion density and speed unit."""
        energy, weight = self._panels(np.r_[-self.floor, self.cuts[self.cuts > -self.floor]])
        return 0.5*np.dot(weight, self.edge_return(energy)) + self.orbits.influx(self.top)

    def return_table(self, points=8):
        """Far energies [eV] and edge return phase densities of the electrons that turn in the outer region, and the
        flux (1/2 int g dE, per far ion density and speed unit) between consecutive energies."""
        top = self.turning_top
        if top <= -self.floor:
            return np.empty(0), np.empty(0), np.empty(0)
        edges = np.r_[-self.floor, self.cuts[(self.cuts > -self.floor) & (self.cuts < top)], top]
        fraction = np.sin(np.pi*np.arange(points)/(2*points))**2
        energy = np.r_[(edges[:-1, None] + np.diff(edges)[:, None]*fraction).ravel(), top]
        inner, weight = self._panels(energy)
        flux = 0.5*np.sum((weight*self.edge_return(inner)).reshape(energy.size - 1, -1), axis=1)
        return energy, self.edge_return(energy), flux


class OuterProfile(_EdgeReturn):
    """Orbit moments on the outer profile potential(tau) for a wall potential and the lowest sheath potential."""

    def __init__(self, orbits, tau, potential, tail, wall, floor):
        self.orbits = orbits
        self.tau = np.asarray(tau, dtype=float)
        self.potential = np.asarray(potential, dtype=float)
        ends = np.r_[self.potential, 0.0]
        self.low = np.minimum(ends[:-1], ends[1:])
        self.high = np.maximum(ends[:-1], ends[1:])
        # Distances are lengths along the path, also for an intermediate collocation iterate that folds back.
        self.dtau = np.r_[np.abs(np.diff(self.tau)), tail]
        self.segments = self.dtau.size
        self.wall = wall
        self.floor = floor
        # Highest far energy that turns in the outer region, and the highest one with any kink.
        self.turning_top = max(0.0, -float(np.min(self.potential)))
        self.top = max(self.turning_top, -floor)
        cuts = np.r_[-self.potential, 0.0, -floor]
        cuts = np.r_[cuts, orbits.emission.breaks(wall, float(np.min(cuts)), self.top)]
        self.cuts = np.unique(cuts[cuts <= self.top])
        self.px, self.pw = unit_gauss(8)

    def legs(self, energy, node):
        """Outward and inward phase densities at a node for far energies the node can reach."""
        energy = np.asarray(energy, dtype=float)
        times, crossed = segment_exponents(energy[..., None], self.low, self.high, self.dtau, self.orbits.clock,
                                           self.orbits.distance)
        index = np.arange(self.segments)
        blocked = ~crossed
        left = np.max(np.where(blocked & (index < node), index, -1), axis=-1)
        right = np.min(np.where(blocked & (index >= node), index, self.segments), axis=-1)
        prefix = np.concatenate([np.zeros_like(times[..., :1]), np.cumsum(times, axis=-1)], axis=-1)
        here = prefix[..., node]
        before = here - np.take_along_axis(prefix, np.maximum(left, 0)[..., None], -1)[..., 0]
        far = right >= self.segments
        after = np.where(far, 0.0, np.take_along_axis(
            prefix, np.minimum(right + 1, self.segments)[..., None], -1)[..., 0] - here)
        outward_target, inward_target = self.orbits.targets(energy)
        decay = np.where(far, 0.0, np.exp(-(before + after)))
        # A closed orbit (between two turning points, or a turning point and a sheath reflection) repeats both legs.
        cycle = (inward_target + outward_target*decay)/(1 + decay)
        from_wall = (left < 0) & (energy >= -self.floor)
        start = np.where(from_wall, self.orbits.photo(energy, self.wall), np.where(far, inward_target, cycle))
        outward = outward_target + (start - outward_target)*np.exp(-before)
        turned = outward_target + (start - outward_target)*decay
        inward = np.where(far, inward_target, inward_target + (turned - inward_target)*np.exp(-after))
        return outward, inward

    def edge_return(self, energy):
        return self.legs(energy, 0)[1]

    def node_fluxes(self):
        """Net electron flux toward the wall at every node, 1/2 int (inward - outward) dE over the far energies the
        node reaches, per far ion density and speed unit.

        The flux needs no speed weight, so one set of far-energy panels between the cut energies serves every node;
        -potential of each node is a cut, so a panel lies wholly above or below it.
        """
        orbits = self.orbits
        energy, weight = self._panels(self.cuts)
        lower = np.repeat(self.cuts[:-1], self.px.size)
        reach = lower[:, None] >= -self.potential[None, :] - 1e-12*(1 + np.abs(self.potential[None, :]))
        times, crossed = segment_exponents(energy[:, None], self.low, self.high, self.dtau, orbits.clock,
                                           orbits.distance)
        index = np.arange(self.segments)
        blocked = ~crossed
        # Last turning segment before each node and first one at or after it (segments and nodes share indices).
        last = np.maximum.accumulate(np.where(blocked, index, -1), axis=1)
        left = np.concatenate([np.full((energy.size, 1), -1), last[:, :-1]], axis=1)
        right = np.minimum.accumulate(np.where(blocked, index, self.segments)[:, ::-1], axis=1)[:, ::-1]
        prefix = np.concatenate([np.zeros((energy.size, 1)), np.cumsum(times, axis=1)], axis=1)
        here = prefix[:, :-1]
        before = here - np.take_along_axis(prefix, np.maximum(left, 0), axis=1)
        far = right >= self.segments
        after = np.where(far, 0.0, np.take_along_axis(prefix, np.minimum(right + 1, self.segments), axis=1) - here)
        outward_target, inward_target = (t[:, None] for t in orbits.targets(energy))
        decay = np.where(far, 0.0, np.exp(-(before + after)))
        cycle = (inward_target + outward_target*decay)/(1 + decay)
        from_wall = (left < 0) & (energy[:, None] >= -self.floor)
        start = np.where(from_wall, orbits.photo(energy, self.wall)[:, None], np.where(far, inward_target, cycle))
        outward = outward_target + (start - outward_target)*np.exp(-before)
        turned = outward_target + (start - outward_target)*decay
        inward = np.where(far, inward_target, inward_target + (turned - inward_target)*np.exp(-after))
        flux = 0.5*np.sum(np.where(reach, weight[:, None]*(inward - outward), 0.0), axis=0)
        # Above the cut energies every orbit runs from the wall to the far reservoir: only the emission relaxes.
        speed = orbits.tail_q
        tail = self.top + speed*speed
        theta = np.cumsum(segment_exponents(tail[:, None], self.low, self.high, self.dtau, orbits.clock,
                                            orbits.distance)[0], axis=1)
        theta = np.concatenate([np.zeros((tail.size, 1)), theta[:, :-1]], axis=1)
        wind_in, wind_out = orbits.wind(tail, 1), orbits.wind(tail, -1)
        relaxing = (orbits.photo(tail, self.wall) - wind_out)[:, None]*np.exp(-theta)
        return flux + (orbits.tail_weights*speed) @ ((wind_in - wind_out)[:, None] - relaxing)

    def node_density(self, node):
        """Electron density at an outer node."""
        orbits = self.orbits
        potential = float(self.potential[node])
        energy, weight = self._speed_panels(potential, -potential)
        outward, inward = self.legs(energy, node)
        # Above the cut energies every orbit runs from the wall to the far reservoir: only the emission relaxes.
        speed = math.sqrt(max(self.top + potential, 0.0)) + orbits.tail_q
        tail = speed*speed - potential
        theta = np.sum(segment_exponents(tail[:, None], self.low[:node], self.high[:node], self.dtau[:node],
                                         orbits.clock, orbits.distance)[0], axis=-1)
        relaxing = (orbits.photo(tail, self.wall) - orbits.wind(tail, -1))*np.exp(-theta)
        far = orbits.passing(np.asarray(-potential), self.top, 1) + orbits.passing(np.asarray(-potential), self.top, -1)
        return np.dot(weight, outward + inward) + np.dot(orbits.tail_weights, relaxing) + far


class LocalReturn(_EdgeReturn):
    """Local closure: an emitted electron that turns in the outer region returns as the fraction eta of the far
    zero-speed value and 1 - eta of its own emission; an orbit closed between the sheath and the outer region holds
    the far zero-speed value, and every far electron reaches the sheath unchanged."""

    segments = 1

    def __init__(self, orbits, wall, floor, eta):
        self.orbits = orbits
        self.wall = wall
        self.floor = floor
        self.eta = eta
        self.turning_top = 0.0
        self.top = max(0.0, -floor)
        cuts = np.r_[0.0, -floor]
        self.cuts = np.unique(np.r_[cuts, orbits.emission.breaks(wall, float(np.min(cuts)), self.top)])
        self.px, self.pw = unit_gauss(8)

    def edge_return(self, energy):
        energy = np.asarray(energy, dtype=float)
        trapped = self.orbits.wind(0.0, 1)
        replaced = (1 - self.eta)*self.orbits.photo(energy, self.wall) + self.eta*trapped
        return np.where(energy < -self.floor, trapped, np.where(energy < 0, replaced, self.orbits.wind(energy, 1)))
