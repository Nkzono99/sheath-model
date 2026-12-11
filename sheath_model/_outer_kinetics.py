"""Electron moments on a quasi-neutral outer profile with electron replacement.

The outer potential is linear in the distance tau between nodes, starting at the sheath edge (tau = 0), and returns
linearly to the far 0 V over a tail. Along an orbit the phase density relaxes toward its replacement target as
exp(-theta). With residence-time replacement the rate is fixed in time, theta = int sqrt(T_ref) dtau / sqrt(E + phi),
so a slow orbit is replaced over a shorter distance than a fast one; with distance replacement the rate is fixed per
length, theta = int dtau along the path, the same for every orbit. A time share a between 0 and 1 on a segment mixes
the two, theta = int [(1 - a) + a sqrt(T_ref) / sqrt(E + phi)] dtau. The targets are the far outward and inward
distributions for a far normal energy E >= 0 and the far zero-speed value below. ScaledProfile multiplies the targets
of every electron but the incoming far ones by an amplitude per segment.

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


def segment_exponents(energy, low, high, dtau, clock, share):
    """Replacement exponent on linear segments and whether an orbit crosses each.

    low and high are the segment end potentials and share the time share of each segment (a scalar for all). With
    residence-time replacement (share 1) a crossed segment contributes 2 c dtau / (sqrt(E+low)+sqrt(E+high)) and one
    with a turning point the time from it to the high end, 2 c dtau sqrt(E+high) / (high-low); with distance
    replacement (share 0) they contribute dtau and the length from the turning point, dtau (E+high) / (high-low).
    A share in between weights the two. An inaccessible segment contributes nothing.
    """
    k0 = energy + low
    k1 = energy + high
    crossed = k0 >= 0
    share = np.asarray(share, dtype=float)
    uniform = share.ndim == 0
    if not (uniform and share == 1):
        length = np.broadcast_to(dtau, np.broadcast(k0, dtau).shape)
        length_part = dtau*np.maximum(k1, 0.0)/np.maximum(high - low, 1e-150)
    if not (uniform and share == 0):
        v0 = np.sqrt(np.maximum(k0, 0.0))
        v1 = np.sqrt(np.maximum(k1, 0.0))
        # An orbit at rest on a flat segment stays there: the floors make its exponent huge but finite.
        time = 2*clock*dtau/np.maximum(v0 + v1, 1e-150)
        time_part = 2*clock*dtau*v1/np.maximum(high - low, 1e-150)
    if uniform and share == 0:
        full, part = length, length_part
    elif uniform and share == 1:
        full, part = time, time_part
    else:
        full, part = (1 - share)*length + share*time, (1 - share)*length_part + share*time_part
    return np.where(crossed, full, np.where(k1 > 0, part, 0.0)), crossed


def since_turn(energy, low, high, dtau, clock, share):
    """Replacement exponent from the last turning point (or the start) to the end of a run of segments."""
    times, crossed = segment_exponents(np.asarray(energy)[..., None], low, high, dtau, clock, share)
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
        self.share = orbits.time_share(self.low, self.high)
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
                                           self.share)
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
                                           self.share)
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
                                            self.share)[0], axis=1)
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
        share = self.share if np.ndim(self.share) == 0 else self.share[:node]
        theta = np.sum(segment_exponents(tail[:, None], self.low[:node], self.high[:node], self.dtau[:node],
                                         orbits.clock, share)[0], axis=-1)
        relaxing = (orbits.photo(tail, self.wall) - orbits.wind(tail, -1))*np.exp(-theta)
        far = orbits.passing(np.asarray(-potential), self.top, 1) + orbits.passing(np.asarray(-potential), self.top, -1)
        return np.dot(weight, outward + inward) + np.dot(orbits.tail_weights, relaxing) + far

    def densities(self, nodes=None):
        """Electron density at the given outer nodes (all by default)."""
        return np.array([self.node_density(k) for k in (range(self.potential.size) if nodes is None else nodes)])


class ScaledProfile(OuterProfile):
    """OuterProfile whose replacement targets carry an amplitude on every segment between nodes.

    amplitude[k] multiplies, between nodes k and k + 1, the target of the outward electrons with E >= 0 and of both
    legs with E < 0 (the band bound to the wall side). The incoming far electrons (inward, E >= 0) keep their far
    target, and so does every electron on the tail beyond the last node. With every amplitude 1 the moments are
    those of OuterProfile.

    An orbit is followed by three sweeps over the segments: the outward leg as an affine function of the value it
    starts with, the inward leg as one of the value at its far end, and then the two ends of each accessible
    interval are closed (wall emission, sheath reflection or turning point on the wall side; far reservoir or
    turning point on the other).
    """

    def __init__(self, orbits, tau, potential, tail, wall, floor, amplitude):
        super().__init__(orbits, tau, potential, tail, wall, floor)
        self.amplitude = np.r_[np.asarray(amplitude, dtype=float), 1.0]
        if self.amplitude.size != self.segments:
            raise ValueError("one amplitude per interval between outer nodes is required")
        ends = np.r_[self.potential, 0.0]
        # The accessible part of a segment with a turning point lies on the side of its higher end.
        self.high_left = ends[:-1] >= ends[1:]

    def both(self, energy):
        """Outward and inward phase densities at every node for far energies, arrays (energy, node); a node an
        energy does not reach holds an unused value."""
        orbits = self.orbits
        energy = np.asarray(energy, dtype=float)
        count, nodes, segments = energy.size, self.potential.size, self.segments
        times, crossed = segment_exponents(energy[:, None], self.low, self.high, self.dtau, orbits.clock, self.share)
        decay, gain = np.exp(-times), -np.expm1(-times)
        outward_target, inward_target = orbits.targets(energy)
        gain_out = self.amplitude*outward_target[:, None]*gain
        gain_in = np.where((energy < 0)[:, None], self.amplitude, 1.0)*inward_target[:, None]*gain
        # Outward: value = a x + b with x the value where the accessible interval starts on the wall side.
        a, b = np.ones(count), np.zeros(count)
        a_node, b_node = np.empty((count, nodes)), np.empty((count, nodes))
        a_turn, b_turn = np.zeros((count, segments)), np.zeros((count, segments))
        for k in range(segments):
            if k < nodes:
                a_node[:, k], b_node[:, k] = a, b
            through, turning = crossed[:, k], ~crossed[:, k]
            next_a, next_b = a*decay[:, k], b*decay[:, k] + gain_out[:, k]
            ends = turning & self.high_left[k]
            starts = turning & ~self.high_left[k]
            a_turn[:, k], b_turn[:, k] = np.where(ends, next_a, 0.0), np.where(ends, next_b, 0.0)
            a = np.where(through, next_a, np.where(starts, decay[:, k], 1.0))
            b = np.where(through, next_b, np.where(starts, gain_out[:, k], 0.0))
        # Inward: value = c y + d with y the value where the inward leg starts (far reservoir or outer turning point).
        c, d = np.ones(count), np.zeros(count)
        far = np.ones(count, dtype=bool)
        a_far, b_far = np.zeros(count), np.zeros(count)
        c_node, d_node = np.empty((count, nodes)), np.empty((count, nodes))
        far_node = np.empty((count, nodes), dtype=bool)
        a_far_node, b_far_node = np.empty((count, nodes)), np.empty((count, nodes))
        c_turn, d_turn = np.zeros((count, segments)), np.zeros((count, segments))
        for k in range(segments - 1, -1, -1):
            through, turning = crossed[:, k], ~crossed[:, k]
            next_c, next_d = c*decay[:, k], d*decay[:, k] + gain_in[:, k]
            ends = turning & ~self.high_left[k]
            starts = turning & self.high_left[k]
            c_turn[:, k], d_turn[:, k] = np.where(ends, next_c, 0.0), np.where(ends, next_d, 0.0)
            c = np.where(through, next_c, np.where(starts, decay[:, k], 1.0))
            d = np.where(through, next_d, np.where(starts, gain_in[:, k], 0.0))
            far = far & through
            a_far = np.where(starts, a_turn[:, k], np.where(through, a_far, 0.0))
            b_far = np.where(starts, b_turn[:, k], np.where(through, b_far, 0.0))
            if k < nodes:
                c_node[:, k], d_node[:, k], far_node[:, k] = c, d, far
                a_far_node[:, k], b_far_node[:, k] = a_far, b_far
        # Wall side of each accessible interval: the wall emission (E >= -floor), a reflection inside the sheath, or
        # a turning point. A closed orbit repeats both legs.
        photo = orbits.photo(energy, self.wall)
        from_wall = energy >= -self.floor
        c_left, d_left = c_node[:, 0].copy(), d_node[:, 0].copy()
        outward, inward = np.empty((count, nodes)), np.empty((count, nodes))
        for k in range(nodes):
            if k:
                turning = ~crossed[:, k - 1]
                from_wall = from_wall & ~turning
                c_left = np.where(turning, c_turn[:, k - 1], c_left)
                d_left = np.where(turning, d_turn[:, k - 1], d_left)
            open_start = np.where(from_wall, photo, c_left*inward_target + d_left)
            closed_start = np.where(from_wall, photo, (c_left*b_far_node[:, k] + d_left)
                                    / np.maximum(1 - c_left*a_far_node[:, k], 1e-300))
            start = np.where(far_node[:, k], open_start, closed_start)
            turned = np.where(far_node[:, k], inward_target, a_far_node[:, k]*start + b_far_node[:, k])
            outward[:, k] = a_node[:, k]*start + b_node[:, k]
            inward[:, k] = c_node[:, k]*turned + d_node[:, k]
        return outward, inward

    def legs(self, energy, node):
        energy = np.asarray(energy, dtype=float)
        outward, inward = self.both(energy.ravel())
        return outward[:, node].reshape(energy.shape), inward[:, node].reshape(energy.shape)

    def node_fluxes(self):
        orbits = self.orbits
        energy, weight = self._panels(self.cuts)
        lower = np.repeat(self.cuts[:-1], self.px.size)
        reach = lower[:, None] >= -self.potential[None, :] - 1e-12*(1 + np.abs(self.potential[None, :]))
        outward, inward = self.both(energy)
        flux = 0.5*np.sum(np.where(reach, weight[:, None]*(inward - outward), 0.0), axis=0)
        speed = orbits.tail_q
        outward, inward = self.both(self.top + speed*speed)
        return flux + (orbits.tail_weights*speed) @ (inward - outward)

    def node_density(self, node):
        return float(self.densities([node])[0])

    def densities(self, nodes=None):
        """Electron density at the given outer nodes (all by default), with the orbits of several nodes followed
        together."""
        orbits = self.orbits
        nodes = list(range(self.potential.size) if nodes is None else nodes)
        panels = [self._speed_panels(float(self.potential[k]), -float(self.potential[k])) for k in nodes]
        tails = []
        for k in nodes:
            potential = float(self.potential[k])
            speed = math.sqrt(max(self.top + potential, 0.0)) + orbits.tail_q
            tails.append(speed*speed - potential)
        values = np.empty(len(nodes))
        start = 0
        while start < len(nodes):
            # A few thousand far energies at a time bound the arrays (energy, node) of the sweeps.
            stop, size = start, 0
            while stop < len(nodes) and (stop == start or size + panels[stop][0].size + tails[stop].size <= 6000):
                size += panels[stop][0].size + tails[stop].size
                stop += 1
            energy = np.concatenate([np.r_[panels[i][0], tails[i]] for i in range(start, stop)])
            outward, inward = self.both(energy)
            offset = 0
            for i in range(start, stop):
                k, (_, weight) = nodes[i], panels[i]
                body = slice(offset, offset + weight.size)
                tail = slice(offset + weight.size, offset + weight.size + tails[i].size)
                offset = tail.stop
                psi = np.asarray(-float(self.potential[k]))
                # Above the cut energies the incoming far electrons keep their far value.
                values[i] = (np.dot(weight, outward[body, k] + inward[body, k])
                             + np.dot(orbits.tail_weights, outward[tail, k] - orbits.wind(tails[i], -1))
                             + orbits.passing(psi, self.top, 1) + orbits.passing(psi, self.top, -1))
            start = stop
        return values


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
