"""Conservative one-dimensional phase-space transport for a newly connected plasma.

The value in a cell is the number density in its velocity bin, averaged
over the spatial cell. Speeds are signed and positive away from the wall.
"""

import numpy as np


def _positive_parabola(f, slope, curve):
    """Limit the three Bernstein coefficients without changing the mean.

    In local coordinates 0 <= x <= 1 the reconstruction is
    f + slope*(2*x-1) + curve*(6*x*x-6*x+1). Its Bernstein ordinates
    are f+curve +/- slope and f-2*curve.
    """
    decrement = np.maximum(np.abs(slope) - curve, 2 * curve)
    steep = decrement > f
    scale = f[steep] / decrement[steep]
    slope[steep] *= scale
    curve[steep] *= scale


def _partition(f, slope, curve, g, gs, gc):
    """Split a spatial parabola into wall and wind contributions.

    Clip the three Bernstein ordinates of the wall contribution to their
    total values. Restore its mean by scaling either it or its complement.
    Both reconstructions then satisfy the same positive outflow bound.
    """
    # An endpoint of the limited total can round slightly below zero.
    left = np.maximum(0., np.minimum(g - gs + gc, f - slope + curve))
    middle = np.maximum(0., np.minimum(g - 2*gc, f - 2*curve))
    right = np.maximum(0., np.minimum(g + gs + gc, f + slope + curve))
    mean = (left + middle + right) / 3
    excess = mean >= g
    target = np.where(excess, g, f - g)
    current = np.where(excess, mean, f - mean)
    scale = np.divide(target, current, out=np.ones_like(g), where=current > 0.)
    rest = np.where(excess, 0., 1 - scale)
    return .5*scale*(right - left) + rest*slope, .5*scale*(mean - middle) + rest*curve


class Streaming:
    """Precompute the departure point of every cell face for each velocity."""

    def __init__(self, z, velocity, dt, wind, emitted):
        dx = np.diff(z)
        self.dx = dx[:, None]
        self.left = np.r_[1., dx[:-1] / dx[1:]][:, None]
        self.right = np.r_[dx[1:] / dx[:-1], 1.][:, None]
        self.inward = velocity < 0
        self.wind, self.emitted = wind, emitted
        x = z[:, None] - velocity * dt
        k = np.clip(np.searchsorted(z, x, side="right") - 1, 0, len(dx) - 1)
        q = np.clip((x - z[k]) / dx[k], 0, 1)
        self.index = k * velocity.size + np.arange(velocity.size)
        self.base = dx[k] * q
        self.linear = -self.base * (1 - q)
        self.quadratic = self.linear * (2 * q - 1)
        # Only the entering half of each distribution is prescribed.
        self.exterior = np.minimum(x, 0)
        self.background = dt * np.dot(velocity, wind)
        self.net_inflow = np.zeros_like(wind, dtype=float)
        # Upwind diffusion proportional to |v| gives a spurious number
        # flux from a velocity shift of a drifting wind. On a coarse
        # grid this can drive plasma oscillations. Use a quadratic majorant
        # of |v| with integral(bound * wind') = 0 for any wind of mean u.
        # Only the *extra* diffusion on the jump of the parabolas is added.
        u = np.dot(velocity, wind) / wind.sum()
        sigma = np.sqrt(np.dot((velocity - u)**2, wind) / wind.sum())
        bound = abs(u) + .5 * (sigma + (velocity - u)**2 / sigma)
        # For a nonnegative parabola each endpoint is <= 3 cell means.
        # Limit both outflows together with the original swept volume.
        cap = np.minimum(dx[1:], dx[:-1])[:, None] / 3
        self.jump = .5 * np.maximum(0., np.minimum(dt * bound, cap) - dt * np.abs(velocity))
        self.primitive = np.empty_like(x)
        self.primitive[-1] = 0

    def _reconstruct(self, f, wind):
        dl, dr = np.empty_like(f), np.empty_like(f)
        dl[1:] = f[:-1] - f[1:]
        dr[:-1] = -dl[1:]
        dl[0] = np.where(self.inward, -dr[0], self.emitted - f[0])
        dr[-1] = np.where(self.inward, wind - f[-1], -dl[-1])
        # Integrate the polynomial over both neighbours, including the change
        # in spacing. The linear and quadratic coefficients have zero mean.
        right = dr / (1 + self.right)
        curve = 0.5 * (dl / (1 + self.left) + right) / (1 + self.left + self.right)
        slope = right - (1 + 2 * self.right) * curve
        return slope, curve

    def advance(self, f, wall=None):
        """Remap the total, optionally tracking the part emitted at the wall."""
        slope, curve = self._reconstruct(f, self.wind)
        _positive_parabola(f, slope, curve)
        moved, transfer = self._remap(f, slope, curve, self.wind, self.background, self.net_inflow)
        if wall is None:
            return moved, transfer
        gs, gc = _partition(f, slope, curve, wall, *self._reconstruct(wall, 0.))
        g, net = self._remap(wall, gs, gc, 0., 0.)
        return moved, transfer, np.minimum(g, moved), net

    def _remap(self, f, slope, curve, wind, background, net_inflow=None):
        # Differences of the same primitive implement both continuity and
        # the face currents even for flights across multiple cells.
        # Integrate only the perturbation from the undisturbed end, so a
        # long uniform far column cannot contaminate the small outer field.
        delta = f - wind
        np.cumsum((-delta * self.dx)[::-1], axis=0, out=self.primitive[-2::-1])
        at = np.take(self.primitive, self.index)
        at += self.base * np.take(delta, self.index)
        at += self.linear * np.take(slope, self.index)
        at += self.quadratic * np.take(curve, self.index)
        at += self.exterior * (self.emitted - wind)
        # Leave the prescribed boundary spectra and multi-cell flights
        # intact. Use the same corrected flux in Ampere and continuity.
        right = f[1:] - slope[1:] + curve[1:]
        left = f[:-1] + slope[:-1] + curve[:-1]
        at[1:-1] += self.jump * (right - left)
        if net_inflow is not None:
            # Per velocity bin, over the entire run. The background flux
            # is identical at both ends and the last primitive is zero.
            net_inflow += (self.primitive[0] - at[0]) + at[-1]
        moved = np.maximum(wind + np.diff(at, axis=0) / self.dx, 0.)
        return moved, background + (self.primitive - at).sum(axis=1)


def accelerate(f, shift, wall=None):
    """Translate each velocity column by shift bins and measure cutoff losses.

    Retain overflow in the last bin for exact charge balance. The caller
    rejects a significant accumulated overflow.
    """
    reverse = shift < 0
    f[reverse] = f[reverse, ::-1]
    distance = np.abs(shift)
    if not np.all(distance < f.shape[1]):
        raise ArithmeticError("Acceleration left the velocity grid")
    whole = distance.astype(int)
    q = (distance - whole)[:, None]
    # Write the parabolic correction as a difference of face terms.
    # Limit each shared term once. Then 0 <= transfer <= f AND its sum
    # stays q*sum(f), i.e. the electric impulse is exact before cutoff.
    transfer = _fractional_transfer(f, q)
    if wall is not None:
        # Limit the amount transported from each bin so both origins
        # fit into its departing AND remaining content. This partition
        # has no influence on the electric impulse of the total.
        wall[reverse] = wall[reverse, ::-1]
        part = np.clip(_fractional_transfer(wall, q), transfer - (f - wall), transfer)
        np.clip(part, 0., wall, out=part)
        _shift_bins(wall, part, whole, reverse)
    loss = _shift_bins(f, transfer, whole, reverse)
    if wall is not None:
        np.minimum(wall, f, out=wall)
    return loss


def _fractional_transfer(f, q):
    left, right = f[:, :-1], f[:, 1:]
    correction = q * (1 - q) / 6 * ((1 + q) * left + (2 - q) * right)
    np.minimum(correction, (1 - q) * left, out=correction)
    np.minimum(correction, q * right, out=correction)
    transfer = q * f
    transfer[:, 1:] -= correction
    transfer[:, :-1] += correction
    return transfer


def _shift_bins(f, transfer, whole, reverse):
    overflow = transfer[:, -1].copy()
    transfer[:, -1] = 0.
    f -= transfer
    f[:, 1:] += transfer[:, :-1]
    for i in np.flatnonzero(whole):
        k = whole[i]
        tail = f[i, -k:].sum()
        # The partial transfer from bin -k-1 is already included in tail.
        overflow[i] = tail
        f[i, k:] = f[i, :-k]
        f[i, :k] = 0.
        f[i, -1] += tail
    np.maximum(f, 0., out=f)
    f[reverse] = f[reverse, ::-1]
    return np.max(overflow)


def _ion_flux(n, momentum, fraction, inlet, sound2):
    """Reconstruct the right state at each face of a supersonic inward flow."""
    if not (np.all(n > 0.) and np.all(momentum < -np.sqrt(sound2) * n)):
        raise ArithmeticError("Ion flow lost the inward supersonic branch")
    density, flux = n.copy(), momentum.copy()
    density[:-1] -= fraction * np.diff(n)
    flux[:-1] -= fraction * np.diff(momentum)
    if not (np.all(density > 0.) and np.all(flux < -np.sqrt(sound2) * density)):
        raise ArithmeticError("Ion flow lost the inward supersonic branch")
    stress = flux**2 / density + sound2 * density
    return np.r_[flux, -inlet], np.r_[stress, inlet**2 + sound2]


def ion_stream(n, momentum, dx, dt, inlet, sound2):
    """Two-stage conservative transport of isothermal ion mass and momentum."""
    fraction = dx[:-1] / (dx[:-1] + dx[1:])
    scale = dt / dx
    j, p = _ion_flux(n, momentum, fraction, inlet, sound2)
    if np.any(scale * (np.sqrt(sound2) - momentum / n) >= 0.5):
        raise ArithmeticError("Ion transit is under-resolved. Reduce the time step")
    j1, p1 = _ion_flux(n - scale * np.diff(j), momentum - scale * np.diff(p),
                       fraction, inlet, sound2)
    flux = (j + j1) * 0.5
    n1 = n - scale * np.diff(flux)
    momentum1 = momentum - 0.5 * scale * np.diff(p + p1)
    if not (np.all(n1 > 0.) and np.all(momentum1 < -np.sqrt(sound2) * n1)):
        raise ArithmeticError("Ion flow lost the inward supersonic branch")
    return n1, momentum1, flux

