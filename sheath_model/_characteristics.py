"""Velocity quadrature and particle characteristics of a planar Vlasov column."""

import math

import numpy as np


def _quiet_rule(sequence, surface):
    """4D Sobol net with a linear scramble and an independent shift per block.

    The ordering also matters. Apply the generating matrices directly to
    the binary spatial or launch-time index, so every dyadic sub-block
    still samples velocity space. Directions use x+1, x²+x+1, x³+x+1.
    """
    state = (104729 * sequence + (155921 if surface else 1)) % 2147483646 + 1

    def word():
        nonlocal state
        state = (16807 * state) % 2147483647
        return state >> 1

    directions = np.empty((14, 4), dtype=np.int64)
    for j, (degree, initial) in enumerate(((0, ()), (1, (1,)), (2, (1, 3)), (3, (1, 3, 1)))):
        lower = [2**i | (word() & (2**i - 1)) for i in range(29, -1, -1)]
        v = []
        for k in range(14):
            if degree == 0:
                q = 1 << (29-k)
            elif k < degree:
                q = initial[k] << (29-k)
            else:
                q = v[k-degree] ^ (v[k-degree] >> degree)
                if degree > 1:
                    q ^= v[k-degree+1]
            v.append(q)
            r = 0
            for i, mask in enumerate(lower):
                if q & (1 << (29-i)):
                    r ^= mask
            directions[k, j] = r
    data = np.zeros((2**14, 4), dtype=np.int64)
    for k, change in enumerate(directions):
        n = 2**k
        data[n:2*n] = data[:n] ^ change
    while True:
        shift = [word() for _ in range(4)]
        yield ((data ^ shift) + 0.5).T * 2.**-30


def wind_samples(number, sequence, components, cosine, sine):
    """Return the three components relative to the bulk wind.

    Component selection and one uniform variate share coordinate zero
    using an inverse mixture CDF. A Box-Muller pair supplies a parallel
    and a transverse Gaussian. The second pair supplies the other one.
    """
    density, tpar, tperp, drift = components.T
    edges = np.r_[0., np.cumsum(density)]
    edges /= edges[-1]
    v = np.empty((3, number))
    rule = _quiet_rule(sequence, False)
    for lo in range(0, number, 16384):
        stop = min(lo + 16384, number)
        mix, azimuth, u, w = next(rule)[:, :stop-lo]
        i = np.searchsorted(edges[1:], mix, side='right')
        p = (mix-edges[i])/(edges[i+1]-edges[i])
        # An exact hit on a cumulative edge is possible on a digital grid.
        p = np.maximum(p, 2.**-31)
        radius = np.sqrt(-2*np.log(p))
        par = drift[i] + np.sqrt(tpar[i])*radius*np.cos(2*math.pi*azimuth)
        tangent = np.sqrt(tperp[i])*radius*np.sin(2*math.pi*azimuth)
        v[0, lo:stop] = cosine*par - sine*tangent
        v[1, lo:stop] = sine*par + cosine*tangent
        v[2, lo:stop] = np.sqrt(-2*tperp[i]*np.log(u))*np.cos(2*math.pi*w)
    return v


def emitted_samples(number, sequence, temperature_ratio, shells):
    """Flux-weighted outward velocities in the body frame."""
    v = np.empty((3, number))
    rule = _quiet_rule(sequence, True)
    if shells is not None:
        edges, mass = shells
    for lo in range(0, number, 16384):
        stop = min(lo + 16384, number)
        a, b, u, w = next(rule)[:, :stop-lo]
        if shells is None:
            normal = np.sqrt(-2*temperature_ratio*np.log(a))
            r = np.sqrt(-2*temperature_ratio*np.log(b))
        else:
            i = np.searchsorted(mass, a, side='right')
            # Constant phase density in each shell: E² and cos²(theta)
            # are independent uniforms, K_normal = E cos²(theta).
            energy = np.sqrt((1-b)*edges[i]**2+b*edges[i+1]**2)
            normal = np.sqrt(2*energy*u)
            r = np.sqrt(2*energy*(1-u))
        v[0, lo:stop] = normal
        v[1, lo:stop] = r*np.cos(2*math.pi*w)
        v[2, lo:stop] = r*np.sin(2*math.pi*w)
    return v


def advance(v, dt, field, omega, cosine, sine):
    """Rotate around B, kick by the normal electric field, rotate again.

    v = (v_body - U) in a right-handed basis with B along (c, s, 0).
    The signed electron angular speed is +e B / m in this convention.
    """
    angle = omega * dt
    c = np.cos(angle)
    s = np.sin(angle)
    f = field * dt
    y = sine*cosine*(1-c)
    a = sine*np.cos(0.5*angle)
    u, w, z = v
    return np.array([(1-sine*sine*(1-c))*u + y*w + (sine*s)*z - (cosine*cosine + sine*a)*f,
                     y*u + (1-cosine*cosine*(1-c))*w - (cosine*s)*z + cosine*(a-sine)*f,
                     -sine*s*u + cosine*s*w + c*z + sine*np.sin(.5*angle)*f])


def volume_field(x, cells, per_cell, spacing, surface):
    """Enforce Gauss's law from the floating wall, with no field reset.

    The surface field and cumulative volume charge give the face field.
    Linear assignment and its adjoint interpolation use node fields
    averaged on the two sides of each deposited charge.
    """
    i = x.astype(np.intp)
    frac = x-i
    counts = (np.bincount(i, 1-frac, minlength=cells+1)
              + np.bincount(i+1, frac, minlength=cells+1))
    charge = 1-counts/per_cell
    charge[0] -= 0.5
    charge[-1] -= 0.5
    charge *= spacing
    faces = np.cumsum(charge) + surface
    return faces - 0.5*charge, faces[:-1], counts



def _record(events, ids, old, new, lateral_velocity, time, dt, limit, height, cells):
    """Save only the first excursion beyond height for each surface characteristic."""
    start, back, absorbed, cut, y, z = events
    launch = (old < height) & (new >= height) & (start[ids] < 0)
    inward = (old >= height) & (new < height) & (back[ids] < 0)
    crossings = launch | inward
    interval = np.broadcast_to(dt, new.shape)
    when = np.broadcast_to(time, new.shape)
    progress = np.zeros_like(new)
    progress[crossings] = when[crossings] + interval[crossings]*(
        (height-np.broadcast_to(old, new.shape)[crossings])/(new[crossings]-np.broadcast_to(old, new.shape)[crossings]))
    start[ids[launch]] = progress[launch]
    active = (start[ids] >= 0) & (back[ids] < 0)
    elapsed = np.where(inward, progress, limit) - np.maximum(when, start[ids])
    y[ids[active]] += lateral_velocity[0, active]*elapsed[active]
    z[ids[active]] += lateral_velocity[1, active]*elapsed[active]
    back[ids[inward]] = progress[inward]
    hit = (new <= 0) & (start[ids] >= 0)
    if np.any(hit):
        absorbed[ids[hit]] = limit - interval[hit]*new[hit]/(new[hit]-np.broadcast_to(old, new.shape)[hit])
    cut[ids[new >= cells]] = limit


def move(population, electric, cells, time, dt, grid, velocity, rotation, height, events):
    """One staggered step. Keep only characteristics in the shrinking integration interval."""
    x, v, ids = population
    i = x.astype(np.intp)
    field = electric[i] + (x-i)*(electric[i+1]-electric[i])
    v = advance(v, dt, field, *rotation)
    new = x + dt*grid*(v[0]+velocity[0])
    if ids is not None:
        _record(events, ids, x, new, v[1:]+velocity[1:, None], time-dt, dt, time, height, cells)
    losses = np.count_nonzero(new <= 0)
    keep = (new > 0) & (new < cells)
    if np.all(keep):
        return (new, v, ids), losses
    return (new[keep], v[:, keep], None if ids is None else ids[keep]), losses


def inject(population, launch, before, after, rate, surface, cells, time, dt, grid, velocity,
           rotation, height, events):
    """Partial first step with the preceding wall field. Velocity at the common half-step."""
    if before == after:
        return population, 0
    x, v, ids = population
    index = np.arange(before, after)
    duration = np.maximum(0., time - (index+.5)/rate)
    initial = launch[:, before:after] - velocity[:, None]
    final = advance(initial, duration, surface, *rotation)
    mean = (initial+final)*0.5 + velocity[:, None]
    new = duration*grid*mean[0]
    _record(events, index, 0., new, mean[1:], time-duration, duration, time, height, cells)
    hit = (new <= 0) & (duration > 0)
    keep = ~hit & (new < cells)
    half = advance(initial[:, keep], duration[keep]-.5*dt, surface, *rotation)
    return (np.r_[x, new[keep]], np.c_[v, half], np.r_[ids, index[keep]]), np.count_nonzero(hit)

