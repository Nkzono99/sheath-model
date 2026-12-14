"""Reference quadrature and characteristic updates for a planar Vlasov column."""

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
