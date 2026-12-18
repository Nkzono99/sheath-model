/*
 * Interactive figures for the sheath-model site.
 *
 * A Markdown page places <div class="sm-widget" data-widget="NAME"></div>; this script fills it.
 * GitHub shows the empty element as nothing, so the same Markdown serves both places.
 *
 *   steady-populations Cross-flow model, inner layer of Type A/B/C: particles moving in the solved
 *                      potential and the local normal velocity distribution at a chosen height
 *                      (examples/steady_populations_data.py).
 *   zhao-populations   The same view for the Zhao model Type A/B/C.
 *   branch-ratio       Fixed-reservoir local test: the neutral valley and the phase-space density
 *                      ratio R for a drifting Maxwellian wind and half-Maxwellian emission.
 *   steady-projection  A mode carried across a sunlit disk, seen from the side and from above.
 *   outer-replacement  Fixed-reservoir A: outgoing electrons replaced along tau at a fixed rate in time or in
 *                      distance (a toggle).
 *   type-explorer      Type over emission current and electron temperature, with the whole potential
 *                      profile (data-model="fixed" or "zhao"; examples/branch_explorer_data.py).
 *   diurnal-explorer   Day-night switch: the solved plane at each solar elevation, laid around the Moon
 *                      (examples/diurnal_explorer_data.py).
 *
 * Velocities inside the physics functions are in sqrt(eV) (v = w * sqrt(2e/m_e)) and
 * distributions are per sqrt(eV), as in sheath_model.branch. Node can load this file to test them.
 */
(function () {
  "use strict";

  const QE = 1.602176634e-19;
  const ME = 9.1093837015e-31;
  const MP = 1.67262192369e-27;
  const UNIT = Math.sqrt((2 * QE) / ME); // m/s per sqrt(eV)
  const SQRT_PI = Math.sqrt(Math.PI);

  // ---------------------------------------------------------------- numerics

  /** exp(x^2) erfc(x); relative error below 1.2e-7 (Numerical Recipes erfcc). */
  function erfcx(x) {
    if (x < 0) return 2 * Math.exp(x * x) - erfcx(-x);
    const t = 1 / (1 + 0.5 * x);
    return t * Math.exp(-1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
      + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  }

  function erfc(x) {
    return x >= 0 ? Math.exp(-x * x) * erfcx(x) : 2 - Math.exp(-x * x) * erfcx(-x);
  }

  function gaussLegendre(n) {
    const x = new Float64Array(n);
    const w = new Float64Array(n);
    for (let i = 0; i < (n + 1) >> 1; i++) {
      let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
      let previous;
      let derivative;
      do {
        let p1 = 1;
        let p2 = 0;
        for (let j = 1; j <= n; j++) {
          const p3 = p2;
          p2 = p1;
          p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
        }
        derivative = (n * (z * p1 - p2)) / (z * z - 1);
        previous = z;
        z = previous - p1 / derivative;
      } while (Math.abs(z - previous) > 1e-15);
      x[i] = (1 - z) / 2;
      x[n - 1 - i] = (1 + z) / 2;
      w[i] = w[n - 1 - i] = 1 / ((1 - z * z) * derivative * derivative);
    }
    return { x, w }; // nodes and weights on [0, 1]
  }

  const GAUSS24 = gaussLegendre(24);

  function integratePanels(f, edges) {
    let total = 0;
    for (let k = 0; k + 1 < edges.length; k++) {
      const width = edges[k + 1] - edges[k];
      if (!(width > 0)) continue;
      for (let i = 0; i < GAUSS24.x.length; i++) total += GAUSS24.w[i] * width * f(edges[k] + width * GAUSS24.x[i]);
    }
    return total;
  }

  /** Root of a bracketing function by bisection, to an absolute tolerance. */
  function bisect(f, a, b, tol) {
    let fa = f(a);
    if (fa === 0) return a;
    for (let i = 0; i < 200 && b - a > tol; i++) {
      const m = 0.5 * (a + b);
      const fm = f(m);
      if (fm === 0) return m;
      if (Math.sign(fm) === Math.sign(fa)) {
        a = m;
        fa = fm;
      } else {
        b = m;
      }
    }
    return 0.5 * (a + b);
  }

  function interp(x, xs, ys) {
    const n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= x) lo = mid;
      else hi = mid;
    }
    const t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + t * (ys[hi] - ys[lo]);
  }

  function linspace(a, b, n) {
    return Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  }

  function trapezoid(ys, xs) {
    let total = 0;
    for (let i = 1; i < xs.length; i++) total += 0.5 * (ys[i] + ys[i - 1]) * (xs[i] - xs[i - 1]);
    return total;
  }

  // ------------------------------------------------------------------ physics

  /** n_i / n_i,inf on the supersonic branch connected to the upstream (sheath_model.ion_density_ratio). */
  function ionDensityRatio(phi, entryEv, pressureEv) {
    const k = entryEv;
    const a = pressureEv;
    if (!(k > 0) || a < 0 || 2 * k <= a) throw new RangeError("ions must enter faster than the ion sound speed");
    if (a === 0) {
      if (phi >= k) throw new RangeError("potential blocks the ion flow");
      return 1 / Math.sqrt(1 - phi / k);
    }
    if (phi === 0) return 1;
    let lower = phi >= 0 ? 0 : -0.5 * Math.log1p((2 * Math.abs(phi)) / k) - 1;
    let upper = phi >= 0 ? 0.5 * Math.log((2 * k) / a) : 0;
    for (let i = 0; i < 64; i++) {
      const mid = 0.5 * (lower + upper);
      const residual = k * Math.expm1(-2 * mid) + a * mid + phi;
      if (residual > 0) lower = mid;
      else upper = mid;
    }
    return Math.exp(0.5 * (lower + upper));
  }

  /**
   * Fixed far reservoir: one drifting Maxwellian (density n, temperature T, drift toward the wall),
   * neutral ions of normal speed u and a half-Maxwellian emission of flux and temperature.
   */
  function makeReservoir(p) {
    const n = p.densityM3;
    const T = p.electronTemperatureEv;
    const drift = p.electronDriftMps / UNIT;
    const thermal = Math.sqrt(T);
    const ionEnergy = (MP * p.ionSpeedMps * p.ionSpeedMps) / (2 * QE);
    const ionPressure = p.ionPressureFactor * p.ionTemperatureEv;
    const r = {
      n, T, drift, thermal, ionEnergy, ionPressure,
      ionFlux: n * p.ionSpeedMps,
      emissionFlux: p.emissionFluxM2S,
      emissionT: p.emissionTemperatureEv,
      phase(w) {
        return (n / Math.sqrt(Math.PI * T)) * Math.exp(-((w - drift) ** 2) / T);
      },
      inwardFlux(depth) {
        const cut = (Math.sqrt(depth) - drift) / thermal;
        return ((n * UNIT) / 2) * ((thermal / SQRT_PI) * Math.exp(-cut * cut) + drift * erfc(cut));
      },
      passingDensity(depth) {
        if (drift === 0) return 0.5 * n * Math.exp(-depth / T);
        const cuts = [];
        for (let k = -12; k <= 12; k += 2) {
          const s = Math.max(0, drift + thermal * k);
          cuts.push(Math.sqrt(Math.max(s * s - depth, 0)));
        }
        if (cuts[cuts.length - 1] === 0) return 0;
        return integratePanels((v) => r.phase(Math.sqrt(v * v + depth)), cuts);
      },
      ionDensity(phi) {
        return n * ionDensityRatio(phi, ionEnergy, ionPressure);
      },
    };
    return r;
  }

  /**
   * The local test of sheath_model.classify_branch for Maxwellian inputs. Returns the neutral valley
   * depth, the emission barrier, R and the factors of R = (1 - Gamma_i/Gamma_in) T_bg,eff/T_em,eff.
   */
  function classifyBranch(p, options) {
    const opts = Object.assign({ scanPoints: 96, ratioTolerance: 1e-7 }, options);
    const res = makeReservoir(p);
    const total = res.emissionFlux;
    if (!(total > 0)) return { outcome: "no_current" };
    const balance = (d) => res.inwardFlux(d) - res.ionFlux;
    if (balance(0) <= 0) return { outcome: "no_current" };
    let high = 1;
    while (balance(high) > 0 && high < 1e12) high *= 2;
    if (balance(high) > 0) return { outcome: "unresolved" };
    const hi = bisect(balance, 0, high, 1e-13 * high);
    const lo = balance(0) > total ? bisect((d) => balance(d) - total, 0, hi, 1e-13 * hi) : 0;
    const emissionDensity = (flux) => (flux / UNIT) * Math.sqrt(Math.PI / res.emissionT);
    const evaluate = (d) => {
      const flux = balance(d);
      const wind = res.passingDensity(d);
      const ions = res.ionDensity(-d);
      const emitted = flux > 0 ? emissionDensity(Math.min(flux, total)) : 0;
      return { excess: wind + emitted - ions, wind, emitted, ions, flux };
    };
    const fractions = new Set(linspace(0, 1, opts.scanPoints));
    for (let i = 0; i < 25; i++) {
      const g = 1e-10 * Math.pow(0.1 / 1e-10, i / 24);
      fractions.add(g);
      fractions.add(1 - g);
    }
    const depths = Array.from(fractions).sort((a, b) => a - b)
      .map((f) => lo + (hi - lo) * Math.min(Math.max(f, 1e-12), 1 - 1e-12));
    const scan = depths.map((d) => Object.assign({ depth: d }, evaluate(d)));
    const nonzero = scan.filter((s) => s.excess !== 0);
    const changes = [];
    for (let i = 0; i + 1 < nonzero.length; i++) {
      if (Math.sign(nonzero[i].excess) !== Math.sign(nonzero[i + 1].excess)) changes.push(i);
    }
    const base = { scan, lo, hi, reservoir: res };
    if (changes.length !== 1) {
      return Object.assign(base, { outcome: scan.every((s) => s.excess < 0) ? "no_minimum" : "unresolved" });
    }
    const index = changes[0];
    if (nonzero[index].excess < 0) return Object.assign(base, { outcome: "unresolved" });
    const depth = bisect((d) => evaluate(d).excess, nonzero[index].depth, nonzero[index + 1].depth, 1e-14);
    const at = evaluate(depth);
    const escape = at.flux;
    const barrier = res.emissionT * Math.log(total / escape);
    const photoEdge = (2 * (escape / res.emissionT)) / UNIT;
    const windEdge = res.phase(Math.sqrt(depth));
    const ratio = windEdge ? photoEdge / windEdge : Infinity;
    const u = res.drift / res.thermal;
    const b = Math.sqrt(depth / res.T);
    const windTemperature = res.T * (1 + SQRT_PI * u * erfcx(b - u));
    const outcome = Math.abs(ratio - 1) <= opts.ratioTolerance ? "marginal" : ratio > 1 ? "A" : "B";
    return Object.assign(base, {
      outcome, depth, barrier, ratio, photoEdge, windEdge,
      windDensity: at.wind, emittedDensity: at.emitted, ionDensity: at.ions,
      escapeFlux: escape, inwardFlux: res.inwardFlux(depth),
      windTemperature, emissionTemperature: res.emissionT,
    });
  }

  /**
   * Outer region of a fixed-reservoir A solution (examples/plot_replacement.py, class Replacement).
   * Outgoing far electrons that turned at tau_turn and emitted electrons that left the edge at tau = 0 relax toward
   * the far outgoing distribution as exp(-theta). In time (law "time"), theta = int sqrt(T_e) dtau / w is the time
   * spent on the way and slow electrons are replaced first; in distance, theta is the path length in tau for every
   * speed. Orbits below the far 0 V are closed and hold the far zero-speed value.
   */
  function makeReplacement(data, law = "time") {
    const v = data.inputs;
    const n = v.density_m3;
    const T = v.electron_temperature_ev;
    const clock = Math.sqrt(T);
    const drift = v.electron_drift_mps / UNIT;
    const tau = data.outer[law].tau;
    const psi = data.outer[law].potential_v.map((phi) => -phi);
    const psiUp = psi.slice().reverse();
    const tauUp = tau.slice().reverse();
    const depth = -data.minimum_potential_v;
    const wall = data.wall_potential_v;
    const wind = (s) => (n / Math.sqrt(Math.PI * T)) * Math.exp(-((s - drift) ** 2) / T);
    const photo = (k) => (k >= 0 ? ((2 * v.emission_flux_m2_s) / (v.emission_temperature_ev * UNIT))
      * Math.exp(-k / v.emission_temperature_ev) : 0);
    const depthAt = (t) => (t >= tau[tau.length - 1] ? 0 : interp(t, tau, psi));
    // Replacement exponent from start to end at far energy E: the potential is linear between the nodes, where the
    // time over a piece is its length over the mean speed.
    function residence(energy, start, end) {
      if (law === "distance") return Math.max(end - start, 0);
      let theta = 0;
      let a = start;
      let sa = Math.sqrt(Math.max(energy - depthAt(a), 0));
      for (let i = 0; i <= tau.length && a < end; i++) {
        const b = i < tau.length ? Math.min(tau[i], end) : end;
        if (b <= a) continue;
        const sb = Math.sqrt(Math.max(energy - depthAt(b), 0));
        theta += (2 * clock * (b - a)) / Math.max(sa + sb, 1e-150);
        a = b;
        sa = sb;
      }
      return theta;
    }
    return {
      data, depth, depthAt,
      parts(t, w) {
        const local = depthAt(t);
        const energy = local + w * w;
        const s = Math.sqrt(Math.max(energy, 0));
        if (w < 0) return { blue: wind(s), green: 0, yellow: 0, orange: 0, target: wind(s) };
        const target = wind(-s);
        if (energy < 0) return { blue: 0, green: 0, yellow: target, orange: 0, target };
        if (energy < depth) {
          const keep = Math.exp(-residence(energy, Math.min(interp(energy, psiUp, tauUp), t), t));
          return { blue: 0, green: wind(s) * keep, yellow: target * (1 - keep), orange: 0, target };
        }
        const keep = Math.exp(-residence(energy, 0, t));
        return { blue: 0, green: 0, yellow: target * (1 - keep), orange: photo(energy + wall) * keep, target };
      },
      /** Fraction of the escaping emitted flux not yet replaced at t (the flux is conserved along an orbit). */
      emissionLeft(t) {
        const local = depthAt(t);
        const cut = Math.sqrt(Math.max(depth - local, 0));
        const ws = [cut, ...linspace(0, 1, 600).map((x) => cut + 1e-9 * Math.pow(4e10, x))];
        const flux = ws.map((w) => w * photo(local + w * w + wall));
        const left = ws.map((w, i) => flux[i] * Math.exp(-residence(local + w * w, 0, t)));
        return trapezoid(left, ws) / trapezoid(flux, ws);
      },
    };
  }

  /**
   * Zhao-model local distributions at a height, per sqrt(eV) and absolute density [m^-3].
   * Background: upstream Maxwellian of normalization Ne and temperature T (no drift).
   * Emission: wall half Maxwellian of normalization Nem (outward wall density Nem/2) and temperature Tem.
   */
  function zhaoParts(model, z, w) {
    const phi = model.potential(z);
    const upper = z >= model.turningHeight; // upstream of the minimum (whole domain for C, none for B)
    const lowest = model.phiMin;
    const out = { bgIn: 0, bgOut: 0, emOut: 0, emBack: 0 };
    const far2 = w * w - phi; // far kinetic energy of a background electron
    const bg = far2 >= 0 ? (model.Ne / Math.sqrt(Math.PI * model.T)) * Math.exp(-far2 / model.T) : 0;
    if (w < 0) {
      if (far2 >= (upper ? 0 : -lowest)) out.bgIn = bg;
    } else if (upper && far2 >= 0 && far2 < -lowest) {
      out.bgOut = bg;
    }
    const k = w * w + model.phiH - phi; // wall normal energy of an emitted electron
    if (k >= 0) {
      const em = (model.Nem / Math.sqrt(Math.PI * model.Tem)) * Math.exp(-k / model.Tem);
      const barrier = model.phiH - lowest;
      if (w >= 0) {
        if (!upper || model.type === "C" || k >= barrier) out.emOut = em;
      } else if (k < barrier && (!upper || model.type === "B")) {
        out.emBack = em;
      }
    }
    return out;
  }

  /**
   * Inner layer of the cross-flow model (data from examples/steady_populations_data.py): the potential
   * from the wall and the local electron distributions, per sqrt(eV) and absolute density [m^-3].
   * An electron entering at the edge keeps w^2 - phi and carries the tabulated edge distribution; an emitted
   * one keeps the same energy from the wall half Maxwellian. Either is present at a height where no lower
   * potential lies between it and its origin, and turns back where one lies ahead. In Type B the incident
   * electrons slower than the returned speed are emitted electrons that the exterior sent back.
   */
  function makeSteadyLayer(d, wind, emissionEv) {
    const zs = d.z_m;
    const phis = d.potential_v;
    const fields = d.electric_field_v_m;
    const last = zs.length - 1;
    const phiE = d.edge_potential_v;
    const phiW = d.wall_potential_v;
    // Lowest potential at and below, and at and above, each tabulated height. Beyond the table the
    // profile approaches the edge value.
    const below = new Array(zs.length);
    const above = new Array(zs.length);
    for (let i = 0, low = Infinity; i <= last; i++) below[i] = low = Math.min(low, phis[i]);
    for (let i = last, low = phiE; i >= 0; i--) above[i] = low = Math.min(low, phis[i]);
    const potential = (z) => (z > zs[last] ? phiE : interp(z, zs, phis));
    const lows = (z, phi) => {
      if (z >= zs[last]) return [Math.min(below[last], phi), Math.min(phi, phiE)];
      let i = 0;
      let j = last;
      while (j - i > 1) {
        const m = (i + j) >> 1;
        if (zs[m] <= z) i = m;
        else j = m;
      }
      return [Math.min(below[i], phi), Math.min(above[j], phi)];
    };
    // Edge distribution per sqrt(eV) against the inward speed in sqrt(eV): returned emitted electrons below
    // the returned speed, wind electrons above. The two tables are not joined across that speed.
    const speeds = d.inward_speed_mps.map((u) => u / UNIT);
    const values = d.inward_vdf_s_m4.map((f) => f * UNIT);
    const split = d.returned_nodes;
    const tabulated = (u, a, b) => {
      if (b <= a || u > speeds[b - 1]) return 0;
      if (u <= speeds[a]) return values[a];
      let i = a;
      let j = b - 1;
      while (j - i > 1) {
        const m = (i + j) >> 1;
        if (speeds[m] <= u) i = m;
        else j = m;
      }
      return values[i] + ((values[j] - values[i]) * (u - speeds[i])) / (speeds[j] - speeds[i]);
    };
    const returnedSpeed = d.returned_speed_mps / UNIT;
    const emitted = (2 * d.emission_flux_m2_s) / (emissionEv * UNIT);

    function parts(z, w) {
      const phi = potential(z);
      const [lowBelow, lowAbove] = lows(z, phi);
      const out = { bgIn: 0, bgOut: 0, emOut: 0, emBack: 0, emReturned: 0 };
      const e = w * w - phi + phiE; // normal energy at the edge
      if (e >= phiE - lowAbove) {
        const u = Math.sqrt(Math.max(e, 0));
        const back = split > 0 && u < returnedSpeed;
        const f = back ? tabulated(u, 0, split) : tabulated(u, split, speeds.length);
        if (w < 0) {
          if (back) out.emReturned = f;
          else out.bgIn = f;
        } else if (e < phiE - lowBelow && !back) {
          out.bgOut = f;
        }
      }
      const k = w * w + phiW - phi; // normal energy at the wall
      if (k >= phiW - lowBelow) {
        const f = emitted * Math.exp(-k / emissionEv);
        if (w >= 0) out.emOut = f;
        else if (k < phiW - lowAbove) out.emBack = f;
      }
      return out;
    }

    /** Incident electrons that reach the height: their flux [m^-2 s^-1] and a flux-weighted draw. */
    function incidentAt(z) {
      const phi = potential(z);
      const need = phiE - lows(z, phi)[1];
      const cumulative = [];
      let flux = 0;
      for (let i = 0; i < speeds.length; i++) {
        if (speeds[i] * speeds[i] >= need) flux += d.speed_weights_mps[i] * d.inward_speed_mps[i] * d.inward_vdf_s_m4[i];
        cumulative.push(flux);
      }
      const draw = () => {
        const target = Math.random() * flux;
        let i = 0;
        let j = speeds.length - 1;
        while (i < j) {
          const m = (i + j) >> 1;
          if (cumulative[m] > target) j = m;
          else i = m + 1;
        }
        const w2 = Math.max(speeds[i] * speeds[i] + phi - phiE, 0);
        return { kind: i < split ? "em" : "bg", v: -Math.sqrt(w2) * UNIT };
      };
      return { flux, draw };
    }

    return {
      type: d.type, zs, phis, potential, parts, incidentAt,
      field: (z) => (z > zs[last] ? 0 : interp(z, zs, fields)),
      phiH: phiW, phiMin: d.minimum_potential_v, phiEdge: phiE,
      turningHeight: d.type === "A" ? d.minimum_height_m : d.type === "C" ? 0 : Infinity,
      ni: wind.density_m3, ionSpeed: wind.speed_mps, ionDensity: () => 1,
      emissionFlux: d.emission_flux_m2_s, Tem: emissionEv, data: d,
    };
  }

  // ------------------------------------------------- type explorers (data from examples/branch_explorer_data.py)

  /**
   * The A or B curve at a smaller current. For a half-Maxwellian source the densities depend on the
   * current J and the wall potential W only through J exp(-W/T_em), so the curve solved at jMax with
   * its wall lowered by T_em ln(jMax/j) is the solution at j. Returns null below the lowest wall
   * (the valley for A, the quasi-neutral edge for B), where this family ends.
   */
  function cutCurve(curve, j, jMax, tem) {
    const z = curve.z;
    const v = curve.v;
    const w = curve.wall - tem * Math.log(jMax / j);
    let end = 0;
    for (let i = 1; i < v.length; i++) if (v[i] < v[end]) end = i;
    if (w <= v[end]) return null;
    if (w >= v[0]) return { wall: v[0], shift: 0, z: z.slice(), v: v.slice() };
    let k = 1;
    while (k < end && v[k] > w) k++;
    const zw = z[k - 1] + ((z[k] - z[k - 1]) * (v[k - 1] - w)) / (v[k - 1] - v[k]);
    return { wall: w, shift: zw, z: [0, ...z.slice(k).map((a) => a - zw)], v: [w, ...v.slice(k)] };
  }

  /**
   * Thin sheath (metres) and outer region (tau times the replacement length) added as one curve, the
   * common quasi-neutral edge potential subtracted once. A fold edge of B_out is approached algebraically, a
   * regular edge and the other branches exponentially.
   */
  function compositeCurve(row, cut, length, kind) {
    const tau = row.tau;
    const o = row.o;
    const band = row.band;
    const z = cut.z;
    const v = cut.v;
    const n = z.length;
    const far = length * tau[tau.length - 1];
    const xs = new Set([0]);
    for (let i = 0; i <= 400; i++) xs.add(0.01 * Math.pow(far / 0.01, i / 400));
    z.forEach((a) => { if (a <= far) xs.add(a); });
    tau.forEach((t) => xs.add(length * t));
    const x = Array.from(xs).sort((a, b) => a - b);
    const decay = n > 1 ? (v[n - 1] - band) / (v[n - 2] - band) : 0;
    const y = x.map((a) => {
      let inner;
      if (a <= z[n - 1]) inner = interp(a, z, v);
      else if (kind === "B_out" && row.edge !== "regular") inner = band + (v[n - 1] - band) * (z[n - 1] / a) ** 2;
      else if (decay > 0 && decay < 1 && z[n - 1] > z[n - 2]) {
        inner = band + (v[n - 1] - band) * Math.exp((Math.log(decay) * (a - z[n - 1])) / (z[n - 1] - z[n - 2]));
      } else inner = band;
      return inner + interp(a / length, tau, o) - band;
    });
    // The sheath ends where the inner curve is within 2% of its drop from the edge (past the valley in A).
    let k = kind === "A" ? v.indexOf(Math.min(...v)) : 0;
    const drop = Math.abs(v[0] - band);
    while (k < n - 1 && Math.abs(v[k] - band) > 0.02 * drop) k++;
    return { x, y, sheathEnd: z[k] };
  }

  /** Top of the Type C currents: contiguous successes from the lowest sample. */
  function cLimit(samples, top, jMin) {
    const sorted = samples.slice().sort((a, b) => a.j - b.j);
    let last = -1;
    for (let i = 0; i < sorted.length && sorted[i].ok; i++) last = i;
    if (last < 0) return jMin;
    if (last === sorted.length - 1) return top;
    return Math.sqrt(sorted[last].j * sorted[last + 1].j);
  }

  /** Current intervals of one temperature row: [{lo, hi, key}] with key A, B_out, B_nw, C or none. */
  function fixedSegments(row, jMin, jMax) {
    const edge = row.kind ? Math.min(jMax, Math.max(jMin, row.j_edge)) : jMax;
    const top = cLimit(row.c, edge, jMin);
    const segments = [];
    if (top > jMin) segments.push({ lo: jMin, hi: top, key: "C" });
    if (edge > top) segments.push({ lo: top, hi: edge, key: "none" });
    if (row.kind && edge < jMax) segments.push({ lo: edge, hi: jMax, key: row.kind });
    return segments;
  }

  const ZHAO_KEYS = ["none", "A", "B", "A+B", "C", "A+C", "B+C", "A+B+C"];

  /**
   * Lower ends of A and B and the upper end of C. The A minimum reaching the wall is the E_H = 0 end
   * of C, so a C end within the bisection accuracy (2%) of the A end is taken to be that end.
   */
  function zhaoLimits(row, jMin, jMax) {
    const clamp = (j) => Math.min(jMax, Math.max(jMin, j));
    const a = row.A ? clamp(row.A.j_edge) : null;
    const b = row.B ? clamp(row.B.j_edge) : null;
    let c = row.c.some((s) => s.ok) ? cLimit(row.c, jMax, jMin) : null;
    if (c !== null && a !== null && Math.abs(Math.log(c / a)) < 0.02) c = a;
    return { a, b, c };
  }

  function zhaoSegments(row, jMin, jMax) {
    const { a, b, c } = zhaoLimits(row, jMin, jMax);
    const marks = Array.from(new Set([jMin, jMax, a, b, c].filter((m) => m !== null))).sort((p, q) => p - q);
    const segments = [];
    for (let i = 0; i + 1 < marks.length; i++) {
      const mid = Math.sqrt(marks[i] * marks[i + 1]);
      const mask = (a !== null && mid >= a ? 1 : 0) | (b !== null && mid >= b ? 2 : 0) | (c !== null && mid <= c ? 4 : 0);
      const key = ZHAO_KEYS[mask];
      const previous = segments[segments.length - 1];
      if (previous && previous.key === key) previous.hi = marks[i + 1];
      else segments.push({ lo: marks[i], hi: marks[i + 1], key });
    }
    return segments;
  }

  /** The computed Type C sample nearest in log current, if j lies in the C range. */
  function nearestC(samples, j, top) {
    if (j > top * (1 + 1e-9)) return null;
    let best = null;
    for (const s of samples) {
      if (s.ok && (!best || Math.abs(Math.log(s.j / j)) < Math.abs(Math.log(best.j / j)))) best = s;
    }
    return best;
  }

  /** Fraction of a uniform disk still covered after translation by shiftR radii. */
  function diskOverlap(shiftR) {
    const x = Math.min(1, shiftR / 2);
    return 2 / Math.PI * (Math.acos(x) - x * Math.sqrt(1 - x * x));
  }

  /**
   * Plane solutions over solar elevation (examples/diurnal_explorer_data.py). The sheath is tabulated in height and
   * the exterior in height / elapsed time; a point is the exterior value plus the sheath's departure from the edge.
   */
  function makeDiurnal(data) {
    const wind = data.inputs.density_cm3;
    const cases = data.cases;
    const angles = cases.map((c) => c.a);
    function nearest(angle) {
      let lo = 0;
      let hi = angles.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (angles[mid] <= angle) lo = mid;
        else hi = mid;
      }
      return angle - angles[lo] < angles[hi] - angle ? lo : hi;
    }
    function value(c, inner, outer, far, height, time) {
      if (!c.s.length) return height <= c.z[c.z.length - 1] ? interp(height, c.z, inner) : far;
      const outside = interp(height / time, c.s, outer);
      return height > c.z[c.z.length - 1] ? outside : outside + interp(height, c.z, inner) - outer[0];
    }
    return {
      cases, nearest,
      potential: (c, height, time) => value(c, c.v, c.sv, 0, height, time),
      electrons: (c, height, time) => value(c, c.ne, c.sn, wind, height, time),
      ions: (c, height, time) => value(c, c.ni, c.sn, wind, height, time),
    };
  }

  const physics = {
    diskOverlap, makeDiurnal,
    erfcx, erfc, ionDensityRatio, makeReservoir, classifyBranch, makeReplacement, zhaoParts, makeSteadyLayer, UNIT,
    cutCurve, compositeCurve, cLimit, fixedSegments, zhaoLimits, zhaoSegments, nearestC,
  };
  if (typeof module === "object" && module.exports) {
    module.exports = physics;
    return;
  }

  // ------------------------------------------------------------- page helpers

  const SCRIPT = document.currentScript && document.currentScript.src;
  const ROOT = SCRIPT ? SCRIPT.replace(/javascripts\/sheath-widgets\.js(\?.*)?$/, "") : "./";
  const SVG = "http://www.w3.org/2000/svg";
  const MINUS = "−";

  function fmt(value, digits) {
    if (!Number.isFinite(value)) return "—";
    const text = value.toFixed(digits);
    return (Number(text) === 0 ? (0).toFixed(digits) : text).replace("-", MINUS);
  }

  function fmtSig(value, digits) {
    if (!Number.isFinite(value)) return "—";
    if (value !== 0 && (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3)) {
      const [m, e] = value.toExponential(digits - 1).split("e");
      return `${m.replace("-", MINUS)} × 10${superscript(Number(e))}`;
    }
    return fmt(value, Math.max(0, digits - 1 - Math.floor(Math.log10(Math.abs(value) || 1))));
  }

  function superscript(n) {
    const map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
    return String(n).split("").map((c) => map[c]).join("");
  }

  function el(tag, attrs, parent, text) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  function svgEl(tag, attrs, parent, text) {
    const node = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  async function fetchText(path) {
    const response = await fetch(ROOT + path);
    if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
    return response.text();
  }

  function parseCsv(text) {
    const lines = text.trim().split(/\r?\n/);
    const header = lines[0].split(",").map((s) => s.trim());
    return lines.slice(1).map((line) => {
      const cells = line.split(",");
      const row = {};
      header.forEach((name, i) => {
        const value = cells[i] === undefined ? "" : cells[i].trim();
        row[name] = value !== "" && !Number.isNaN(Number(value)) ? Number(value) : value;
      });
      return row;
    });
  }

  function niceTicks(min, max, count) {
    const span = max - min;
    if (!(span > 0)) return [min];
    const raw = span / count;
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= count + 0.5) || 10 * power;
    const ticks = [];
    for (let t = Math.ceil(min / step - 1e-9) * step; t <= max + step * 1e-9; t += step) ticks.push(Math.abs(t) < step * 1e-9 ? 0 : t);
    return ticks;
  }

  /** Decade ticks, with 2 and 5 in between when the range spans few decades. */
  function logTicks(min, max) {
    const ticks = [];
    const few = Math.log10(max / min) < 2.6;
    for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
      for (const m of few ? [1, 2, 5] : [1]) {
        const t = m * Math.pow(10, e);
        if (t >= min * (1 - 1e-9) && t <= max * (1 + 1e-9)) ticks.push(t);
      }
    }
    return ticks;
  }

  /** Powers of ten as 10⁻², other values as plain numbers. */
  function fmtPower(t) {
    const e = Math.round(Math.log10(t));
    if (Math.abs(t - Math.pow(10, e)) > 1e-9 * t || (e >= -1 && e <= 2)) return fmtTick(t);
    return `10${superscript(e)}`;
  }

  /** A small SVG chart: linear or logarithmic axes, ticks and named layers, drawn in a fixed viewBox. */
  class Chart {
    constructor(parent, options) {
      this.o = Object.assign({ width: 640, height: 260, margin: { top: 16, right: 16, bottom: 44, left: 58 } }, options);
      const { width, height } = this.o;
      this.svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, class: "sm-chart", role: "img" }, parent);
      if (this.o.label) this.svg.setAttribute("aria-label", this.o.label);
      this.axes = svgEl("g", {}, this.svg);
      this.layers = {};
    }

    /** Match the viewBox to the rendered width so that text keeps its CSS pixel size. */
    fit() {
      const width = Math.round(this.svg.getBoundingClientRect().width);
      if (width > 0 && Math.abs(width - this.o.width) > 1) {
        this.o.width = width;
        this.svg.setAttribute("viewBox", `0 0 ${width} ${this.o.height}`);
      }
    }

    get inner() {
      const { width, height, margin } = this.o;
      return { x0: margin.left, x1: width - margin.right, y0: height - margin.bottom, y1: margin.top };
    }

    domain(x, y) {
      this.xd = x;
      this.yd = y;
      this.drawAxes();
    }

    /** Options xLog and yLog give logarithmic axes; yAsinh is the linear half-width of an asinh axis. */
    tx(v) {
      return this.o.xLog ? Math.log10(Math.max(v, this.xd[0] * 1e-3)) : v;
    }

    ty(v) {
      if (this.o.yAsinh) return Math.asinh(v / this.o.yAsinh);
      return this.o.yLog ? Math.log10(Math.max(v, this.yd[0] * 1e-3)) : v;
    }

    x(v) {
      const { x0, x1 } = this.inner;
      const [a, b] = [this.tx(this.xd[0]), this.tx(this.xd[1])];
      return x0 + ((this.tx(v) - a) / (b - a)) * (x1 - x0);
    }

    y(v) {
      const { y0, y1 } = this.inner;
      const [a, b] = [this.ty(this.yd[0]), this.ty(this.yd[1])];
      return y0 + ((this.ty(v) - a) / (b - a)) * (y1 - y0);
    }

    invertX(px) {
      const { x0, x1 } = this.inner;
      const [a, b] = [this.tx(this.xd[0]), this.tx(this.xd[1])];
      const t = a + ((px - x0) / (x1 - x0)) * (b - a);
      return this.o.xLog ? Math.pow(10, t) : t;
    }

    invertY(py) {
      const { y0, y1 } = this.inner;
      const [a, b] = [this.ty(this.yd[0]), this.ty(this.yd[1])];
      const t = a + ((py - y0) / (y1 - y0)) * (b - a);
      return this.o.yLog ? Math.pow(10, t) : t;
    }

    drawAxes() {
      const g = this.axes;
      g.replaceChildren();
      const { x0, x1, y0, y1 } = this.inner;
      const o = this.o;
      const yTicks = o.yAsinh ? [-300, -100, -30, -10, -3, 0].filter((t) => t >= this.yd[0] && t <= this.yd[1])
        : o.yLog ? logTicks(this.yd[0], this.yd[1]) : niceTicks(this.yd[0], this.yd[1], o.yTicks || 5);
      for (const t of yTicks) {
        svgEl("line", { x1: x0, x2: x1, y1: this.y(t), y2: this.y(t), class: "sm-grid" }, g);
        svgEl("text", { x: x0 - 7, y: this.y(t) + 4, class: "sm-tick", "text-anchor": "end" }, g,
          o.yLog ? fmtPower(t) : fmtTick(t));
      }
      const xTicks = o.xValues || (o.xLog ? logTicks(this.xd[0], this.xd[1]) : niceTicks(this.xd[0], this.xd[1], o.xTicks || 6));
      for (const t of xTicks) {
        if (o.xLog && o.xGrid) svgEl("line", { x1: this.x(t), x2: this.x(t), y1: y0, y2: y1, class: "sm-grid" }, g);
        svgEl("line", { x1: this.x(t), x2: this.x(t), y1: y0, y2: y0 + 5, class: "sm-axis" }, g);
        svgEl("text", { x: this.x(t), y: y0 + 19, class: "sm-tick", "text-anchor": "middle" }, g,
          o.xLog ? fmtPower(t) : fmtTick(t));
      }
      svgEl("line", { x1: x0, x2: x1, y1: y0, y2: y0, class: "sm-axis" }, g);
      svgEl("line", { x1: x0, x2: x0, y1: y0, y2: y1, class: "sm-axis" }, g);
      if (o.xLabel) svgEl("text", { x: (x0 + x1) / 2, y: o.height - 6, class: "sm-label", "text-anchor": "middle" }, g, o.xLabel);
      if (o.yLabel) {
        svgEl("text", { x: 0, y: 0, class: "sm-label", "text-anchor": "middle",
          transform: `translate(${Math.max(14, o.margin.left - 46)} ${(y0 + y1) / 2}) rotate(-90)` }, g, o.yLabel);
      }
    }

    layer(name) {
      if (!this.layers[name]) this.layers[name] = svgEl("g", { class: `sm-layer-${name}` }, this.svg);
      return this.layers[name];
    }

    clear(name) {
      this.layer(name).replaceChildren();
      return this.layer(name);
    }

    line(layer, xs, ys, cls, extra) {
      const d = xs.map((x, i) => `${i ? "L" : "M"}${this.x(x).toFixed(2)},${this.y(ys[i]).toFixed(2)}`).join("");
      return svgEl("path", Object.assign({ d, class: cls }, extra), this.layer(layer));
    }

    area(layer, xs, lows, highs, cls) {
      const top = xs.map((x, i) => `${i ? "L" : "M"}${this.x(x).toFixed(2)},${this.y(highs[i]).toFixed(2)}`).join("");
      const bottom = xs.map((x, i) => i).reverse()
        .map((i) => `L${this.x(xs[i]).toFixed(2)},${this.y(lows[i]).toFixed(2)}`).join("");
      return svgEl("path", { d: `${top}${bottom}Z`, class: cls }, this.layer(layer));
    }
  }

  function fmtTick(t) {
    const text = Math.abs(t) >= 1e4 || (Math.abs(t) < 1e-3 && t !== 0) ? t.toExponential(0) : String(Number(t.toPrecision(6)));
    return text.replace("-", MINUS);
  }

  function slider(parent, { label, min, max, step, value, unit, digits, log }) {
    const row = el("label", { class: "sm-slider" }, parent);
    el("span", { class: "sm-slider-label" }, row, label);
    const toSlider = (v) => (log ? Math.log10(v) : v);
    const fromSlider = (s) => (log ? Math.pow(10, s) : s);
    const input = el("input", {
      type: "range", min: toSlider(min), max: toSlider(max), step: log ? "any" : step,
      value: toSlider(value),
    }, row);
    const out = el("output", { class: "sm-slider-value" }, row);
    const read = () => fromSlider(Number(input.value));
    const show = () => {
      out.textContent = `${fmt(read(), digits)} ${unit}`;
    };
    show();
    return { input, read, show, set(v) { input.value = toSlider(v); show(); } };
  }

  function buttons(parent, items, onPick, className) {
    const group = el("div", { class: `sm-buttons ${className || ""}`, role: "group" }, parent);
    const nodes = items.map((item) => {
      const b = el("button", { type: "button", class: "sm-button" }, group, item.label);
      b.addEventListener("click", () => {
        nodes.forEach((n) => n.classList.toggle("sm-active", n === b));
        onPick(item);
      });
      return b;
    });
    return { group, nodes, pick(i) { nodes[i].click(); } };
  }

  function legend(parent, items) {
    const box = el("div", { class: "sm-legend" }, parent);
    for (const item of items) {
      const entry = el("span", { class: "sm-legend-item" }, box);
      el("span", { class: `sm-swatch ${item.cls}` }, entry);
      el("span", {}, entry, item.label);
    }
    return box;
  }

  /** Refit the charts and redraw whenever the widget width changes. */
  function responsive(root, charts, redraw) {
    let width = 0;
    const run = () => {
      const w = root.clientWidth;
      if (!w || w === width) return;
      width = w;
      charts.forEach((chart) => chart.fit());
      redraw();
    };
    if ("ResizeObserver" in window) new ResizeObserver(run).observe(root);
    else window.addEventListener("resize", run);
    run();
  }

  function cssColor(node, name) {
    return getComputedStyle(node).getPropertyValue(name).trim() || "#888";
  }

  function onVisible(node, start, stop) {
    if (!("IntersectionObserver" in window)) {
      start();
      return;
    }
    new IntersectionObserver((entries) => {
      for (const entry of entries) (entry.isIntersecting ? start : stop)();
    }, { threshold: 0.05 }).observe(node);
  }

  // ------------------------------------------ widgets: populations in a solved potential
  //
  // One view for both model families: particles moving in the solved potential and the local normal
  // velocity distribution at a chosen height. A model supplies potential(z), field(z), parts(z, w),
  // incidentAt(z) = { flux, draw() }, ionDensity(phi), the emitted flux and temperature, and its texts.

  const ZHAO = {
    A: { alpha: 60, title: "Type A", note: "境界と上流の間に電位の谷がある" },
    B: { alpha: 20, title: "Type B", note: "正の境界電位から上流 0 V へ単調に下がる" },
    C: { alpha: 10, title: "Type C", note: "負の境界電位から上流 0 V へ単調に上がる" },
  };

  const ZHAO_TEXT = {
    height: "境界からの高さ z [m]",
    legend: ["背景電子（入射）", "背景電子（反射して上流へ）", "放出電子（上流へ）", "放出電子（境界へ戻る）"],
    lanes: ["背景電子", "イオン", "放出電子"],
    bands: ["反射して上流へ戻る背景電子がいる範囲", "境界へ戻る放出電子がいる範囲"],
    rows: ["背景電子（入射）", "背景電子（反射）", "放出電子（上流へ）", "放出電子（戻り）"],
    speed: "法線速度 v_z [10³ km/s]（+ は上流向き）", value: "f [n_i∞ /(10³ km/s)]",
    inward: "← 境界へ", outward: "上流へ →",
    density: "密度は上流イオン密度 n_i∞ で割った値。シース内では電子とイオンの差が空間電荷になる。",
  };

  const STEADY = {
    A: { title: "Type A", note: "内層の中に電位の谷がある" },
    B: { title: "Type B", note: "壁が最高で、端へ向けて単調に下がる" },
    C: { title: "Type C", note: "壁が最低で、端へ向けて単調に上がる" },
  };

  const STEADY_TEXT = {
    height: "壁からの高さ z [m]",
    legend: ["風の電子（壁へ向かう）", "風の電子（跳ね返って外側へ）", "放出電子（外側へ）", "放出電子（壁へ戻る）"],
    lanes: ["風の電子", "イオン", "放出電子"],
    bands: ["跳ね返った風の電子", "壁へ戻る放出電子"],
    rows: ["風の電子（壁へ）", "風の電子（跳ね返り）", "放出電子（外側へ）", "放出電子（壁へ戻る）"],
    returned: "うち外側から戻ってきた分",
    speed: "法線速度 v_z [10³ km/s]（+ は外側向き）", value: "f [n_0 /(10³ km/s)]",
    inward: "← 壁へ", outward: "外側へ →",
    density: "密度は遠方の風の密度 n_0 で割った値。内層では電子とイオンの差が空間電荷になり、端で 0 になる。イオンの密度は一定として解いている。",
  };

  async function zhaoPopulations(root) {
    const zMax = Number(root.dataset.zmax || 40);
    const [metaText, ...profileTexts] = await Promise.all([
      fetchText("figures/data/profile_metadata.csv"),
      fetchText("figures/data/profile_A.csv"),
      fetchText("figures/data/profile_B.csv"),
      fetchText("figures/data/profile_C.csv"),
    ]);
    const meta = parseCsv(metaText);
    const models = {};
    ["A", "B", "C"].forEach((type, i) => {
      const rows = parseCsv(profileTexts[i]);
      const m = meta.find((r) => r.type === type);
      const alpha = (m.alpha_deg * Math.PI) / 180;
      const zs = rows.map((r) => r.z_m);
      const phis = rows.map((r) => r.potential_v);
      const fields = rows.map((r) => r.electric_field_v_m);
      const zLast = zs[zs.length - 1];
      const model = {
        type,
        alphaDeg: m.alpha_deg,
        Ne: m.electron_normalization_m3,
        T: 12,
        Nem: 64e6 * Math.sin(alpha),
        Tem: 2.2,
        ni: 8.7e6,
        ionSpeed: 468e3 * Math.sin(alpha),
        phiH: m.phi_surface_v,
        phiMin: m.phi_min_v,
        turningHeight: type === "A" ? m.turning_height_m : type === "C" ? 0 : Infinity,
        potential: (z) => (z > zLast ? 0 : interp(z, zs, phis)),
        field: (z) => (z > zLast ? 0 : interp(z, zs, fields)),
        zs, phis,
      };
      const entry = (MP * model.ionSpeed ** 2) / (2 * QE);
      model.parts = (z, w) => zhaoParts(model, z, w);
      model.ionDensity = (phi) => ionDensityRatio(phi, entry, 0);
      model.emissionFlux = (model.Nem * Math.sqrt(model.Tem) * UNIT) / (2 * SQRT_PI);
      model.incidentAt = (z) => {
        const phiTop = model.potential(z);
        return {
          flux: ((model.Ne * Math.sqrt(model.T) * UNIT) / (2 * SQRT_PI)) * (phiTop >= 0 ? 1 : Math.exp(phiTop / model.T)),
          // Flux-weighted far speed with enough energy to reach the height, carried to the local potential.
          draw() {
            let a2;
            do a2 = -model.T * Math.log(Math.random()); while (a2 + phiTop < 0);
            return { kind: "bg", v: -Math.sqrt(a2 + phiTop) * UNIT };
          },
        };
      };
      model.label = `${ZHAO[type].title}（α = ${model.alphaDeg}°）`;
      model.note = `${ZHAO[type].title}：${ZHAO[type].note}。太陽高度 ${model.alphaDeg}°、零電流の解（図と計算例の代表プロファイル）。`;
      model.marks = [{ z: 0, phi: model.phiH, text: `φ_H = ${fmt(model.phiH, 2)} V`, dy: model.phiH >= 0 ? -6 : 16 }];
      if (type === "A") {
        model.marks.push({ z: model.turningHeight, phi: model.phiMin, text: `谷 φ_m = ${fmt(model.phiMin, 2)} V`, dy: 18 });
        model.remark = (z) => {
          if (Math.abs(z - model.turningHeight) >= 0.05 * zMax) return null;
          const below = zhaoParts(model, model.turningHeight, -1e-9).bgIn;
          const above = zhaoParts(model, model.turningHeight, 1e-9).emOut;
          return `谷底の v_z = 0 での位相空間密度の比（放出電子 / 背景電子）は ${fmt(above / below, 2)}。3.1 節の R に当たる量。`;
        };
      }
      models[type] = model;
    });
    populations(root, { models, zMax, text: ZHAO_TEXT });
  }

  async function steadyPopulations(root) {
    const zMax = Number(root.dataset.zmax || 40);
    const data = JSON.parse(await fetchText("figures/data/steady_populations.json"));
    const models = {};
    for (const d of data.layers) {
      const model = makeSteadyLayer(d, data.wind, data.emission_temperature_ev);
      const words = STEADY[d.type];
      const condition = d.exterior === "linear"
        ? "線形の端の条件（球・円板の既定）"
        : "非線形の端の条件（Type B はこの条件でだけ解ける）";
      const inputs = `${fmtTick(d.electron_temperature_ev)} eV、${fmtTick(d.emission_current_ua_m2)} µA/m²`;
      model.label = `${words.title}（${inputs}）`;
      model.note = `${words.title}：${words.note}。太陽風 ${fmtTick(data.wind.density_m3 / 1e6)} cm⁻³・`
        + `${fmtTick(data.wind.speed_mps / 1e3)} km/s、風の電子 ${fmtTick(d.electron_temperature_ev)} eV、`
        + `放出 ${fmtTick(d.emission_current_ua_m2)} µA/m²（${fmtTick(data.emission_temperature_ev)} eV）の内層を、${condition}で解いた零電流の解。`;
      model.marks = [{ z: 0, phi: model.phiH, text: `壁 ${fmt(model.phiH, 2)} V`, dy: d.type === "C" ? 16 : -6 }];
      if (d.type === "A") model.marks.push({ z: model.turningHeight, phi: model.phiMin, text: `谷 ${fmt(model.phiMin, 2)} V`, dy: 18 });
      model.levels = [
        { phi: model.phiEdge, text: `端 ${fmt(model.phiEdge, 2)} V`, dy: -6 },
        { phi: 0, text: "遠方の風 0 V", dy: 14 },
      ];
      const escaping = (100 * d.escaping_flux_m2_s) / d.emission_flux_m2_s;
      const returned = (100 * d.returned_flux_m2_s) / d.escaping_flux_m2_s;
      model.remark = () => (d.type === "C"
        ? "放出電子はすべて端を越えて外側へ抜ける。"
        : `端を越えて外側へ抜ける放出電子は、放出の ${fmt(escaping, 1)} %。`
          + (d.returned_flux_m2_s > 0
            ? `そのうち ${fmt(returned, 2)} % が外側から戻り、端に ${fmt(d.returned_speed_mps / 1e3, 1)} km/s より遅く入ってくる。`
            : ""));
      models[d.type] = model;
    }
    populations(root, { models, zMax, text: STEADY_TEXT });
  }

  function populations(root, { models, zMax, text }) {
    root.classList.add("sm-ready");
    const head = el("div", { class: "sm-head" }, root);
    el("div", { class: "sm-title" }, head, "粒子は解いた電位の中をどう動くか");
    const picker = el("div", { class: "sm-controls" }, root);
    const typeButtons = buttons(picker, ["A", "B", "C"].map((t) => ({ label: models[t].label, type: t })),
      (item) => select(item.type));
    const play = el("button", { type: "button", class: "sm-button sm-play" }, picker, "一時停止");
    const note = el("p", { class: "sm-note" }, root);

    const potential = new Chart(root, {
      height: 230, xLabel: text.height, yLabel: "電位 φ [V]", label: "電位プロファイル",
      margin: { top: 14, right: 18, bottom: 44, left: 74 },
    });
    const bandBox = el("div", { class: "sm-bands" }, root);
    const canvas = el("canvas", { class: "sm-particles", "aria-label": "粒子の動き" }, root);
    legend(root, [
      { cls: "sm-c-bg-in", label: text.legend[0] },
      { cls: "sm-c-bg-out", label: text.legend[1] },
      { cls: "sm-c-em-out", label: text.legend[2] },
      { cls: "sm-c-em-back", label: text.legend[3] },
      { cls: "sm-c-ion", label: "イオン" },
    ]);
    const lower = el("div", { class: "sm-split" }, root);
    const vdf = new Chart(lower, {
      width: 520, height: 250, xLabel: text.speed, yLabel: text.value,
      label: "選んだ高さでの速度分布", margin: { top: 14, right: 14, bottom: 44, left: 62 },
    });
    const readout = el("div", { class: "sm-readout" }, lower);
    el("p", { class: "sm-hint" }, root, "電位の図をクリック（またはドラッグ）すると、その高さでの法線速度分布を右下に表示します。");

    let model = null;
    let zPick = 20;
    const vMax = 6;
    const perW = (1e6 / UNIT);

    function drawPotential() {
      const zs = [];
      const phis = [];
      for (const z of linspace(0, zMax, 400)) {
        zs.push(z);
        phis.push(model.potential(z));
      }
      const lo = Math.min(...phis, 0);
      const hi = Math.max(...phis, 0);
      const pad = 0.12 * (hi - lo || 1);
      potential.domain([0, zMax], [lo - pad, hi + pad]);
      const g = potential.clear("curve");
      svgEl("line", { x1: potential.x(0), x2: potential.x(zMax), y1: potential.y(0), y2: potential.y(0), class: "sm-zero" }, g);
      for (const level of model.levels || []) {
        if (level.phi !== 0) {
          svgEl("line", { x1: potential.x(0), x2: potential.x(zMax), y1: potential.y(level.phi), y2: potential.y(level.phi),
            class: "sm-zero" }, g);
        }
        svgEl("text", { x: potential.x(zMax) - 6, y: potential.y(level.phi) + level.dy, class: "sm-annot", "text-anchor": "end" },
          g, level.text);
      }
      potential.line("curve", zs, phis, "sm-curve");
      for (const mark of model.marks) {
        svgEl("circle", { cx: potential.x(mark.z), cy: potential.y(mark.phi), r: 4.5, class: "sm-dot" }, g);
        svgEl("text", { x: potential.x(mark.z) + 12, y: potential.y(mark.phi) + mark.dy, class: "sm-annot" }, g, mark.text);
      }
      drawCursor();
      drawBands();
    }

    function drawBands() {
      bandBox.replaceChildren();
      const { x0, x1 } = potential.inner;
      const w = potential.o.width;
      const left = (x0 / w) * 100;
      const span = ((x1 - x0) / w) * 100;
      const range = (a, b) => [Math.max(0, a), Math.min(zMax, b)];
      const bands = [
        { cls: "sm-c-bg-out", label: text.bands[0], r: model.type === "B" ? null : range(model.turningHeight, zMax) },
        { cls: "sm-c-em-back", label: text.bands[1], r: model.type === "C" ? null : range(0, model.type === "A" ? model.turningHeight : zMax) },
      ];
      for (const b of bands) {
        const row = el("div", { class: "sm-band-row", style: `margin-left:${left}%;width:${span}%` }, bandBox);
        if (b.r) {
          const band = el("div", { class: `sm-band ${b.cls}`,
            style: `left:${(b.r[0] / zMax) * 100}%;width:${((b.r[1] - b.r[0]) / zMax) * 100}%` }, row);
          el("span", { class: "sm-band-text" }, band, b.label);
        } else {
          el("span", { class: "sm-band-none" }, row, `${b.label.replace("がいる範囲", "")}：なし`);
        }
      }
    }

    function drawCursor() {
      const g = potential.clear("cursor");
      const { y0, y1 } = potential.inner;
      svgEl("line", { x1: potential.x(zPick), x2: potential.x(zPick), y1: y0, y2: y1, class: "sm-cursor" }, g);
      svgEl("circle", { cx: potential.x(zPick), cy: potential.y(model.potential(zPick)), r: 5, class: "sm-cursor-dot" }, g);
    }

    function drawVdf() {
      const ws = linspace(-vMax / (UNIT / 1e6), vMax / (UNIT / 1e6), 1201);
      const v = ws.map((w) => (w * UNIT) / 1e6);
      const parts = ws.map((w) => model.parts(zPick, w));
      const scale = perW / model.ni;
      const get = (k) => parts.map((p) => (p[k] || 0) * scale);
      const bgIn = get("bgIn");
      const bgOut = get("bgOut");
      const emOut = get("emOut");
      const emReturned = get("emReturned");
      const emBack = get("emBack").map((x, i) => x + emReturned[i]);
      const zero = v.map(() => 0);
      const sum1 = bgIn.map((x, i) => x + bgOut[i]);
      const sum2 = sum1.map((x, i) => x + emOut[i] + emBack[i]);
      const top = Math.max(0.35, ...sum2) * 1.08;
      vdf.domain([-vMax, vMax], [0, top]);
      vdf.clear("fill");
      vdf.area("fill", v, zero, bgIn, "sm-f-bg-in");
      vdf.area("fill", v, bgIn, sum1, "sm-f-bg-out");
      vdf.area("fill", v, sum1, sum1.map((x, i) => x + emOut[i]), "sm-f-em-out");
      vdf.area("fill", v, sum1, sum1.map((x, i) => x + emBack[i]), "sm-f-em-back");
      const g = vdf.layer("fill");
      svgEl("line", { x1: vdf.x(0), x2: vdf.x(0), y1: vdf.inner.y0, y2: vdf.inner.y1, class: "sm-zero" }, g);
      svgEl("text", { x: vdf.inner.x0 + 6, y: vdf.inner.y1 + 12, class: "sm-annot" }, g, text.inward);
      svgEl("text", { x: vdf.inner.x1 - 6, y: vdf.inner.y1 + 12, class: "sm-annot", "text-anchor": "end" }, g, text.outward);
      const dens = (arr) => trapezoid(arr.map((x) => x / scale), ws) / model.ni;
      const phi = model.potential(zPick);
      const ions = model.ionDensity(phi);
      readout.replaceChildren();
      el("div", { class: "sm-readout-title" }, readout, `z = ${fmt(zPick, 1)} m、φ = ${fmt(phi, 3)} V`);
      const table = el("table", {}, readout);
      const row = (label, value, cls) => {
        const tr = el("tr", {}, table);
        const th = el("th", {}, tr);
        if (cls) el("span", { class: `sm-swatch ${cls}` }, th);
        th.appendChild(document.createTextNode(label));
        el("td", {}, tr, value);
      };
      const nIn = dens(bgIn);
      const nOut = dens(bgOut);
      const nEm = dens(emOut);
      const nBack = dens(emBack);
      row(text.rows[0], fmt(nIn, 3), "sm-c-bg-in");
      row(text.rows[1], fmt(nOut, 3), "sm-c-bg-out");
      row(text.rows[2], fmt(nEm, 3), "sm-c-em-out");
      row(text.rows[3], fmt(nBack, 3), "sm-c-em-back");
      if (text.returned && model.type === "B") row(text.returned, fmt(dens(emReturned), 3));
      row("電子の合計", fmt(nIn + nOut + nEm + nBack, 3));
      row("イオン", fmt(ions, 3), "sm-c-ion");
      el("p", { class: "sm-small" }, readout, text.density);
      const remark = model.remark && model.remark(zPick);
      if (remark) el("p", { class: "sm-small" }, readout, remark);
    }

    // particles --------------------------------------------------------------
    const sim = { particles: [], acc: { bg: 0, ion: 0, em: 0 }, running: true, visible: false, frame: 0, last: 0 };
    const lanes = { bg: [0.06, 0.36], ion: [0.4, 0.6], em: [0.64, 0.94] };
    const dtSub = 2e-8;
    let scale = 0; // particles per (m^-3 m): about 140 ions in the view
    let incident = null;

    function spawn(kind, z, v) {
      const [a, b] = lanes[kind];
      sim.particles.push({ kind, z, v, y: a + (b - a) * Math.random(), turned: false });
    }

    function step(seconds) {
      const m = model;
      const phiTop = m.potential(zMax);
      sim.acc.bg += incident.flux * scale * seconds;
      sim.acc.ion += m.ni * m.ionSpeed * scale * seconds;
      sim.acc.em += m.emissionFlux * scale * seconds;
      while (sim.acc.bg >= 1) {
        sim.acc.bg -= 1;
        const drawn = incident.draw();
        spawn(drawn.kind, zMax, drawn.v);
      }
      while (sim.acc.ion >= 1) {
        sim.acc.ion -= 1;
        const k = (MP * m.ionSpeed ** 2) / (2 * QE) - phiTop;
        spawn("ion", zMax, -Math.sqrt((2 * QE * k) / MP));
      }
      while (sim.acc.em >= 1) {
        sim.acc.em -= 1;
        spawn("em", 0, Math.sqrt(-m.Tem * Math.log(Math.random())) * UNIT);
      }
      const steps = Math.max(1, Math.round(seconds / dtSub));
      const dt = seconds / steps;
      for (const p of sim.particles) {
        const qm = p.kind === "ion" ? QE / MP : -QE / ME;
        for (let s = 0; s < steps; s++) {
          p.v += 0.5 * dt * qm * m.field(p.z);
          p.z += dt * p.v;
          p.v += 0.5 * dt * qm * m.field(p.z);
        }
        if ((p.kind === "bg" && p.v > 0) || (p.kind === "em" && p.v < 0)) p.turned = true;
      }
      sim.particles = sim.particles.filter((p) => p.z > 0 && p.z <= zMax + 1e-9);
    }

    function paint() {
      const dpr = window.devicePixelRatio || 1;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      const { x0, x1 } = potential.inner;
      const left = (x0 / potential.o.width) * width;
      const right = (x1 / potential.o.width) * width;
      const xOf = (z) => left + ((right - left) * z) / zMax;
      const colors = {
        bgIn: cssColor(root, "--sm-bg-in"), bgOut: cssColor(root, "--sm-bg-out"), emOut: cssColor(root, "--sm-em-out"),
        emBack: cssColor(root, "--sm-em-back"), ion: cssColor(root, "--sm-ion"), ink: cssColor(root, "--sm-muted"),
        wall: cssColor(root, "--sm-wall"),
      };
      ctx.fillStyle = colors.wall;
      ctx.fillRect(left - 8, 0, 8, height);
      ctx.font = `12px ${getComputedStyle(root).fontFamily || "sans-serif"}`;
      ctx.fillStyle = colors.ink;
      ctx.textBaseline = "middle";
      ctx.textAlign = "right";
      ctx.fillText(text.lanes[0], left - 14, height * 0.21);
      ctx.fillText(text.lanes[1], left - 14, height * 0.5);
      ctx.fillText(text.lanes[2], left - 14, height * 0.79);
      if (model.type === "A") {
        ctx.strokeStyle = colors.ink;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(xOf(model.turningHeight), 0);
        ctx.lineTo(xOf(model.turningHeight), height);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      for (const p of sim.particles) {
        let color = colors.ion;
        if (p.kind === "bg") color = p.v > 0 ? colors.bgOut : colors.bgIn;
        if (p.kind === "em") color = p.v < 0 ? colors.emBack : colors.emOut;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(xOf(p.z), p.y * height, p.kind === "ion" ? 3.2 : 2.6, 0, 2 * Math.PI);
        ctx.fill();
      }
    }

    function loop(time) {
      if (!sim.visible) return;
      if (sim.running) {
        const elapsed = sim.last ? Math.min(0.05, (time - sim.last) / 1000) : 1 / 60;
        step(elapsed * 6e-6); // 6 microseconds of plasma time per second of animation
      }
      sim.last = time;
      paint();
      sim.frame = requestAnimationFrame(loop);
    }

    function warmUp() {
      sim.particles = [];
      sim.acc = { bg: Math.random(), ion: Math.random(), em: Math.random() };
      // Ions cross the domain slowly, so place the steady cold beam directly: the model's density
      // n_i(z) and the speed from energy conservation. Electrons settle within the stepped warm-up.
      const m = model;
      const entry = (MP * m.ionSpeed ** 2) / (2 * QE);
      const grid = linspace(0, zMax, 200);
      const ratios = grid.map((z) => m.ionDensity(m.potential(z)));
      const top = Math.max(...ratios);
      const count = Math.round(m.ni * scale * trapezoid(ratios, grid));
      while (sim.particles.length < count) {
        const z = Math.random() * zMax;
        if (Math.random() * top <= m.ionDensity(m.potential(z))) {
          spawn("ion", z, -Math.sqrt((2 * QE * (entry - m.potential(z))) / MP));
        }
      }
      for (let i = 0; i < 240; i++) step(0.5e-6);
    }

    function select(type) {
      model = models[type];
      scale = 140 / (model.ni * zMax);
      incident = model.incidentAt(zMax);
      note.textContent = model.note;
      if (type === "A") zPick = model.turningHeight;
      drawPotential();
      drawVdf();
      warmUp();
      paint();
    }

    function pickFrom(event) {
      const rect = potential.svg.getBoundingClientRect();
      const px = ((event.clientX - rect.left) / rect.width) * potential.o.width;
      zPick = Math.min(zMax, Math.max(0.05, potential.invertX(px)));
      drawCursor();
      drawVdf();
    }

    potential.svg.addEventListener("pointerdown", (e) => {
      potential.svg.setPointerCapture(e.pointerId);
      pickFrom(e);
    });
    potential.svg.addEventListener("pointermove", (e) => {
      if (e.buttons) pickFrom(e);
    });
    play.addEventListener("click", () => {
      sim.running = !sim.running;
      play.textContent = sim.running ? "一時停止" : "再生";
    });
    typeButtons.pick(Math.max(0, ["A", "B", "C"].indexOf(root.dataset.type || "A")));
    responsive(root, [potential, vdf], () => {
      drawPotential();
      drawVdf();
      paint();
    });
    onVisible(canvas, () => {
      if (!sim.visible) {
        sim.visible = true;
        sim.last = 0;
        sim.frame = requestAnimationFrame(loop);
      }
    }, () => {
      sim.visible = false;
      cancelAnimationFrame(sim.frame);
    });
  }

  // -------------------------------------------------------- widget: branch R

  async function branchRatio(root) {
    root.classList.add("sm-ready");
    const head = el("div", { class: "sm-head" }, root);
    el("div", { class: "sm-title" }, head, "谷底の位相空間密度比 R を入力から求める");
    const controls = el("div", { class: "sm-sliders" }, root);
    const s = {
      n: slider(controls, { label: "遠方の密度 n", min: 1, max: 30, step: 0.1, value: 5, unit: "cm⁻³", digits: 1 }),
      Te: slider(controls, { label: "電子温度 T_e", min: 2, max: 40, step: 0.5, value: 10, unit: "eV", digits: 1 }),
      vd: slider(controls, { label: "電子ドリフト v_d（壁向き）", min: -1000, max: 3000, step: 50, value: 0, unit: "km/s", digits: 0 }),
      ui: slider(controls, { label: "イオン法線速度 u_i", min: 30, max: 800, step: 5, value: 100, unit: "km/s", digits: 0 }),
      Ti: slider(controls, { label: "イオン温度 T_i（圧力係数 3）", min: 0, max: 20, step: 0.5, value: 0, unit: "eV", digits: 1 }),
      Tem: slider(controls, { label: "放出電子温度 T_em", min: 0.5, max: 20, step: 0.1, value: 2.2, unit: "eV", digits: 1 }),
      J: slider(controls, { label: "放出電流 J_em", min: 0.01, max: 100, value: 4.5, unit: "µA/m²", digits: 2, log: true }),
    };
    const verdict = el("div", { class: "sm-verdict" }, root);
    const grid = el("div", { class: "sm-split" }, root);
    const dist = new Chart(grid, {
      width: 520, height: 260, xLabel: "谷底での法線速度 v_z [10³ km/s]（+ は遠方向き）",
      yLabel: "f [n /(10³ km/s)]", label: "谷底での速度分布", margin: { top: 14, right: 14, bottom: 44, left: 62 },
    });
    const valley = new Chart(grid, {
      width: 520, height: 260, xLabel: "谷の深さ d [V]", yLabel: "(n_bg,m + n_em,m − n_i) / n",
      label: "谷底の中性条件", margin: { top: 14, right: 14, bottom: 44, left: 62 },
    });
    legend(root, [
      { cls: "sm-c-bg-in", label: "谷を越えて壁へ向かう背景電子" },
      { cls: "sm-c-em-out", label: "谷を越えて遠方へ抜ける放出電子" },
    ]);
    const factors = el("div", { class: "sm-factors" }, root);

    function params() {
      return {
        densityM3: s.n.read() * 1e6,
        electronTemperatureEv: s.Te.read(),
        electronDriftMps: s.vd.read() * 1e3,
        ionSpeedMps: s.ui.read() * 1e3,
        ionTemperatureEv: s.Ti.read(),
        ionPressureFactor: 3,
        emissionTemperatureEv: s.Tem.read(),
        emissionFluxM2S: (s.J.read() * 1e-6) / QE,
      };
    }

    const MESSAGES = {
      no_current: "遠方の電子流束がイオン流束以下で、谷を越えて放出電子を逃がす零電流の谷底がありません。",
      no_minimum: "どの深さでも谷底の電子がイオンより少なく、中性の谷底が見つかりません。枝はこの判定からは決まらないので、実際に解いて確かめます。",
      unresolved: "走査範囲で中性の谷底を一意に決められませんでした。",
    };

    function update() {
      Object.values(s).forEach((x) => x.show());
      let result;
      try {
        result = classifyBranch(params());
      } catch (error) {
        result = { outcome: "error", message: error.message };
      }
      verdict.replaceChildren();
      dist.clear("fill");
      valley.clear("curve");
      factors.replaceChildren();
      if (result.scan) drawValley(result);
      if (!Number.isFinite(result.ratio)) {
        verdict.className = "sm-verdict sm-none";
        el("strong", {}, verdict, "判定できません　");
        verdict.appendChild(document.createTextNode(result.outcome === "error"
          ? "イオンの入口速度がイオン音速以下です。u_i を上げるか T_i を下げてください。" : MESSAGES[result.outcome] || result.outcome));
        if (!result.scan) valley.domain([0, 1], [-1, 1]);
        dist.domain([-6, 6], [0, 1]);
        return;
      }
      const sideA = result.ratio > 1;
      verdict.className = `sm-verdict ${sideA ? "sm-a" : "sm-b"}`;
      el("strong", {}, verdict, `R = ${fmt(result.ratio, 3)}`);
      verdict.appendChild(document.createTextNode(sideA
        ? "　> 1：谷は壁と準中性域の間（無衝突シース内）にできる Type A 側"
        : "　< 1：壁から準中性域まで単調で、谷は外側へ出る Type B 側"));
      drawDistributions(result);
      const r = result;
      const fluxFactor = r.escapeFlux / r.inwardFlux;
      const tempFactor = r.windTemperature / r.emissionTemperature;
      const table = el("table", { class: "sm-factor-table" }, factors);
      const rows = [
        ["中性の谷底の深さ d", `${fmt(r.depth, 3)} V`],
        ["壁〜谷の放出障壁 B", `${fmt(r.barrier, 3)} V`],
        ["流束比 Γ_esc / Γ_e,in = 1 − Γ_i / Γ_e,in", fmt(fluxFactor, 4)],
        ["背景電子の実効温度 T_bg,eff", `${fmt(r.windTemperature, 3)} eV`],
        ["放出電子の実効温度 T_em,eff", `${fmt(r.emissionTemperature, 3)} eV`],
        ["R = 流束比 × T_bg,eff / T_em,eff", `${fmt(fluxFactor, 4)} × ${fmt(tempFactor, 4)} = ${fmt(fluxFactor * tempFactor, 4)}`],
      ];
      for (const [k, v] of rows) {
        const tr = el("tr", {}, table);
        el("th", {}, tr, k);
        el("td", {}, tr, v);
      }
    }

    function drawValley(r) {
      const xs = r.scan.map((p) => p.depth);
      const ys = r.scan.map((p) => p.excess / r.reservoir.n);
      const lo = Math.min(...ys);
      const hi = Math.max(...ys);
      const pad = 0.1 * (hi - lo || 1);
      valley.domain([r.lo, r.hi], [Math.min(lo, 0) - pad, Math.max(hi, 0) + pad]);
      const g = valley.layer("curve");
      svgEl("line", { x1: valley.x(r.lo), x2: valley.x(r.hi), y1: valley.y(0), y2: valley.y(0), class: "sm-zero" }, g);
      valley.line("curve", xs, ys, "sm-curve");
      if (Number.isFinite(r.depth)) {
        svgEl("circle", { cx: valley.x(r.depth), cy: valley.y(0), r: 5, class: "sm-dot" }, g);
        svgEl("text", { x: valley.x(r.depth) + 8, y: valley.y(0) - 8, class: "sm-annot" }, g, `中性の谷底 d = ${fmt(r.depth, 2)} V`);
      }
      svgEl("text", { x: valley.inner.x1 - 4, y: valley.inner.y1 + 12, class: "sm-annot", "text-anchor": "end" }, g,
        "右端：放出電子がすべて戻る深さ");
    }

    function drawDistributions(r) {
      const res = r.reservoir;
      const perN = 1e6 / UNIT / res.n;
      const vMax = 6;
      const wMax = vMax / (UNIT / 1e6);
      const wind = [];
      const emit = [];
      const vs = [];
      for (const w of linspace(-wMax, wMax, 801)) {
        vs.push((w * UNIT) / 1e6);
        // Background electrons crossing the valley toward the wall; emitted ones crossing it outward.
        wind.push(w <= 0 ? res.phase(Math.sqrt(w * w + r.depth)) * perN : 0);
        emit.push(w >= 0 ? ((2 * (r.escapeFlux / res.emissionT)) / UNIT) * Math.exp(-(w * w) / res.emissionT) * perN : 0);
      }
      const top = Math.max(...wind, ...emit) * 1.15;
      dist.domain([-vMax, vMax], [0, top]);
      const zero = vs.map(() => 0);
      dist.area("fill", vs, zero, wind, "sm-f-bg-in");
      dist.area("fill", vs, zero, emit, "sm-f-em-out");
      const g = dist.layer("fill");
      svgEl("line", { x1: dist.x(0), x2: dist.x(0), y1: dist.inner.y0, y2: dist.inner.y1, class: "sm-zero" }, g);
      const a = r.windEdge * perN;
      const b = r.photoEdge * perN;
      svgEl("circle", { cx: dist.x(0), cy: dist.y(a), r: 5, class: "sm-dot sm-dot-bg" }, g);
      svgEl("circle", { cx: dist.x(0), cy: dist.y(b), r: 5, class: "sm-dot sm-dot-em" }, g);
      svgEl("text", { x: dist.x(0) - 9, y: dist.y(a) - 8, class: "sm-annot", "text-anchor": "end" }, g, `f_bg(0) = ${fmt(a, 3)}`);
      svgEl("text", { x: dist.x(0) + 9, y: dist.y(b) - 8, class: "sm-annot" }, g, `f_em(0) = ${fmt(b, 3)}`);
      svgEl("text", { x: dist.inner.x0 + 6, y: dist.inner.y1 + 12, class: "sm-annot" }, g, "← 壁へ");
      svgEl("text", { x: dist.inner.x1 - 6, y: dist.inner.y1 + 12, class: "sm-annot", "text-anchor": "end" }, g, "遠方へ →");
    }

    let pending = 0;
    Object.values(s).forEach((x) => x.input.addEventListener("input", () => {
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(update);
    }));
    responsive(root, [dist, valley], update);
  }

  // ----------------------------------------------- widget: outer replacement

  async function outerReplacement(root) {
    const data = JSON.parse(await fetchText("figures/data/presheath_replacement.json"));
    const models = { time: makeReplacement(data, "time"), distance: makeReplacement(data, "distance") };
    let model = models.time;
    root.classList.add("sm-ready");
    const head = el("div", { class: "sm-head" }, root);
    el("div", { class: "sm-title" }, head, "距離 τ を動かして、外へ向かう電子が入れ替わる様子を見る");
    const controls = el("div", { class: "sm-controls" }, root);
    const laws = buttons(controls, [{ label: "滞在時間に比例", law: "time" }, { label: "距離に比例", law: "distance" }],
      (item) => {
        model = models[item.law];
        drawProfile();
        draw();
      });
    laws.nodes[0].classList.add("sm-active");
    const tauSlider = slider(controls, { label: "距離 τ", min: 0, max: 12, step: 0.01, value: 0.25, unit: "", digits: 2 });
    const play = el("button", { type: "button", class: "sm-button sm-play" }, controls, "再生");
    const marks = [0, 0.25, 0.75, 2, 10];
    buttons(controls, marks.map((t, i) => ({ label: "①②③④⑤"[i], t })), (item) => {
      tauSlider.set(item.t);
      draw();
    }, "sm-compact");

    const potential = new Chart(root, {
      height: 210, xLabel: "準中性域の端からの距離 τ（置換長 ℓ を 1 とする）", yLabel: "電位 [V]",
      label: "外側領域の電位", margin: { top: 12, right: 18, bottom: 44, left: 58 },
    });
    const tauEnd = 12;
    const taus = linspace(0, tauEnd, 600);
    const curves = Object.fromEntries(Object.entries(models).map(([law, m]) => [law, taus.map((t) => -m.depthAt(t))]));
    const lowest = Math.min(...curves.time, ...curves.distance);
    function drawProfile() {
      potential.domain([0, tauEnd], [lowest - 1, 1.5]);
      const g = potential.clear("curve");
      svgEl("line", { x1: potential.x(0), x2: potential.x(tauEnd), y1: potential.y(0), y2: potential.y(0), class: "sm-zero" }, g);
      // The other law in a dashed line for comparison.
      potential.line("curve", taus, curves[model === models.time ? "distance" : "time"], "sm-target");
      potential.line("curve", taus, curves[model === models.time ? "time" : "distance"], "sm-curve");
      marks.forEach((t, i) => {
        const dx = i === 0 ? -12 : i === 1 ? 4 : 0;
        svgEl("text", { x: potential.x(t) + dx, y: potential.y(-model.depthAt(t)) - 10, class: "sm-annot", "text-anchor": "middle" },
          g, "①②③④⑤"[i]);
      });
    }
    const lower = el("div", { class: "sm-split" }, root);
    const vdf = new Chart(lower, {
      width: 520, height: 260, xLabel: "法線方向の速度 v_z [10³ km/s]", yLabel: "f [n_i /(10³ km/s)]",
      label: "その位置での法線速度分布", margin: { top: 14, right: 14, bottom: 44, left: 62 },
    });
    const readout = el("div", { class: "sm-readout" }, lower);
    legend(root, [
      { cls: "sm-c-bg-in", label: "入ってくる太陽風電子（変わらない）" },
      { cls: "sm-c-bg-out", label: "坂で跳ね返った太陽風電子（残り）" },
      { cls: "sm-c-replaced", label: "置き換わって入った太陽風電子" },
      { cls: "sm-c-em-out", label: "光電子（残り）" },
      { cls: "sm-c-target", label: "置き換え先（遠方の太陽風をこの電位へ運んだ分布）" },
    ]);
    const vMax = 5.2;
    const wMax = vMax / (UNIT / 1e6);
    const per = 1e6 / UNIT / data.inputs.density_m3;
    const ionEnergy = (MP * data.inputs.ion_speed_mps ** 2) / (2 * QE);
    const ionPressure = data.inputs.ion_pressure_factor * data.inputs.ion_temperature_ev;

    function draw() {
      tauSlider.show();
      const t = tauSlider.read();
      const local = model.depthAt(t);
      const cut = Math.sqrt(model.depth - local);
      const ws = Array.from(new Set([...linspace(-wMax, 0, 500), ...linspace(0, cut, 300),
        ...linspace(cut + 1e-9, wMax, 500)])).sort((a, b) => a - b);
      const parts = ws.map((w) => model.parts(t, w));
      const vs = ws.map((w) => (w * UNIT) / 1e6);
      const pick = (k) => parts.map((p) => p[k] * per);
      const blue = pick("blue");
      const yellow = pick("yellow");
      const green = pick("green");
      const orange = pick("orange");
      const zero = vs.map(() => 0);
      const y1 = yellow;
      const y2 = y1.map((y, i) => y + green[i]);
      const y3 = y2.map((y, i) => y + orange[i]);
      vdf.domain([-vMax, vMax], [0, 0.82]);
      vdf.clear("fill");
      vdf.area("fill", vs, zero, blue, "sm-f-bg-in");
      vdf.area("fill", vs, zero, y1, "sm-f-replaced");
      vdf.area("fill", vs, y1, y2, "sm-f-bg-out");
      vdf.area("fill", vs, y2, y3, "sm-f-em-out");
      vdf.line("fill", vs, pick("target"), "sm-target");
      const g = vdf.layer("fill");
      svgEl("line", { x1: vdf.x(0), x2: vdf.x(0), y1: vdf.inner.y0, y2: vdf.inner.y1, class: "sm-zero" }, g);
      svgEl("text", { x: vdf.inner.x0 + 6, y: vdf.inner.y1 + 12, class: "sm-annot" }, g, "← 表面へ");
      svgEl("text", { x: vdf.inner.x1 - 6, y: vdf.inner.y1 + 12, class: "sm-annot", "text-anchor": "end" }, g, "遠方へ →");
      const c = potential.clear("cursor");
      svgEl("line", { x1: potential.x(t), x2: potential.x(t), y1: potential.inner.y0, y2: potential.inner.y1, class: "sm-cursor" }, c);
      svgEl("circle", { cx: potential.x(t), cy: potential.y(-local), r: 5.5, class: "sm-cursor-dot" }, c);
      const dens = (arr) => trapezoid(arr, vs);
      readout.replaceChildren();
      el("div", { class: "sm-readout-title" }, readout, `τ = ${fmt(t, 2)}、電位 ${fmt(-local, 2)} V`);
      const table = el("table", {}, readout);
      const row = (label, value, cls) => {
        const tr = el("tr", {}, table);
        const th = el("th", {}, tr);
        if (cls) el("span", { class: `sm-swatch ${cls}` }, th);
        th.appendChild(document.createTextNode(label));
        el("td", {}, tr, value);
      };
      row("光電子流束の残り", `${fmt(100 * model.emissionLeft(t), 1)} %`);
      row("入ってくる太陽風電子", fmt(dens(blue), 3), "sm-c-bg-in");
      row("跳ね返った太陽風電子（残り）", fmt(dens(green), 3), "sm-c-bg-out");
      row("置き換わった太陽風電子", fmt(dens(yellow), 3), "sm-c-replaced");
      row("光電子（残り）", fmt(dens(orange), 3), "sm-c-em-out");
      row("電子の合計", fmt(dens(blue) + dens(green) + dens(yellow) + dens(orange), 3));
      row("イオン", fmt(ionDensityRatio(-local, ionEnergy, ionPressure), 3), "sm-c-ion");
      el("p", { class: "sm-small" }, readout, "密度は遠方の密度 n_i で割った値。外側領域は準中性なので、電子の合計はその電位でのイオン密度に等しい。");
    }

    let playing = false;
    let last = 0;
    function animate(time) {
      if (!playing) return;
      const elapsed = last ? (time - last) / 1000 : 0;
      last = time;
      let t = tauSlider.read();
      // Move faster where the profile is flat.
      t += elapsed * (t < 1 ? 0.25 : t < 3 ? 0.6 : 2);
      if (t >= 12) {
        t = 12;
        playing = false;
        play.textContent = "再生";
      }
      tauSlider.set(t);
      draw();
      if (playing) requestAnimationFrame(animate);
    }
    play.addEventListener("click", () => {
      playing = !playing;
      play.textContent = playing ? "一時停止" : "再生";
      if (playing) {
        if (tauSlider.read() >= 12) tauSlider.set(0);
        last = 0;
        requestAnimationFrame(animate);
      }
    });
    tauSlider.input.addEventListener("input", draw);
    responsive(root, [potential, vdf], () => {
      drawProfile();
      draw();
    });
  }

  // ---------------------------------------------------- widget: type explorer

  const EXPLORER = {
    fixed: {
      file: "figures/data/explorer_fixed.json",
      title: "放出電流と電子温度で型がどう変わるか（遠方固定モデル・外側領域付き）",
      names: {
        A: ["A", "谷がシースの中（壁と準中性域の間）"],
        B_out: ["B_out", "谷が外側の領域（準中性域より遠方）"],
        B_nw: ["B_nw", "谷なし（壁から準中性域へ単調に下がる）"],
        C: ["C", "壁が最低電位（放出電子はすべて逃げる）"],
        none: ["解なし", "この計算では解が見つからない"],
      },
      // B_nw does not occur on this grid (the low-temperature side is B_out with a regular edge).
      legend: ["A", "B_out", "C", "none"],
    },
    zhao: {
      file: "figures/data/explorer_zhao.json",
      title: "放出電流と電子温度で型がどう変わるか（Zhao モデル）",
      names: {
        A: ["A", "谷あり（非単調）"],
        B: ["B", "正の壁から単調に下がる"],
        C: ["C", "負の壁から単調に上がる"],
        none: ["解なし", "この探索では解が見つからない"],
      },
      legend: ["A", "B", "A+B", "C", "B+C", "A+B+C", "none"],
    },
  };

  const TYPE_CLASS = (key) => `sm-type-${key.toLowerCase().replace(/\+/g, "").replace("_", "-")}`;

  function volts(value) {
    if (!Number.isFinite(value)) return "—";
    const sign = value > 0 ? "+" : value < 0 ? MINUS : "";
    const a = Math.abs(value);
    if (a >= 1) return `${sign}${a.toFixed(2)} V`;
    if (a >= 0.01) return `${sign}${a.toFixed(3)} V`;
    return `${sign}${(a * 1000).toFixed(2)} mV`;
  }

  function current(j) {
    return `${j >= 10 ? j.toFixed(0) : j >= 1 ? j.toFixed(1) : j.toFixed(2)} µA/m²`;
  }

  function metres(z) {
    if (z >= 1e5) return `${(z / 1e3).toExponential(1).replace("e+", " × 10^")} km`;
    if (z >= 1e3) return `${(z / 1e3).toFixed(z >= 1e4 ? 0 : 1)} km`;
    return `${z >= 10 ? z.toFixed(1) : z.toFixed(2)} m`;
  }

  async function typeExplorer(root) {
    const model = root.dataset.model === "zhao" ? "zhao" : "fixed";
    const spec = EXPLORER[model];
    const data = JSON.parse(await fetchText(spec.file));
    const rows = data.rows;
    const inputs = data.inputs;
    const jMin = inputs.j_min_ua;
    const jMax = inputs.j_max_ua;
    const tem = inputs.emission_temperature_ev;
    // Outer distance tau in replacement lengths: the reference thermal speed times the replacement time.
    const lengthOf = (i) => inputs.replacement_time_s * UNIT * Math.sqrt(rows[i].te);
    const tLo = rows[0].te;
    const tHi = rows[rows.length - 1].te;
    const segments = rows.map((r) => (model === "fixed" ? fixedSegments(r, jMin, jMax) : zhaoSegments(r, jMin, jMax)));
    const cTop = rows.map((r, i) => {
      if (model === "fixed") {
        const edge = r.kind ? Math.min(jMax, Math.max(jMin, r.j_edge)) : jMax;
        return cLimit(r.c, edge, jMin);
      }
      const { c } = zhaoLimits(r, jMin, jMax);
      return c === null ? 0 : c;
    });

    root.classList.add("sm-ready");
    const head = el("div", { class: "sm-head" }, root);
    el("div", { class: "sm-title" }, head, spec.title);
    const top = el("div", { class: "sm-explorer" }, root);
    const map = new Chart(top, {
      width: 360, height: 320, xLog: true, yLog: true, xLabel: "放出電流 [µA/m²]", yLabel: "電子温度 T_e [eV]",
      label: "型の地図", margin: { top: 10, right: 12, bottom: 44, left: 56 },
    });
    const side = el("div", { class: "sm-explorer-side" }, top);
    const jSlider = slider(side, { label: "放出電流", min: jMin, max: jMax, value: 4.5, unit: "µA/m²", digits: 2, log: true });
    const tSlider = slider(side, { label: "電子温度 T_e", min: tLo, max: tHi, value: model === "fixed" ? 6 : 20, unit: "eV", digits: 2, log: true });
    const readout = el("div", { class: "sm-readout" }, side);
    const present = new Set(segments.flat().map((s) => s.key));
    legend(root, spec.legend.filter((key) => present.has(key))
      .map((key) => ({ cls: `${TYPE_CLASS(key)} sm-swatch-type`, label: spec.names[key] ? spec.names[key][0] : key })));
    const full = new Chart(root, {
      height: 250, xLog: true, xGrid: true, xLabel: "表面からの高さ [m]", yLabel: "電位 [V]（遠方 0 V）",
      label: "全域の電位", margin: { top: 12, right: 18, bottom: 44, left: 62 },
    });
    const zoom = new Chart(root, {
      height: 200, xLog: true, xGrid: true, xLabel: "表面からの高さ [m]", yLabel: "拡大 [V]",
      label: "電位の拡大", margin: { top: 12, right: 18, bottom: 44, left: 62 },
    });
    el("p", { class: "sm-hint" }, root, model === "fixed"
      ? "地図をクリック（ドラッグ）するかスライダーで選ぶ。灰色の背景はシース、その外は外側の領域（電子が入れ替わる時間を、太陽風が月半径を渡る約 4.3 秒として長さに直した目安で、高度の分布ではない）。細い灰色の線は同じ温度の 1・10・100 µA/m²。"
      : "地図をクリック（ドラッグ）するかスライダーで選ぶ。同じ入力で複数の型が見つかる点では、見つかった型をすべて描く。");

    let row = 0;
    let j = 4.5;

    const nearestRow = (t) => {
      let best = 0;
      rows.forEach((r, i) => { if (Math.abs(Math.log(r.te / t)) < Math.abs(Math.log(rows[best].te / t))) best = i; });
      return best;
    };
    const bandOf = (i) => [i ? Math.sqrt(rows[i - 1].te * rows[i].te) : tLo, i < rows.length - 1 ? Math.sqrt(rows[i].te * rows[i + 1].te) : tHi];

    function drawMap() {
      map.domain([jMin, jMax], [tLo, tHi]);
      const g = map.clear("cells");
      const best = {};
      rows.forEach((r, i) => {
        const [lo, hi] = bandOf(i);
        for (const s of segments[i]) {
          const x = map.x(s.lo);
          const w = map.x(s.hi) - x;
          svgEl("rect", { x, y: map.y(hi), width: Math.max(0, w + 0.4), height: map.y(lo) - map.y(hi) + 0.4,
            class: `sm-map-cell ${TYPE_CLASS(s.key)}` }, g);
          const area = Math.log(s.hi / s.lo) * Math.log(hi / lo);
          if (!best[s.key] || area > best[s.key].area) best[s.key] = { area, s, lo, hi };
        }
      });
      // Label each type once, in its widest run of cells.
      for (const [key, b] of Object.entries(best)) {
        const name = spec.names[key] ? spec.names[key][0] : key;
        if (b.area < 0.25) continue;
        svgEl("text", { x: map.x(Math.sqrt(b.s.lo * b.s.hi)), y: map.y(Math.sqrt(b.lo * b.hi)) + 5,
          class: "sm-map-label", "text-anchor": "middle" }, g, name);
      }
      svgEl("line", { x1: map.x(4.5), x2: map.x(4.5), y1: map.inner.y0, y2: map.inner.y1, class: "sm-zero" }, g);
      svgEl("text", { x: map.x(4.5) + 4, y: map.inner.y1 + 12, class: "sm-annot" }, g, "4.5");
      drawDot();
    }

    function drawDot() {
      const g = map.clear("dot");
      const x = map.x(j);
      const y = map.y(rows[row].te);
      svgEl("circle", { cx: x, cy: y, r: 8, class: "sm-map-dot" }, g);
      svgEl("circle", { cx: x, cy: y, r: 3, class: "sm-map-dot-core" }, g);
    }

    function pickMap(event) {
      const rect = map.svg.getBoundingClientRect();
      const px = ((event.clientX - rect.left) / rect.width) * map.o.width;
      const py = ((event.clientY - rect.top) / rect.height) * map.o.height;
      const { x0, x1, y0, y1 } = map.inner;
      if (px < x0 - 6 || px > x1 + 6 || py < y1 - 6 || py > y0 + 6) return;
      j = Math.min(jMax, Math.max(jMin, map.invertX(px)));
      row = nearestRow(Math.min(tHi, Math.max(tLo, map.invertY(py))));
      jSlider.set(j);
      tSlider.set(rows[row].te);
      update();
    }

    /** Curves at the selection: [{key, x, y, wall, valley, valleyZ, band, sheathEnd, sample}]. */
    function curves(i, jj, withC = true) {
      const r = rows[i];
      const out = [];
      if (model === "fixed") {
        const cut = r.kind && jj >= r.j_edge ? cutCurve(r, jj, jMax, tem) : null;
        if (cut) out.push(fixedEntry(r, cut, r.kind, null, lengthOf(i)));
        else if (withC) {
          const c = nearestC(r.c, jj, cTop[i]);
          if (c) out.push(fixedEntry(c, { wall: c.wall, shift: 0, z: c.z, v: c.v }, "C", c.j, lengthOf(i)));
        }
        return out;
      }
      for (const key of ["A", "B"]) {
        const curve = r[key];
        if (!curve || jj < curve.j_edge) continue;
        const cut = cutCurve(curve, jj, jMax, tem);
        if (!cut) continue;
        const k = cut.v.indexOf(Math.min(...cut.v));
        out.push({ key, x: cut.z, y: cut.v, wall: cut.wall, valley: key === "A" ? cut.v[k] : null,
          valleyZ: key === "A" ? cut.z[k] : null, band: 0, sample: null });
      }
      const c = withC ? nearestC(r.c, jj, cTop[i]) : null;
      if (c) out.push({ key: "C", x: c.z, y: c.v, wall: c.wall, valley: null, valleyZ: null, band: 0, sample: c.j });
      return out;
    }

    function fixedEntry(r, cut, key, sample, length) {
      const comp = compositeCurve(r, cut, length, key);
      let k = 0;
      comp.y.forEach((y, n) => { if (y < comp.y[k]) k = n; });
      const outer = key === "B_out";
      return { key, x: comp.x, y: comp.y, wall: cut.wall, band: r.band, sheathEnd: comp.sheathEnd,
        valley: key === "A" || outer ? comp.y[k] : null, valleyZ: key === "A" || outer ? comp.x[k] : null, sample };
    }

    function drawProfiles(found) {
      const xLo = 1e-2;
      const xHi = model === "fixed" ? lengthOf(row) * rows[row].tau[rows[row].tau.length - 1]
        : Math.pow(10, Math.ceil(Math.log10(Math.max(10, ...rows.flatMap((r) => [r.A, r.B].filter(Boolean)
          .map((c) => c.z[c.z.length - 1]))))));
      const refs = model === "fixed" ? [1, 10, 100].map((jr) => curves(row, jr, false)[0]).filter(Boolean) : [];
      const all = [...found, ...refs];
      const ys = all.flatMap((c) => c.y);
      const yLo = Math.min(0, ...ys);
      const yHi = Math.max(0, ...ys);
      const pad = 0.08 * (yHi - yLo || 1);
      full.domain([xLo, xHi], [yLo - pad, yHi + pad]);
      zoom.domain([xLo, xHi], zoomRange(found));
      for (const chart of [full, zoom]) {
        const g = chart.clear("curves");
        const clip = `sm-clip-${Math.random().toString(36).slice(2)}`;
        const cp = svgEl("clipPath", { id: clip }, svgEl("defs", {}, g));
        const { x0, x1, y0, y1 } = chart.inner;
        svgEl("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1 }, cp);
        const body = svgEl("g", { "clip-path": `url(#${clip})` }, g);
        const sheath = found.find((c) => c.sheathEnd);
        if (sheath) {
          svgEl("rect", { x: x0, y: y1, width: Math.max(0, chart.x(sheath.sheathEnd) - x0), height: y0 - y1, class: "sm-sheath-bg" }, body);
        }
        svgEl("line", { x1: x0, x2: x1, y1: chart.y(0), y2: chart.y(0), class: "sm-zero" }, body);
        const draw = (c, cls) => {
          const d = c.x.map((x, n) => `${n ? "L" : "M"}${chart.x(Math.max(x, xLo)).toFixed(2)},${chart.y(c.y[n]).toFixed(2)}`).join("");
          svgEl("path", { d, class: cls }, body);
        };
        if (chart === full) {
          refs.forEach((c) => draw(c, "sm-ref-curve"));
          refs.forEach((c, n) => {
            if (Math.abs(c.wall - (found[0] ? found[0].wall : NaN)) < 0.06 * (yHi - yLo)) return;
            svgEl("text", { x: x0 + 6, y: chart.y(c.wall) - 5, class: "sm-ref-label" }, body, current([1, 10, 100][n]));
          });
        }
        found.forEach((c) => draw(c, `sm-type-curve ${TYPE_CLASS(c.key)}`));
        if (chart === zoom) {
          for (const c of found) {
            if (c.band !== 0 && Number.isFinite(c.band)) {
              svgEl("line", { x1: x0, x2: x1, y1: chart.y(c.band), y2: chart.y(c.band), class: "sm-band-line" }, body);
              svgEl("text", { x: x1 - 6, y: chart.y(c.band) - 5, class: "sm-annot", "text-anchor": "end" }, body,
                `準中性域 ${volts(c.band)}`);
            }
            if (c.valleyZ !== null && c.valleyZ > xLo) {
              const vx = chart.x(c.valleyZ);
              const vy = chart.y(c.valley);
              svgEl("path", { d: `M${vx},${vy + 4}l-5,9h10z`, class: `sm-valley-mark ${TYPE_CLASS(c.key)}` }, body);
              svgEl("text", { x: vx, y: vy + 26, class: "sm-annot", "text-anchor": "middle" }, body, `谷 ${volts(c.valley)}`);
            }
          }
        } else if (found[0]) {
          if (found[0].sheathEnd) {
            svgEl("text", { x: chart.x(found[0].sheathEnd) - 6, y: y1 + 14, class: "sm-annot sm-muted-text", "text-anchor": "end" }, body, "シース");
            svgEl("text", { x: x1 - 6, y: y1 + 14, class: "sm-annot sm-muted-text", "text-anchor": "end" }, body, "外側の領域（入れ替わり時間 4.3 s）");
          }
          // Wall values listed at the upper right of the sheath side, one line per type.
          found.forEach((c, n) => {
            svgEl("text", { x: x0 + 8 + (refs.length ? 90 : 0), y: y1 + 16 + 16 * n, class: `sm-annot sm-strong sm-type-text ${TYPE_CLASS(c.key)}` }, body,
              `${found.length > 1 ? `${c.key}：` : ""}月面 ${volts(c.wall)}`);
          });
        }
      }
    }

    /** The zoom shows the quasi-neutral part (fixed) or the potential near 0 V (Zhao). */
    function zoomRange(found) {
      if (!found.length) return [-1, 1];
      let lo = 0;
      let hi = 0;
      for (const c of found) {
        if (model === "fixed") {
          c.x.forEach((x, n) => { if (x >= c.sheathEnd) { lo = Math.min(lo, c.y[n]); hi = Math.max(hi, c.y[n]); } });
          if (c.valley !== null && c.key !== "A") lo = Math.min(lo, c.valley);
        } else {
          const limit = Math.max(0.02 * Math.abs(c.wall), 1e-3);
          c.y.forEach((y) => { if (Math.abs(y) <= limit) { lo = Math.min(lo, y); hi = Math.max(hi, y); } });
          if (c.valley !== null) lo = Math.min(lo, c.valley);
        }
      }
      const pad = 0.15 * (hi - lo || 0.01);
      return [lo - pad, hi + pad];
    }

    function drawReadout(found) {
      readout.replaceChildren();
      const r = rows[row];
      if (!found.length) {
        const title = el("div", { class: "sm-kind" }, readout);
        el("span", { class: `sm-swatch ${TYPE_CLASS("none")} sm-swatch-type` }, title);
        title.appendChild(document.createTextNode(`${spec.names.none[0]}：${spec.names.none[1]}`));
        return;
      }
      for (const c of found) {
        const title = el("div", { class: "sm-kind" }, readout);
        el("span", { class: `sm-swatch ${TYPE_CLASS(c.key)} sm-swatch-type` }, title);
        title.appendChild(document.createTextNode(`${spec.names[c.key][0]}：${spec.names[c.key][1]}`));
        const table = el("table", {}, readout);
        const line = (k, v) => {
          const tr = el("tr", {}, table);
          el("th", {}, tr, k);
          el("td", {}, tr, v);
        };
        line("月面（壁）", volts(c.wall));
        if (model === "fixed") line("準中性域", volts(c.band));
        if (c.valley !== null) line("谷底", `${volts(c.valley)}（高さ ${metres(c.valleyZ)}）`);
        if (c.sample) line("計算点", `${current(c.sample)} の解`);
      }
      if (model === "fixed" && r.ratio) {
        el("p", { class: "sm-small" }, readout, `谷底の位相空間密度比 R = ${fmt(r.ratio, 3)}（3.1 節）。`);
      }
    }

    function update() {
      jSlider.show();
      const found = curves(row, j);
      drawDot();
      drawProfiles(found);
      drawReadout(found);
    }

    jSlider.input.addEventListener("input", () => {
      j = jSlider.read();
      update();
    });
    tSlider.input.addEventListener("input", () => {
      row = nearestRow(tSlider.read());
      tSlider.set(rows[row].te); // computed temperatures only
      update();
    });
    map.svg.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      map.svg.setPointerCapture(e.pointerId);
      pickMap(e);
    });
    map.svg.addEventListener("pointermove", (e) => {
      if (e.buttons) pickMap(e);
    });
    row = nearestRow(tSlider.read());
    tSlider.set(rows[row].te);
    responsive(root, [map, full, zoom], () => {
      drawMap();
      update();
    });
  }

  // ----------------------------------------------- widget: steady projection

  async function steadyProjection(root) {
    // Keep the Markdown illustration if scripting is disabled or setup fails.
    const panel = document.createDocumentFragment();
    const head = el("div", { class: "sm-head" }, panel);
    el("div", { class: "sm-title" }, head, "円板の重なり（s = C）");
    const controls = el("div", { class: "sm-controls" }, panel);
    const play = el("button", { type: "button", class: "sm-button sm-play" }, controls, "最初から再生");
    const height = slider(controls, { label: "高さ h / R", min: 0, max: 2, step: 0.01, value: 1, unit: "", digits: 2 });
    const views = el("div", { class: "sm-projection" }, panel);
    const radius = 60;
    const blue = "var(--sm-bg-in)", orange = "var(--sm-em-out)", green = "var(--sm-bg-out)";
    function view(title) {
      const svg = svgEl("svg", { viewBox: "0 0 280 194", class: "sm-chart", role: "img", "aria-label": title }, views);
      svgEl("text", { x: 140, y: 16, class: "sm-annot sm-strong", "text-anchor": "middle" }, svg, title);
      return svg;
    }

    const side = view("横から見た上昇と横流れ");
    svgEl("rect", { x: 20, y: 35, width: 120, height: 120, fill: blue, opacity: 0.12 }, side);
    svgEl("path", { d: "M20 155H140", stroke: blue, "stroke-width": 6 }, side);
    const tracks = svgEl("path", { stroke: orange, "stroke-width": 1.5, "stroke-dasharray": "4 3" }, side);
    const front = svgEl("path", { d: "M20 155H140", stroke: orange, "stroke-width": 4 }, side);
    svgEl("text", { x: 80, y: 181, "text-anchor": "middle", class: "sm-annot" }, side, "日照面");
    const shift = svgEl("text", { x: 261, y: 181, "text-anchor": "end", class: "sm-annot" }, side);
    const top = view("上から見た重なり");
    svgEl("circle", { cx: 80, cy: 95, r: radius, fill: blue, "fill-opacity": 0.12, stroke: blue, "stroke-width": 2 }, top);
    const lens = svgEl("path", { fill: green, opacity: 0.72 }, top);
    const disk = svgEl("circle", { cy: 95, r: radius, fill: "none", stroke: orange, "stroke-width": 2 }, top);
    const fraction = svgEl("text", { x: 140, y: 181, "text-anchor": "middle", class: "sm-annot sm-strong" }, top);
    legend(panel, [
      { cls: "sm-c-bg-in", label: "日照面" },
      { cls: "sm-c-em-out", label: "移動した擾乱" },
      { cls: "sm-c-bg-out", label: "日照面の真上に残る部分" },
    ]);

    function draw() {
      const h = height.read();
      const d = radius * h; // s = C, so horizontal displacement and height are both h in units of R.
      front.setAttribute("transform", `translate(${d} ${-d})`);
      tracks.setAttribute("d", [20, 80, 140].map(x => `M${x} 155l${d} ${-d}`).join(""));
      shift.textContent = `横ずれ ${fmt(h, 2)} R`;
      disk.setAttribute("cx", 80 + d);
      const x = 80 + d / 2;
      const y = Math.sqrt(radius ** 2 - (d / 2) ** 2);
      const arc = `A${radius} ${radius} 0 0 1`;
      lens.setAttribute("d", `M${x} ${95 - y} ${arc} ${x} ${95 + y} ${arc} ${x} ${95 - y}Z`);
      fraction.textContent = `残る割合 ${fmt(100 * diskOverlap(h), 1)} %`;
      height.input.setAttribute("aria-valuetext", `高さ ${fmt(h, 2)} R、${fraction.textContent}`);
    }

    let frame = null;
    let restart = true;
    let start;
    function pause() {
      cancelAnimationFrame(frame);
      frame = null;
      restart = height.read() === 2;
      play.textContent = restart ? "最初から再生" : "再生";
    }
    function advance(now) {
      const h = Math.min(2, (now - start) / 4000);
      height.set(h);
      draw();
      if (h < 2) frame = requestAnimationFrame(advance);
      else pause();
    }
    play.addEventListener("click", () => {
      if (frame !== null) return pause();
      if (restart) height.set(0);
      play.textContent = "一時停止";
      start = performance.now() - height.read() * 4000;
      frame = requestAnimationFrame(advance);
    });
    height.input.addEventListener("input", () => {
      pause();
      height.show();
      draw();
    });
    draw();
    root.replaceChildren(panel);
    root.classList.add("sm-ready");
  }

  // ----------------------------------------------- widget: solar elevation and the Moon

  const DIURNAL_MAPS = {
    potential: {
      label: "電位", unit: "V", ticks: [-490, -100, -30, -10, -3, 0],
      stops: ["#0b1f4b", "#1b4b8f", "#3d7fc1", "#86b6df", "#cfe2f2", "#ffffff"],
      scale: (v) => 1 - Math.asinh(Math.min(v, 0) / 3) / Math.asinh(-490 / 3),
    },
    electrons: {
      label: "電子密度", unit: "cm⁻³", ticks: [0.0003, 0.003, 0.03, 0.3, 8.7],
      stops: ["#2b1150", "#59308c", "#8f69b8", "#c0a6d8", "#e6dcf0", "#ffffff"],
      scale: (n) => Math.log(n / 0.0003) / Math.log(8.7 / 0.0003),
    },
  };

  function colorTable(stops, size) {
    const rgb = stops.map((s) => [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)));
    const table = new Uint8ClampedArray(size * 3);
    for (let i = 0; i < size; i++) {
      const t = (i / (size - 1)) * (rgb.length - 1);
      const k = Math.min(Math.floor(t), rgb.length - 2);
      for (let c = 0; c < 3; c++) table[3 * i + c] = rgb[k][c] + (t - k) * (rgb[k + 1][c] - rgb[k][c]);
    }
    return table;
  }

  function fmtHeight(m) {
    return m >= 1e3 ? `${fmtSig(m / 1e3, m >= 1e6 ? 4 : 3)} km` : `${fmtSig(m, m >= 100 ? 3 : 2)} m`;
  }

  async function diurnalExplorer(root) {
    const data = JSON.parse(await fetchText("figures/data/diurnal_explorer.json"));
    const model = makeDiurnal(data);
    const R = data.radius_m / 1e3;
    const X = [-3700, 4200];
    const Y = [-3350, 3350];
    const state = { index: model.nearest(-45), side: 1, height: 1e5, time: data.elapsed_s, map: "potential", chart: "voltage", zoom: false };
    const panel = document.createDocumentFragment(); // the Markdown illustration stays until the widget is ready
    const head = el("div", { class: "sm-head" }, panel);
    el("div", { class: "sm-title" }, head, "太陽高度を変えて、シースと月の周りの分布を見る");

    const controls = el("div", { class: "sm-controls" }, panel);
    const play = el("button", { type: "button", class: "sm-button" }, controls, "再生");
    buttons(controls, [["真夜中 −90°", -90], ["明暗境界 0°", 0], ["切り替え直前 4°", 4], ["直後 4.25°", 4.25], ["正午 90°", 90]]
      .map(([label, a]) => ({ label, a })), (item) => { stop(); select(model.nearest(item.a)); }, "sm-compact sm-momentary");
    const angle = slider(el("div", { class: "sm-controls" }, panel),
      { label: "太陽高度 α", min: -90, max: 90, step: 0.25, value: model.cases[state.index].a, unit: "°", digits: 2 });

    // ---- map
    const top = el("div", { class: "sm-explorer" }, panel);
    const left = el("div", {}, top);
    const mapTabs = buttons(left, Object.entries(DIURNAL_MAPS).map(([key, m]) => ({ key, label: m.label })), (item) => {
      state.map = item.key;
      paint();
    }, "sm-compact");
    const stage = el("div", { class: "sm-moon" }, left);
    const canvas = el("canvas", { width: 474, height: 402, "aria-hidden": "true" }, stage);
    const svg = svgEl("svg", { viewBox: `${X[0]} ${Y[0]} ${X[1] - X[0]} ${Y[1] - Y[0]}`, role: "img",
      "aria-label": "月の断面。左から太陽光と太陽風。選んだ太陽高度の方向を線で示す" }, stage);
    const switchAngle = data.switch_deg * Math.PI / 180;
    const rim = (from, to, color) => { // angles from the top of the limb, positive toward the Sun
      const p = (a) => `${-(R - 75) * Math.sin(a)} ${-(R - 75) * Math.cos(a)}`;
      for (const flip of ["", "scale(1 -1)"]) {
        svgEl("path", { d: `M${p(from)}A${R - 75} ${R - 75} 0 0 0 ${p(to)}`, fill: "none", stroke: color, "stroke-width": 150, transform: flip }, svg);
      }
    };
    svgEl("circle", { r: R, fill: "#3c4853" }, svg);
    svgEl("path", { d: `M0 ${-R}A${R} ${R} 0 0 0 0 ${R}Z`, fill: "#dde2e6" }, svg);
    rim(switchAngle, Math.PI / 2, "#e08a4a");
    rim(-Math.PI / 2, switchAngle, "#5fa3d6");
    svgEl("path", { d: "M-3500 -2750H-2420M-2620 -2860L-2420 -2750L-2620 -2640", fill: "none", stroke: "#b87900", "stroke-width": 50 }, svg);
    for (const [x, y, text, color, anchor] of [[-3500, -2930, "太陽光・太陽風", "#7a5200", "start"], [-800, 90, "昼", "#202f3c", "middle"], [800, 90, "夜", "#fff", "middle"],
      [-1380, 640, "横流れ", "#8a4310", "start"], [1380, 640, "希薄波", "#b9dcf5", "end"]]) {
      svgEl("text", { x, y, fill: color, "text-anchor": anchor, class: "sm-moon-text" }, svg, text);
    }
    const halo = svgEl("line", { stroke: "#fff", "stroke-width": 130, "stroke-opacity": 0.75 }, svg);
    const ray = svgEl("line", { stroke: "#d8442a", "stroke-width": 55 }, svg);
    const spot = svgEl("circle", { r: 95, fill: "#d8442a", stroke: "#fff", "stroke-width": 40 }, svg);
    const bar = el("div", { class: "sm-colorbar" }, left);
    const time = slider(left, { label: "外側の経過時間（既定は 月半径 ÷ 風速）", min: 1, max: 8, step: 0.01, value: state.time, unit: "秒", digits: 2 });

    // ---- boundary values against elevation
    const right = el("div", {}, top);
    const tabs = el("div", { class: "sm-controls" }, right);
    const chartTabs = buttons(tabs, [{ key: "voltage", label: "電位" }, { key: "flux", label: "壁の流束" }], (item) => {
      state.chart = item.key;
      drawScan();
      drawCursor();
    }, "sm-compact");
    const zoomTabs = buttons(tabs, [{ zoom: false, label: "全体" }, { zoom: true, label: "−5〜20°" }], (item) => {
      state.zoom = item.zoom;
      drawScan();
      drawCursor();
    }, "sm-compact sm-apart");
    const scan = new Chart(right, { height: 300, xLabel: "太陽高度 α [度]", yLabel: "電位 [V]", label: "太陽高度に対する壁・谷・端の電位、または壁での流束" });
    const scanLegend = el("div", {}, right);

    // ---- profiles
    const bottom = el("div", { class: "sm-explorer" }, panel);
    const heightRange = { xLog: true, height: 230, xLabel: "月面からの高さ [m]", xTicks: 8 };
    const voltage = new Chart(el("div", {}, bottom), Object.assign({ yLabel: "電位 [V]", label: "選んだ太陽高度の電位の高さ分布" }, heightRange));
    const density = new Chart(el("div", {}, bottom), Object.assign({ yLog: true, yLabel: "密度 [cm⁻³]", label: "選んだ太陽高度の電子とイオンの密度" }, heightRange));
    legend(panel, [{ cls: "sm-c-bg-in", label: "電子密度" }, { cls: "sm-c-ion", label: "イオン密度" }, { cls: "sm-c-sheath", label: "シース（端との電位差の 95 % が戻る高さまで）" }]);
    const readout = el("div", { class: "sm-readout sm-diurnal-readout", "aria-live": "off" }, panel);
    el("p", { class: "sm-hint" }, panel, "月の図では方向と高さ、太陽高度のグラフでは太陽高度、高さのグラフでは高さを、指した位置で選べます。各方向の解は互いに独立で、方向の間の粒子や電位のやりとりは含みません。");

    const current = () => model.cases[state.index];
    const volts = (v, digits) => `${v > 0 ? "+" : ""}${fmt(v, digits)} V`;
    const HEIGHTS = linspace(-2, 7, 361).map((e) => Math.pow(10, e));

    // Pixels outside the Moon with their direction and height, once.
    const pixels = { at: [], column: [], height: [] };
    for (let j = 0; j < canvas.height; j++) {
      for (let i = 0; i < canvas.width; i++) {
        const x = X[0] + ((i + 0.5) / canvas.width) * (X[1] - X[0]);
        const y = Y[0] + ((j + 0.5) / canvas.height) * (Y[1] - Y[0]);
        const h = Math.hypot(x, y) - R;
        if (h < -40) continue; // the disc drawn on top covers the pixels that straddle the limb
        pixels.at.push(4 * (j * canvas.width + i));
        pixels.column.push(model.nearest(Math.atan2(-x, Math.abs(y)) * 180 / Math.PI));
        pixels.height.push(Math.max(h, 0) * 1e3);
      }
    }
    const tables = Object.fromEntries(Object.entries(DIURNAL_MAPS).map(([k, m]) => [k, colorTable(m.stops, 512)]));

    function paint() {
      const m = DIURNAL_MAPS[state.map];
      const table = tables[state.map];
      const context = canvas.getContext("2d");
      const image = context.createImageData(canvas.width, canvas.height);
      const field = model[state.map];
      for (let p = 0; p < pixels.at.length; p++) {
        const v = field(model.cases[pixels.column[p]], pixels.height[p], state.time);
        const k = 3 * Math.round(511 * Math.min(1, Math.max(0, m.scale(v))));
        const q = pixels.at[p];
        image.data[q] = table[k];
        image.data[q + 1] = table[k + 1];
        image.data[q + 2] = table[k + 2];
        image.data[q + 3] = 255;
      }
      context.putImageData(image, 0, 0);
      bar.replaceChildren();
      el("div", { class: "sm-colorbar-strip", style: `background:linear-gradient(to right,${m.stops.join(",")})` }, bar);
      for (const t of m.ticks) el("span", { style: `left:${100 * m.scale(t)}%` }, bar, String(t).replace("-", MINUS));
      el("div", { class: "sm-colorbar-unit" }, bar, `${m.label} [${m.unit}]`);
    }

    function drawScan() {
      const flux = state.chart === "flux";
      const range = state.zoom ? [-5, 20] : [-90, 90];
      scan.o.yAsinh = flux ? 0 : 3;
      scan.o.yLog = flux;
      scan.o.xValues = state.zoom ? null : linspace(-90, 90, 7);
      scan.o.yLabel = flux ? "流束 [m⁻² s⁻¹]" : "電位 [V]";
      const cases = model.cases.filter((c) => c.a >= range[0] && c.a <= range[1]);
      scan.domain(range, flux ? (state.zoom ? [1e10, 1e13] : [2e7, 2e13]) : [state.zoom ? -120 : -1200, 6]);
      scan.clear("curves");
      const lines = flux
        ? [[5, "sm-l-electron", "sm-c-bg-in", "入射する風の電子"], [7, "sm-l-emission", "sm-c-em-out", "逃げる放出電子"], [4, "sm-l-ion", "sm-c-ion", "入射するイオン"]]
        : [[1, "sm-l-edge", "sm-c-edge", "シースの端"], [0, "sm-curve", "sm-c-wall", "壁"], [2, "sm-l-valley", "sm-c-em-out", "最低電位"]];
      const x = scan.x(data.switch_deg);
      svgEl("line", { x1: x, x2: x, y1: scan.inner.y0, y2: scan.inner.y1, class: "sm-zero" }, scan.layer("curves"));
      for (const name of ["rarefaction", "crossflow"]) {
        const part = cases.filter((c) => c.model === name);
        for (const [k, cls] of lines) scan.line("curves", part.map((c) => c.a), part.map((c) => c.selected[k]), cls);
        const other = cases.filter((c) => c.model !== name && c.other);
        if (!flux && other.length) scan.line("curves", other.map((c) => c.a), other.map((c) => c.other[0]), "sm-ref-curve");
      }
      svgEl("text", { x: x - 5, y: scan.inner.y1 + 9, "text-anchor": "end", class: "sm-annot sm-muted-text" }, scan.layer("curves"), "希薄波");
      svgEl("text", { x: x + 5, y: scan.inner.y1 + 9, class: "sm-annot sm-muted-text" }, scan.layer("curves"), "横流れ");
      scanLegend.replaceChildren();
      legend(scanLegend, lines.map(([, , cls, label]) => ({ cls, label }))
        .concat(flux ? [] : [{ cls: "sm-c-ref", label: "選ばなかったモデルの壁" }]));
    }

    function drawCursor() {
      const c = current();
      const g = scan.clear("cursor");
      if (c.a < scan.xd[0] || c.a > scan.xd[1]) return;
      const x = scan.x(c.a);
      svgEl("line", { x1: x, x2: x, y1: scan.inner.y0, y2: scan.inner.y1, class: "sm-cursor" }, g);
      const k = state.chart === "flux" ? 5 : 0;
      const y = scan.y(c.selected[k]);
      svgEl("circle", { cx: x, cy: y, r: 4.5, class: "sm-cursor-dot" }, g);
      if (k) return;
      const before = x > (scan.inner.x0 + scan.inner.x1) / 2;
      svgEl("text", { x: x + (before ? -9 : 9), y: y + (before ? (state.zoom ? -22 : -9) : 18), class: "sm-annot sm-strong", "text-anchor": before ? "end" : "start" }, g, `壁 ${volts(c.selected[0], 1)}`);
    }

    function drawProfiles() {
      const c = current();
      const edge = c.thickness; // height where 95 % of the lowest-to-edge potential has been recovered
      const v = HEIGHTS.map((h) => model.potential(c, h, state.time));
      const ne = HEIGHTS.map((h) => model.electrons(c, h, state.time));
      const ni = HEIGHTS.map((h) => model.ions(c, h, state.time));
      const low = Math.min(...v);
      const high = Math.max(0, ...v);
      const pad = 0.12 * (high - low);
      voltage.domain([HEIGHTS[0], HEIGHTS[360]], [low - pad, high + pad]);
      density.domain([HEIGHTS[0], HEIGHTS[360]], [Math.min(...ne, ...ni) / 1.6, Math.max(...ne, ...ni) * 1.6]);
      for (const chart of [voltage, density]) {
        const g = chart.clear("curve");
        const { x0, y0, y1 } = chart.inner;
        svgEl("rect", { x: x0, y: y1, width: chart.x(edge) - x0, height: y0 - y1, class: "sm-sheath" }, g);
      }
      svgEl("text", { x: voltage.inner.x0 + 6, y: voltage.inner.y1 + 13, class: "sm-annot" }, voltage.layer("curve"), `シース 約 ${fmtHeight(edge)}`);
      const zero = voltage.y(0);
      svgEl("line", { x1: voltage.inner.x0, x2: voltage.inner.x1, y1: zero, y2: zero, class: "sm-zero" }, voltage.layer("curve"));
      voltage.line("curve", HEIGHTS, v, "sm-curve");
      density.line("curve", HEIGHTS, ni, "sm-l-ion");
      density.line("curve", HEIGHTS, ne, "sm-l-electron");
    }

    function drawHeight() {
      const c = current();
      const h = state.height;
      const values = [[voltage, [model.potential(c, h, state.time)]], [density, [model.electrons(c, h, state.time), model.ions(c, h, state.time)]]];
      for (const [chart, ys] of values) {
        const g = chart.clear("cursor");
        const x = chart.x(Math.min(Math.max(h, HEIGHTS[0]), HEIGHTS[360]));
        svgEl("line", { x1: x, x2: x, y1: chart.inner.y0, y2: chart.inner.y1, class: "sm-cursor" }, g);
        for (const y of ys) svgEl("circle", { cx: x, cy: chart.y(y), r: 4, class: "sm-cursor-dot" }, g);
      }
      const a = c.a * Math.PI / 180;
      const n = [-Math.sin(a), -state.side * Math.cos(a)];
      const r = R + Math.min(h / 1e3, 6000);
      for (const line of [halo, ray]) {
        for (const [k, v] of Object.entries({ x1: n[0] * R, y1: n[1] * R, x2: n[0] * 8000, y2: n[1] * 8000 })) line.setAttribute(k, v);
      }
      spot.setAttribute("cx", n[0] * r);
      spot.setAttribute("cy", n[1] * r);
      drawReadout();
    }

    function drawReadout() {
      const c = current();
      const [wall, edge, valley, , ions, electrons, , escaping] = c.selected;
      readout.replaceChildren();
      const share = (x) => `${fmt(100 * x / electrons, 0)} %`;
      const source = c.a > 0 ? (c.model === "crossflow" ? "光電子" : "光電子と二次電子") : "二次電子";
      el("div", { class: "sm-readout-title" }, readout,
        `α = ${fmt(c.a, 2)}°：${c.model === "crossflow" ? `横流れモデル（外側は${c.linear ? "線形" : "非線形"}）` : "希薄波モデル"}、${{
          A: "Type A（壁の前に電位の谷）", B: "Type B（壁から端へ下がる）", C: "Type C（壁が最低電位）" }[c.type]}`);
      el("p", {}, readout, `壁に入る風の電子のうち ${share(escaping)} を逃げる${source}が、${share(ions)} をイオンが打ち消し、正味の電流が 0 になる。`);
      const columns = el("div", { class: "sm-readout-columns" }, readout);
      const table = (rows) => {
        const t = el("table", { class: "sm-factor-table" }, columns);
        for (const [k, v] of rows) {
          const tr = el("tr", {}, t);
          el("th", {}, tr, k);
          el("td", {}, tr, v);
        }
      };
      table([["壁の電位", volts(wall, 2)], ["最低電位", volts(valley, 2)], ["シースの端の電位", volts(edge, 2)], ["法線マッハ数 M", fmt(c.mach, 2)]]);
      const h = state.height;
      table([["選んだ高さ", fmtHeight(h)], ["電位", volts(model.potential(c, h, state.time), 2)],
        ["電子密度", `${fmtSig(model.electrons(c, h, state.time), 3)} cm⁻³`], ["イオン密度", `${fmtSig(model.ions(c, h, state.time), 3)} cm⁻³`]]);
    }

    function select(index) {
      state.index = index;
      angle.set(current().a);
      angle.input.setAttribute("aria-valuetext", `太陽高度 ${fmt(current().a, 2)} 度、壁 ${fmt(current().selected[0], 1)} V`);
      drawCursor();
      drawProfiles();
      drawHeight();
    }

    // ---- input
    let frame = 0;
    const later = (f) => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(f);
    };
    let timer = 0;
    function stop() {
      clearInterval(timer);
      timer = 0;
      play.textContent = "再生";
    }
    play.addEventListener("click", () => {
      if (timer) return stop();
      if (state.index === model.cases.length - 1) select(0);
      play.textContent = "一時停止";
      timer = setInterval(() => {
        if (!root.isConnected || state.index === model.cases.length - 1) return stop();
        select(state.index + 1);
      }, 45);
    });
    angle.input.addEventListener("input", () => {
      stop();
      const index = model.nearest(angle.read());
      later(() => select(index));
    });
    time.input.addEventListener("input", () => {
      state.time = time.read();
      time.show();
      later(() => {
        paint();
        drawProfiles();
        drawHeight();
      });
    });
    function drag(target, pick) {
      target.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        target.setPointerCapture(e.pointerId);
        stop();
        pick(e);
      });
      target.addEventListener("pointermove", (e) => {
        if (e.buttons || (e.pointerType === "mouse" && target !== scan.svg && target !== svg)) pick(e);
      });
    }
    drag(svg, (e) => {
      const box = svg.getBoundingClientRect();
      const x = X[0] + ((e.clientX - box.left) / box.width) * (X[1] - X[0]);
      const y = Y[0] + ((e.clientY - box.top) / box.height) * (Y[1] - Y[0]);
      state.side = y > 0 ? -1 : 1;
      state.height = Math.max((Math.hypot(x, y) - R) * 1e3, HEIGHTS[0]);
      select(model.nearest(Math.atan2(-x, Math.abs(y)) * 180 / Math.PI));
    });
    drag(scan.svg, (e) => {
      const a = scan.invertX(e.clientX - scan.svg.getBoundingClientRect().left);
      select(model.nearest(Math.min(90, Math.max(-90, a))));
    });
    for (const chart of [voltage, density]) {
      drag(chart.svg, (e) => {
        state.height = Math.min(HEIGHTS[360], Math.max(HEIGHTS[0], chart.invertX(e.clientX - chart.svg.getBoundingClientRect().left)));
        drawHeight();
      });
    }

    root.replaceChildren(panel);
    root.classList.add("sm-ready");
    mapTabs.nodes[0].classList.add("sm-active");
    chartTabs.nodes[0].classList.add("sm-active");
    zoomTabs.nodes[0].classList.add("sm-active");
    paint();
    responsive(root, [scan, voltage, density], () => {
      drawScan();
      select(state.index);
    });
  }

  // ------------------------------------------------------------------ mount

  const WIDGETS = {
    "zhao-populations": zhaoPopulations, "steady-populations": steadyPopulations, "branch-ratio": branchRatio,
    "outer-replacement": outerReplacement, "type-explorer": typeExplorer, "steady-projection": steadyProjection,
    "diurnal-explorer": diurnalExplorer,
  };

  function mountAll() {
    document.querySelectorAll(".sm-widget[data-widget]").forEach((node) => {
      if (node.dataset.mounted) return;
      node.dataset.mounted = "1";
      const build = WIDGETS[node.dataset.widget];
      if (!build) return;
      build(node).catch((error) => {
        node.classList.add("sm-ready");
        el("p", { class: "sm-error" }, node, `対話図を読み込めませんでした：${error.message}`);
      });
    });
  }

  if (window.document$) window.document$.subscribe(mountAll);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountAll);
  else mountAll();
})();
