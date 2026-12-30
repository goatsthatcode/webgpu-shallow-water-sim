// Run: node tests/tracer.test.mjs [--quick]
// Float64 reference checks of the T8a semi-Lagrangian tracer math (src/tracer-sl-cpu.js):
//   1. interpolation weights, limiter, flat departure points and torus wrap;
//   2. sphere grid table, point location, pole-crossing interpolation and departure points
//      (solid-body rotation about a tilted / equatorial axis, compared with the exact rotation);
//   3. flat translation of a Gaussian (SL vs the pre-T8a upwind scheme, same test);
//   4. Williamson case 1 (cosine bell, solid-body rotation) at T42 grid, dt = 600 s, one revolution,
//      alpha = 0, pi/4, pi/2, without and with the T8b global mass fixer. --quick skips 3 and 4.
//   5. (T8b) moisture physics: q_sat(T), single-cell relaxation, precipitation threshold, q >= 0,
//      global budget sum(E) - sum(P) = d/dt sum(q) on a quiescent flow (flat and sphere).
import {
  cubicWeightsUniform, cubicWeights, flatDeparture, cubicFlat, flatStep,
  sphereGrid, sphereLocate, cart, latlon, cubicSphere, sphereDeparture, sphereStep,
} from '../src/tracer-sl-cpu.js';
import { GAMMA, RH_CRIT, K_COUPLE, T_OFFSET, COUPLE_LIM, coupledTproxy, finishStep, flatTproxy, sphereTproxy, qSat, moistureSources, flatRows, sphereRows } from '../src/tracer-physics.js';
import { williamson1, sphereNorms, flatTranslation, flatNorms, upwindStep, fmtNorms, FLAT_T, EARTH_A, W1 } from './tracer-cases.js';

const quick = process.argv.includes('--quick');
let failed = 0;
const check = (name, err, tol) => {
  const ok = Number.isFinite(err) && err <= tol; if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(62)} ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
};
const info = (s) => console.log('INFO  ' + s);

// ── 1. weights / flat ────────────────────────────────────────────────────────────────────────────
{
  const poly = (x) => 0.3 - 1.7 * x + 0.9 * x * x + 0.45 * x * x * x;
  let e = 0;
  for (const t of [0, 0.1, 0.37, 0.5, 0.999]) {
    const w = cubicWeightsUniform(t);
    e = Math.max(e, Math.abs(w[0] * poly(-1) + w[1] * poly(0) + w[2] * poly(1) + w[3] * poly(2) - poly(t)));
  }
  check('uniform cubic weights reproduce a cubic', e, 1e-14);
  const xs = [-1.3, -0.2, 0.75, 2.1];
  e = 0;
  for (const x of [-0.2, 0.1, 0.5, 0.74]) {
    const w = cubicWeights(x, xs);
    e = Math.max(e, Math.abs(w.reduce((s, wk, k) => s + wk * poly(xs[k]), 0) - poly(x)));
  }
  check('non-uniform cubic weights reproduce a cubic', e, 1e-13);

  const nx = 32, ny = 16, n = nx * ny, dt = 0.4;
  const u = new Float64Array(n).fill(1.7), v = new Float64Array(n).fill(-0.6);
  const [xd, yd] = flatDeparture(u, v, nx, ny, dt, 3, 5);
  check('flat departure, uniform flow = x - u dt', Math.hypot(xd - (3 - 0.68), yd - (5 + 0.24)), 1e-14);
  const c = new Float64Array(n).fill(0.42);
  check('flat: constant field preserved (C = 0.68)', Math.max(...flatStep(c, u, v, { nx, ny, dt }).map((x) => Math.abs(x - 0.42))), 1e-15);
  // Integer shift (u dt = 1 cell, v dt = -2 cells): exact permutation, including across the wrap.
  const r = Float64Array.from({ length: n }, (_, k) => Math.sin(k * 12.9898) * 43758.5453 % 1);
  const sh = flatStep(r, new Float64Array(n).fill(2.5), new Float64Array(n).fill(-5), { nx, ny, dt });
  let es = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) es = Math.max(es, Math.abs(sh[j * nx + i] - r[((j + 2) % ny) * nx + (i + nx - 1) % nx]));
  check('flat: integer-cell shift is an exact torus permutation', es, 1e-15);
  // Smooth periodic field, sub-cell shift: cubic accuracy.
  const s = Float64Array.from({ length: n }, (_, k) => Math.sin(2 * Math.PI * (k % nx) / nx) * Math.cos(2 * Math.PI * Math.floor(k / nx) / ny));
  const xq = 7.3, yq = 15.6; // yq between the last row and row 0 (wrap)
  const exact = Math.sin(2 * Math.PI * xq / nx) * Math.cos(2 * Math.PI * yq / ny);
  check('flat: cubic interp of a smooth field across the y wrap', Math.abs(cubicFlat(s, nx, ny, xq, yq).val - exact), 2e-3);
  // Limiter: a step makes the raw cubic overshoot; the clamped value stays in the corner range.
  const stp = Float64Array.from({ length: n }, (_, k) => (k % nx) >= 10 ? 1 : 0);
  const li = cubicFlat(stp, nx, ny, 10.4, 3);
  check('flat limiter: raw cubic overshoots at a step (raw - 1 > 0)', li.raw > 1 ? 0 : 1, 0);
  check('flat limiter: clamped value within corner [min, max]', Math.max(li.val - li.hi, li.lo - li.val, 0), 0);
}

// ── 2. sphere math ───────────────────────────────────────────────────────────────────────────────
const G = sphereGrid(64, 128);
{
  const { nlat } = G;
  let e = 0;
  for (let r = -2; r <= nlat + 1; r++) {
    const [p, src] = G.row(r);
    if (r < 0) e = Math.max(e, Math.abs(p - (-Math.PI - G.phi[src])));
    if (r >= nlat) e = Math.max(e, Math.abs(p - (Math.PI - G.phi[src])));
    if (r > -2 && G.row(r)[0] <= G.row(r - 1)[0]) e = 1;
  }
  check('row table: mirrored rows, strictly increasing phi_ext', e, 1e-15);
  let bad = 0;
  const tol = 1e-4 * 0.05; // SNAP x row spacing (rad)
  for (let k = 0; k < 20000; k++) {
    const lam = (k * 0.618034) % (2 * Math.PI) - 1, phi = Math.asin(2 * ((k * 0.7548777) % 1) - 1);
    const L = sphereLocate(G, lam, phi);
    if (!(G.row(L.r)[0] - tol <= phi && phi <= G.row(L.r + 1)[0] && L.fx >= 0 && L.fx < 1 && L.i0 >= 0 && L.i0 < G.nlon)) bad++;
  }
  for (const phi of [Math.PI / 2, -Math.PI / 2, G.phi[63], G.phi[0], 0, G.phi[20] - 1e-7, G.phi[20] + 1e-7]) {
    const L = sphereLocate(G, 0.3, phi);
    if (!(G.row(L.r)[0] - tol <= phi && phi <= G.row(L.r + 1)[0])) bad++;
  }
  check('sphereLocate brackets 20000 random points + poles (snap tol)', bad, 0);
  // grid-line snapping: a point within roundoff of a row lands exactly on it (fy = 0, phiS = row phi)
  const Ls = sphereLocate(G, 0.3, G.phi[20] - 1e-9);
  check('sphereLocate snaps a near-row point onto the row', Math.abs(Ls.r - 20) + Ls.fy + Math.abs(Ls.phiS - G.phi[20]), 0);

  // Smooth field defined in Cartesian coordinates (no pole singularity): exact values anywhere.
  const fC = (p) => 1 + 0.5 * p[0] - 0.3 * p[1] + 0.8 * p[2] + 0.4 * p[0] * p[2] + 0.2 * p[1] * p[1];
  const q = new Float64Array(G.nlat * G.nlon);
  for (let j = 0; j < G.nlat; j++) for (let i = 0; i < G.nlon; i++) q[j * G.nlon + i] = fC(cart(G.lam[i], G.phi[j]));
  // Accuracy is checked on the RAW cubic: the field's maximum along a meridian lies at the pole,
  // between the outermost rows, so the quasi-monotone clamp legitimately clips it there (by design).
  let emid = 0, epole = 0, ecross = 0, eclip = 0;
  for (let k = 0; k < 400; k++) {
    const lam = 2 * Math.PI * k / 400;
    for (const phi of [0.31, -0.77, 1.2]) emid = Math.max(emid, Math.abs(cubicSphere(G, q, lam, phi).raw - fC(cart(lam, phi))));
    // beyond the outermost Gaussian rows (stencil uses mirrored rows across the pole), and at the poles
    for (const phi of [0.5 * (G.phi[63] + Math.PI / 2), Math.PI / 2, -0.5 * (G.phi[63] + Math.PI / 2), -Math.PI / 2, G.phi[63] + 1e-9]) {
      const c = cubicSphere(G, q, lam, phi);
      epole = Math.max(epole, Math.abs(c.raw - fC(cart(lam, phi))));
      eclip = Math.max(eclip, Math.abs(c.val - fC(cart(lam, phi))));
    }
    // continuity: the same physical point written as (lam, phi) and as (lam + pi, pi - phi) via latlon(cart())
    const phi = 1.555;
    const [l2, p2] = latlon(cart(lam + Math.PI, Math.PI - phi));
    ecross = Math.max(ecross, Math.abs(cubicSphere(G, q, lam, phi).val - cubicSphere(G, q, l2, p2).val));
  }
  check('sphere cubic (raw): smooth Cartesian field, mid-latitudes', emid, 1e-5);
  check('sphere cubic (raw): beyond last row / at the poles (pole continuation)', epole, 1e-5);
  check('sphere cubic: single-valued at the pole (lam, phi) == (lam+pi, pi-phi)', ecross, 1e-12);
  info(`sphere cubic max errors on a quadratic Cartesian field: raw mid ${emid.toExponential(2)}, raw polar ${epole.toExponential(2)}, ` +
       `clamped polar ${eclip.toExponential(2)} (limiter clips the polar extremum)`);

  // Departure points for solid-body rotation about the axis tilted by alpha: exact departure is the
  // rotation of P by -w dt about that axis (w = u0 / a). Compare all grid points.
  const dt = 600;
  for (const alpha of [0, Math.PI / 4, Math.PI / 2]) {
    const { u, v } = williamson1(G, alpha);
    const w = 2 * Math.PI / (W1.days * 86400);
    const ax = [-Math.sin(alpha), 0, Math.cos(alpha)]; // rotation axis (u formula above)
    let emax = 0;
    for (let j = 0; j < G.nlat; j++) for (let i = 0; i < G.nlon; i++) {
      const d = sphereDeparture(G, u, v, dt, EARTH_A, i, j);
      const P = cart(G.lam[i], G.phi[j]), th = -w * dt;
      // Rodrigues rotation of P about ax by th
      const c = Math.cos(th), s = Math.sin(th), kd = ax[0] * P[0] + ax[1] * P[1] + ax[2] * P[2];
      const kx = [ax[1] * P[2] - ax[2] * P[1], ax[2] * P[0] - ax[0] * P[2], ax[0] * P[1] - ax[1] * P[0]];
      const E = [0, 1, 2].map((m) => P[m] * c + kx[m] * s + ax[m] * kd * (1 - c));
      emax = Math.max(emax, Math.hypot(d.D[0] - E[0], d.D[1] - E[1], d.D[2] - E[2]));
    }
    // 2 pi / 128 = 0.049 rad grid spacing; displacement per step w dt a = 2.2e-3 rad
    check(`sphere departure vs exact rotation, alpha=${(alpha / Math.PI).toFixed(2)}pi (rad)`, emax, 1e-6);
  }
}

if (!quick) {
  // ── 3. flat translation: SL vs pre-T8a upwind ─────────────────────────────────────────────────
  for (const [u0, v0, steps, label] of [[0.5, 0.25, 2560, 'C=(0.2,0.1), 2560 steps: x 2 crossings, y 1'],
                                         [3.25, 1.625, 394, 'C=(1.3,0.65), 394 steps: x 2.0 crossings']]) {
    const { nx, ny, dt } = FLAT_T;
    const ic = flatTranslation(FLAT_T, u0, v0);
    // exact solution: IC shifted by (u0, v0) dt steps (periodic); Gaussian sampled analytically
    const sx = u0 * dt * steps, sy = v0 * dt * steps;
    const qT = new Float64Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const dx = ((i - nx / 2 - sx) % nx + 1.5 * nx) % nx - nx / 2, dy = ((j - ny / 2 - sy) % ny + 1.5 * ny) % ny - ny / 2;
      qT[j * nx + i] = Math.exp(-(dx * dx + dy * dy) / (2 * FLAT_T.sigma ** 2));
    }
    let a = ic.q, b = ic.q;
    const t0 = Date.now();
    for (let s = 0; s < steps; s++) a = flatStep(a, ic.u, ic.v, { nx, ny, dt });
    const tSL = Date.now() - t0;
    for (let s = 0; s < steps; s++) b = upwindStep(b, ic.u, ic.v, { nx, ny, dt });
    const rs = flatNorms(a, qT), ru = flatNorms(b, qT);
    info(`flat translation ${label}`);
    info(`  semi-Lagrangian: ${fmtNorms(rs)}  (${tSL} ms CPU)`);
    info(`  old upwind     : ${fmtNorms(ru)}`);
    check(`flat SL ${label.split(',')[0]}: no new extrema (min >= 0, max <= 1)`, Math.max(0, -rs.min, rs.max - 1), 0);
    check(`flat SL ${label.split(',')[0]}: l2 error < 0.25`, rs.l2, 0.25);
    check(`flat SL ${label.split(',')[0]}: SL l2 better than upwind (ratio)`, rs.l2 / ru.l2, 0.5);
  }

  // ── 4. Williamson 1 ────────────────────────────────────────────────────────────────────────────
  for (const alpha of [0, Math.PI / 4, Math.PI / 2]) {
    const c = williamson1(G, alpha);
    const res = {};
    for (const fixer of [false, true]) {
      let q = c.q;
      const t0 = Date.now();
      for (let s = 0; s < c.steps; s++) q = sphereStep(G, q, c.u, c.v, { dt: W1.dt, a: EARTH_A, fixer });
      const r = sphereNorms(G, q, c.q);
      res[fixer] = r;
      const tag = `W1 alpha=${(alpha / Math.PI).toFixed(2)}pi fixer ${fixer ? 'ON ' : 'OFF'}`;
      info(`${tag}, ${c.steps} steps (12 days), CPU f64: ${fmtNorms(r)}  (${Date.now() - t0} ms)`);
      if (!fixer) {
        check(`${tag}: no new extrema (min >= 0, max <= h0)`, Math.max(0, -r.min, r.max - W1.h0), 0);
        // Regression guards, not accuracy targets. Measured (T8a): l2 0.26-0.30, mass +1.5% .. +6.7%. The
        // error is dominated by the quasi-monotone clamp eroding the smooth peak at the small Courant number
        // (u0 dt / dx ~ 0.074): without the clamp l2 ~ 0.21 and mass drift < 1e-2 (see the T8a report).
        check(`${tag}: normalized l2 < 0.35 (regression guard)`, r.l2, 0.35);
        check(`${tag}: |mass drift| < 0.1 (regression guard)`, Math.abs(r.mass), 0.1);
      } else {
        // T8b mass fixer: multiplicative rescale to the pre-advection total each step (target 1e-3).
        check(`${tag}: q >= 0 and max <= h0 (fixer only scales down: drift was positive)`, Math.max(0, -r.min, r.max - W1.h0), 0);
        check(`${tag}: |mass drift| < 1e-3`, Math.abs(r.mass), 1e-3);
        check(`${tag}: normalized l2 < 0.35 (regression guard)`, r.l2, 0.35);
      }
    }
  }
}

// ── 5. moisture physics (T8b) ─────────────────────────────────────────────────────────────────────
{
  const par = (o) => ({ k_evap: 0.05, k_prec: 2, q_sat: 1, ...o });
  // q_sat(T): warm tropics / cold poles, ratio exp(2 GAMMA); both geometries share the shape.
  const ratioFlat = qSat(1, flatTproxy(128, 256)) / qSat(1, flatTproxy(0, 256));
  check('q_sat equator/pole ratio (flat) = exp(2 gamma) = 7.39, in the 5-10x target', Math.abs(ratioFlat - Math.exp(2 * GAMMA)) + (ratioFlat >= 5 && ratioFlat <= 10 ? 0 : 1), 1e-12);
  const Gs = sphereGrid(64, 128);
  const ratioSph = qSat(1, sphereTproxy(Gs.phi[32])) / qSat(1, sphereTproxy(Gs.phi[63]));
  info(`q_sat equatorial row / outermost Gaussian row (sphere) = ${ratioSph.toFixed(3)} (exp(2 gamma) = ${Math.exp(2 * GAMMA).toFixed(3)} at the exact poles)`);
  check('sphere Tproxy cos(2 phi) == flat -cos(2 pi j/ny) with phi = pi j/ny - pi/2',
    Math.max(...Array.from({ length: 64 }, (_, j) => Math.abs(sphereTproxy(Math.PI * j / 64 - Math.PI / 2) - flatTproxy(j, 64)))), 1e-14);

  // single cell relaxes to q_sat from dry (no precipitation); with precipitation it settles at the
  // fixed point of the discrete map.
  const Tp = 0.4, qs = qSat(1, Tp);
  let q = 0;
  for (let n = 0; n < 4000; n++) q = moistureSources(q, Tp, par({ k_prec: 0 }), 0.4).q;
  check('single cell: dry -> q_sat (k_prec = 0, 4000 steps)', Math.abs(q - qs) / qs, 1e-9);
  q = 0;
  const kE = 0.05, kP = 2, dtr = 0.4;
  let maxq = 0;
  for (let n = 0; n < 4000; n++) { q = moistureSources(q, Tp, par({}), dtr).q; maxq = Math.max(maxq, q); }
  // discrete fixed point: q = q1 - dp with q1 = q + a (qs - q), dp = b (q1 - rh qs), a = kE dtr, b = kP dtr
  const a1 = kE * dtr, b1 = Math.min(1, kP * dtr);
  // solve q = (1-b) q1 + b rh qs, q1 = (1-a) q + a qs  ->  q = ((1-b) a qs + b rh qs) / (1 - (1-b)(1-a))
  const qstar = ((1 - b1) * a1 * qs + b1 * RH_CRIT * qs) / (1 - (1 - b1) * (1 - a1));
  check('single cell with precipitation: fixed point of the discrete map', Math.abs(q - qstar) / qs, 1e-9);
  check('single cell with precipitation: stays in [RH_crit q_sat, q_sat] (q_eq/q_sat = ' + (qstar / qs).toFixed(4) + ')',
    Math.max(0, RH_CRIT * qs - q - 1e-12, q - qs), 0);
  // precipitation only above RH_crit q_sat
  let bad = 0;
  for (const f of [0, 0.3, 0.6, 0.8999, 0.9]) if (moistureSources(f * qs, Tp, par({ k_evap: 0 }), 0.4).prec !== 0) bad++;
  for (const f of [0.9001, 1.0, 1.5, 4]) if (!(moistureSources(f * qs, Tp, par({ k_evap: 0 }), 0.4).prec > 0)) bad++;
  check('precipitation is zero at/below RH_crit q_sat and positive above', bad, 0);
  // large k dt: limited form, q >= 0, never below RH_crit q_sat after precipitation, never above q_sat from evaporation
  let worst = 0, neg = 0;
  for (const kdt of [0.1, 1, 10, 1e3]) for (const f of [0, 0.5, 0.95, 1, 3, 20]) {
    const r = moistureSources(f * qs, Tp, par({ k_evap: kdt, k_prec: kdt }), 1);
    if (!(r.q >= 0)) neg++;
    if (f <= 1) worst = Math.max(worst, r.q - qs);
  }
  check('limited form: q >= 0 for k dt up to 1e3; evaporation never overshoots q_sat', neg + worst, 0);

  // global budget on a quiescent flow (u = v = 0): per step, change of the (area-weighted) total
  // equals sum(E dt) - sum(P dt) exactly, and matches the continuous-time budget sum(E) - sum(P) to O(k dt).
  const budget = (label, rows, nx, ny, stepFn, q0, sources, dt, steps) => {
    let q = q0, maxExact = 0, maxRate = 0;
    const tot = (f) => { let t = 0; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) t += rows.w[j] * f[j * nx + i]; return t; };
    for (let n = 0; n < steps; n++) {
      const diag = {};
      const qn = stepFn(q, diag);
      const dTot = tot(qn) - tot(q);
      let E = 0, P = 0, Ec = 0, Pc = 0;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const k = j * nx + i, w = rows.w[j], qsat = qSat(sources.q_sat, rows.T[j]), rs = sources.rateScale ?? 1;
        E += w * diag.evap[k]; P += w * diag.precip[k] * dt * rs;
        Ec += w * sources.k_evap * Math.max(0, qsat - q[k]) * rs;
        Pc += w * sources.k_prec * Math.max(0, q[k] - RH_CRIT * qsat) * rs;
      }
      maxExact = Math.max(maxExact, Math.abs(dTot - (E - P)) / Math.max(1e-30, tot(qn)));
      if (n % 10 === 0) maxRate = Math.max(maxRate, Math.abs(dTot / dt - (Ec - Pc)) / Math.max(1e-12, Math.abs(Ec) + Math.abs(Pc)));
      q = qn;
    }
    check(`${label}: step budget sum(E dt) - sum(P dt) == d(sum q), exact (relative)`, maxExact, 1e-13);
    check(`${label}: continuous budget sum(E) - sum(P) vs d/dt sum q (relative to |E|+|P|, O(k dt))`, maxRate, 0.06);
    return tot(q);
  };
  {
    const nx = 32, ny = 32, rows = flatRows(ny), dt = 0.05;
    const src = { k_evap: 0.5, k_prec: 1, q_sat: 1 };
    const q0 = Float64Array.from({ length: nx * ny }, (_, k) => 2.5 * Math.abs(Math.sin(k * 0.7311)) ** 2);
    const z = new Float64Array(nx * ny);
    const tot = budget('flat quiescent', rows, nx, ny, (q, diag) => flatStep(q, z, z, { nx, ny, dt, sources: src, fixer: true, diag }), q0, src, dt, 400);
    info(`flat quiescent final total ${tot.toFixed(3)}`);
  }
  {
    const rows = sphereRows(Gs), nx = 128, ny = 64, dt = 600;
    const src = { k_evap: 0.2, k_prec: 0.4, q_sat: 1, rateScale: 1 / 3600 };
    const q0 = Float64Array.from({ length: nx * ny }, (_, k) => 2.5 * Math.abs(Math.sin(k * 0.7311)) ** 2);
    const z = new Float64Array(nx * ny);
    budget('sphere quiescent', rows, nx, ny, (q, diag) => sphereStep(Gs, q, z, z, { dt, a: EARTH_A, sources: src, fixer: true, diag }), q0, src, dt, 40);
  }
}

// ── 6. (T13c) temperature-coupled q_sat: per-cell Tproxy from the height field ───────────────────────
{
  check('coupledTproxy: T_OFFSET at the mean, +1 per k DeltaH above it', Math.abs(coupledTproxy(5000, 5000, 3000) - T_OFFSET) + Math.abs(coupledTproxy(5000 + 0.2 * K_COUPLE * 3000, 5000, 3000) - T_OFFSET - 0.2), 1e-12);
  check('coupledTproxy: clamped to +-1.5', Math.abs(coupledTproxy(1e9, 0, 3000) - COUPLE_LIM) + Math.abs(coupledTproxy(-1e9, 0, 3000) + COUPLE_LIM), 0);
  check('coupledTproxy: DeltaH = 0 does not divide by zero', Number.isFinite(coupledTproxy(10, 0, 0)) ? 0 : 1, 0);
  // finishStep: Tcell equal to the row profile == the row path (bit-identical); a varying Tcell is used per cell
  const nx = 16, ny = 8, rows = flatRows(ny), q = Float64Array.from({ length: nx * ny }, (_, k) => 0.3 + 0.2 * Math.sin(k)), src = { k_evap: 0.3, k_prec: 1, q_sat: 1, rateScale: 1 };
  const Trow = new Float64Array(nx * ny); for (let j = 0; j < ny; j++) Trow.fill(rows.T[j], j * nx, (j + 1) * nx);
  const a = finishStep(rows, nx, ny, q, q, { sources: src, fixer: true, dt: 0.4 }), b = finishStep(rows, nx, ny, q, q, { sources: src, fixer: true, dt: 0.4, Tcell: Trow });
  check('finishStep: Tcell = row profile is bit-identical to the row path', a.every((x, k) => Object.is(x, b[k])) ? 0 : 1, 0);
  const Tc = Float64Array.from(Trow, (t, k) => t + 0.5 * Math.sin(3 * k)), c = finishStep(rows, nx, ny, q, q, { sources: src, fixer: false, dt: 0.4, Tcell: Tc });
  let worst = 0;
  for (let k = 0; k < nx * ny; k++) worst = Math.max(worst, Math.abs(c[k] - moistureSources(q[k], Tc[k], src, 0.4).q));
  check('finishStep: per-cell Tcell == moistureSources(q, Tcell[k])', worst, 0);
}

console.log(failed ? `\nFAILED (${failed})` : '\nALL PASS');
process.exit(failed ? 1 : 0);
