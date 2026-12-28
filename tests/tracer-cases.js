// Shared by tests/tracer.test.mjs (node, float64 reference) and tests/tracer-gpu.html (GPU).
// Pure JS, no DOM / WebGPU.
import { sphereIntegrate } from '../src/tracer-sl-cpu.js';

export const EARTH_A = 6.37122e6;
export const DAY = 86400;

// Williamson et al. (1992) test case 1: cosine bell advected by solid-body rotation.
//   u = u0 (cos phi cos alpha + sin phi cos lam sin alpha), v = -u0 sin lam sin alpha,
//   u0 = 2 pi a / 12 days, bell h0/2 (1 + cos(pi r / R)) for r < R, R = a/3 (great-circle distance),
//   centre (3 pi/2, 0), h0 = 1000 m. One revolution = 12 days = 1728 steps at dt = 600 s.
export const W1 = { h0: 1000, R: 1 / 3, lc: 3 * Math.PI / 2, pc: 0, days: 12, dt: 600 };
export function williamson1(G, alpha) {
  const { nlat, nlon } = G, n = nlat * nlon;
  const u0 = 2 * Math.PI * EARTH_A / (W1.days * DAY);
  const u = new Float64Array(n), v = new Float64Array(n), q = new Float64Array(n);
  for (let j = 0; j < nlat; j++) {
    const ph = G.phi[j];
    for (let i = 0; i < nlon; i++) {
      const la = G.lam[i], k = j * nlon + i;
      u[k] = u0 * (Math.cos(ph) * Math.cos(alpha) + Math.sin(ph) * Math.cos(la) * Math.sin(alpha));
      v[k] = -u0 * Math.sin(la) * Math.sin(alpha);
      const c = Math.sin(W1.pc) * Math.sin(ph) + Math.cos(W1.pc) * Math.cos(ph) * Math.cos(la - W1.lc);
      const r = Math.acos(Math.max(-1, Math.min(1, c)));
      q[k] = r < W1.R ? W1.h0 / 2 * (1 + Math.cos(Math.PI * r / W1.R)) : 0;
    }
  }
  return { u, v, q, steps: Math.round(W1.days * DAY / W1.dt) };
}

// Normalized Williamson error norms (area-weighted) of q vs the exact qT, plus extrema and mass drift.
export function sphereNorms(G, q, qT) {
  const n = q.length, d = new Float64Array(n), ad = new Float64Array(n), d2 = new Float64Array(n);
  const aT = new Float64Array(n), T2 = new Float64Array(n);
  let linf = 0, maxT = 0, min = Infinity, max = -Infinity;
  for (let k = 0; k < n; k++) {
    d[k] = q[k] - qT[k]; ad[k] = Math.abs(d[k]); d2[k] = d[k] * d[k];
    aT[k] = Math.abs(qT[k]); T2[k] = qT[k] * qT[k];
    linf = Math.max(linf, ad[k]); maxT = Math.max(maxT, aT[k]);
    min = Math.min(min, q[k]); max = Math.max(max, q[k]);
  }
  return {
    l1: sphereIntegrate(G, ad) / sphereIntegrate(G, aT),
    l2: Math.sqrt(sphereIntegrate(G, d2) / sphereIntegrate(G, T2)),
    linf: linf / maxT,
    min, max,
    mass: sphereIntegrate(G, q) / sphereIntegrate(G, qT) - 1,
  };
}

// Flat translation test: Gaussian blob (sigma in cells) on the 256x256 torus, uniform velocity
// (grid units per unit time), dt = 0.4 (flat model). Default: u = 0.5, v = 0.25 -> Courant 0.2 / 0.1
// per step; 2560 steps = 2 domain crossings in x and 1 in y, exact solution = IC.
export const FLAT_T = { nx: 256, ny: 256, dt: 0.4, sigma: 6 };
export function flatTranslation({ nx, ny, sigma } = FLAT_T, u0 = 0.5, v0 = 0.25) {
  const n = nx * ny, q = new Float64Array(n);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const dx = i - nx / 2, dy = j - ny / 2;
    q[j * nx + i] = Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
  }
  return { q, u: new Float64Array(n).fill(u0), v: new Float64Array(n).fill(v0) };
}
export function flatNorms(q, qT) {
  let s1 = 0, s2 = 0, t1 = 0, t2 = 0, linf = 0, maxT = 0, min = Infinity, max = -Infinity, m = 0, mT = 0;
  for (let k = 0; k < q.length; k++) {
    const d = q[k] - qT[k];
    s1 += Math.abs(d); s2 += d * d; t1 += Math.abs(qT[k]); t2 += qT[k] * qT[k];
    linf = Math.max(linf, Math.abs(d)); maxT = Math.max(maxT, Math.abs(qT[k]));
    min = Math.min(min, q[k]); max = Math.max(max, q[k]); m += q[k]; mT += qT[k];
  }
  return { l1: s1 / t1, l2: Math.sqrt(s2 / t2), linf: linf / maxT, min, max, mass: m / mT - 1 };
}

// The pre-T8a flat scheme (src/shaders/tracer.wgsl before T8a), pure advection part, for comparison:
// first-order upwind with the CFL clamp that scales the velocity down when (|u|+|v|) dt/dx > 0.9.
export function upwindStep(q, u, v, { nx, ny, dt }) {
  const out = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const il = (i + nx - 1) % nx, ir = (i + 1) % nx, jd = (j + ny - 1) % ny, ju = (j + 1) % ny;
    const k = j * nx + i, qc = q[k];
    const cfl = (Math.abs(u[k]) + Math.abs(v[k])) * dt;
    const safe = cfl > 0.9 ? 0.9 / cfl : 1;
    const us = u[k] * safe, vs = v[k] * safe;
    const dqx = us < 0 ? q[j * nx + ir] - qc : qc - q[j * nx + il];
    const dqy = vs < 0 ? q[ju * nx + i] - qc : qc - q[jd * nx + i];
    out[k] = Math.max(0, qc - dt * (us * dqx + vs * dqy));
  }
  return out;
}

export const fmtNorms = (r) =>
  `l1 ${r.l1.toExponential(3)}  l2 ${r.l2.toExponential(3)}  linf ${r.linf.toExponential(3)}  ` +
  `min ${r.min.toExponential(2)}  max ${r.max.toPrecision(6)}  mass drift ${r.mass.toExponential(2)}`;
