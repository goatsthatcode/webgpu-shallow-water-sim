// Semi-Lagrangian quasi-monotone cubic tracer advection: plain-JS float64 reference (no GPU, runs
// under node). Mirrors src/shaders/tracer.wgsl (flat) and src/shaders/tracer-sphere.wgsl (sphere)
// operation by operation, so tests/tracer.test.mjs can check the math and tests/tracer-gpu.html can
// compare the GPU kernels against it. Also builds the sphere row table the GPU kernel reads.
//
// Scheme (docs/SPEC-T8-tracers.md, design decision 1), one step q^n -> q^{n+1} at every grid point:
//   1. Departure point by a two-iteration midpoint trajectory with the (frozen) layer-1 velocity:
//        alpha = dt u(x);  repeat 2x: alpha = dt u(x - alpha/2) (velocity bilinearly interpolated);
//        x_d = x - alpha.
//      Flat: grid units (dx = 1), torus wrap. Sphere: the displacement is a rotation of the unit
//      position vector along a great circle (no lat/lon integration, so nothing is singular at the
//      poles); velocities are interpolated as 3D Cartesian vectors (smooth across the poles, unlike
//      the (u, v) components).
//   2. q(x_d) by tensor-product cubic Lagrange interpolation on the 4x4 surrounding grid points
//      (sphere: uniform in longitude, non-uniform in latitude on the Gaussian rows).
//   3. Quasi-monotone limiter (ECMWF style): clamp to [min, max] of the 4 corner values of the cell
//      containing x_d, so no new extrema (no negative moisture, no ringing).
//      Grid-line snapping: a fractional offset within SNAP (1e-4 of a cell) of a grid line is snapped
//      onto it, and a point ON a grid line is bounded by the corners of EVERY cell containing it (2
//      cells on an edge, 4 on a node: a 2x3 / 3x3 block, all inside the 4x4 stencil). Without this,
//      for exactly grid-aligned flow (zonal flow on the sphere, axis-aligned flow on the torus) the
//      departure point sits on a row up to roundoff and f32 vs f64 rounding decides which neighbouring
//      row bounds the limiter: the Williamson-1 alpha = 0 mass drift was +1.5% on the CPU and -5.8% on
//      the GPU before the fix. (Bounding by the edge's own two values instead is deterministic too but
//      clips more: alpha = 0 l2 0.352, mass -7.5%, vs 0.297 / +1.5% with the union rule.)
//   4. Source terms (T8a = the pre-T8 formulas, applied after advection), see flatSources/sphereSources.
// Not conservative: total mass drifts slightly (reported by the tests).
//
// Sphere grid conventions (same as the spectral scheme): nlat Gaussian rows, j = 0 southernmost,
// phi_j = asin(mu_j); lambda_i = 2 pi i / nlon. Pole continuation: the row "beyond" the northernmost
// row r = nlat - 1 is row nlat - 1 itself seen across the pole, i.e. latitude pi - phi, longitude
// shifted by pi (nlon/2 columns); likewise row nlat + 1 <- row nlat - 2 and, in the south,
// row -1 <- row 0 (latitude -pi - phi), row -2 <- row 1. Extended rows r = -2 .. nlat + 1.
import { gaussLegendre } from './spectral/legendre-cpu.js';

const TAU = 2 * Math.PI;
const mod = (a, n) => ((a % n) + n) % n;
export const SNAP = 1e-4; // grid-line snapping tolerance, fraction of a cell (same in the WGSL kernels)

// Split a coordinate in cell units into [integer cell, fraction] with grid-line snapping.
export function splitSnap(x) {
  let i0 = Math.floor(x), f = x - i0;
  if (f < SNAP) f = 0;
  else if (f > 1 - SNAP) { i0 += 1; f = 0; }
  return [i0, f];
}

// Limiter bounds from the 4x4 stencil s[4*b + a] (rows j0-1+b, columns i0-1+a): [min, max] over the
// corners of every cell containing the point: columns {i0, i0+1} if fx > 0 else {i0-1, i0, i0+1},
// rows likewise with fy.
export function stencilBounds(s, fx, fy) {
  let lo = Infinity, hi = -Infinity;
  for (let b = fy > 0 ? 1 : 0; b <= 2; b++) {
    for (let a = fx > 0 ? 1 : 0; a <= 2; a++) { lo = Math.min(lo, s[4 * b + a]); hi = Math.max(hi, s[4 * b + a]); }
  }
  return [lo, hi];
}
const st = new Float64Array(16); // stencil scratch (single-threaded reference)

// Tensor-product cubic of the stencil in st with weights wx (columns), wy (rows).
function tensor(wx, wy) {
  let raw = 0;
  for (let b = 0; b < 4; b++) raw += wy[b] * (wx[0] * st[4 * b] + wx[1] * st[4 * b + 1] + wx[2] * st[4 * b + 2] + wx[3] * st[4 * b + 3]);
  return raw;
}

// Cubic Lagrange weights on the uniform nodes -1, 0, 1, 2 at fractional offset t in [0, 1).
export function cubicWeightsUniform(t) {
  return [
    -t * (t - 1) * (t - 2) / 6,
    (t + 1) * (t - 1) * (t - 2) / 2,
    -(t + 1) * t * (t - 2) / 2,
    (t + 1) * t * (t - 1) / 6,
  ];
}

// Cubic Lagrange weights at x on 4 arbitrary distinct nodes xs.
export function cubicWeights(x, xs) {
  const w = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    let p = 1;
    for (let m = 0; m < 4; m++) if (m !== k) p *= (x - xs[m]) / (xs[k] - xs[m]);
    w[k] = p;
  }
  return w;
}

// ───────────────────────────────────────────────────────────────── flat (torus, dx = 1)

export function bilinearFlat(f, nx, ny, x, y) {
  const i0 = Math.floor(x), j0 = Math.floor(y), fx = x - i0, fy = y - j0;
  const ia = mod(i0, nx), ib = mod(i0 + 1, nx), ja = mod(j0, ny), jb = mod(j0 + 1, ny);
  const a = f[ja * nx + ia] * (1 - fx) + f[ja * nx + ib] * fx;
  const b = f[jb * nx + ia] * (1 - fx) + f[jb * nx + ib] * fx;
  return a * (1 - fy) + b * fy;
}

// Departure point of grid point (i, j); u, v in grid units per unit time. Returns unwrapped [x, y].
export function flatDeparture(u, v, nx, ny, dt, i, j) {
  let ax = dt * u[j * nx + i], ay = dt * v[j * nx + i];
  for (let it = 0; it < 2; it++) {
    const xm = i - 0.5 * ax, ym = j - 0.5 * ay;
    ax = dt * bilinearFlat(u, nx, ny, xm, ym);
    ay = dt * bilinearFlat(v, nx, ny, xm, ym);
  }
  return [i - ax, j - ay];
}

// Quasi-monotone bicubic interpolation at (x, y). Returns { val (clamped), raw, lo, hi }.
export function cubicFlat(q, nx, ny, x, y) {
  const [i0, fx] = splitSnap(x), [j0, fy] = splitSnap(y);
  const wx = cubicWeightsUniform(fx), wy = cubicWeightsUniform(fy);
  for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) st[4 * b + a] = q[mod(j0 - 1 + b, ny) * nx + mod(i0 - 1 + a, nx)];
  const raw = tensor(wx, wy);
  const [lo, hi] = stencilBounds(st, fx, fy);
  return { val: Math.min(Math.max(raw, lo), hi), raw, lo, hi };
}

// Pre-T8 flat source terms (unchanged formulas): evaporation e_evap*max(0, -cos(2 pi j/ny)) in the
// equatorial half of the domain, Newtonian precipitation k_prec*max(0, q - q_sat), explicit, q >= 0.
export function flatSources(qa, j, ny, dt, { e_evap, k_prec, q_sat }) {
  const evap = e_evap * Math.max(0, -Math.cos(TAU * j / ny));
  const prec = k_prec * Math.max(0, qa - q_sat);
  return Math.max(0, qa + dt * (evap - prec));
}

// One flat step. sources: { e_evap, k_prec, q_sat } or null (pure advection).
export function flatStep(q, u, v, { nx, ny, dt, sources = null }) {
  const out = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const [xd, yd] = flatDeparture(u, v, nx, ny, dt, i, j);
    const qa = cubicFlat(q, nx, ny, xd, yd).val;
    out[j * nx + i] = sources ? flatSources(qa, j, ny, dt, sources) : qa;
  }
  return out;
}

// ───────────────────────────────────────────────────────────────── sphere (Gaussian grid)

// Grid description shared by the CPU reference and the GPU kernel.
//   rowTable: Float32Array(4 * (nlat + 4)), entry r + 2 for extended row r = -2 .. nlat+1:
//     (phi_ext, source row, longitude shift in columns (0 or nlon/2), 0). Uploaded as is to the GPU.
export function sphereGrid(nlat, nlon) {
  if (nlon % 2) throw new Error('sphereGrid: nlon must be even (pole continuation shifts by nlon/2)');
  const { mu, w } = gaussLegendre(nlat);
  const phi = Float64Array.from(mu, Math.asin);
  const ext = (r) => {
    if (r < 0) { const s = -1 - r; return [-Math.PI - phi[s], s, nlon / 2]; }
    if (r >= nlat) { const s = 2 * nlat - 1 - r; return [Math.PI - phi[s], s, nlon / 2]; }
    return [phi[r], r, 0];
  };
  const rowTable = new Float32Array(4 * (nlat + 4));
  const rows = [];
  for (let r = -2; r <= nlat + 1; r++) {
    const e = ext(r);
    rows.push(e);
    rowTable.set([e[0], e[1], e[2], 0], 4 * (r + 2));
  }
  const lam = Float64Array.from({ length: nlon }, (_, i) => TAU * i / nlon);
  return { nlat, nlon, mu, w, phi, lam, rows, rowTable, row: (r) => rows[r + 2] };
}

export const cart = (lam, phi) => [Math.cos(phi) * Math.cos(lam), Math.cos(phi) * Math.sin(lam), Math.sin(phi)];
export const latlon = (p) => [Math.atan2(p[1], p[0]), Math.atan2(p[2], Math.hypot(p[0], p[1]))];

// Locate (lam, phi) on the extended grid: column i0 in [0, nlon) and fraction fx, bracketing
// extended row r in [-1, nlat - 1] with rowPhi(r) <= phi < rowPhi(r + 1), and fy in [0, 1); both
// fractions snapped to grid lines (SNAP). phiS = phi snapped onto row r when fy was snapped to 0.
export function sphereLocate(G, lam, phi) {
  const { nlat, nlon } = G;
  let [i0, fx] = splitSnap(mod(lam / TAU * nlon, nlon));
  i0 = mod(i0, nlon); // snapping (or mod() rounding) can give nlon
  let r = Math.floor((phi + Math.PI / 2) / Math.PI * nlat - 0.5);
  r = Math.max(-1, Math.min(nlat - 1, r));
  while (r > -1 && phi < G.row(r)[0]) r--;
  while (r < nlat - 1 && phi >= G.row(r + 1)[0]) r++;
  const p0 = G.row(r)[0], p1 = G.row(r + 1)[0];
  let fy = Math.min(1, Math.max(0, (phi - p0) / (p1 - p0)));
  if (fy < SNAP) fy = 0;
  else if (fy > 1 - SNAP && r < nlat - 1) { r += 1; fy = 0; }
  const phiS = fy === 0 ? G.row(r)[0] : phi;
  return { i0, fx, r, fy, phiS };
}

// Index into a (nlat x nlon) field of extended row r, column c (any integer).
export function sphereIndex(G, r, c) {
  const [, src, shift] = G.row(r);
  return src * G.nlon + mod(c + shift, G.nlon);
}

// 3D Cartesian velocity (m/s) at real grid point (column i, row j): u e_lambda + v e_phi.
export function velCart(G, u, v, i, j) {
  const k = j * G.nlon + i, lam = G.lam[i], ph = G.phi[j];
  const sl = Math.sin(lam), cl = Math.cos(lam), sp = Math.sin(ph), cp = Math.cos(ph);
  return [-u[k] * sl - v[k] * sp * cl, u[k] * cl - v[k] * sp * sl, v[k] * cp];
}

// Bilinear interpolation of the Cartesian velocity at (lam, phi).
export function interpVelSphere(G, u, v, lam, phi) {
  const { i0, fx, r, fy } = sphereLocate(G, lam, phi);
  const out = [0, 0, 0];
  const corners = [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]];
  for (const [di, dj, wgt] of corners) {
    const k = sphereIndex(G, r + dj, i0 + di);
    const V = velCart(G, u, v, k % G.nlon, Math.floor(k / G.nlon));
    out[0] += wgt * V[0]; out[1] += wgt * V[1]; out[2] += wgt * V[2];
  }
  return out;
}

// Move unit vector P a great-circle distance s * t / a against direction V (V projected onto the
// tangent plane at P): returns P cos(th) - Vhat sin(th), th = |V_t| t / a.
export function rotateBack(P, V, t, a) {
  const d = V[0] * P[0] + V[1] * P[1] + V[2] * P[2];
  const Vt = [V[0] - d * P[0], V[1] - d * P[1], V[2] - d * P[2]];
  const s = Math.hypot(Vt[0], Vt[1], Vt[2]);
  if (s === 0) return P.slice();
  const th = s * t / a, c = Math.cos(th), sn = Math.sin(th) / s;
  return [P[0] * c - Vt[0] * sn, P[1] * c - Vt[1] * sn, P[2] * c - Vt[2] * sn];
}

// Departure point of grid point (i, j). Returns { P, D, lam, phi } (D, lam, phi = departure point).
export function sphereDeparture(G, u, v, dt, a, i, j) {
  const P = cart(G.lam[i], G.phi[j]);
  let Vm = velCart(G, u, v, i, j);
  for (let it = 0; it < 2; it++) {
    const M = rotateBack(P, Vm, 0.5 * dt, a);
    const [lm, pm] = latlon(M);
    Vm = interpVelSphere(G, u, v, lm, pm);
  }
  const D = rotateBack(P, Vm, dt, a);
  const [lam, phi] = latlon(D);
  return { P, D, lam, phi };
}

// Quasi-monotone cubic interpolation of q at (lam, phi). Returns { val, raw, lo, hi }.
export function cubicSphere(G, q, lam, phi) {
  const { i0, fx, r, fy, phiS } = sphereLocate(G, lam, phi);
  const wx = cubicWeightsUniform(fx);
  const xs = [G.row(r - 1)[0], G.row(r)[0], G.row(r + 1)[0], G.row(r + 2)[0]];
  const wy = cubicWeights(phiS, xs);
  for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) st[4 * b + a] = q[sphereIndex(G, r - 1 + b, i0 - 1 + a)];
  const raw = tensor(wx, wy);
  const [lo, hi] = stencilBounds(st, fx, fy);
  return { val: Math.min(Math.max(raw, lo), hi), raw, lo, hi };
}

// T8a sphere source terms: the flat formulas on the Gaussian rows. The flat profile
// max(0, -cos(2 pi j/ny)) with "latitude" pi j/ny - pi/2 equals max(0, cos(2 phi)), i.e. an
// evaporation belt |phi| < 45 deg peaking at the equator. Rates are per rate unit; rateScale converts
// to per second (sphere: 1/3600, i.e. the slider values are per model hour).
export function sphereSources(qa, phi, dt, { e_evap, k_prec, q_sat, rateScale }) {
  const evap = e_evap * rateScale * Math.max(0, Math.cos(2 * phi));
  const prec = k_prec * rateScale * Math.max(0, qa - q_sat);
  return Math.max(0, qa + dt * (evap - prec));
}

// One sphere step. u, v in m/s (nlat*nlon, row-major, j = 0 south), dt in s, a in m.
export function sphereStep(G, q, u, v, { dt, a, sources = null }) {
  const { nlat, nlon } = G;
  const out = new Float64Array(nlat * nlon);
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
    const d = sphereDeparture(G, u, v, dt, a, i, j);
    const qa = cubicSphere(G, q, d.lam, d.phi).val;
    out[j * nlon + i] = sources ? sphereSources(qa, G.phi[j], dt, sources) : qa;
  }
  return out;
}

// Area integral over the sphere (unit sphere / 4 pi): Gaussian weights sum to 1 over latitude.
export function sphereIntegrate(G, f) {
  let s = 0;
  for (let j = 0; j < G.nlat; j++) {
    let r = 0;
    for (let i = 0; i < G.nlon; i++) r += f[j * G.nlon + i];
    s += G.w[j] * r / G.nlon;
  }
  return s;
}
