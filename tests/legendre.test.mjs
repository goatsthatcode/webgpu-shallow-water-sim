// Run: node tests/legendre.test.mjs   (float64 CPU reference; exits non-zero on failure)
import { buildLegendre, forwardCPU, inverseCPU, specOffset, specIndex, triSize, legendreTables } from '../src/spectral/legendre-cpu.js';

let failed = 0;
function check(name, err, tol) {
  const ok = err <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(58)} max err = ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
}
// deterministic PRNG
let s = 12345;
const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;

const configs = [[42, 64], [85, 128], [21, 32]];
for (const [T, nlat] of configs) {
  console.log(`\n== T=${T}, nlat=${nlat} ==`);
  const L = buildLegendre(T, nlat);
  const { mu, w, P, H } = L;

  // weights sum to 1; nodes symmetric
  check('sum of weights = 1', Math.abs(w.reduce((a, b) => a + b, 0) - 1), 1e-14);

  // quadrature exactness: sum w mu^k = 1/(k+1) (k even), 0 (k odd), k <= 2 nlat - 1
  let qe = 0;
  for (let k = 0; k <= 2 * nlat - 1; k++) {
    let sum = 0;
    for (let j = 0; j < nlat; j++) sum += w[j] * Math.pow(mu[j], k);
    qe = Math.max(qe, Math.abs(sum - (k % 2 ? 0 : 1 / (k + 1))));
  }
  check(`Gauss quadrature exact for degree <= ${2 * nlat - 1}`, qe, 1e-14);

  // orthonormality
  let oe = 0;
  for (let m = 0; m <= T; m++) {
    const nl = T - m + 1, base = nlat * specOffset(T, m);
    for (let a = 0; a < nl; a++) for (let b = a; b < nl; b++) {
      let sum = 0;
      for (let j = 0; j < nlat; j++) sum += w[j] * P[base + j * nl + a] * P[base + j * nl + b];
      oe = Math.max(oe, Math.abs(sum - (a === b ? 1 : 0)));
    }
  }
  check('orthonormality sum_j w Pbar_l Pbar_l\' = delta', oe, 1e-12);

  // round trip c -> grid -> c
  let rt = 0, rt32 = 0;
  const L32 = buildLegendre(T, nlat, { f32: true });
  for (let trial = 0; trial < 5; trial++) {
    const c = new Float64Array(2 * L.ntri);
    for (let i = 0; i < c.length; i++) c[i] = rnd();
    const back = forwardCPU(L, inverseCPU(L, c));
    const back32 = forwardCPU(L32, inverseCPU(L32, c));
    for (let i = 0; i < c.length; i++) {
      rt = Math.max(rt, Math.abs(back[i] - c[i]));
      rt32 = Math.max(rt32, Math.abs(back32[i] - c[i]));
    }
  }
  check('round trip c -> grid -> c (random coeffs in [-1,1])', rt, 1e-10);
  console.log(`INFO  f32-quantized tables (f64 arithmetic) round trip max err = ${rt32.toExponential(3)}`);

  // H vs finite difference of P, and Laplacian eigenvalue ODE
  // d/dmu[(1-mu^2) dP/dmu] - m^2/(1-mu^2) P = -l(l+1) P, checked at off-grid points.
  const pts = Float64Array.from({ length: 7 }, (_, i) => -0.9 + 0.3 * i + 0.013);
  const h = 1e-5; // 5-point stencil: truncation ~ h^4 l^5 is negligible
  const mk = (d) => legendreTables(T, pts.map((x) => x + d));
  const Pc = mk(0), Pp = mk(h), Pm = mk(-h), Pp2 = mk(2 * h), Pm2 = mk(-2 * h);
  const d5 = (A, B, C, D, i) => (8 * (A[i] - B[i]) - (C[i] - D[i])) / (12 * h);
  let he = 0, le = 0;
  for (let m = 0; m <= T; m++) {
    const nl = T - m + 1, base = pts.length * specOffset(T, m);
    for (let j = 0; j < pts.length; j++) for (let k = 0; k < nl; k++) {
      const i = base + j * nl + k, x = pts[j], l = m + k;
      const dP = d5(Pp.P, Pm.P, Pp2.P, Pm2.P, i);
      const scale = Math.max(1, Math.abs(Pc.H[i]));
      he = Math.max(he, Math.abs((1 - x * x) * dP - Pc.H[i]) / scale);
      const dH = d5(Pp.H, Pm.H, Pp2.H, Pm2.H, i);
      const lhs = dH - (m * m / (1 - x * x)) * Pc.P[i];
      const sc = Math.max(1, Math.abs(l * (l + 1) * Pc.P[i]));
      le = Math.max(le, Math.abs(lhs + l * (l + 1) * Pc.P[i]) / sc);
    }
  }
  check('H = (1-mu^2) dPbar/dmu vs 5-pt FD (relative)', he, 1e-5);
  check('Laplacian eigenvalue -l(l+1) via H (5-pt FD, relative)', le, 1e-4);

  // inverseH applies H
  const c = new Float64Array(2 * L.ntri); c[2 * specIndex(T, 3, 1)] = 1;
  const g = inverseCPU(L, c, undefined, 'H');
  let ie = 0;
  for (let j = 0; j < nlat; j++) ie = Math.max(ie, Math.abs(g[2 * (1 * nlat + j)] - H[nlat * specOffset(T, 1) + j * (T) + 2]));
  check('inverseH picks the H table', ie, 1e-15);

  // known functions
  let k1 = 0, k2 = 0, k11 = 0;
  for (let j = 0; j < nlat; j++) {
    const x = mu[j];
    k1 = Math.max(k1, Math.abs(P[nlat * 0 + j * (T + 1) + 1] - Math.sqrt(3) * x));              // Pbar_1^0
    k2 = Math.max(k2, Math.abs(P[j * (T + 1) + 2] - Math.sqrt(5) * (3 * x * x - 1) / 2));       // Pbar_2^0
    k11 = Math.max(k11, Math.abs(P[nlat * specOffset(T, 1) + j * T + 0] - Math.sqrt(1.5) * Math.sqrt(1 - x * x))); // Pbar_1^1
  }
  check('Pbar_1^0 = sqrt3 sin(phi)', k1, 1e-14);
  check('Pbar_2^0 = sqrt5 (3 mu^2 - 1)/2', k2, 1e-14);
  check('Pbar_1^1 = sqrt(3/2) cos(phi)', k11, 1e-14);
}

console.log(failed ? `\n${failed} check(s) FAILED` : '\nall checks passed');
process.exit(failed ? 1 : 0);
