// T8d latent-heating feedback, sphere CPU reference (node, float64). Run: node tests/latent.test.mjs
// Checks for swe-sphere-cpu.js setPhiSource (d Phi'/dt += analysis(g lambda P) with (0,0) dropped):
//   1. dropping the (0,0) coefficient == analysing g lambda (P - area mean P) (Gaussian quadrature)
//   2. the tendency changes by exactly the source spectrum (linear add, nothing else touched)
//   3. WS5 + an imposed precipitation blob, 1 day: Phi'_00 stays EXACTLY 0 every step, mass by grid
//      quadrature conserved to roundoff, local depth rises under the blob relative to lambda = 0
//   4. setPhiSource(null) restores the unforced solver bit-for-bit
import { createSWESphereCPU, DAY } from '../src/spectral/swe-sphere-cpu.js';

let fails = 0;
const check = (name, ok, extra = '') => { if (!ok) fails++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${extra}`); };

const T = 42, nlat = 64, nlon = 128, DT = 600, FILTER = { K: 1 / (3 * 3600), p: 4 };
const sw = createSWESphereCPU({ T, nlat, nlon, filter: FILTER });
const { phi: lat, lon } = sw.sht;
const NG = nlat * nlon;

// Imposed precipitation (per model hour, like the tracer's buffer): Gaussian blob at (90 E, 20 N),
// radius ~ 10 degrees, peak 0.05 q/h, plus a weak broad positive background (non-zero mean).
function precipBlob(peak = 0.05) {
  const P = new Float64Array(NG), lc = Math.PI / 2, pc = Math.PI / 9, R = Math.PI / 18;
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
    const c = Math.sin(lat[j]) * Math.sin(pc) + Math.cos(lat[j]) * Math.cos(pc) * Math.cos(lon[i] - lc);
    const d = Math.acos(Math.max(-1, Math.min(1, c)));
    P[j * nlon + i] = peak * Math.exp(-((d / R) ** 2)) + 0.002 * (1 + Math.cos(2 * lat[j]));
  }
  return P;
}
const LAMBDA = 1000; // m per unit q
const scale = sw.g * LAMBDA / 3600; // P per hour -> per second
const P = precipBlob();

// 1. (0,0) drop == mean removal
{
  const ic = sw.makeIC('ws5');
  const src = sw.setPhiSource(P, scale);
  const mean = sw.integrate(P);
  const ref = sw.sht.analysis(Float64Array.from(P, (x) => scale * (x - mean)));
  let d = 0, m = 0;
  for (let i = 0; i < ref.length; i++) { d = Math.max(d, Math.abs(src[i] - ref[i])); m = Math.max(m, Math.abs(ref[i])); }
  check('source with (0,0) dropped == analysis(g lambda (P - mean P))', d / m < 1e-13, `rel ${(d / m).toExponential(2)}, |ref_00| ${Math.abs(ref[0]).toExponential(2)} (vs max ${m.toExponential(2)})`);
  check('source (0,0) coefficient exactly 0', src[0] === 0 && src[1] === 0);
  // 2. tendency difference
  const st = ic.state;
  const k1 = sw.tendency(st);
  sw.setPhiSource(null);
  const k0 = sw.tendency(st);
  let dz = 0, dd = 0, dp = 0;
  for (let i = 0; i < k0.phi.length; i++) {
    dz = Math.max(dz, Math.abs(k1.zeta[i] - k0.zeta[i])); dd = Math.max(dd, Math.abs(k1.delta[i] - k0.delta[i]));
    dp = Math.max(dp, Math.abs((k1.phi[i] - k0.phi[i]) - src[i]));
  }
  check('tendency: d zeta, d delta unchanged; d Phi\' changes by exactly the source', dz === 0 && dd === 0 && dp <= 1e-12 * m, `dz ${dz} dd ${dd} |dPhi' - S| ${dp.toExponential(2)}`);
}

// 3. 1-day WS5 runs, with and without the source
function runDay(withSrc) {
  const ic = sw.makeIC('ws5');
  sw.setPhiSource(withSrc ? P : null, scale);
  const d0 = sw.diagnostics(ic.state);
  let s = ic.state, phi00Max = 0, massMax = 0;
  for (let n = 1; n <= 144; n++) {
    s = sw.rk4Step(s, DT);
    phi00Max = Math.max(phi00Max, Math.abs(s.phi[0]), Math.abs(s.phi[1]));
    if (n % 24 === 0) massMax = Math.max(massMax, Math.abs(sw.diagnostics(s).massGrid - d0.massGrid) / d0.massGrid);
  }
  return { s, phi00Max, massMax, h: sw.heightGrid(s), d: sw.diagnostics(s) };
}
const t0 = Date.now();
const r1 = runDay(true), r0 = runDay(false);
console.log(`      (2 x 144 steps in ${((Date.now() - t0) / 1000).toFixed(1)} s)`);
check('lambda = 1000 m: Phi\'_00 exactly 0 at every step for 1 day', r1.phi00Max === 0, `max |Phi'_00| ${r1.phi00Max}`);
check('lambda = 1000 m: mass (grid quadrature) conserved to roundoff', r1.massMax < 1e-13, `max rel drift ${r1.massMax.toExponential(2)} (lambda 0: ${r0.massMax.toExponential(2)})`);
{
  // depth response at the blob centre vs a far point, and the expected magnitude:
  // integral of g lambda (P - mean)/s over a day at the centre ~ lambda * (P_c - mean) * 24 h (in m)
  const jc = lat.reduce((b, x, j) => (Math.abs(x - Math.PI / 9) < Math.abs(lat[b] - Math.PI / 9) ? j : b), 0);
  const ic = lon.reduce((b, x, i) => (Math.abs(x - Math.PI / 2) < Math.abs(lon[b] - Math.PI / 2) ? i : b), 0);
  const k = jc * nlon + ic, dh = r1.h[k] - r0.h[k];
  const expect = LAMBDA * (P[k] - sw.integrate(P)) * 24;
  let maxAbs = 0; for (let q = 0; q < NG; q++) maxAbs = Math.max(maxAbs, Math.abs(r1.h[q] - r0.h[q]));
  // Most of the added mass radiates away as gravity waves (deformation radius ~5000 km >> blob radius),
  // so only a few % of the no-dynamics estimate stays; check the sign and that the peak is at the blob.
  check('h rises under the precipitation blob (lambda run minus lambda 0 run, day 1)', dh > 0 && dh > 0.5 * maxAbs,
    `dh(centre) ${dh.toFixed(2)} m, no-dynamics estimate ${expect.toFixed(2)} m (gravity waves spread it), max |dh| ${maxAbs.toFixed(2)} m`);
  check('finite / energy reported', Number.isFinite(r1.d.energy), `energy ${r1.d.energy.toExponential(6)} vs ${r0.d.energy.toExponential(6)}, h in [${r1.d.hmin.toFixed(1)}, ${r1.d.hmax.toFixed(1)}]`);
}

// 4. null source restores the unforced path bit-for-bit
{
  const ic = sw.makeIC('ws5');
  sw.setPhiSource(null);
  let a = ic.state; for (let n = 0; n < 3; n++) a = sw.rk4Step(a, DT);
  sw.setPhiSource(P, 0); // scale 0 also clears
  let b = ic.state; for (let n = 0; n < 3; n++) b = sw.rk4Step(b, DT);
  let same = sw.phiSource === null;
  for (const q of ['zeta', 'delta', 'phi']) for (let i = 0; i < a[q].length; i++) same &&= Object.is(a[q][i], b[q][i]);
  check('setPhiSource(null) / scale 0: unforced solver bit-identical', same);
}
void DAY;
console.log(fails ? `\n${fails} FAILED` : '\nALL PASS');
process.exit(fails ? 1 : 0);
