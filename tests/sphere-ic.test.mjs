// Run: node tests/sphere-ic.test.mjs
// Checks the plain-JS sphere IC generator (src/geometries/sphere-ic.js, what the UI uploads)
// against the float64 CPU solver's makeIC (src/spectral/swe-sphere-cpu.js), and the block layout.
import { makeSphereIC, makeCoriolis, CASE_DEPTH, RH, GALEWSKY, galewskyU, kelvinRadius, TEST_CASES, KELVIN } from '../src/geometries/sphere-ic.js';
import { gaussLegendre } from '../src/spectral/legendre-cpu.js';
import { createSWESphereCPU, EARTH } from '../src/spectral/swe-sphere-cpu.js';

const nlat = 64, nlon = 128, ng = nlat * nlon;
const sw = createSWESphereCPU({ T: 42, nlat, nlon });
let failed = 0;
const check = (name, err, tol) => {
  const ok = Number.isFinite(err) && err <= tol; if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(48)} ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
};
const maxd = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };

for (const [id, caseId, opts] of [['ws2', 'ws2', {}], ['ws2-tilt', 'ws2', { alpha: Math.PI / 4 }], ['ws5', 'ws5', {}]]) {
  const cpu = sw.makeIC(caseId, opts), ic = makeSphereIC(id, { nlat, nlon });
  const f32 = (a) => Float32Array.from(a); // generator output is f32: compare at f32 precision
  const blk = (b) => ic.data.subarray(b * ng, (b + 1) * ng);
  check(`${id}: h  (rel to max|h|)`, maxd(blk(0), f32(cpu.grid.h)) / maxabs(cpu.grid.h), 1e-7);
  check(`${id}: u  (rel)`, maxd(blk(1), f32(cpu.grid.u)) / maxabs(cpu.grid.u), 1e-7);
  check(`${id}: v  (rel; v = 0 for alpha = 0)`, maxd(blk(2), f32(cpu.grid.v)) / Math.max(maxabs(cpu.grid.v), 1), 1e-7);
  check(`${id}: block 3 is zero`, maxabs(blk(3)), 0);
  check(`${id}: h_s (rel to 2000 m)`, maxd(blk(4), f32(cpu.grid.hs ?? new Float64Array(ng))) / 2000, 1e-7);
  check(`${id}: f  (rel to 2 Omega)`, maxd(blk(5), f32(sw.fGrid)) / (2 * EARTH.Omega), 1e-7);
  if (id === 'ws5') {
    // sw.fGrid is whatever makeIC last set; cross-check area mean of h against the CPU quadrature
    check('ws5: meanDepth vs CPU quadrature', Math.abs(ic.meanDepth - sw.integrate(cpu.grid.h)) / ic.meanDepth, 1e-12);
  }
}
// Bump: rest state, no topography, standard f, positive anomaly of the requested amplitude.
const b = makeSphereIC('bump', { nlat, nlon, sigma: 0.1 });
const blk = (k) => b.data.subarray(k * ng, (k + 1) * ng);
check('bump: u = v = h_s = block3 = 0', Math.max(maxabs(blk(1)), maxabs(blk(2)), maxabs(blk(3)), maxabs(blk(4))), 0);
let hmax = 0; for (const x of blk(0)) hmax = Math.max(hmax, x);
check('bump: peak anomaly ~ 300 m (grid sampled)', Math.abs(hmax - 5960 - 300) / 300, 0.05);
check('bump: f = 2 Omega sin(phi) (row 63 ~ north)', Math.abs(blk(5)[63 * nlon] / (2 * EARTH.Omega) - 1), 1e-3);

// ── T11a demo cases: layout, means, analytic winds, f, omegaScale ──
const { mu, w } = gaussLegendre(nlat);
const areaMean = (x) => { let m = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) m += w[j] * x[j * nlon + i] / nlon; return m; };
const fStd = (sc = 1) => { const f = new Float32Array(ng); for (let j = 0; j < nlat; j++) f.fill(2 * EARTH.Omega * sc * mu[j], j * nlon, (j + 1) * nlon); return f; };
check('TEST_CASES lists 10 cases (4 old + 4 demos + rest + manual)', Math.abs(TEST_CASES.length - 10), 0);
{ // 'rest' (T13c): uniform depth CASE_DEPTH.rest (or the depth option), no flow, no terrain, f = 2 Omega sin(phi)
  const ic = makeSphereIC('rest', { nlat, nlon }), blk = (k) => ic.data.subarray(k * ng, (k + 1) * ng);
  const f = fStd(1);
  let dh = 0; for (let k = 0; k < ng; k++) dh = Math.max(dh, Math.abs(blk(0)[k] - CASE_DEPTH.rest));
  check('rest: h = CASE_DEPTH.rest (5000) everywhere, mean depth', dh + Math.abs(ic.meanDepth - 5000), 1e-9);
  check('rest: u = v = 0, h_s = 0, block 3 = 0', Math.max(maxabs(blk(1)), maxabs(blk(2)), maxabs(blk(3)), maxabs(blk(4))), 0);
  let df = 0; for (let k = 0; k < ng; k++) df = Math.max(df, Math.abs(blk(5)[k] - f[k]));
  check('rest: f = 2 Omega sin(phi)', df, 1e-12);
  check('rest: depth option', Math.abs(makeSphereIC('rest', { nlat, nlon, depth: 3000 }).meanDepth - 3000), 1e-9);
}
for (const id of ['rh4', 'kelvin', 'galewsky', 'galewsky-sym']) {
  const ic = makeSphereIC(id, { nlat, nlon }), blk = (k) => ic.data.subarray(k * ng, (k + 1) * ng);
  check(`${id}: block 3 = h_s = 0, all finite`, Math.max(maxabs(blk(3)), maxabs(blk(4)), ic.data.every(Number.isFinite) ? 0 : 1), 0);
  check(`${id}: f = 2 Omega sin(phi) (= makeCoriolis)`, maxd(blk(5), fStd()) / (2 * EARTH.Omega) + maxd(blk(5), makeCoriolis(id, { nlat, nlon })), 1e-7);
  check(`${id}: meanDepth = area mean of block 0`, Math.abs(ic.meanDepth - areaMean(ic.grid.h)) / ic.meanDepth, 1e-12);
}
{ // rh4: winds = analytic derivatives of psi = a^2 K cos^R sin cos(R lam) (exactly representable at T42)
  const ic = makeSphereIC('rh4', { nlat, nlon }), { R, K } = RH, a = EARTH.a;
  let eu = 0, ev = 0, um = 0;
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
    const c = Math.sqrt(1 - mu[j] * mu[j]), s = mu[j], la = 2 * Math.PI * i / nlon, k = j * nlon + i;
    // u = -(1/a) dpsi/dphi, v = (1/(a cos)) dpsi/dlam
    const u = -a * K * (Math.pow(c, R + 1) - R * Math.pow(c, R - 1) * s * s) * Math.cos(R * la);
    const v = -a * K * R * Math.pow(c, R - 1) * s * Math.sin(R * la);
    eu = Math.max(eu, Math.abs(ic.grid.u[k] - u)); ev = Math.max(ev, Math.abs(ic.grid.v[k] - v)); um = Math.max(um, Math.abs(u));
  }
  check('rh4: u, v = analytic winds of psi (rel)', Math.max(eu, ev) / um, 1e-10);
  check('rh4: area-mean depth = 8000 m', Math.abs(ic.meanDepth - RH.H0), 1e-6);
}
{ // kelvin: rest, Gaussian on the equator at lon 180, amp KELVIN.ampFrac of depth, radius sqrt(c/beta)
  for (const depth of [CASE_DEPTH.kelvin, 5960]) {
    const ic = makeSphereIC('kelvin', { nlat, nlon, depth }), frac = KELVIN.ampFrac, blk = (k) => ic.data.subarray(k * ng, (k + 1) * ng);
    let hmax = -Infinity, kmax = 0; blk(0).forEach((x, k) => { if (x > hmax) { hmax = x; kmax = k; } });
    check(`kelvin ${depth} m: u = v = 0`, Math.max(maxabs(blk(1)), maxabs(blk(2))), 0);
    check(`kelvin ${depth} m: peak ~ depth * (1 + ampFrac) (grid sampled, rel)`, Math.abs(hmax - (1 + frac) * depth) / (frac * depth), 0.05);
    check(`kelvin ${depth} m: peak at lon 180 next to the equator`, Math.abs(kmax % nlon - nlon / 2) + (Math.abs(Math.floor(kmax / nlon) - nlat / 2 + 0.5) - 0.5), 0);
  }
  check('kelvin: radius at 500 m = 1749 km', Math.abs(kelvinRadius(500) / 1e3 - 1749), 1);
  check('default depths: bump 5960, kelvin 500', Math.abs(CASE_DEPTH.bump - 5960) + Math.abs(CASE_DEPTH.kelvin - 500), 0);
}
{ // galewsky: jet profile, mean depth incl. perturbation, perturbation amplitude and centre; sym variant mirrored
  const u45 = galewskyU(Math.PI / 4), en = Math.exp(-4 / (GALEWSKY.phi1 - GALEWSKY.phi0) ** 2);
  check('galewsky: u(45N) = umax (jet centre)', Math.abs(u45 - 80) / 80, 1e-12);
  check('galewsky: u = 0 outside (phi0, phi1) and in the south', galewskyU(0.3) + galewskyU(1.3) + galewskyU(-Math.PI / 4), 0);
  void en;
  const p0 = makeSphereIC('galewsky', { nlat, nlon, hhat: 0 }), p1 = makeSphereIC('galewsky', { nlat, nlon });
  const dh = p1.grid.h.map((x, k) => x - p0.grid.h[k]);
  let m = 0, km = 0; dh.forEach((x, k) => { if (x > m) { m = x; km = k; } });
  check('galewsky: perturbation peak ~ 85 m (rows 1.4 deg off 45N, beta 3.8 deg: rel)', Math.abs(m - 120 * Math.cos(Math.PI / 4)) / 85, 0.15);
  check('galewsky: perturbation centred at lon 180', Math.abs(km % nlon - nlon / 2), 0);
  check('galewsky: unperturbed area-mean depth = 10000 m', Math.abs(p0.meanDepth - 10000), 1e-6);
  const s = makeSphereIC('galewsky-sym', { nlat, nlon });
  let asym = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) asym = Math.max(asym, Math.abs(s.grid.h[j * nlon + i] - s.grid.h[(nlat - 1 - j) * nlon + i]) + Math.abs(s.grid.u[j * nlon + i] - s.grid.u[(nlat - 1 - j) * nlon + i]));
  check('galewsky-sym: h, u mirror-symmetric about the equator', asym, 1e-8);
}
{ // omegaScale enters f and the balance; depth option / per-case defaults
  const a2 = makeSphereIC('galewsky', { nlat, nlon, omegaScale: 2 });
  check('omegaScale 2: f doubled (galewsky)', maxd(a2.data.subarray(5 * ng), fStd(2)) / (4 * EARTH.Omega), 1e-7);
  const b = makeSphereIC('bump', { nlat, nlon, depth: 500 }), b2 = makeSphereIC('bump', { nlat, nlon, bumpDepth: 500 });
  check('bump: depth option = legacy bumpDepth', maxd(b.data, b2.data), 0);
}
// T18: every case at the T63 (96x256) and T85 (128x256) grids: finite, the same area-mean depth as T42 (the ICs are
// defined in physical units, only the quadrature changes), h range within 1% and max |u| within 3% of T42 (analytic
// fields sampled at other points: e.g. the 80 m/s Galewsky jet peak is hit more closely by the finer rows).
for (const [T, la, lo] of [[63, 96, 256], [85, 128, 256]]) {
  let eMean = 0, eRange = 0, eU = 0, fin = true;
  const st = (ic, m) => { let um = 0, hmin = Infinity, hmax = -Infinity; for (let k = 0; k < m; k++) { const h = ic.data[k], u = Math.hypot(ic.data[m + k], ic.data[2 * m + k]); if (!Number.isFinite(h + u)) fin = false; um = Math.max(um, u); hmin = Math.min(hmin, h); hmax = Math.max(hmax, h); } return { um, range: hmax - hmin }; };
  for (const { id } of TEST_CASES) {
    const a = makeSphereIC(id, { nlat, nlon }), b = makeSphereIC(id, { nlat: la, nlon: lo, T });
    const A = st(a, ng), B = st(b, la * lo);
    eMean = Math.max(eMean, Math.abs(b.meanDepth / a.meanDepth - 1));
    if (A.range > 1) eRange = Math.max(eRange, Math.abs(B.range / A.range - 1));
    if (A.um > 1) eU = Math.max(eU, Math.abs(B.um / A.um - 1));
  }
  check(`T${T}: all ${TEST_CASES.length} cases finite, area-mean depth == T42 (rel)`, fin ? eMean : Infinity, 1e-6);
  check(`T${T}: h range (rel to T42, worst case)`, eRange, 1e-2);
  check(`T${T}: max |u| (rel to T42, worst case)`, eU, 3e-2);
}

console.log(failed ? `\nFAILED (${failed})` : '\nALL PASS');
process.exit(failed ? 1 : 0);
