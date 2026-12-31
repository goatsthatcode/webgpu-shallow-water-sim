// Run: node tests/swe-sphere.test.mjs [--update-snapshot]
// Float64 CPU reference for the spherical shallow-water solver (T7a). Exits non-zero on failure.
// Writes tests/swe-sphere-ws5-day15.json if missing (or with --update-snapshot); otherwise
// compares the day-15 Williamson case 5 result against it.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createSHTCPU } from '../src/spectral/sht-cpu.js';
import { specIndex } from '../src/spectral/legendre-cpu.js';
import { createSWESphereCPU, createFastSHT, EARTH, DAY } from '../src/spectral/swe-sphere-cpu.js';

const here = dirname(fileURLToPath(import.meta.url));
const snapPath = join(here, 'swe-sphere-ws5-day15.json');
const t00 = performance.now();

let failed = 0;
function check(name, err, tol) {
  const ok = Number.isFinite(err) && err <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(66)} ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
}
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };
const maxd = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
const reld = (x, y) => maxd(x, y) / Math.max(maxabs(y), 1e-300);
let seed = 7;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;

const T = 42, nlat = 64, nlon = 128, DT = 600;
// Dissipation: integrating-factor hyperdiffusion, p = 4 (del^8), e-folding time 3 h at l = T.
// Chosen a priori (not tuned): 3 h ~ the advective time across one T42 grid interval
// (2 pi a / 128 ~ 313 km at ~30 m/s). At l = 2 the rate is (6/1806)^4/3h ~ 1e-14 /s, i.e.
// negligible for the large-scale balanced flow.
const FILTER = { K: 1 / (3 * 3600), p: 4 };

// ======================================================================= 0. transforms
console.log('== 0. fast transforms == reference sht-cpu.js (random fields, a = Earth) ==');
{
  const S = createSHTCPU({ T, nlat, nlon, a: EARTH.a }), F = createFastSHT(S);
  const g1 = Float64Array.from({ length: S.gridSize }, rnd), g2 = Float64Array.from({ length: S.gridSize }, rnd);
  const c = S.analysis(g1), c2 = S.analysis(g2);
  check('analysis', reld(F.analysis(g1), S.analysis(g1)), 1e-13);
  check('synthesis', reld(F.synthesis(c), S.synthesis(c)), 1e-13);
  const a = S.synthesisUV(c, c2), b = F.synthesisUV(c, c2);
  check('synthesisUV', Math.max(reld(b.u, a.u), reld(b.v, a.v)), 1e-13);
  const d1 = S.analysisDivCurl(g1, g2), d2 = F.analysisDivCurl(g1, g2);
  check('analysisDivCurl', Math.max(reld(d2.div, d1.div), reld(d2.curl, d1.curl)), 1e-13);
  const fs = createSWESphereCPU({ T, nlat, nlon }), rs = createSWESphereCPU({ T, nlat, nlon, transforms: 'reference' });
  const st = fs.makeIC('ws5').state; rs.makeIC('ws5');
  for (const q of ['zeta', 'delta', 'phi']) for (let i = 0; i < st[q].length; i++) st[q][i] += 1e-3 * rnd() * (q === 'phi' ? 1e3 : 1e-5);
  const kf = fs.tendency(st), kr = rs.tendency(st);
  check('full tendency fast vs reference (perturbed WS5 state)', Math.max(reld(kf.zeta, kr.zeta), reld(kf.delta, kr.delta), reld(kf.phi, kr.phi)), 1e-11);
}

// ======================================================================= 1. tendency-level analytic checks
console.log('\n== 1a. linear rotating tendency of a single vorticity harmonic (sign of f, factor 2) ==');
{
  const sw = createSWESphereCPU({ T, nlat, nlon, linear: true });
  const { a, Omega } = sw, e = (l, m) => (l <= m ? 0 : Math.sqrt((l * l - m * m) / (4 * l * l - 1)));
  for (const [l, m] of [[1, 0], [3, 0], [5, 2], [12, 7], [30, 1]]) {
    const ic = sw.makeIC('mode', { l, m, amp: 0 }); const s = ic.state;
    const zr = 1e-5, zi = m ? 0.3e-5 : 0, k = 2 * specIndex(T, l, m);
    s.zeta[k] = zr; s.zeta[k + 1] = zi;
    const d = sw.tendency(s);
    // Rossby-Haurwitz: d zeta_lm/dt = i 2 Omega m/(l(l+1)) zeta_lm   (omega = -2 Omega m/(l(l+1)))
    const w = 2 * Omega * m / (l * (l + 1)), ez = Float64Array.from(s.zeta.map(() => 0));
    ez[k] = -w * zi; ez[k + 1] = w * zr;
    // d delta/dt = curl(f V) = 2 Omega [mu zeta + (1-mu^2)/a^2 dpsi/dmu]:
    //   l+1: -2 Omega e_{l+1} l(l+2) psi/a^2,  l-1: -2 Omega e_l (l+1)(l-1) psi/a^2,  psi = -a^2 zeta/(l(l+1))
    const ed = new Float64Array(ez.length), pr = -zr / (l * (l + 1)), pi = -zi / (l * (l + 1));
    if (l + 1 <= T) { const c = -2 * Omega * e(l + 1, m) * l * (l + 2), kk = 2 * specIndex(T, l + 1, m); ed[kk] = c * pr; ed[kk + 1] = c * pi; }
    if (l - 1 >= m) { const c = -2 * Omega * e(l, m) * (l + 1) * (l - 1), kk = 2 * specIndex(T, l - 1, m); ed[kk] = c * pr; ed[kk + 1] = c * pi; }
    const scale = 2 * Omega * 1e-5;
    check(`(l,m)=(${l},${m}): d zeta/dt = i 2 Omega m/(l(l+1)) zeta`, maxd(d.zeta, ez) / scale, 1e-12);
    check(`(l,m)=(${l},${m}): d delta/dt = curl(fV) coupling to l+-1`, maxd(d.delta, ed) / scale, 1e-12);
    check(`(l,m)=(${l},${m}): d Phi'/dt = 0`, maxabs(d.phi), 1e-20);
  }
}

console.log('\n== 1b. per-stage intermediates (keep=true) are self-consistent ==');
{
  const sw = createSWESphereCPU({ T, nlat, nlon, filter: FILTER });
  const s = sw.makeIC('ws5').state;
  const d = sw.tendency(s, true), st = d.stages;
  check('dzeta = -divEta', maxd(d.zeta, st.divEta.map((x) => -x)), 0);
  check('ddelta = curlEta - lap(KE + Phi\' + Phi_s)', reld(d.delta, st.curlEta.map((x, i) => x - st.lapBern[i])), 1e-15);
  check('KE grid = (u^2+v^2)/2', maxd(st.ke, st.u.map((x, i) => 0.5 * (x * x + st.v[i] * st.v[i]))), 0);
  check('dPhi\'_00 = 0 exactly (mass)', Math.abs(d.phi[0]), 0);
  const r = sw.rk4Step(s, DT, true), k = r.stages;
  let e = 0; for (const q of ['zeta', 'delta', 'phi']) e = Math.max(e, reld(k.unfiltered[q], s[q].map((x, i) => x + DT / 6 * (k.k1[q][i] + 2 * k.k2[q][i] + 2 * k.k3[q][i] + k.k4[q][i]))));
  check('rk4Step = s + dt/6 (k1 + 2k2 + 2k3 + k4) before filter', e, 1e-15);
  check('rk4Step(keep) == rk4Step (no hidden state)', Math.max(maxd(r.phi, sw.rk4Step(s, DT).phi), maxd(r.zeta, sw.rk4Step(s, DT).zeta)), 0);
  const fl = sw.applyFilter(k.unfiltered, DT);
  check('filter leaves l=0 untouched and equals rk4Step output', Math.max(Math.abs(fl.phi[0] - k.unfiltered.phi[0]), maxd(fl.delta, r.delta)), 0);
  console.log(`      filter factor per step at l=1: ${Math.exp(-DT * sw.filterRate[1]).toPrecision(17)}, l=${T}: ${Math.exp(-DT * sw.filterRate[T]).toFixed(6)}`);
}

// ======================================================================= 2. gravity waves
console.log('\n== 2a. linear gravity-wave dispersion, Omega = 0: one-step map eigenvalues ==');
{
  const R4 = (x) => ({ re: 1 - x * x / 2 + x ** 4 / 24, im: x - x ** 3 / 6 }); // RK4 amplification at z = i x
  for (const dt of [DT, 10]) {
    const sw = createSWESphereCPU({ T, nlat, nlon, Omega: 0, linear: true });
    for (const [l, m] of [[1, 0], [2, 1], [10, 5], [T, 0], [T, T]]) {
      const PhiBar = 2.94e4, k = 2 * specIndex(T, l, m);
      const col = (which) => {
        const s = sw.makeIC('mode', { l, m, amp: which === 'phi' ? 1 : 0, PhiBar }).state;
        if (which === 'delta') s.delta[k] = 1;
        const r = sw.rk4Step(s, dt);
        let leak = 0; for (const q of ['zeta', 'delta', 'phi']) for (let i = 0; i < r[q].length; i++) if (!(q !== 'zeta' && i === k)) leak = Math.max(leak, Math.abs(r[q][i]) * (q === 'delta' ? Math.sqrt(PhiBar) * sw.a : 1));
        return { p: r.phi[k], d: r.delta[k], leak };
      };
      const c1 = col('phi'), c2 = col('delta');
      const tr = c1.p + c2.d, det = c1.p * c2.d - c2.p * c1.d;
      const thMeas = Math.acos(tr / (2 * Math.sqrt(det))), w = Math.sqrt(PhiBar * l * (l + 1)) / sw.a;
      const R = R4(w * dt), thRK = Math.atan2(R.im, R.re), rRK = Math.hypot(R.re, R.im);
      const tag = `dt=${dt}s (l,m)=(${l},${m})`;
      console.log(`      ${tag}: omega exact ${w.toExponential(6)}  measured ${(thMeas / dt).toExponential(6)}  RK4-predicted ${(thRK / dt).toExponential(6)}  |amp| ${Math.sqrt(det).toPrecision(12)} vs ${rRK.toPrecision(12)}`);
      check(`${tag}: phase/step vs RK4 prediction for omega^2=PhiBar l(l+1)/a^2`, Math.abs(thMeas - thRK) / thRK, 1e-9);
      check(`${tag}: amplification |R| vs RK4 prediction (<=1, no growth)`, Math.abs(Math.sqrt(det) - rRK) + Math.max(0, Math.sqrt(det) - 1), 1e-12);
      if (dt === 10) check(`${tag}: measured omega vs exact (dt -> 0)`, Math.abs(thMeas / dt - w) / w, 1e-8);
      check(`${tag}: no leakage to other coefficients`, Math.max(c1.leak, c2.leak), 1e-12);
    }
  }
}

console.log('\n== 2b. full nonlinear model, tiny Y_4^2 bump at rest, Omega = 0: zero-crossing period ==');
{
  const sw = createSWESphereCPU({ T, nlat, nlon, Omega: 0 });
  const l = 4, m = 2, PhiBar = 2.94e4, k = 2 * specIndex(T, l, m);
  let s = sw.makeIC('mode', { l, m, amp: 1e-6 * PhiBar, PhiBar }).state;
  const w = Math.sqrt(PhiBar * l * (l + 1)) / sw.a, x = w * DT;
  const wRK = Math.atan2(x - x ** 3 / 6, 1 - x * x / 2 + x ** 4 / 24) / DT;
  const nsteps = Math.ceil(3.2 * 2 * Math.PI / w / DT), cross = [];
  let prev = s.phi[k], amax = 0;
  for (let n = 1; n <= nsteps; n++) {
    s = sw.rk4Step(s, DT);
    const cur = s.phi[k]; amax = Math.max(amax, Math.abs(cur) / (1e-6 * PhiBar));
    if (Math.sign(cur) !== Math.sign(prev)) cross.push((n - 1 + prev / (prev - cur)) * DT);
    prev = cur;
  }
  const wMeas = Math.PI * (cross.length - 1) / (cross.at(-1) - cross[0]);
  console.log(`      ${cross.length} zero crossings in ${nsteps} steps; omega exact ${w.toExponential(6)}, RK4 ${wRK.toExponential(6)}, measured ${wMeas.toExponential(6)}; max |amp|/amp0 ${amax.toFixed(9)}`);
  check('measured omega vs sqrt(PhiBar l(l+1))/a', Math.abs(wMeas - w) / w, 1e-4);
  check('oscillates without growth (max |amp|/amp0 - 1)', Math.max(0, amax - 1), 1e-6);
}

// ======================================================================= 3. Williamson case 2
console.log('\n== 3. Williamson case 2 (steady geostrophic flow), T42, dt = 600 s, 5 days ==');
for (const filter of [FILTER, null]) for (const alpha of [0, Math.PI / 4]) {
  const sw = createSWESphereCPU({ T, nlat, nlon, filter });
  const ic = sw.makeIC('ws2', { alpha });
  const t0 = performance.now();
  const s = sw.run(ic.state, DT, 5 * DAY / DT);
  const e = sw.errorNorms(sw.heightGrid(s), ic.hExact);
  const tag = `alpha=${alpha ? 'pi/4' : '0'} filter=${filter ? 'on ' : 'off'}`;
  console.log(`      ${tag}: l1 ${e.l1.toExponential(3)}  l2 ${e.l2.toExponential(3)}  linf ${e.linf.toExponential(3)}   (PhiBar ${ic.PhiBar.toFixed(3)}, ${((performance.now() - t0) / 1000).toFixed(1)} s)`);
  check(`${tag}: normalized l2(h) after 5 days`, e.l2, 1e-5);
  check(`${tag}: normalized linf(h) after 5 days`, e.linf, 1e-5);
}

// ======================================================================= 4. Williamson case 5
console.log('\n== 4. Williamson case 5 (zonal flow over an isolated mountain), T42, dt = 600 s, 15 days ==');
let snapRun = null;
for (const filter of [FILTER, null]) {
  const sw = createSWESphereCPU({ T, nlat, nlon, filter });
  const ic = sw.makeIC('ws5');
  const d0 = sw.diagnostics(ic.state), tag = `filter=${filter ? 'on ' : 'off'}`;
  let s = ic.state, ok = true, maxMass = 0, maxMassGrid = 0;
  const t0 = performance.now();
  for (let day = 1; day <= 15; day++) {
    s = sw.run(s, DT, DAY / DT);
    const d = sw.diagnostics(s);
    maxMass = Math.max(maxMass, Math.abs(d.mass - d0.mass) / d0.mass);
    maxMassGrid = Math.max(maxMassGrid, Math.abs(d.massGrid - d0.massGrid) / d0.massGrid);
    if (!Number.isFinite(d.energy) || d.depthMin <= 0) { ok = false; console.log(`      ${tag}: blew up at day ${day}`); break; }
    if (day % 5 === 0) console.log(`      ${tag} day ${String(day).padStart(2)}: h in [${d.hmin.toFixed(2)}, ${d.hmax.toFixed(2)}] m, mass drift ${((d.mass - d0.mass) / d0.mass).toExponential(2)}, energy drift ${((d.energy - d0.energy) / d0.energy).toExponential(3)}, enstrophy drift ${((d.enstrophy - d0.enstrophy) / d0.enstrophy).toExponential(3)}`);
  }
  console.log(`      ${tag}: ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  if (filter) {
    check(`${tag}: stable for 15 days`, ok ? 0 : 1, 0);
    check(`${tag}: max relative mass drift over 15 days (spectral c_00)`, maxMass, 1e-10);
    check(`${tag}: max relative mass drift over 15 days (grid quadrature)`, maxMassGrid, 1e-10);
    const d = sw.diagnostics(s);
    check(`${tag}: |energy drift| at day 15 (loose sanity bound)`, Math.abs((d.energy - d0.energy) / d0.energy), 1e-3);
    snapRun = { sw, s, ic };
  } else {
    console.log(`      ${tag}: (informational) stable=${ok}, max mass drift ${maxMass.toExponential(2)} (spectral), ${maxMassGrid.toExponential(2)} (grid)`);
  }
}

// ---- compact day-15 snapshot (free-surface h, metres) for the T7b GPU comparison
{
  const { sw, s, ic } = snapRun, h = sw.heightGrid(s);
  const si = 8, sj = 4, samples = [];
  for (let j = sj / 2; j < nlat; j += sj) for (let i = 0; i < nlon; i += si) samples.push(+h[j * nlon + i].toFixed(6));
  const d = sw.diagnostics(s), sq = h.map((x) => x * x);
  const snap = {
    description: 'Williamson case 5, T42 (64x128 Gaussian grid), dt=600 s, RK4 + del^8 filter, day 15. Free-surface height h (m) = (PhiBar + Phi\')/g + h_s, h_s = synthesis of the T42-truncated mountain.',
    config: { T, nlat, nlon, dt: DT, steps: 15 * DAY / DT, a: sw.a, Omega: sw.Omega, g: sw.g, PhiBar: ic.PhiBar, filter: { p: FILTER.p, efoldSecondsAtT: 1 / FILTER.K } },
    sampling: { rows: `j = ${sj / 2}, ${sj / 2 + sj}, ... < ${nlat} (j=0 southernmost Gaussian latitude)`, cols: `i = 0, ${si}, ... < ${nlon} (lambda = 2 pi i/nlon)`, nRows: nlat / sj, nCols: nlon / si, layout: 'row-major [row][col]' },
    norms: { mean: sw.integrate(h), l2: Math.sqrt(sw.integrate(sq)), min: d.hmin, max: d.hmax },
    diagnostics: { mass: d.mass, energy: d.energy, enstrophy: d.enstrophy },
    phiSpecLowOrder: Object.fromEntries([[0, 0], [1, 0], [2, 0], [1, 1], [2, 1], [2, 2], [4, 2], [6, 4]].map(([l, m]) => [`l${l}m${m}`, [s.phi[2 * specIndex(T, l, m)], s.phi[2 * specIndex(T, l, m) + 1]]])),
    hSamples: samples,
  };
  const update = process.argv.includes('--update-snapshot') || !existsSync(snapPath);
  if (update) {
    writeFileSync(snapPath, JSON.stringify(snap, null, 1) + '\n');
    console.log(`      wrote ${snapPath} (${samples.length} samples; h mean ${snap.norms.mean.toFixed(4)}, l2 ${snap.norms.l2.toFixed(4)}, min ${snap.norms.min.toFixed(3)}, max ${snap.norms.max.toFixed(3)})`);
  } else {
    const ref = JSON.parse(readFileSync(snapPath, 'utf8'));
    console.log(`      day-15 h: mean ${snap.norms.mean.toFixed(4)}, l2 ${snap.norms.l2.toFixed(4)}, min ${snap.norms.min.toFixed(3)}, max ${snap.norms.max.toFixed(3)}`);
    check('day-15 h samples vs saved snapshot (max abs diff, m)', maxd(samples, ref.hSamples), 1e-5);
  }
}

// ======================================================================= 4. T63 / T85 (T18)
// The other resolutions of src/geometries/sphere.js at their dt: WS2 (alpha = pi/4) stays steady, WS5 conserves mass,
// and 1 model day of WS5 converges: T63 is closer to T85 than T42 is (all compared on the T42 grid after spectral
// truncation of Phi' + Phi_s). Full 15-day convergence numbers vs a T170 GPU reference: docs/SPEC-T7-sphere-swe.md 'T18 results'.
console.log('\n== 4. T63 (96x256, dt 400 s) / T85 (128x256, dt 300 s): smoke + 1-day convergence ==');
{
  const RES = [[42, 64, 128, 600], [63, 96, 256, 400], [85, 128, 256, 300]];
  const { specOffset } = await import('../src/spectral/legendre-cpu.js');
  const trunc = (spec, Ts, Td) => { const o = new Float64Array((Td + 1) * (Td + 2)); for (let m = 0; m <= Td; m++) for (let l = m; l <= Td; l++) { const i = specOffset(Ts, m) + l - m, j = specOffset(Td, m) + l - m; o[2 * j] = spec[2 * i]; o[2 * j + 1] = spec[2 * i + 1]; } return o; };
  const S42 = createSHTCPU({ T: 42, nlat: 64, nlon: 128, a: EARTH.a });
  const day1 = {};
  for (const [Tr, nla, nlo, dt] of RES) {
    const t0 = performance.now(), sw = createSWESphereCPU({ T: Tr, nlat: nla, nlon: nlo, filter: FILTER });
    const steps = Math.round(DAY / dt);
    if (Tr !== 42) {
      const ic2 = sw.makeIC('ws2', { alpha: Math.PI / 4 });
      const e = sw.errorNorms(sw.heightGrid(sw.run(ic2.state, dt, steps)), ic2.hExact);
      check(`T${Tr} WS2 alpha=pi/4, 1 day: normalized l2(h)`, e.l2, 1e-9);
    }
    const ic = sw.makeIC('ws5'), d0 = sw.diagnostics(ic.state);
    const s1 = sw.run(ic.state, dt, steps), d1 = sw.diagnostics(s1);
    if (Tr !== 42) check(`T${Tr} WS5, 1 day: relative mass drift (grid quadrature)`, Math.abs(d1.massGrid - d0.massGrid) / d0.massGrid, 1e-13);
    // free-surface geopotential minus its mean, on the T42 grid
    day1[Tr] = { X: trunc(Float64Array.from(s1.phi, (x, i) => x + sw.phisSpec[i]), Tr, 42), PhiBar: sw.PhiBar };
    console.log(`      T${Tr}: ${steps} steps in ${((performance.now() - t0) / 1000).toFixed(1)} s, h in [${d1.hmin.toFixed(3)}, ${d1.hmax.toFixed(3)}] m`);
  }
  const hOn42 = (r) => Float64Array.from(S42.synthesis(r.X), (x) => (r.PhiBar + x) / EARTH.g);
  const ref = hOn42(day1[85]);
  const err = (Tr) => { const h = hOn42(day1[Tr]); let n = 0, d = 0; for (let j = 0; j < 64; j++) for (let i = 0; i < 128; i++) { const k = j * 128 + i; n += S42.legendre.w[j] * (h[k] - ref[k]) ** 2; d += S42.legendre.w[j] * ref[k] ** 2; } return Math.sqrt(n / d); };
  const e42 = err(42), e63 = err(63);
  console.log(`      WS5 day 1, normalized l2 of h vs T85 (on the T42 grid): T42 ${e42.toExponential(3)}, T63 ${e63.toExponential(3)}`);
  check('WS5 day 1 converges: l2(T63 - T85) / l2(T42 - T85) (< 1)', e63 / e42, 0.7);
}

console.log(`\ntotal ${((performance.now() - t00) / 1000).toFixed(1)} s`);
console.log(failed ? `${failed} check(s) FAILED` : 'all checks passed');
process.exit(failed ? 1 : 0);
