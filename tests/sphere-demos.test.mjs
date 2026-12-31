// Run: node tests/sphere-demos.test.mjs [--quick]
// T11a: nonlinear balance + the sphere GFD demo initial conditions, verified on the float64 CPU solver
// (src/spectral/swe-sphere-cpu.js, same T42 / dt 600 s / hyperdiffusion filter as the GPU scheme).
// Prints the measured numbers (the T11a report quotes them) and checks them against loose tolerances.
// --quick skips the multi-day runs (Kelvin 2 laps, Galewsky day 6, the adjustment sweep); full run ~1 min.
import { balancedHeight } from '../src/spectral/balance-cpu.js';
import { createSWESphereCPU, EARTH, DAY } from '../src/spectral/swe-sphere-cpu.js';
import { specIndex } from '../src/spectral/legendre-cpu.js';
import {
  makeSphereIC, galewskyHeightIntegral, sphereSHT, rhAngularSpeed, kelvinRadius, RH, CASE_DEPTH, KELVIN,
} from '../src/geometries/sphere-ic.js';

import { startPrecip, checkPrecip } from './precip-demos.mjs';

const QUICK = process.argv.includes('--quick');
const precipRuns = startPrecip(QUICK); // T15: precipitation preset scenarios run in child processes while this file runs
const T = 42, nlat = 64, nlon = 128, ng = nlat * nlon, DT = 600;
const FILTER = { K: 1 / (3 * 3600), p: 4 }; // = SPECTRAL_SWE_DEFAULTS.filter (GPU scheme)
const { a, g, Omega } = EARTH;
const t00 = performance.now();

let failed = 0;
function check(name, val, ok, extra = '') {
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name.padEnd(64)} ${typeof val === 'number' ? val.toPrecision(4) : val} ${extra}`);
}
const info = (s) => console.log(`      ${s}`);
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };
const maxd = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };

const sw = createSWESphereCPU({ T, nlat, nlon, filter: FILTER });
const S = sphereSHT(T, nlat, nlon);
const lat = S.phi, w = S.legendre.w;
const fStd = (scale = 1) => { const f = new Float64Array(ng); for (let j = 0; j < nlat; j++) f.fill(2 * Omega * scale * S.mu[j], j * nlon, (j + 1) * nlon); return f; };

// Load a sphere-ic IC (float64 grids) into the CPU solver, like the GPU's setCur(0) does with the f32 upload.
function load(ic) {
  const r = sw.fromGrid({ h: ic.grid.h, u: ic.grid.u, v: ic.grid.v, hs: ic.grid.hs });
  sw.fGrid = Float64Array.from(ic.grid.f);
  return r.state;
}
const rmsSpecGrid = (spec) => { const gr = S.synthesis(spec); let s = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) s += w[j] / nlon * gr[j * nlon + i] ** 2; return Math.sqrt(s); };
const unwrap = (ph) => { const o = [ph[0]]; for (let k = 1; k < ph.length; k++) { let d = ph[k] - ph[k - 1]; d -= 2 * Math.PI * Math.round(d / (2 * Math.PI)); o.push(o[k - 1] + d); } return o; };
const slope = (x, y) => { const n = x.length, mx = x.reduce((s, v) => s + v, 0) / n, my = y.reduce((s, v) => s + v, 0) / n; let sxy = 0, sxx = 0; for (let k = 0; k < n; k++) { sxy += (x[k] - mx) * (y[k] - my); sxx += (x[k] - mx) ** 2; } return sxy / sxx; };

// ======================================================================= 1. balancedHeight
console.log('== 1. balancedHeight (nonlinear balance from the model divergence equation) ==');
for (const [id, alpha] of [['ws2', 0], ['ws2-tilt', Math.PI / 4]]) {
  // WS2 is an exactly balanced steady flow: the balance must reproduce its analytic height.
  const ic = makeSphereIC(id, { nlat, nlon });
  const meanDepth = sw.integrate(ic.grid.h);
  const bal = balancedHeight(S, { u: ic.grid.u, v: ic.grid.v, f: ic.grid.f, meanDepth, g });
  const rel = maxd(bal.h, ic.grid.h) / maxabs(ic.grid.h);
  const relAnom = maxd(bal.h, ic.grid.h) / (Math.max(...ic.grid.h) - Math.min(...ic.grid.h));
  check(`${id}: balanced h vs analytic (rel to max h)`, rel, rel < 1e-4, `(rel to h range ${relAnom.toExponential(2)}, tol 1e-4)`);
  check(`${id}: truncated winds = analytic winds (rel)`, maxd(bal.u, ic.grid.u) / maxabs(ic.grid.u), maxd(bal.u, ic.grid.u) / maxabs(ic.grid.u) < 1e-10, '(tol 1e-10)');
  void alpha;
}
{
  // WS5 (topography): the WS2-type balance with h_s; free surface h = depth + h_s.
  const ic = makeSphereIC('ws5', { nlat, nlon });
  let md = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) md += w[j] / nlon * (ic.grid.h[j * nlon + i] - ic.grid.hs[j * nlon + i]);
  const bal = balancedHeight(S, { u: ic.grid.u, v: ic.grid.v, f: ic.grid.f, meanDepth: md, hs: ic.grid.hs, g });
  // The analytic WS5 h is the free surface of a flow with no knowledge of the mountain, so compare h - h_s(trunc) offsets:
  // balancedHeight returns h = depth + h_s(truncated) with depth balanced; for a zonal flow depth+h_s = analytic h up to the mountain's truncation.
  const err = maxd(bal.h, ic.grid.h);
  info(`ws5 (with h_s): max |h_bal - h_analytic| = ${err.toFixed(3)} m (only the T42 truncation of the cone, which has a slope discontinuity)`);
}

// Balanced vs unbalanced start: rms divergence after 1 hour (rh4 winds with balanced h vs flat h = 8000 m).
{
  const ic = makeSphereIC('rh4', { nlat, nlon });
  const flat = { grid: { ...ic.grid, h: new Float64Array(ng).fill(RH.H0) } };
  const run1h = (icx) => { let s = load(icx); s = sw.run(s, DT, 6); return rmsSpecGrid(s.delta); };
  const dBal = run1h(ic), dUnb = run1h(flat);
  const zRms = rmsSpecGrid(load(ic).zeta);
  // The balanced start removes the gravity-wave adjustment; what remains is the small divergence of the
  // propagating wave itself (~ (1/H) dh/dt ~ 600 m x 4 x 4.5e-6 /s / 8000 m ~ 1.4e-6 /s at the peak).
  check('rh4: rms divergence after 1 h, balanced IC (1/s)', dBal, dBal < 0.1 * dUnb, `| unbalanced (flat h): ${dUnb.toExponential(3)} | ratio ${(dBal / dUnb).toExponential(2)} | rms zeta ${zRms.toExponential(2)}`);
}

// Galewsky: balancedHeight vs Galewsky's own latitude integral.
{
  for (const sym of [false, true]) {
    const id = sym ? 'galewsky-sym' : 'galewsky';
    const ic = makeSphereIC(id, { nlat, nlon, hhat: 0 });
    const hInt = galewskyHeightIntegral(lat, w, { sym });
    let e = 0; for (let j = 0; j < nlat; j++) e = Math.max(e, Math.abs(ic.grid.h[j * nlon] - hInt[j]));
    const range = Math.max(...hInt) - Math.min(...hInt);
    check(`${id}: balancedHeight vs Galewsky integral, max |dh| (m)`, e, e < 0.01 * range, `(h range ${range.toFixed(0)} m; tol 1% of range)`);
  }
}

// ======================================================================= 2. Rossby-Haurwitz R=4
console.log('== 2. rh4: Rossby-Haurwitz wave on a resting sphere ==');
function rhPhaseSpeed({ linear = false, Kscale = 1, days = 5 } = {}) {
  const swx = linear ? createSWESphereCPU({ T, nlat, nlon, filter: FILTER, linear: true }) : sw;
  const ic = makeSphereIC('rh4', { nlat, nlon });
  if (Kscale !== 1) { // small-amplitude version: scale the anomalies
    const h = ic.grid.h.map((x) => RH.H0 + (x - RH.H0) * Kscale);
    ic.grid = { ...ic.grid, h, u: ic.grid.u.map((x) => x * Kscale), v: ic.grid.v.map((x) => x * Kscale) };
  }
  const r = swx.fromGrid({ h: ic.grid.h, u: ic.grid.u, v: ic.grid.v, hs: ic.grid.hs }); swx.fGrid = Float64Array.from(ic.grid.f);
  let s = r.state; const idx = 2 * specIndex(T, RH.R + 1, RH.R);
  const ts = [0], ph = [Math.atan2(s.zeta[idx + 1], s.zeta[idx])], amp0 = Math.hypot(s.zeta[idx], s.zeta[idx + 1]);
  const per = 36, nOut = Math.round(days * DAY / DT / per);
  for (let n = 1; n <= nOut; n++) { s = swx.run(s, DT, per); ts.push(s.t); ph.push(Math.atan2(s.zeta[idx + 1], s.zeta[idx])); }
  const c = -slope(ts, unwrap(ph)) / RH.R; // coefficient of e^{i m lambda} ~ e^{-i m c t}
  return { c, ampRatio: Math.hypot(s.zeta[idx], s.zeta[idx + 1]) / amp0, diag: swx.diagnostics(s) };
}
{
  const theory = rhAngularSpeed();
  const nl = rhPhaseSpeed();
  const lin = rhPhaseSpeed({ linear: true, Kscale: 1e-3 });
  const degDay = (c) => (c * DAY * 180 / Math.PI).toFixed(2);
  info(`theory (non-divergent barotropic): ${theory.toExponential(4)} rad/s = ${degDay(theory)} deg/day`);
  info(`linear SWE, H = ${RH.H0} m (free surface only): ${lin.c.toExponential(4)} rad/s = ${degDay(lin.c)} deg/day (${((lin.c / theory - 1) * 100).toFixed(2)} %)`);
  // beta-plane-style estimate of the free-surface (deformation-radius) slow-down: l(l+1) -> l(l+1) + a^2/L_R^2 at the wave's latitude
  const phiMax = Math.atan(1 / Math.sqrt(RH.R)), LR = Math.sqrt(g * RH.H0) / (2 * Omega * Math.sin(phiMax));
  info(`  (estimate: l(l+1) = 30 -> 30 + a^2/L_R^2 = ${(30 + (a / LR) ** 2).toFixed(1)} at ${(phiMax * 180 / Math.PI).toFixed(1)} deg, i.e. ${((30 / (30 + (a / LR) ** 2) - 1) * 100).toFixed(1)} %)`);
  check('rh4 nonlinear SWE: phase speed over 5 days (rad/s)', nl.c, Math.abs(nl.c / theory - 1) < 0.2,
    `= ${degDay(nl.c)} deg/day, ${((nl.c / theory - 1) * 100).toFixed(2)} % vs theory; (5,4) amplitude ratio ${nl.ampRatio.toFixed(4)}; hmin ${nl.diag.hmin.toFixed(0)} m`);
  check('rh4 linear SWE: slower than non-divergent theory', lin.c / theory, lin.c / theory < 1 && lin.c / theory > 0.8);
}

// ======================================================================= 3. Kelvin wave
console.log('== 3. kelvin: equatorial bump -> eastward Kelvin wave ==');
function kelvinRun(depth, laps, linear = false) {
  const ic = makeSphereIC('kelvin', { nlat, nlon, depth, ampFrac: kelvinFrac(depth) });
  const sw = linear ? swLin : swMain; // shadows the module solver for this run
  const r0 = sw.fromGrid({ h: ic.grid.h, u: ic.grid.u, v: ic.grid.v, hs: ic.grid.hs }); sw.fGrid = Float64Array.from(ic.grid.f);
  let s = r0.state;
  const c = Math.sqrt(g * depth), lapT = 2 * Math.PI * a / c;
  const per = depth < 2000 ? 18 : 6; // sample every 3 h / 1 h
  const j0 = nlat / 2 - 1, j1 = nlat / 2; // the two rows nearest the equator (+-1.4 deg)
  const eq = () => {
    const hg = sw.heightGrid(s), row = new Float64Array(nlon); let zm = 0;
    for (let i = 0; i < nlon; i++) { row[i] = 0.5 * (hg[j0 * nlon + i] + hg[j1 * nlon + i]); zm += row[i] / nlon; }
    return row.map((x) => x - zm);
  };
  // greedy tracking of the eastward maximum (unbiased: window [prev - 5 deg, prev + 3x the expected step])
  const dLon = 360 / nlon, stepDeg = c * per * DT / a * 180 / Math.PI;
  let pos = 180; const ts = [], xs = [], amps = [];
  const nOut = Math.ceil(laps * lapT / (per * DT));
  for (let n = 1; n <= nOut; n++) {
    s = sw.run(s, DT, per);
    const row = eq();
    let best = -Infinity, bi = 0;
    for (let x = pos - 5; x <= pos + 3 * stepDeg; x += dLon / 4) {
      const i = Math.round(x / dLon); const ii = ((i % nlon) + nlon) % nlon;
      if (row[ii] > best) { best = row[ii]; bi = i; }
    }
    const ym = row[(((bi - 1) % nlon) + nlon) % nlon], y0 = row[((bi % nlon) + nlon) % nlon], yp = row[(((bi + 1) % nlon) + nlon) % nlon];
    const off = (ym - yp) / (2 * (ym - 2 * y0 + yp)) || 0;
    pos = (bi + Math.max(-0.5, Math.min(0.5, off))) * dLon;
    ts.push(s.t); xs.push(pos); amps.push(y0);
  }
  // speed from t >= 0.25 lap (after the Kelvin and Rossby parts have separated) to the end
  const k0 = ts.findIndex((t) => t >= 0.25 * lapT);
  const cm = slope(ts.slice(k0), xs.slice(k0)) * Math.PI / 180 * a;
  const ampAt = (frac) => amps[Math.min(amps.length - 1, ts.findIndex((t) => t >= frac * lapT))];
  return { c, cm, lapT, amp0: KELVIN_AMP(depth), a025: ampAt(0.25), a125: ampAt(1.25), aEnd: amps[amps.length - 1], laps, rows: { ts, xs } };
}
// the 500 m preset uses KELVIN.ampFrac (10%); the 5960 m comparison keeps the original 5% (a 10% bump is too steep there)
const kelvinFrac = (d) => d === CASE_DEPTH.kelvin ? KELVIN.ampFrac : 0.05;
const KELVIN_AMP = (d) => kelvinFrac(d) * d;
const swMain = sw, swLin = createSWESphereCPU({ T, nlat, nlon, filter: FILTER, linear: true });
for (const depth of [CASE_DEPTH.kelvin, 5960]) {
  if (QUICK && depth !== CASE_DEPTH.kelvin) continue;
  const laps = QUICK ? 0.6 : 1.5;
  const r = kelvinRun(depth, laps);
  info(`H = ${depth} m: c = sqrt(gH) = ${r.c.toFixed(2)} m/s, lap ${(r.lapT / DAY).toFixed(2)} d, deformation radius ${(kelvinRadius(depth) / 1e3).toFixed(0)} km, bump amp ${r.amp0.toFixed(1)} m`);
  check(`kelvin H=${depth}: tracked eastward speed / sqrt(gH)`, r.cm / r.c, Math.abs(r.cm / r.c - 1) < 0.1,
    `(measured ${r.cm.toFixed(2)} m/s over ${laps} lap; tol 10 %)`);
  if (!QUICK) {
    const rl = kelvinRun(depth, laps, true);
    info(`  linear SWE (same IC): ${(rl.cm / rl.c).toFixed(4)} x sqrt(gH) -> sphericity accounts for ${((rl.cm / rl.c - 1) * 100).toFixed(1)} %, ` +
      `finite amplitude (steepening) for the remaining ${((r.cm / rl.cm - 1) * 100).toFixed(1)} %; linear peak ${rl.a025.toFixed(2)} -> ${rl.a125.toFixed(2)} m over one lap`);
  }
  if (!QUICK) {
    info(`  equatorial Kelvin peak: ${r.a025.toFixed(2)} m at 0.25 lap -> ${r.a125.toFixed(2)} m at 1.25 laps (ratio ${(r.a125 / r.a025).toFixed(3)} after one full lap)`);
    check(`kelvin H=${depth}: survives one lap (amplitude ratio > 0.5)`, r.a125 / r.a025, r.a125 / r.a025 > 0.5);
  }
}

// ======================================================================= 4. Galewsky
console.log('== 4. galewsky: barotropic instability ==');
{
  const ic0 = makeSphereIC('galewsky', { nlat, nlon, hhat: 0 });
  let s = load(ic0); const h0 = sw.heightGrid(s);
  s = sw.run(s, DT, 144);
  const dh = maxd(sw.heightGrid(s), h0);
  // Without the hyperdiffusion filter the balanced jet is steady to roundoff (checked: 0.000 m); the drift
  // is the filter (e-folding 3 h at l = 42) slowly eroding the sharp, T42-truncated jet.
  check('galewsky unperturbed: max |h(1 d) - h(0)| (m)', dh, dh < 5, '(tol 5 m; jet height drop ~1100 m; all from the filter)');
  // same with Galewsky's integral height instead of balancedHeight (grid winds = the truncated ones)
  const hInt = galewskyHeightIntegral(lat, w, {}), hI = new Float64Array(ng);
  for (let j = 0; j < nlat; j++) hI.fill(hInt[j], j * nlon, (j + 1) * nlon);
  let s2 = load({ grid: { ...ic0.grid, h: hI } }); const h20 = sw.heightGrid(s2); s2 = sw.run(s2, DT, 144);
  info(`  (with the latitude-integral height instead: max |dh| after 1 d = ${maxd(sw.heightGrid(s2), h20).toFixed(2)} m)`);
}
{
  const days = QUICK ? 2 : 6;
  const ic = makeSphereIC('galewsky', { nlat, nlon });
  let s = load(ic);
  const zstats = () => {
    const zg = S.synthesis(s.zeta); let zmax = 0, ens = 0, eddy = 0;
    for (let j = 0; j < nlat; j++) {
      let zm = 0; for (let i = 0; i < nlon; i++) zm += zg[j * nlon + i] / nlon;
      for (let i = 0; i < nlon; i++) { const z = zg[j * nlon + i]; zmax = Math.max(zmax, Math.abs(z)); ens += w[j] / nlon * z * z; eddy += w[j] / nlon * (z - zm) ** 2; }
    }
    return { zmax, ens, eddy: Math.sqrt(eddy) };
  };
  const rows = [];
  for (let d = 0; d <= days; d++) { if (d) s = sw.run(s, DT, 144); rows.push({ d, ...zstats(), hmin: sw.diagnostics(s).hmin }); }
  for (const r of rows) info(`day ${r.d}: max|zeta| ${r.zmax.toExponential(3)}  enstrophy (area-mean zeta^2) ${r.ens.toExponential(3)}  rms eddy zeta (m != 0) ${r.eddy.toExponential(3)}  hmin ${r.hmin.toFixed(0)}`);
  const growth = rows[rows.length - 1].eddy / rows[1].eddy;
  check(`galewsky perturbed: rms eddy vorticity growth day 1 -> ${days}`, growth, growth > (QUICK ? 1.5 : 5));
}

// ======================================================================= 5. Geostrophic adjustment
console.log('== 5. geostrophic adjustment of the bump (retained fraction at day 3) ==');
// Linear f-plane theory for a Gaussian exp(-r^2/r0^2): final peak / initial = b e^b E1(b), b = r0^2 / (4 L_R^2).
function E1(x) { // exponential integral
  if (x < 1) { let s = 0, t = 1; for (let k = 1; k < 40; k++) { t *= -x / k; s += t / k; } return -0.5772156649015329 - Math.log(x) - s; }
  let f = 0; for (let k = 60; k >= 1; k--) f = k / (1 + k / (x + f)); return Math.exp(-x) / (x + f);
}
function adjust(sigma, depth, omegaScale = 1) {
  const ic = makeSphereIC('bump', { nlat, nlon, sigma, depth, omegaScale });
  let s = load(ic);
  const r0 = 2 * sigma; // rad
  const lat0 = Math.PI / 6, lon0 = Math.PI;
  const dist = (j, i) => Math.acos(Math.max(-1, Math.min(1, Math.sin(lat[j]) * Math.sin(lat0) + Math.cos(lat[j]) * Math.cos(lat0) * Math.cos(S.lon[i] - lon0))));
  const meas = () => {
    const hg = sw.heightGrid(s); let cap = 0, wc = 0, peak = -Infinity;
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
      const d = dist(j, i), an = hg[j * nlon + i] - depth;
      if (d < r0) { cap += w[j] * an; wc += w[j]; }
      if (d < Math.PI / 4) peak = Math.max(peak, an);
    }
    return { cap: cap / wc, peak };
  };
  const m0 = meas();
  const steps = 3 * 144; s = sw.run(s, DT, steps);
  const m3 = meas(), diag = sw.diagnostics(s);
  const LR = Math.sqrt(g * depth) / (2 * Omega * omegaScale * Math.sin(lat0));
  const b = (r0 * a) ** 2 / (4 * LR * LR);
  return { capFrac: m3.cap / m0.cap, peakFrac: m3.peak / m0.peak, theory: omegaScale ? b * Math.exp(b) * E1(b) : 0, LR, r0km: r0 * a / 1e3, depthMin: diag.depthMin };
}
{
  const runs = QUICK ? [[0.05, 5960, 1], [0.2, 500, 1]] :
    [[0.05, 5960, 1], [0.1, 5960, 1], [0.2, 5960, 1], [0.05, 500, 1], [0.1, 500, 1], [0.2, 500, 1], [0.2, 500, 0], [0.1, 5960, 0]];
  const res = {};
  for (const [sig, dep, om] of runs) {
    const r = adjust(sig, dep, om); res[`${sig},${dep},${om}`] = r;
    info(`sigma ${sig.toFixed(2)} (r0 ${r.r0km.toFixed(0)} km), H ${dep} m, Omega x${om}: L_R(30N) ${om ? (r.LR / 1e3).toFixed(0) + ' km' : 'inf'}, ` +
      `day 3: cap-mean retained ${(100 * r.capFrac).toFixed(1)} %, peak retained ${(100 * r.peakFrac).toFixed(1)} %, f-plane theory ${(100 * r.theory).toFixed(1)} %, min depth ${r.depthMin.toFixed(0)} m`);
  }
  // Primary metric: peak anomaly within 45 deg of the start / initial peak (the adjusted vortex drifts west
  // by beta, so the fixed-cap mean under-counts what is retained for the large bump).
  const small = res['0.05,5960,1'], large = res['0.2,500,1'];
  check('adjustment: small bump (sigma 0.05, 5960 m) keeps < 10 % (peak)', small.peakFrac, small.peakFrac < 0.1);
  check('adjustment: large bump (sigma 0.2, 500 m) keeps > 40 % (peak)', large.peakFrac, large.peakFrac > 0.4);
  if (!QUICK) {
    const r0 = res['0.2,500,0'];
    check('adjustment: Omega = 0 (sigma 0.2, 500 m) keeps ~nothing (peak < 5 %)', r0.peakFrac, Math.abs(r0.peakFrac) < 0.05);
  }
}

// ======================================================================= 6. Precipitation presets (T15)
console.log('== 6. precipitation presets (T15): measured claims of mountain-rain, rain-belt-solstice, sun-chasing-rain, jet-rain ==');
checkPrecip(await precipRuns, QUICK, check, info);

console.log(`\n${failed ? `FAILED (${failed})` : 'ALL PASS'}  (${((performance.now() - t00) / 1000).toFixed(1)} s${QUICK ? ', --quick' : ''})`);
process.exit(failed ? 1 : 0);
