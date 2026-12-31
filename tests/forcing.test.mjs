// T13a radiative relaxation + linear drag, sphere CPU reference (node, float64).
// Run: node tests/forcing.test.mjs [--long]     (--long adds the 100-day spin-up experiments, ~3-4 min)
// Checks (docs/SPEC-T13-forcing.md):
//   1. insolation: closed-form daily mean (incl. polar day / night) == direct time average of max(0, cos zenith);
//      zonal average of the point-sun field == daily mean (the two modes are consistent)
//   2. Phi_eq': (0,0) exactly 0, Im(m=0) = 0, == analysis of g DeltaH (Q - mean)/Qref; contrast == DeltaH at equinox
//   3. applyForcing alone: exact exponential relaxation / decay; off (null or infinite taus) bit-identical
//   4. full model with forcing: Phi'_00 exactly 0 every step, grid mass to roundoff; single-mode relaxation and
//      drag e-folding with dynamics running (tau << dynamical time scales)
//   5. stability: tau_rad, tau_drag from 1 h to 100 d at dt = 600 s (2 days each, finite)
//   8. (T13b) diurnal cycle: rotated base spectrum == rebuilt spectrum at the shifted sun (exact for grid-multiple shifts, aliasing
//      level for arbitrary ones), sun phase after n steps at dt 600/400/300 == f64 formula (no drift), coefficient phase advance
//      m w t, period D of the forced response, zonal-mean (m=0) part independent of the sun, diurnal off bit-identical, mass
//   --long 6. equinox spin-up from rest (100 d): zonal-mean u vs gradient-wind balance with the model's own
//      height gradient; jet speed / latitude; eddy energy (barotropic instability?) and 7. solstice asymmetry
import { createSWESphereCPU, DAY } from '../src/spectral/swe-sphere-cpu.js';
import { specIndex, specOffset } from '../src/spectral/legendre-cpu.js';
import { createSHTCPU } from '../src/spectral/sht-cpu.js';
import { dailyMeanInsolation, pointSunInsolation, insolationGrid, equilibriumPhiSpec, buildPhiEqSpec,
  forcingFactors, FORCING_DEFAULTS, QREF, DEG, sunLon, rotationTable, rotateSpec } from '../src/spectral/forcing.js';

const LONG = process.argv.includes('--long');
let fails = 0;
const check = (name, ok, extra = '') => { if (!ok) fails++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${extra}`); };
const info = (s) => console.log(`      ${s}`);
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };
const rel = (x, y) => { let d = 0; for (let i = 0; i < y.length; i++) d = Math.max(d, Math.abs(x[i] - y[i])); return d / (maxabs(y) || 1); };
const bitsEq = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

const T = 42, nlat = 64, nlon = 128, DT = 600, FILTER = { K: 1 / (3 * 3600), p: 4 };
const sw = createSWESphereCPU({ T, nlat, nlon, filter: FILTER });
const S = sw.sht, { phi: lat } = S, NG = nlat * nlon, SF = S.specFloats;

// ============================================================ 1. insolation
console.log('== 1. insolation formula vs direct time average ==');
{
  const N = 200000;
  const numeric = (la, d) => { let s = 0; for (let k = 0; k < N; k++) s += pointSunInsolation(la, (k + 0.5) * 2 * Math.PI / N, d, 0); return s / N; };
  let worst = 0, wl = '';
  const lats = [-90, -89.9, -80, -70, -66.6, -60, -45, -20, 0, 10, 30, 60, 66.5, 67, 75, 85, 89.9, 90];
  for (const dd of [0, 10, 23.44, -23.44, 45]) for (const la of lats) {
    const e = Math.abs(dailyMeanInsolation(la * DEG, dd * DEG) - numeric(la * DEG, dd * DEG));
    if (e > worst) { worst = e; wl = `(lat ${la}, delta ${dd})`; }
  }
  check('daily mean == time average of max(0, cos zenith), 90 (lat, delta) pairs incl. polar day/night', worst < 1e-8, `max |diff| ${worst.toExponential(2)} at ${wl} (units of S0)`);
  const d = 23.44 * DEG;
  check('polar night (lat 80 S, delta 23.44): Q = 0 exactly', dailyMeanInsolation(-80 * DEG, d) === 0);
  check('polar day (lat 80 N): Q = sin(lat) sin(delta) (h0 = pi)', Math.abs(dailyMeanInsolation(80 * DEG, d) - Math.sin(80 * DEG) * Math.sin(d)) < 1e-15);
  check('equinox equator Q = 1/pi, poles 0', Math.abs(dailyMeanInsolation(0, 0) - 1 / Math.PI) < 1e-15 && Math.abs(dailyMeanInsolation(Math.PI / 2, 0)) < 1e-15);
  info(`solstice (delta 23.44): Q(90 N) ${dailyMeanInsolation(Math.PI / 2, d).toFixed(4)}, Q(0) ${dailyMeanInsolation(0, d).toFixed(4)}, Q(45 N) ${dailyMeanInsolation(45 * DEG, d).toFixed(4)}, Q(45 S) ${dailyMeanInsolation(-45 * DEG, d).toFixed(4)} S0`);
  // zonal mean of the point-sun field on the model grid == daily mean (trapezoid in longitude, kinked integrand)
  let e2 = 0;
  for (const dd of [0, 23.44, -10]) {
    const Q = insolationGrid(S, { mode: 'point-sun', declination: dd * DEG, subsolarLon: 0.3 });
    for (let j = 0; j < nlat; j++) { let a = 0; for (let i = 0; i < nlon; i++) a += Q[j * nlon + i]; e2 = Math.max(e2, Math.abs(a / nlon - dailyMeanInsolation(lat[j], dd * DEG))); }
  }
  check('zonal mean of point-sun grid (128 lon) == daily mean (zonal-mean mode)', e2 < 2e-4, `max |diff| ${e2.toExponential(2)}`);
}

// ============================================================ 2. equilibrium spectrum
console.log('\n== 2. equilibrium geopotential Phi_eq\' ==');
for (const [mode, dd] of [['zonal-mean', 0], ['zonal-mean', 23.44], ['point-sun', 0], ['point-sun', 23.44]]) {
  const DH = 1000, eq = equilibriumPhiSpec(S, { mode, declination: dd * DEG, subsolarLon: Math.PI, DeltaH: DH, g: sw.g });
  const Q = insolationGrid(S, { mode, declination: dd * DEG, subsolarLon: Math.PI }), mQ = sw.integrate(Q);
  const ref = S.analysis(Float64Array.from(Q, (q) => sw.g * DH * (q - mQ) / QREF[mode]));
  let imm0 = 0; for (let l = 0; l <= T; l++) imm0 = Math.max(imm0, Math.abs(eq[2 * l + 1]));
  const ok = eq[0] === 0 && eq[1] === 0 && imm0 === 0 && rel(eq, ref) < 1e-13;
  const hg = S.synthesis(eq).map((x) => x / sw.g), hQ = Float64Array.from(Q, (q) => DH * (q - mQ) / QREF[mode]);
  let hmin = Infinity, hmax = -Infinity, qmin = Infinity, qmax = -Infinity;
  for (let k = 0; k < NG; k++) { hmin = Math.min(hmin, hg[k]); hmax = Math.max(hmax, hg[k]); qmin = Math.min(qmin, hQ[k]); qmax = Math.max(qmax, hQ[k]); }
  check(`${mode} delta ${dd}: (0,0) = 0, Im(m=0) = 0, == analysis(g DeltaH (Q - mean)/Qref)`, ok, `rel ${rel(eq, ref).toExponential(2)}`);
  info(`   grid contrast max-min of DeltaH (Q - mean)/Qref = ${((qmax - qmin) / DH).toFixed(4)} DeltaH; T${T}-truncated h_eq' ${hmin.toFixed(1)}..${hmax.toFixed(1)} m (DeltaH ${DH}; Gibbs overshoot for the kinked fields)`);
}
{
  const a = buildPhiEqSpec({ T, nlat, nlon, mode: 'point-sun', declination: 0.1, subsolarLon: 1, DeltaH: 500 });
  const b = equilibriumPhiSpec(S, { mode: 'point-sun', declination: 0.1, subsolarLon: 1, DeltaH: 500 });
  check('buildPhiEqSpec (cached reference SHT) == equilibriumPhiSpec (solver fast SHT) to roundoff', rel(a, b) < 1e-13, `rel ${rel(a, b).toExponential(2)}`);
}

// ============================================================ 2b. other resolutions (T18)
console.log('\n== 2b. Phi_eq\' at T63 (96x256) and T85 (128x256): cache keyed by resolution, normalisation, consistency with T42 ==');
{
  const lowOrder = (spec, Tsrc, L = 10) => { const o = []; for (let m = 0; m <= L; m++) for (let l = m; l <= L; l++) { const i = specOffset(Tsrc, m) + l - m; o.push(spec[2 * i], spec[2 * i + 1]); } return o; };
  for (const [mode, dd] of [['zonal-mean', 0], ['zonal-mean', 23.44], ['point-sun', 0]]) {
    const DH = 3000, opts = { mode, declination: dd * DEG, subsolarLon: Math.PI, DeltaH: DH };
    const ref = buildPhiEqSpec({ T, nlat, nlon, ...opts });
    for (const [Tr, nla, nlo] of [[63, 96, 256], [85, 128, 256]]) {
      const eq = buildPhiEqSpec({ T: Tr, nlat: nla, nlon: nlo, ...opts });
      const Sr = createSHTCPU({ T: Tr, nlat: nla, nlon: nlo, a: sw.a });
      let imm0 = 0; for (let l = 0; l <= Tr; l++) imm0 = Math.max(imm0, Math.abs(eq[2 * l + 1]));
      const hg = Sr.synthesis(eq).map((x) => x / sw.g);
      let hmin = Infinity, hmax = -Infinity; for (const x of hg) { hmin = Math.min(hmin, x); hmax = Math.max(hmax, x); }
      const lo = rel(lowOrder(eq, Tr), lowOrder(ref, T));
      // equinox zonal mean: truncated h_eq' contrast == the contrast of DeltaH Q/Qref sampled on the same grid (equator - pole = DeltaH,
      // minus what the outermost Gaussian rows miss of the pole)
      const Qg = insolationGrid(Sr, { mode, declination: dd * DEG, subsolarLon: Math.PI });
      const qc = DH * (Math.max(...Qg) - Math.min(...Qg)) / QREF[mode];
      const contrastOk = mode === 'zonal-mean' && dd === 0 ? Math.abs((hmax - hmin) / qc - 1) < 0.01 && Math.abs(qc / DH - 1) < 0.03 : true;
      check(`T${Tr} ${mode} delta ${dd}: length (T+1)(T+2), (0,0) = 0, Im(m=0) = 0, l <= 10 coefficients == T42 (rel < 2e-3)${mode === 'zonal-mean' && dd === 0 ? ', contrast == sampled DeltaH Q/Qref contrast (1%)' : ''}`,
        eq.length === (Tr + 1) * (Tr + 2) && eq[0] === 0 && eq[1] === 0 && imm0 === 0 && lo < 2e-3 && contrastOk,
        `h_eq' ${hmin.toFixed(1)}..${hmax.toFixed(1)} m (contrast ${((hmax - hmin) / DH).toFixed(4)} DeltaH; sampled Q: ${(qc / DH).toFixed(4)}), low-order rel diff vs T42 ${lo.toExponential(2)}`);
    }
  }
}

// ============================================================ 3. applyForcing alone
console.log('\n== 3. split step alone: exact exponentials, off = identity ==');
{
  const eq = equilibriumPhiSpec(S, { DeltaH: 1000, g: sw.g });
  const tr = 2 * DAY, td = 3 * DAY, fc = { tauRad: tr, tauDrag: td, PhiEqSpec: eq };
  const z0 = new Float64Array(SF), k = 2 * specIndex(T, 5, 3); z0[k] = 1e-5; z0[k + 1] = -2e-6;
  let s = { zeta: z0, delta: Float64Array.from(z0, (x) => 0.5 * x), phi: new Float64Array(SF), t: 0 };
  const n = 500;
  for (let i = 0; i < n; i++) s = sw.applyForcing(s, DT, fc);
  const t = n * DT, er = Math.exp(-t / tr), ed = Math.exp(-t / td);
  const ephi = rel(s.phi, eq.map((x) => x * (1 - er))), ez = rel(s.zeta, z0.map((x) => x * ed)), edl = rel(s.delta, z0.map((x) => 0.5 * x * ed));
  check(`${n} split steps: Phi' = Phi_eq' (1 - e^{-t/tau_rad}), zeta/delta = e^{-t/tau_drag}`, Math.max(ephi, ez, edl) < 1e-12, `rel ${ephi.toExponential(2)} ${ez.toExponential(2)} ${edl.toExponential(2)}`);
  const { kRad } = forcingFactors(DT, 3600, Infinity);
  check('forcingFactors: k = 1 - e^{-dt/tau}; tau Infinity/0/null -> 0', Math.abs(kRad - (1 - Math.exp(-1 / 6))) < 1e-15 && forcingFactors(DT, Infinity, 0).kRad === 0 && forcingFactors(DT, null, -1).kDrag === 0);
  // tau_rad infinite + drag: Phi' array passed through untouched
  const s2 = sw.applyForcing(s, DT, { tauRad: Infinity, tauDrag: td, PhiEqSpec: eq });
  check('drag only: Phi\' untouched (same array)', s2.phi === s.phi);
  // off: bit-identical RK4
  const ic = sw.makeIC('ws5');
  sw.setForcing(null);
  let a = ic.state; for (let i = 0; i < 3; i++) a = sw.rk4Step(a, DT);
  const r = sw.setForcing({ tauRad: Infinity, tauDrag: null, PhiEqSpec: eq });
  let b = ic.state; for (let i = 0; i < 3; i++) b = sw.rk4Step(b, DT);
  check('setForcing(null) / both taus infinite: forcing null, RK4 bit-identical to unforced', r === null && sw.forcing === null && ['zeta', 'delta', 'phi'].every((q) => bitsEq(a[q], b[q])));
  const swDefault = createSWESphereCPU({ T, nlat, nlon, filter: FILTER }); swDefault.makeIC('ws5');
  let c = ic.state; for (let i = 0; i < 3; i++) c = swDefault.rk4Step(c, DT);
  check('default construction (no forcing option): bit-identical', swDefault.forcing === null && ['zeta', 'delta', 'phi'].every((q) => bitsEq(a[q], c[q])));
  // forcing on: rk4Step == applyForcing(applyFilter(RK4))
  sw.setForcing(fc);
  const f1 = sw.rk4Step(ic.state, DT, true), f1ref = sw.applyForcing(sw.applyFilter(f1.stages.unfiltered, DT), DT, sw.forcing);
  check('forcing on: rk4Step = applyForcing(applyFilter(RK4 update)) (filter first, then forcing)', ['zeta', 'delta', 'phi'].every((q) => bitsEq(f1[q], f1ref[q])));
  sw.setForcing(null);
}

// ============================================================ 4. full model with forcing
console.log('\n== 4. full model with forcing on ==');
{
  // (a) WS5 + strong forcing (tau 1 d both) for 1 day: Phi'_00 exactly 0, grid mass to roundoff
  const ic = sw.makeIC('ws5');
  sw.setForcing({ tauRad: DAY, tauDrag: DAY, PhiEqSpec: equilibriumPhiSpec(S, { mode: 'point-sun', declination: 0.3, DeltaH: 1000, g: sw.g }) });
  const d0 = sw.diagnostics(ic.state);
  let s = ic.state, p00 = 0, md = 0;
  for (let n = 1; n <= 144; n++) {
    s = sw.rk4Step(s, DT); p00 = Math.max(p00, Math.abs(s.phi[0]), Math.abs(s.phi[1]));
    if (n % 24 === 0) md = Math.max(md, Math.abs(sw.diagnostics(s).massGrid - d0.massGrid) / d0.massGrid);
  }
  check("WS5 + point-sun forcing (tau 1 d): Phi'_00 exactly 0 every step for 1 day", p00 === 0, `max |Phi'_00| ${p00}`);
  check('WS5 + forcing: grid-quadrature mass drift ~ roundoff', md < 1e-13, `max rel drift ${md.toExponential(2)}`);
  sw.setForcing(null);
}
{
  // (b) single-mode relaxation with dynamics: rest, shallow (depth 100 m, so the gravity-wave response
  // -PhiBar delta is weak), Phi_eq' = A Y_2^1 (complex amplitude), tau_rad = 1 h: Phi'_21(t) ~ eq (1 - e^{-t/tau})
  const DEPTH = 100;
  const eq = new Float64Array(SF), k = 2 * specIndex(T, 2, 1); eq[k] = 500; eq[k + 1] = 300;
  const tau = 3600;
  sw.setForcing({ tauRad: tau, PhiEqSpec: eq });
  let s = sw.makeIC('rest', { depth: DEPTH }).state, worst = 0;
  for (let n = 1; n <= 18; n++) { // 3 h = 3 tau
    s = sw.rk4Step(s, DT);
    const fr = 1 - Math.exp(-n * DT / tau);
    worst = Math.max(worst, Math.hypot(s.phi[k] - eq[k] * fr, s.phi[k + 1] - eq[k + 1] * fr) / Math.hypot(eq[k], eq[k + 1]));
  }
  check(`single mode (2,1), tau_rad 1 h, depth ${DEPTH} m, with dynamics: Phi'_21 follows eq (1 - e^{-t/tau}) within 1% over 3 tau`, worst < 0.01, `max dev ${(100 * worst).toFixed(3)} % of |eq| (the rest is the gravity-wave / adjustment response)`);
  for (const depth of [100, 1000]) {
    const tau2 = 6 * 3600; sw.setForcing({ tauRad: tau2, PhiEqSpec: eq });
    s = sw.makeIC('rest', { depth }).state;
    for (let n = 0; n < 36; n++) s = sw.rk4Step(s, DT);
    const proj = (s.phi[k] * eq[k] + s.phi[k + 1] * eq[k + 1]) / (eq[k] ** 2 + eq[k + 1] ** 2);
    info(`tau_rad 6 h, depth ${depth} m: projection of Phi' on Phi_eq' at t = tau = ${proj.toFixed(4)} (pure relaxation ${(1 - Math.exp(-1)).toFixed(4)}; apparent e-folding ${(-6 / Math.log(1 - proj)).toFixed(3)} h; deeper layer = stronger gravity-wave adjustment)`);
  }
  // (c) drag + relaxation decay of a BALANCED zonal flow: zeta = (3,0) mode with Phi' in nonlinear balance
  // (balance-cpu.js logic: lap(Phi' + KE) = curl(eta V)), Phi_eq' = 0, tau_rad = tau_drag = 1 d. The whole state
  // decays as e^{-t/tau} and stays (linearly) balanced, so the dynamics barely act: zeta_30(t) ~ e^{-t/tau}.
  {
    const ic = sw.makeIC('rest', { depth: 5000 }), kz = 2 * specIndex(T, 3, 0);
    const st = ic.state; st.zeta[kz] = 4e-6; // ~ 5 m/s peak
    const psi = S.invLaplacian(st.zeta), { u, v } = S.synthesisUV(psi, new Float64Array(SF)), zg = S.synthesis(st.zeta);
    const eu = new Float64Array(NG), ev = new Float64Array(NG), ke = new Float64Array(NG);
    for (let q = 0; q < NG; q++) { const e = zg[q] + sw.fGrid[q]; eu[q] = e * u[q]; ev[q] = e * v[q]; ke[q] = 0.5 * (u[q] ** 2 + v[q] ** 2); }
    const r = S.invLaplacian(S.analysisDivCurl(eu, ev).curl), kes = S.analysis(ke);
    for (let i = 2; i < SF; i++) st.phi[i] = r[i] - kes[i];
    const k0 = sw.tendency(st);
    info(`balanced IC: max |d delta/dt| ${maxabs(k0.delta).toExponential(2)} vs |f zeta| ~ ${(1e-4 * 4e-6).toExponential(1)} /s^2`);
    sw.setForcing({ tauRad: DAY, tauDrag: DAY }); // Phi_eq' = 0
    let sz = st, wz = 0, wp = 0;
    for (let n = 1; n <= 432; n++) {
      sz = sw.rk4Step(sz, DT);
      const e = Math.exp(-n * DT / DAY);
      wz = Math.max(wz, Math.abs(sz.zeta[kz] / 4e-6 - e)); wp = Math.max(wp, rel(sz.phi, st.phi.map((x) => x * e)));
    }
    check("balanced zonal flow, tau_rad = tau_drag = 1 d, Phi_eq' = 0: zeta_30 and the whole Phi' ~ e^{-t/tau} within 1% over 3 d", Math.max(wz, wp) < 0.01, `max dev zeta ${(100 * wz).toFixed(3)} %, Phi' ${(100 * wp).toFixed(3)} % (max-norm rel)`);
  }
  sw.setForcing(null);
}

// ============================================================ 5. stability sweep
console.log('\n== 5. stability: tau from 1 h to 100 d at dt = 600 s (WS5 + zonal-mean forcing, 2 days each) ==');
{
  const taus = [3600, 6 * 3600, DAY, 10 * DAY, 100 * DAY], eq = equilibriumPhiSpec(S, { DeltaH: 2000, g: sw.g });
  let bad = 0; const res = [];
  for (const tr of taus) for (const td of [3600, 10 * DAY, 100 * DAY]) {
    const ic = sw.makeIC('ws5'); sw.setForcing({ tauRad: tr, tauDrag: td, PhiEqSpec: eq });
    let s = ic.state; for (let n = 0; n < 288; n++) s = sw.rk4Step(s, DT);
    const d = sw.diagnostics(s), ok = Number.isFinite(d.energy) && Number.isFinite(d.hmin);
    if (!ok) bad++;
    res.push(`${(tr / 3600).toFixed(0)}h/${(td / 3600).toFixed(0)}h:${ok ? d.hmin.toFixed(0) + '-' + d.hmax.toFixed(0) : 'NaN'}`);
  }
  check('15 (tau_rad, tau_drag) combinations finite after 2 days', bad === 0, '');
  info(`h range per tau_rad/tau_drag: ${res.join('  ')}`);
  sw.setForcing(null);
}

// ============================================================ 6/7. long spin-up runs
function zonalMean(f) { const o = new Float64Array(nlat); for (let j = 0; j < nlat; j++) { let a = 0; for (let i = 0; i < nlon; i++) a += f[j * nlon + i]; o[j] = a / nlon; } return o; }
// Steady zonal flow on the sphere: gradient-wind balance u (f + u tan(phi)/a) = -(1/a) dPhi/dphi. G = -(1/a) dPhi'/dphi
// is computed exactly from the spectrum (synthesisUV with psi = Phi': u = -(1/a) dpsi/dphi), zonally averaged.
function gradientWind(s) {
  const G = zonalMean(S.synthesisUV(s.phi, new Float64Array(SF)).u);
  return Float64Array.from(G, (Gj, j) => {
    const f = 2 * sw.Omega * Math.sin(lat[j]), tn = Math.tan(lat[j]) / sw.a;
    return (-f + Math.sign(f) * Math.sqrt(f * f + 4 * tn * Gj)) / (2 * tn); // root -> G/f as tan -> 0
  });
}
function spinup({ depth, DeltaH, tauRad, tauDrag, declination = 0, days = 100, noise = 1e-3, label }) {
  const ic = sw.makeIC('rest', { depth });
  sw.setForcing({ tauRad, tauDrag, PhiEqSpec: equilibriumPhiSpec(S, { declination, DeltaH, g: sw.g }) });
  // tiny non-zonal noise in Phi' (m^2/s^2; m >= 1 coefficients) so a barotropic instability can show up
  let seed = 3; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  for (let i = 2 * (T + 1); i < SF; i++) ic.state.phi[i] = noise * rnd();
  let s = ic.state; const hist = [];
  const t0 = performance.now();
  for (let d = 1; d <= days; d++) {
    for (let n = 0; n < DAY / DT; n++) s = sw.rk4Step(s, DT);
    if (d % 10 === 0) {
      const { u, v } = S.synthesisUV(S.invLaplacian(s.zeta), S.invLaplacian(s.delta)), ub = zonalMean(u), vb = zonalMean(v);
      let eke = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) { const k = j * nlon + i; eke += sw.wArea[j] * 0.5 * ((u[k] - ub[j]) ** 2 + (v[k] - vb[j]) ** 2); }
      let jn = nlat / 2, js = nlat / 2 - 1;
      for (let j = nlat / 2; j < nlat; j++) if (ub[j] > ub[jn]) jn = j;
      for (let j = 0; j < nlat / 2; j++) if (ub[j] > ub[js]) js = j;
      hist.push({ d, ub, jn, js, eke, s, phi00: s.phi[0] });
    }
  }
  sw.setForcing(null);
  const last = hist[hist.length - 1];
  info(`${label}: ${days} d in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
  for (const h of hist) info(`  day ${String(h.d).padStart(3)}: NH jet ${h.ub[h.jn].toFixed(2)} m/s @ ${(lat[h.jn] / DEG).toFixed(1)}, SH jet ${h.ub[h.js].toFixed(2)} m/s @ ${(lat[h.js] / DEG).toFixed(1)}, eddy KE ${h.eke.toExponential(2)} m^2/s^2`);
  return last;
}
if (LONG) {
  const D = FORCING_DEFAULTS, depth = 5000;
  console.log(`\n== 6. equinox spin-up from rest: depth ${depth} m, DeltaH ${D.DeltaH} m, tau_rad ${D.tauRad / DAY} d, tau_drag ${D.tauDrag / DAY} d ==`);
  const L = spinup({ depth, DeltaH: D.DeltaH, tauRad: D.tauRad, tauDrag: D.tauDrag, label: 'equinox' });
  const ug = gradientWind(L.s);
  let worst = 0; const rows = [];
  for (let j = 0; j < nlat; j++) {
    const la = Math.abs(lat[j]) / DEG;
    const e = Math.abs(L.ub[j] - ug[j]) / Math.max(...L.ub.map(Math.abs));
    if (la >= 20 && la <= 85) worst = Math.max(worst, e);
    if (j % 4 === 1 && lat[j] > 0) rows.push(`${(lat[j] / DEG).toFixed(1)}: ${L.ub[j].toFixed(2)} vs ${ug[j].toFixed(2)}`);
  }
  info(`  zonal-mean u (model) vs gradient wind from the model's h, NH: ${rows.join(' | ')}`);
  check('equinox day 100: zonal-mean u == gradient wind (|diff| / max u) < 3% for 20 <= |lat| <= 85', worst < 0.03, `max ${(100 * worst).toFixed(2)} %`);
  check('equinox day 100: hemispherically symmetric jets, Phi\'_00 = 0', Math.abs(L.ub[L.jn] - L.ub[L.js]) < 1e-3 * L.ub[L.jn] && L.phi00 === 0, `NH ${L.ub[L.jn].toFixed(3)} SH ${L.ub[L.js].toFixed(3)} m/s`);
  console.log('\n== 7. solstice (delta 23.44 deg) spin-up ==');
  const Ls = spinup({ depth, DeltaH: D.DeltaH, tauRad: D.tauRad, tauDrag: D.tauDrag, declination: 23.44 * DEG, label: 'NH summer solstice' });
  const ugs = gradientWind(Ls.s);
  let ws = 0; for (let j = 0; j < nlat; j++) { const la = Math.abs(lat[j]) / DEG; if (la >= 20 && la <= 85) ws = Math.max(ws, Math.abs(Ls.ub[j] - ugs[j]) / Math.max(...Ls.ub.map(Math.abs))); }
  check('solstice: winter (SH) jet stronger than summer (NH) jet', Ls.ub[Ls.js] > Ls.ub[Ls.jn], `SH ${Ls.ub[Ls.js].toFixed(2)} m/s @ ${(lat[Ls.js] / DEG).toFixed(1)}, NH ${Ls.ub[Ls.jn].toFixed(2)} m/s @ ${(lat[Ls.jn] / DEG).toFixed(1)}`);
  check('solstice day 100: gradient-wind balance < 3% (20..85)', ws < 0.03, `max ${(100 * ws).toFixed(2)} %`);
} else console.log('\n(skipping the 100-day spin-up runs; pass --long)');


// ============================================================ 8. diurnal cycle (T13b)
console.log('\n== 8. diurnal cycle (moving point sun) ==');
{
  const base = equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: 0, DeltaH: 1000, g: sw.g });
  // 8a. rotated base == rebuilt spectrum at the shifted sun
  const dgrid = 2 * Math.PI / nlon;
  let eGrid = 0;
  for (const k of [1, 5, 37, 64, 100]) eGrid = Math.max(eGrid, rel(rotateSpec(T, base, k * dgrid), equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: k * dgrid, DeltaH: 1000, g: sw.g })));
  check('rotated lon_s = 0 spectrum == rebuilt spectrum for sun shifts of whole grid cells (rel < 1e-12)', eGrid < 1e-12, `max rel ${eGrid.toExponential(2)}`);
  let eAny = 0;
  for (const lon of [0.1, 0.77, 2.5, 3.9, 5.5]) eAny = Math.max(eAny, rel(rotateSpec(T, base, lon), equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: lon, DeltaH: 1000, g: sw.g })));
  info(`arbitrary shifts: rel diff to a rebuild ${eAny.toExponential(2)} (the kinked terminator aliases onto the 128-point grid differently for every sun position: the rebuilt spectrum is NOT shift invariant, the rotated one is exactly invariant)`);
  check('rotated vs rebuilt at arbitrary shifts: only grid-aliasing difference (rel < 5e-3)', eAny < 5e-3);
  const r0 = rotateSpec(T, base, 1.234);
  check('rotation preserves (0,0) = 0, Im(m=0) = 0, |c_l^m| and the m = 0 column exactly', r0[0] === 0 && r0[1] === 0 && Array.from({ length: T + 1 }, (_, l) => r0[2 * l + 1]).every((v) => v === 0)
    && Array.from({ length: T + 1 }, (_, l) => r0[2 * l] === base[2 * l]).every(Boolean));
  let ampErr = 0; for (let i = 0; i < SF; i += 2) ampErr = Math.max(ampErr, Math.abs(Math.hypot(r0[i], r0[i + 1]) - Math.hypot(base[i], base[i + 1])));
  check('rotation preserves every |c_l^m| (<= 1e-9 m^2/s^2)', ampErr < 1e-9, `max ${ampErr.toExponential(2)}`);

  // 8b. sun phase law
  const D = 24 * 3600, lon0 = 2.0;
  const exact = (t) => { const x = lon0 - 2 * Math.PI * t / D; return ((x % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI); };
  const angDiff = (a, b) => { let d = Math.abs(a - b) % (2 * Math.PI); return Math.min(d, 2 * Math.PI - d); };
  let worstP = 0;
  for (const dt of [600, 400, 300]) for (const n of [0, 1, 7, 144, 1000, 123456, 1e7]) worstP = Math.max(worstP, angDiff(sunLon(n * dt, { lon0, dayLength: D }), exact(n * dt)));
  check('sun phase after n steps (dt 600/400/300, n up to 1e7 = 190 model years) == f64 formula', worstP < 1e-9, `max ${worstP.toExponential(2)} rad`);
  // the same time reached at different dt gives the same sun
  check('sun longitude depends on model time only: 144 x 600 s == 216 x 400 s == 288 x 300 s', sunLon(144 * 600, { lon0, dayLength: D }) === sunLon(216 * 400, { lon0, dayLength: D }) && sunLon(216 * 400, { lon0, dayLength: D }) === sunLon(288 * 300, { lon0, dayLength: D }));
  check('sun moves WEST (lon decreases), one lap per day length; t = 0 gives lon0',
    sunLon(0, { lon0, dayLength: D }) === lon0 && sunLon(3600, { lon0, dayLength: D }) < lon0 && angDiff(sunLon(D, { lon0, dayLength: D }), lon0) < 1e-12 && angDiff(sunLon(D / 4, { lon0, dayLength: D }), lon0 - Math.PI / 2) < 1e-12);

  // 8c. coefficient phase advances by m w t
  let wp = 0;
  for (const [l, m] of [[1, 1], [3, 1], [2, 2], [7, 5], [20, 12], [40, 30]]) {
    const i = 2 * specIndex(T, l, m);
    if (Math.hypot(base[i], base[i + 1]) < 1e-6) continue;
    const a0 = Math.atan2(base[i + 1], base[i]);
    for (const t of [0, 3600, 7 * 3600, 20.5 * 3600, 3 * D + 1234]) {
      const rt = rotateSpec(T, base, sunLon(t, { lon0: 0, dayLength: D }));
      const adv = Math.atan2(rt[i + 1], rt[i]) - a0, expect = m * 2 * Math.PI * t / D; // westward sun: arg c increases by m w t
      wp = Math.max(wp, angDiff(adv, expect));
    }
  }
  check('arg c_l^m advances by exactly m w t (several (l, m), t up to 3 days)', wp < 1e-9, `max ${wp.toExponential(2)} rad`);

  // 8d. dynamics: linear model, rest, tau_rad 0.5 d, tau_drag 1 d, D = 24 h
  const swl = createSWESphereCPU({ T, nlat, nlon, filter: FILTER, linear: true });
  const runL = (diurnal, days) => {
    const ic = swl.makeIC('rest', { depth: 1000 });
    swl.setForcing({ tauRad: 0.5 * DAY, tauDrag: DAY, PhiEqSpec: diurnal ? base : rotateSpec(T, base, lon0), // fixed sun at lon0 (the rotated spectrum, not a rebuild: see 8a)
      ...(diurnal ? { diurnal: { dayLength: D, lon0 } } : {}) });
    let st = ic.state; const out = {};
    for (let n = 1; n <= days * DAY / DT; n++) { st = swl.rk4Step(st, DT); if (n * DT % (DAY / 4) === 0) out[n * DT / DAY] = st; }
    swl.setForcing(null);
    return out;
  };
  const dyn = runL(true, 9), sta = runL(false, 9);
  // m = 0 block of phi: independent of the sun position (the rotation does not touch m = 0) in a linear model
  const m0 = 2 * (T + 1);
  let e0 = 0; for (const k of [3, 6, 9]) e0 = Math.max(e0, rel(dyn[k].phi.subarray(0, m0), sta[k].phi.subarray(0, m0)));
  check('linear model: the zonal-mean (m = 0) response to the moving sun == that to a fixed sun (rel < 1e-9)', e0 < 1e-9, `max rel ${e0.toExponential(2)}`);
  // periodic response: state at t and t + D equal after the transients (e^{-9 d / 1 d} ~ 1e-4 of the start)
  const per = rel(dyn[9].phi, dyn[8].phi), half = rel(dyn[9].phi, dyn[8.5].phi);
  check('linear model: forced response is periodic with the day length (state(9 d) == state(8 d), differs from state(8.5 d))', per < 2e-3 && half > 0.05, `rel ${per.toExponential(2)} vs half-day ${half.toExponential(2)}`);
  // the m >= 1 part lags the sun, rotating with it: c(t) e^{+i m lonS(t)} (the sun-fixed frame) is ~stationary
  let fr = 0, ref = 0;
  { const i = 2 * specIndex(T, 2, 2), v = (k) => { const c = dyn[k].phi, a = sunLon(k * DAY, { lon0, dayLength: D }); const x = c[i], y = c[i + 1]; return [x * Math.cos(2 * a) - y * Math.sin(2 * a), x * Math.sin(2 * a) + y * Math.cos(2 * a)]; };
    const a = v(8), b = v(8.25), c = v(8.5); fr = Math.hypot(a[0] - c[0], a[1] - c[1]); ref = Math.hypot(a[0], a[1]); info(`sun-frame c_2^2 at 8, 8.25, 8.5 d: ${a.map((x) => x.toFixed(3))} | ${b.map((x) => x.toFixed(3))} | ${c.map((x) => x.toFixed(3))}`); }
  check('sun-fixed frame: c_2^2 e^{2 i lonS} is stationary after spin-up (rel < 1e-3)', fr / ref < 1e-3, `${(fr / ref).toExponential(2)}`);
}
{
  // 8e. nonlinear model: mass, diurnal off bit-identical, tau_rad = 1 h and 3 h day stable
  const base = equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: 0, DeltaH: 600, g: sw.g });
  const run = (fc, nsteps) => { const ic = sw.makeIC('rest', { depth: 1000 }); sw.setForcing(fc); let s = ic.state; let m00 = 0; for (let n = 0; n < nsteps; n++) { s = sw.rk4Step(s, DT); m00 = Math.max(m00, Math.abs(s.phi[0]), Math.abs(s.phi[1])); } sw.setForcing(null); return { s, m00 }; };
  const a = run({ tauRad: DAY, tauDrag: 5 * DAY, PhiEqSpec: base, diurnal: { dayLength: 24 * 3600, lon0: Math.PI } }, 288);
  check('diurnal full model, 2 days: Phi\'_00 stays exactly 0, finite', a.m00 === 0 && a.s.phi.every(Number.isFinite), `max |Phi'_00| ${a.m00}`);
  const eqS = equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: Math.PI, DeltaH: 600, g: sw.g });
  const x1 = run({ tauRad: DAY, tauDrag: 5 * DAY, PhiEqSpec: eqS }, 100), x2 = run({ tauRad: DAY, tauDrag: 5 * DAY, PhiEqSpec: eqS, diurnal: undefined }, 100);
  check('no diurnal field: identical to the static forced run (bit-exact)', bitsEq(x1.s.phi, x2.s.phi) && bitsEq(x1.s.zeta, x2.s.zeta));
  // an infinitely long day is a static sun (m w t = 0): same trajectory to roundoff
  const x3 = run({ tauRad: DAY, tauDrag: 5 * DAY, PhiEqSpec: rotateSpec(T, eqS, 0), diurnal: { dayLength: 1e30, lon0: 0 } }, 100);
  const x4 = run({ tauRad: DAY, tauDrag: 5 * DAY, PhiEqSpec: eqS }, 100);
  check('day length -> infinity, lon0 = 180 deg: equals the static sun at 180 deg', rel(x3.s.phi, x4.s.phi) < 1e-9, `rel ${rel(x3.s.phi, x4.s.phi).toExponential(2)}`);
  // stability: tau_rad 1 h, tau_drag 1 h, 3 h day, dt 600 s (the sun moves 20 degrees per step)
  const b = run({ tauRad: 3600, tauDrag: 3600, PhiEqSpec: base, diurnal: { dayLength: 3 * 3600, lon0: 0 } }, 144);
  check('stability: tau_rad = tau_drag = 1 h, 3 h day, dt 600 s (sun moves 20 deg/step), 1 day: finite, max |h anomaly| bounded', b.s.phi.every(Number.isFinite) && maxabs(sw.heightGrid(b.s)) < 5000,
    `max Phi' coefficient ${maxabs(b.s.phi).toExponential(2)}`);
}

console.log(fails ? `\n${fails} FAILED` : '\nALL PASS');
process.exit(fails ? 1 : 0);
