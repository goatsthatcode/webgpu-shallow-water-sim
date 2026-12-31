// GPU validation of the T13a radiative relaxation + linear drag (docs/SPEC-T13-forcing.md) in
// src/schemes/spectral-swe.js (kernel src/spectral/swe-forcing.wgsl) against the float64 CPU reference
// (swe-sphere-cpu.js setForcing / applyForcing, src/spectral/forcing.js). Checks:
//   1. the forcing kernel alone: 500 split steps == exact exponentials (relaxation + drag), f32 rate accuracy
//   2. single-mode relaxation with the full step (rest, Phi_eq' = Y_2^1, tau 1 h) vs analytic and CPU
//   3. one RK4 step + forcing (WS5 day-1 state, strong forcing) vs CPU; the forcing increment vs CPU
//   4. 10 model days GPU vs CPU: (a) rest + equinox zonal-mean forcing (defaults), (b) WS5 + point-sun forcing;
//      Phi'_00 exactly 0 throughout
//   5. stability sweep tau_rad x tau_drag in {1 h, 6 h, 1 d, 10 d, 100 d} at dt = 600 s, 10 days each: finite
//   6. forcing OFF: never enabled / enabled-then-disabled / infinite taus are bit-identical; dispatch counts;
//      WS5 300-step state hash == the pre-T13a value; API (partial updates, callback phiEqSpec)
//   7. no buffer leaks (all sswe-* buffers destroyed by scheme.destroy()), no WebGPU validation errors
//   9. (T13b) diurnal cycle (moving point sun, kernel swe-forcing-diurnal.wgsl): GPU vs CPU 3 days at T42 (irregular tick sizes),
//      explicit step index (tick(e, n, step0)), T63 / T85 short runs, diurnal off / toggled off before the first step == static
//      forced trajectory bit-for-bit, dispatch counts, ring-size guard
//   8. (T18) T63 / T85 (their dt 400 / 300 s, Phi_eq' from buildPhiEqSpec at that T, as the sim builds it): one forced RK4
//      step vs CPU, and 1 model day of rest + equinox forcing (defaults) vs CPU with Phi'_00 exactly 0
import { createSpectralSWE } from '../src/schemes/spectral-swe.js';
import { RESOLUTIONS } from '../src/geometries/sphere.js';
import { createSWESphereCPU, DAY } from '../src/spectral/swe-sphere-cpu.js';
import { specIndex } from '../src/spectral/legendre-cpu.js';
import { equilibriumPhiSpec, buildPhiEqSpec, FORCING_DEFAULTS, DEG, rotateSpec, sunLon } from '../src/spectral/forcing.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const info = (s) => log(`      ${s}`);

// buffer bookkeeping (leak check): every buffer created with a label, destroyed or not
const live = new Map();
function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    if (d.label && d.label !== 'rb') {
      live.set(b, d.label);
      const od = b.destroy.bind(b);
      b.destroy = () => { live.delete(b); od(); };
    }
    return b;
  };
}
async function readback(device, buf, floats, offFloats = 0) {
  const stage = device.createBuffer({ label: 'rb', size: floats * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, offFloats * 4, stage, 0, floats * 4);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap(); stage.destroy();
  return o;
}
const maxabs = (x) => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };
const rel = (x, ref) => { let d = 0; for (let i = 0; i < ref.length; i++) d = Math.max(d, Math.abs(x[i] - ref[i])); return d / (maxabs(ref) || 1); };
const bitsEq = (a, b) => { const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length); if (x.length !== y.length) return false; for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false; return true; };
const hash = (a) => { const u = new Uint32Array(a.buffer, a.byteOffset, a.length); let h = 2166136261; for (const x of u) { h ^= x; h = Math.imul(h, 16777619) >>> 0; } return h.toString(16); };
const f32 = (x) => Float64Array.from(Float32Array.from(x));
const f32state = (s) => ({ zeta: f32(s.zeta), delta: f32(s.delta), phi: f32(s.phi), t: 0 });

const T = 42, nlat = 64, nlon = 128, NG = nlat * nlon, DT = 600, FILTER = { K: 1 / (3 * 3600), p: 4 };
const mkSW = () => createSWESphereCPU({ T, nlat, nlon, filter: FILTER });

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  const mkBufs = () => [0, 1].map((i) => device.createBuffer({ label: `fc-state-${i}`, size: NG * 24, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  const schemes = [];
  // scheme with the CPU solver's case constants and state installed exactly
  function mkScheme(sw, state) {
    const bufs = mkBufs(), sch = createSpectralSWE(device, { bufs, nx: nlon, ny: nlat });
    sch.debug.loadCase({ PhiBar: sw.PhiBar, phisSpec: sw.phisSpec, phisGrid: sw.phisGrid, fGrid: sw.fGrid });
    if (state) sch.debug.loadState(state);
    schemes.push([sch, bufs]);
    return sch;
  }
  const readState = async (sch) => {
    const { SF } = sch.debug, x = await readback(device, sch.debug.buffers.state, 3 * SF);
    return { zeta: x.subarray(0, SF), delta: x.subarray(SF, 2 * SF), phi: x.subarray(2 * SF), all: x };
  };
  async function ticks(sch, n, per = 72) {
    for (let d = 0; d < n; d += per) { const e = device.createCommandEncoder(); sch.tick(e, Math.min(per, n - d)); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
  }
  const sw = mkSW(), S = sw.sht, SF = S.specFloats;

  // ------------------------------------------------------------ 1. kernel alone
  log('== 1. forcing kernel alone (repeated split steps) vs exact exponentials ==');
  {
    sw.makeIC('rest', { depth: 3000 });
    const eq = equilibriumPhiSpec(S, { DeltaH: 1000, g: sw.g });
    const z0 = new Float64Array(SF);
    for (let i = 2; i < SF; i++) z0[i] = 1e-5 * Math.sin(0.37 * i) / (1 + (i >> 4));
    const st = { zeta: f32(z0), delta: f32(z0.map((x) => 0.3 * x)), phi: new Float64Array(SF) };
    // n steps: 500 (3.5 d), or 18 (3 h) when a tau is 1 h (e^{-500/6} would underflow f32)
    for (const [tr, td, n] of [[2 * DAY, 3 * DAY, 500], [100 * DAY, 3600, 18], [3600, 100 * DAY, 18]]) {
      const sch = mkScheme(sw, st);
      sch.setForcing({ enabled: true, tauRad: tr, tauDrag: td, phiEqSpec: eq });
      const e = device.createCommandEncoder(); for (let q = 0; q < n; q++) sch.debug.encodeForcing(e); device.queue.submit([e.finish()]);
      const g = await readState(sch);
      const t = n * DT, er = Math.exp(-t / tr), ed = Math.exp(-t / td);
      const eP = rel(g.phi, eq.map((x) => x * (1 - er))), eZ = rel(g.zeta, st.zeta.map((x) => x * ed)), eD = rel(g.delta, st.delta.map((x) => x * ed));
      // rate accuracy: apparent tau from the result (the f32-stored k = 1 - e^{-dt/tau} keeps it accurate for tau >> dt)
      const kz = 2 * specIndex(T, 3, 1), tauApp = -t / Math.log(g.zeta[kz] / st.zeta[kz]);
      check(`${n} steps, tau_rad ${tr / 3600} h, tau_drag ${td / 3600} h: Phi', zeta, delta vs exact, rel < 2e-5`, Math.max(eP, eZ, eD) < 2e-5,
        `rel ${eP.toExponential(2)} ${eZ.toExponential(2)} ${eD.toExponential(2)}; apparent tau_drag ${(tauApp / 3600).toPrecision(7)} h`);
    }
  }

  // ------------------------------------------------------------ 2. single mode, full step
  log('\n== 2. single-mode relaxation with dynamics (rest depth 100 m, Phi_eq\' = Y_2^1, tau_rad 1 h, 18 steps) ==');
  {
    const ic = sw.makeIC('rest', { depth: 100 });
    const eq = new Float64Array(SF), k = 2 * specIndex(T, 2, 1); eq[k] = 500; eq[k + 1] = 300;
    sw.setForcing({ tauRad: 3600, PhiEqSpec: eq });
    const sch = mkScheme(sw, ic.state);
    sch.setForcing({ enabled: true, tauRad: 3600, tauDrag: Infinity, phiEqSpec: eq });
    let s = ic.state, worst = 0, worstCPU = 0;
    for (let n = 1; n <= 18; n++) {
      s = sw.rk4Step(s, DT);
      await ticks(sch, 1);
      const g = (await readState(sch)).phi, fr = 1 - Math.exp(-n * DT / 3600), A = Math.hypot(eq[k], eq[k + 1]);
      worst = Math.max(worst, Math.hypot(g[k] - eq[k] * fr, g[k + 1] - eq[k + 1] * fr) / A);
      worstCPU = Math.max(worstCPU, Math.hypot(g[k] - s.phi[k], g[k + 1] - s.phi[k + 1]) / A);
    }
    check('GPU Phi\'_21 follows eq (1 - e^{-t/tau}) within 1% (dynamics running)', worst < 0.01, `max dev ${(100 * worst).toFixed(3)} %`);
    check('GPU Phi\'_21 == CPU within 1e-5 of |eq| over 18 steps', worstCPU < 1e-5, `max ${worstCPU.toExponential(2)}`);
    sw.setForcing(null);
  }

  // ------------------------------------------------------------ 3. one RK4 step
  log('\n== 3. one RK4 step with forcing (WS5 day-1 state; zonal-mean solstice, DeltaH 2000 m, tau 1 d both) ==');
  const eqSol = equilibriumPhiSpec(S, { declination: 23.44 * DEG, DeltaH: 2000, g: sw.g });
  {
    const ic = sw.makeIC('ws5');
    const st = f32state(sw.run(ic.state, DT, 144));
    const sch = mkScheme(sw, st);
    sch.setForcing({ enabled: true, tauRad: DAY, tauDrag: DAY, phiEqSpec: eqSol });
    check('dispatches per step with forcing on = 20 + 1', sch.dispatchesPerStep === 21 && sch.forcingEnabled, String(sch.dispatchesPerStep));
    { const e = device.createCommandEncoder(); sch.debug.encodeStep(e, false); device.queue.submit([e.finish()]); }
    const g = await readState(sch);
    sw.setForcing({ tauRad: DAY, tauDrag: DAY, PhiEqSpec: Float64Array.from(Float32Array.from(eqSol)) });
    const r = sw.rk4Step(st, DT);
    const ez = rel(g.zeta, r.zeta), ed = rel(g.delta, r.delta), ep = rel(g.phi, r.phi);
    check('one forced step: state vs CPU, rel < 1e-5', Math.max(ez, ed, ep) < 1e-5, `zeta ${ez.toExponential(2)} delta ${ed.toExponential(2)} Phi' ${ep.toExponential(2)}`);
    sw.setForcing(null); const r0 = sw.rk4Step(st, DT);
    const sch0 = mkScheme(sw, st);
    { const e = device.createCommandEncoder(); sch0.debug.encodeStep(e, false); device.queue.submit([e.finish()]); }
    const g0 = await readState(sch0);
    const dG = Float64Array.from(g.phi, (x, i) => x - g0.phi[i]), dC = Float64Array.from(r.phi, (x, i) => x - r0.phi[i]);
    const dGz = Float64Array.from(g.zeta, (x, i) => x - g0.zeta[i]), dCz = Float64Array.from(r.zeta, (x, i) => x - r0.zeta[i]);
    info(`forcing increment (forced - unforced) GPU vs CPU: Phi' rel ${rel(dG, dC).toExponential(2)}, zeta rel ${rel(dGz, dCz).toExponential(2)} (difference of two f32 states; |dPhi'|/|Phi'| = ${(maxabs(dC) / maxabs(r.phi)).toExponential(2)})`);
    check('forcing increment GPU vs CPU rel < 1e-3', rel(dG, dC) < 1e-3 && rel(dGz, dCz) < 1e-3);
  }

  // ------------------------------------------------------------ 4. 10 days
  log('\n== 4. 10 model days GPU vs CPU with forcing ==');
  const runs = [
    { name: 'rest (depth 5000 m) + equinox zonal-mean, defaults', ic: () => sw.makeIC('rest', { depth: 5000 }),
      fc: { tauRad: FORCING_DEFAULTS.tauRad, tauDrag: FORCING_DEFAULTS.tauDrag, eq: equilibriumPhiSpec(S, { DeltaH: FORCING_DEFAULTS.DeltaH, g: sw.g }) } },
    { name: 'WS5 + point-sun (decl 10 deg, lon_s 90 E), DeltaH 1000 m, tau_rad 5 d, tau_drag 10 d', ic: () => sw.makeIC('ws5'),
      fc: { tauRad: 5 * DAY, tauDrag: 10 * DAY, eq: equilibriumPhiSpec(S, { mode: 'point-sun', declination: 10 * DEG, subsolarLon: Math.PI / 2, DeltaH: 1000, g: sw.g }) } },
  ];
  for (const R of runs) {
    const ic = R.ic(), st = f32state(ic.state), eq32 = Float64Array.from(Float32Array.from(R.fc.eq));
    const sch = mkScheme(sw, st);
    sch.setForcing({ enabled: true, tauRad: R.fc.tauRad, tauDrag: R.fc.tauDrag, phiEqSpec: R.fc.eq });
    sw.setForcing({ tauRad: R.fc.tauRad, tauDrag: R.fc.tauDrag, PhiEqSpec: eq32 });
    const t0 = performance.now();
    let s = st, p00 = 0;
    for (let d = 1; d <= 10; d++) {
      s = sw.run(s, DT, 144);
      await ticks(sch, 144);
      const x = await readback(device, sch.debug.buffers.state, 2, 2 * SF); p00 = Math.max(p00, Math.abs(x[0]), Math.abs(x[1]));
    }
    const g = await readState(sch);
    const ez = rel(g.zeta, s.zeta), ed = rel(g.delta, s.delta), ep = rel(g.phi, s.phi);
    const hG = await readback(device, schemes[schemes.length - 1][1][0], NG), hC = sw.heightGrid(s);
    let dh = 0, mn = Infinity, mx = -Infinity; for (let k = 0; k < NG; k++) { dh = Math.max(dh, Math.abs(hG[k] - hC[k])); mn = Math.min(mn, hC[k]); mx = Math.max(mx, hC[k]); }
    info(`${R.name}: ${((performance.now() - t0) / 1000).toFixed(1)} s; CPU h in [${mn.toFixed(1)}, ${mx.toFixed(1)}] m`);
    check(`${R.name}: day 10 state rel diff < 1e-3`, Math.max(ez, ed, ep) < 1e-3, `zeta ${ez.toExponential(2)} delta ${ed.toExponential(2)} Phi' ${ep.toExponential(2)}; max |h_GPU - h_CPU| ${dh.toExponential(2)} m`);
    check(`${R.name}: Phi'_00 exactly 0 (GPU, daily)`, p00 === 0, String(p00));
    sw.setForcing(null);
  }

  // ------------------------------------------------------------ 5. stability sweep
  log('\n== 5. stability sweep (WS5 + zonal-mean DeltaH 2000 m, 10 days each, dt = 600 s) ==');
  {
    const taus = [3600, 6 * 3600, DAY, 10 * DAY, 100 * DAY], name = (t) => (t < DAY ? `${t / 3600}h` : `${t / DAY}d`);
    const ic = sw.makeIC('ws5'), st = f32state(ic.state), eq = equilibriumPhiSpec(S, { DeltaH: 2000, g: sw.g });
    let bad = 0; const res = [];
    for (const tr of taus) for (const td of taus) {
      const sch = mkScheme(sw, st);
      sch.setForcing({ enabled: true, tauRad: tr, tauDrag: td, phiEqSpec: eq });
      await ticks(sch, 1440, 240);
      const h = await readback(device, schemes[schemes.length - 1][1][0], 3 * NG);
      let fin = true, mn = Infinity, mx = -Infinity, um = 0;
      for (let k = 0; k < NG; k++) { if (!Number.isFinite(h[k])) fin = false; mn = Math.min(mn, h[k]); mx = Math.max(mx, h[k]); }
      for (let k = NG; k < 3 * NG; k++) { if (!Number.isFinite(h[k])) fin = false; um = Math.max(um, Math.abs(h[k])); }
      if (!fin) bad++;
      res.push(`${name(tr)}/${name(td)}: ${fin ? `h ${mn.toFixed(0)}..${mx.toFixed(0)} |u|<${um.toFixed(0)}` : 'NaN'}`);
      const [s0, b0] = schemes.pop(); s0.destroy(); b0.forEach((b) => b.destroy());
    }
    check('25 (tau_rad, tau_drag) combinations, 1 h .. 100 d: finite after 10 days', bad === 0);
    for (let i = 0; i < res.length; i += 5) info(res.slice(i, i + 5).join('   '));
  }

  // ------------------------------------------------------------ 6. forcing off: bit-exact
  log('\n== 6. forcing off: bit-exactness, API ==');
  {
    const ic = sw.makeIC('ws5'), st = f32state(sw.run(ic.state, DT, 6));
    const A = mkScheme(sw, st), Bs = mkScheme(sw, st), C = mkScheme(sw, st);
    check('never enabled: forcingEnabled false, 20 dispatches/step, no forcing buffer', !A.forcingEnabled && A.dispatchesPerStep === 20 && A.debug.forcingBuffer === null);
    Bs.setForcing({ enabled: true, tauRad: DAY, tauDrag: DAY, phiEqSpec: eqSol });
    await ticks(Bs, 3); Bs.debug.loadState(st);
    Bs.setForcing({ enabled: false });
    C.setForcing({ enabled: true, tauRad: Infinity, tauDrag: 0, phiEqSpec: eqSol });
    check('disabled after use / enabled with infinite taus: forcingEnabled false, 20 dispatches', !Bs.forcingEnabled && !C.forcingEnabled && Bs.dispatchesPerStep === 20 && C.dispatchesPerStep === 20);
    await ticks(A, 30); await ticks(Bs, 30); await ticks(C, 30);
    const a = (await readState(A)).all, b = (await readState(Bs)).all, c = (await readState(C)).all;
    check('30 steps: never-enabled == disabled-after-use == infinite-tau (bit-identical spectral state)', bitsEq(a, b) && bitsEq(a, c));
    const ga = await readback(device, schemes[schemes.length - 3][1][0], 4 * NG), gb = await readback(device, schemes[schemes.length - 2][1][0], 4 * NG);
    check('... and grid output blocks 0-3 bit-identical', bitsEq(ga, gb));
    // pre-T13a reference: WS5 from the GPU IC analysis, 300 steps (same recipe as before the change)
    const sw5 = mkSW(), ic5 = sw5.makeIC('ws5'), bufs = mkBufs();
    const d = new Float32Array(6 * NG); d.set(ic5.grid.h, 0); d.set(ic5.grid.u, NG); d.set(ic5.grid.v, 2 * NG); d.set(ic5.grid.hs, 4 * NG); d.set(sw5.fGrid, 5 * NG);
    device.queue.writeBuffer(bufs[0], 0, d);
    const H = createSpectralSWE(device, { bufs, nx: nlon, ny: nlat });
    H.setForcing({ enabled: true, tauRad: DAY, tauDrag: DAY, phiEqSpec: eqSol }); await ticks(H, 3);
    device.queue.writeBuffer(bufs[0], 0, d); // re-upload the IC (the forced ticks overwrote the output blocks)
    H.setCur(0); H.setForcing({ enabled: false });
    for (let k = 0; k < 10; k++) { const e = device.createCommandEncoder(); H.tick(e, 30); device.queue.submit([e.finish()]); }
    const hh = hash(await readback(device, bufs[0], 6 * NG));
    check('WS5 300 steps (after a forced run, setCur(0), forcing off): output hash == pre-T13a value 16f20543', hh === '16f20543', `hash ${hh} (recorded on this machine's GPU before the T13a change)`);
    H.destroy(); bufs.forEach((x) => x.destroy());
    // API: partial updates and callback phiEqSpec
    const D2 = mkScheme(sw, st);
    D2.setForcing({ enabled: true, tauRad: 10 * DAY, tauDrag: 5 * DAY, phiEqSpec: (ctx) => buildPhiEqSpec({ ...ctx, mode: 'point-sun', DeltaH: 700 }) });
    D2.setForcing({ tauRad: 20 * DAY });
    const fb = await readback(device, D2.debug.forcingBuffer, SF + 4);
    const ref = buildPhiEqSpec({ T, nlat, nlon, a: sw.a, g: sw.g, mode: 'point-sun', DeltaH: 700 });
    const f = D2.forcing;
    check('callback phiEqSpec uploaded (== buildPhiEqSpec, f32); partial update keeps tauDrag, re-uploads k', rel(fb.subarray(0, SF), ref) < 1e-6 && f.tauRad === 20 * DAY && f.tauDrag === 5 * DAY
      && Math.abs(fb[SF] - -Math.expm1(-DT / (20 * DAY))) < 1e-9 && Math.abs(fb[SF + 1] - -Math.expm1(-DT / (5 * DAY))) < 1e-9, `k ${fb[SF].toExponential(4)} ${fb[SF + 1].toExponential(4)}`);
    let threw = false; try { D2.setForcing({ phiEqSpec: new Float32Array(10) }); } catch { threw = true; }
    check('wrong-length phiEqSpec throws', threw);
  }

  // ------------------------------------------------------------ 8. other resolutions (T18)
  for (const R of RESOLUTIONS.filter((r) => r.id !== 'T42')) {
    log(`\n== 8. ${R.id} (${R.nlat}x${R.nlon}, dt ${R.dt} s) with forcing ==`);
    const NGr = R.nlat * R.nlon;
    const swr = createSWESphereCPU({ T: R.T, nlat: R.nlat, nlon: R.nlon, filter: FILTER });
    const mk = (state) => {
      const bufs = [0, 1].map((i) => device.createBuffer({ label: `fc-state-${R.id}-${i}`, size: NGr * 24, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
      const sch = createSpectralSWE(device, { bufs, nx: R.nlon, ny: R.nlat, T: R.T, dt: R.dt });
      sch.debug.loadCase({ PhiBar: swr.PhiBar, phisSpec: swr.phisSpec, phisGrid: swr.phisGrid, fGrid: swr.fGrid });
      sch.debug.loadState(state); schemes.push([sch, bufs]); return sch;
    };
    { // one forced step from the WS5 IC: solstice zonal mean, DeltaH 2000 m, tau 1 d (delta starts at 0: its diff is
      // normalised by max |zeta|, same units)
      const ic = swr.makeIC('ws5'), st = f32state(ic.state);
      const eq = buildPhiEqSpec({ T: R.T, nlat: R.nlat, nlon: R.nlon, declination: 23.44 * DEG, DeltaH: 2000 });
      const sch = mk(st);
      sch.setForcing({ enabled: true, tauRad: DAY, tauDrag: DAY, phiEqSpec: (c) => buildPhiEqSpec({ ...c, declination: 23.44 * DEG, DeltaH: 2000 }) });
      { const e = device.createCommandEncoder(); sch.debug.encodeStep(e, false); device.queue.submit([e.finish()]); }
      const { SF: SFr } = sch.debug, x = await readback(device, sch.debug.buffers.state, 3 * SFr);
      swr.setForcing({ tauRad: DAY, tauDrag: DAY, PhiEqSpec: Float64Array.from(Float32Array.from(eq)) });
      const r = swr.rk4Step(st, R.dt);
      const ez = rel(x.subarray(0, SFr), r.zeta), ep = rel(x.subarray(2 * SFr), r.phi);
      const ed = rel(x.subarray(SFr, 2 * SFr), r.delta) * maxabs(r.delta) / maxabs(r.zeta);
      check(`${R.id}: one forced step vs CPU (callback phiEqSpec at T${R.T}): zeta, Phi' rel < 1e-5, delta diff / max|zeta| < 1e-5`, sch.dispatchesPerStep === 21 && Math.max(ez, ed, ep) < 1e-5,
        `zeta ${ez.toExponential(2)} delta ${ed.toExponential(2)} Phi' ${ep.toExponential(2)}`);
      swr.setForcing(null);
    }
    { // 1 model day rest + equinox defaults
      const ic = swr.makeIC('rest', { depth: 5000 }), st = f32state(ic.state);
      const eq = buildPhiEqSpec({ T: R.T, nlat: R.nlat, nlon: R.nlon, DeltaH: FORCING_DEFAULTS.DeltaH });
      const sch = mk(st);
      sch.setForcing({ enabled: true, tauRad: FORCING_DEFAULTS.tauRad, tauDrag: FORCING_DEFAULTS.tauDrag, phiEqSpec: eq });
      swr.setForcing({ tauRad: FORCING_DEFAULTS.tauRad, tauDrag: FORCING_DEFAULTS.tauDrag, PhiEqSpec: Float64Array.from(Float32Array.from(eq)) });
      const steps = Math.round(DAY / R.dt);
      const sC = swr.run(st, R.dt, steps);
      await ticks(sch, steps);
      const { SF: SFr } = sch.debug, x = await readback(device, sch.debug.buffers.state, 3 * SFr);
      const ep = rel(x.subarray(2 * SFr), sC.phi), ez = rel(x.subarray(0, SFr), sC.zeta);
      check(`${R.id}: rest + equinox forcing, 1 day (${steps} steps) vs CPU: Phi' rel < 1e-4, zeta rel < 1e-3, Phi'_00 exactly 0`, ep < 1e-4 && ez < 1e-3 && x[2 * SFr] === 0 && x[2 * SFr + 1] === 0,
        `Phi' ${ep.toExponential(2)} zeta ${ez.toExponential(2)} Phi'_00 ${x[2 * SFr]}`);
      swr.setForcing(null);
    }
  }


  // ------------------------------------------------------------ 9. diurnal cycle (T13b)
  log('\n== 9. diurnal cycle: moving point sun (rest 1000 m, DeltaH 600 m, tau_rad 1 d, tau_drag 5 d, 24 h day, lon_s(0) = 180 E) ==');
  {
    const D24 = 24 * 3600, lon0 = Math.PI, TR = DAY, TD = 5 * DAY;
    const base = equilibriumPhiSpec(S, { mode: 'point-sun', subsolarLon: 0, DeltaH: 600, g: sw.g });
    const ic = sw.makeIC('rest', { depth: 1000 }), st = f32state(ic.state);
    const cpuFc = (extra = {}) => ({ tauRad: TR, tauDrag: TD, PhiEqSpec: Float64Array.from(Float32Array.from(base)), diurnal: { dayLength: D24, lon0 }, ...extra });
    {
      const sch = mkScheme(sw, st);
      sch.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: base, diurnal: { enabled: true, dayLength: D24, lon0 } });
      check('diurnal on: forcingEnabled, 21 dispatches/step, diurnalEnabled', sch.forcingEnabled && sch.diurnalEnabled && sch.dispatchesPerStep === 21);
      sw.setForcing(cpuFc());
      let s = st; const worst = [];
      for (let d = 1; d <= 3; d++) {
        s = sw.run(s, DT, 144);
        await ticks(sch, 144, 100); // 100 + 44 steps per encoder: the moving sun must advance per recorded step
        const g = await readState(sch);
        worst.push([rel(g.zeta, s.zeta), rel(g.delta, s.delta), rel(g.phi, s.phi)]);
      }
      const hG = await readback(device, schemes[schemes.length - 1][1][0], NG), hC = sw.heightGrid(s);
      let dh = 0, mn = Infinity, mx = -Infinity; for (let k = 0; k < NG; k++) { dh = Math.max(dh, Math.abs(hG[k] - hC[k])); mn = Math.min(mn, hC[k]); mx = Math.max(mx, hC[k]); }
      info(`T42, 3 days, 432 steps: daily max rel (zeta, delta, Phi'): ${worst.map((w) => w.map((x) => x.toExponential(1)).join(' ')).join(' | ')}; max |h_GPU - h_CPU| ${dh.toExponential(2)} m; CPU h in [${mn.toFixed(1)}, ${mx.toFixed(1)}]`);
      check('diurnal T42, 3 days: GPU vs CPU state rel diff < 1e-4 (zeta, delta, Phi\')', Math.max(...worst.flat()) < 1e-4, `max ${Math.max(...worst.flat()).toExponential(2)}`);
      const x = await readback(device, sch.debug.buffers.state, 2, 2 * SF);
      check('diurnal: Phi\'_00 exactly 0 after 3 days', x[0] === 0 && x[1] === 0);
      // the sun really moved: Phi' after 1/4 day differs from the static-sun run (sanity that the kernel rotates)
      sw.setForcing(null);
    }
    { // explicit step index (sim passes its step counter): the sun starts at step 288 (2 days) instead of 0
      const sch = mkScheme(sw, st);
      sch.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: base, diurnal: { enabled: true, dayLength: D24, lon0: 1.0 } });
      { const e = device.createCommandEncoder(); sch.tick(e, 20, 288 + 36); device.queue.submit([e.finish()]); } // 288 + 36 steps = 2.25 d
      sw.setForcing(cpuFc({ diurnal: { dayLength: D24, lon0: 1.0 } }));
      const s = sw.run({ ...st, t: (288 + 36) * DT }, DT, 20), g = await readState(sch);
      const e = Math.max(rel(g.zeta, s.zeta), rel(g.delta, s.delta), rel(g.phi, s.phi));
      check('tick(encoder, 20, step0 = 324): the sun follows the model clock given by step0 (rel vs CPU at t0 = 2.25 d < 1e-5)', e < 1e-5, `rel ${e.toExponential(2)}`);
      sw.setForcing(null);
      let threw = false; try { const en = device.createCommandEncoder(); sch.tick(en, 5000); } catch { threw = true; }
      check('more than 4096 substeps in one diurnal tick throws (ring size guard)', threw);
    }
    { // switching: diurnal enabled then disabled before the first step == the static scheme, bit for bit
      const lon = 2.0;
      const stat = rotateSpec(T, base, lon);
      const A = mkScheme(sw, st), Bt = mkScheme(sw, st), Cc = mkScheme(sw, st);
      A.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: stat });
      Bt.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: base, diurnal: { enabled: true, dayLength: D24, lon0: lon } });
      Bt.setForcing({ phiEqSpec: stat, diurnal: { enabled: false } });
      check('diurnal toggled off: back to the static dispatch (21 per step, diurnalEnabled false)', !Bt.diurnalEnabled && Bt.dispatchesPerStep === 21 && !A.diurnalEnabled);
      // a diurnal scheme with an absurdly long day is the static sun to f32 accuracy
      Cc.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: base, diurnal: { enabled: true, dayLength: 1e12, lon0: lon } });
      await ticks(A, 60, 30); await ticks(Bt, 60, 30); await ticks(Cc, 60, 30);
      const a = (await readState(A)).all, b = (await readState(Bt)).all, c = (await readState(Cc)).all;
      check('toggled off before the first step: 60 steps bit-identical to the static-forced scheme', bitsEq(a, b));
      const ec = rel(c, a); info(`infinite-day diurnal kernel vs static spectrum (f32 rotation of the base): rel ${ec.toExponential(2)}`);
      check('day length 1e12 s (static sun) through the diurnal kernel == static scheme (rel < 1e-5)', ec < 1e-5);
    }
    for (const R of RESOLUTIONS.filter((r) => r.id !== 'T42')) { // T63 / T85, 1 day (dt 400 / 300 s)
      const swr = createSWESphereCPU({ T: R.T, nlat: R.nlat, nlon: R.nlon, filter: FILTER }), NGr = R.nlat * R.nlon;
      const baseR = buildPhiEqSpec({ T: R.T, nlat: R.nlat, nlon: R.nlon, mode: 'point-sun', subsolarLon: 0, DeltaH: 600 });
      const icr = swr.makeIC('rest', { depth: 1000 }), str = f32state(icr.state);
      const bufs = [0, 1].map((i) => device.createBuffer({ label: `fc-state-d-${R.id}-${i}`, size: NGr * 24, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
      const sch = createSpectralSWE(device, { bufs, nx: R.nlon, ny: R.nlat, T: R.T, dt: R.dt });
      sch.debug.loadCase({ PhiBar: swr.PhiBar, phisSpec: swr.phisSpec, phisGrid: swr.phisGrid, fGrid: swr.fGrid }); sch.debug.loadState(str); schemes.push([sch, bufs]);
      sch.setForcing({ enabled: true, tauRad: TR, tauDrag: TD, phiEqSpec: baseR, diurnal: { enabled: true, dayLength: D24, lon0 } });
      swr.setForcing({ tauRad: TR, tauDrag: TD, PhiEqSpec: Float64Array.from(Float32Array.from(baseR)), diurnal: { dayLength: D24, lon0 } });
      const steps = Math.round(DAY / R.dt), sC = swr.run(str, R.dt, steps);
      await ticks(sch, steps, 64);
      const { SF: SFr } = sch.debug, x = await readback(device, sch.debug.buffers.state, 3 * SFr);
      const ep = rel(x.subarray(2 * SFr), sC.phi), ez = rel(x.subarray(0, SFr), sC.zeta);
      check(`${R.id}: diurnal, 1 day (${steps} steps of ${R.dt} s) vs CPU: Phi' rel < 1e-4, zeta rel < 1e-3, Phi'_00 exactly 0`, ep < 1e-4 && ez < 1e-3 && x[2 * SFr] === 0 && x[2 * SFr + 1] === 0,
        `Phi' ${ep.toExponential(2)} zeta ${ez.toExponential(2)}`);
      swr.setForcing(null);
    }
    { // stability: 3 h day, tau_rad = tau_drag = 1 h at dt 600 (20 deg of sun motion per step), 3 days
      const sch = mkScheme(sw, st);
      sch.setForcing({ enabled: true, tauRad: 3600, tauDrag: 3600, phiEqSpec: base, diurnal: { enabled: true, dayLength: 3 * 3600, lon0: 0 } });
      await ticks(sch, 432, 144);
      const g = await readState(sch);
      sw.setForcing({ tauRad: 3600, tauDrag: 3600, PhiEqSpec: Float64Array.from(Float32Array.from(base)), diurnal: { dayLength: 3 * 3600, lon0: 0 } });
      const s = sw.run(st, DT, 432); sw.setForcing(null);
      const e = rel(g.phi, s.phi);
      check('stability: 3 h day, tau_rad = tau_drag = 1 h, dt 600 s, 3 days: finite and == CPU (Phi\' rel < 1e-4)', [...g.all].every(Number.isFinite) && e < 1e-4, `rel ${e.toExponential(2)}`);
    }
  }

  // ------------------------------------------------------------ timing (informational)
  {
    const ic = sw.makeIC('ws5'), sch = mkScheme(sw, f32state(ic.state));
    const per = async () => { const t0 = performance.now(), e = device.createCommandEncoder(); for (let k = 0; k < 30; k++) sch.tick(e, 10); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); return (performance.now() - t0) / 300; };
    await per();
    const off = await per();
    sch.setForcing({ enabled: true, tauRad: 10 * DAY, tauDrag: 20 * DAY, phiEqSpec: eqSol }); await per();
    const on = await per();
    info(`timing: ${off.toFixed(3)} ms/step forcing off, ${on.toFixed(3)} ms/step forcing on (300 steps, one submission)`);
  }

  // ------------------------------------------------------------ 7. cleanup / leaks
  for (const [s, b] of schemes) { s.destroy(); b.forEach((x) => x.destroy()); }
  await device.queue.onSubmittedWorkDone();
  const leaked = [...live.values()];
  check('no leaked buffers after destroy() (incl. the lazily created sswe-forcing buffer)', leaked.length === 0, leaked.slice(0, 5).join(', '));
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
