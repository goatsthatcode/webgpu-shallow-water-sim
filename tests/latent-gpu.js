// GPU validation of the T8d latent-heating feedback (docs/SPEC-T8-tracers.md decision 4). Checks:
//   1. sphere (spectral-swe): imposed precipitation blob, lambda = 1000 m. GPU source spectrum, one
//      tendency (d Phi'/dt) and one RK4 step vs the CPU f64 reference (swe-sphere-cpu.js setPhiSource);
//      Phi'_00 exactly 0 over 1 model day; lambda = 0 with a non-zero precip buffer is bit-identical
//      to a scheme without precip (the source is fully off).
//   2. flat LF and RK4 (1 and 2 layers): imposed blob, A_eq = 0 / no relaxation: mean(h1) unchanged to
//      f32 roundoff over 400 steps, h1 rises under the blob (vs the lambda = 0 run), lambda = 0 with
//      the blob is bit-identical to no precip.
//   3. full chain through createSimulation: tracer cs_pmean output diag[3] == area-weighted mean of the
//      precipitation buffer (flat and sphere), cs_pmean gating (only flat with lambda != 0, plus the
//      refresh on enabling); sphere sim with lambda > 0: Phi'_00 stays 0.
//   4. no WebGPU validation errors.
import { createSpectralSWE } from '../src/schemes/spectral-swe.js';
import { createLaxFriedrichs } from '../src/schemes/lax-friedrichs.js';
import { createRK4 } from '../src/schemes/rk4.js';
import { createParams } from '../src/params.js';
import { createSimulation } from '../src/sim.js';
import { createSWESphereCPU } from '../src/spectral/swe-sphere-cpu.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const info = (s) => log(`      ${s}`);

const latest = {};
function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    if (d.label) latest[d.label] = b;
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
const rel = (x, ref) => { let d = 0, m = 0; for (let i = 0; i < ref.length; i++) { d = Math.max(d, Math.abs(x[i] - ref[i])); m = Math.max(m, Math.abs(ref[i])); } return d / (m || 1); };
const bitsEq = (a, b) => { const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length); for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false; return true; };

async function sphereTests(device) {
  log('== 1. sphere spectral-swe: imposed precipitation blob, GPU vs CPU ==');
  const T = 42, nlat = 64, nlon = 128, NG = nlat * nlon, DT = 600, LAMBDA = 1000, RS = 1 / 3600;
  const sw = createSWESphereCPU({ T, nlat, nlon, filter: { K: 1 / (3 * 3600), p: 4 } });
  const { phi: lat, lon } = sw.sht;
  const P = new Float64Array(NG);
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
    const c = Math.sin(lat[j]) * Math.sin(Math.PI / 9) + Math.cos(lat[j]) * Math.cos(Math.PI / 9) * Math.cos(lon[i] - Math.PI / 2);
    const d = Math.acos(Math.max(-1, Math.min(1, c)));
    P[j * nlon + i] = 0.05 * Math.exp(-((d / (Math.PI / 18)) ** 2)) + 0.002 * (1 + Math.cos(2 * lat[j]));
  }
  const Pf = Float32Array.from(P), P64 = Float64Array.from(Pf); // CPU uses the same f32-rounded P
  const mkBufs = () => [0, 1].map(() => device.createBuffer({ label: 'lt-state', size: NG * 24, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
  const precip = device.createBuffer({ label: 'lt-precip', size: NG * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(precip, 0, Pf);
  // start from the CPU-evolved WS5 day-1 state (as tests/swe-sphere-gpu.html: at t = 0 delta is
  // analytically 0, so its max-relative error after one step is an f32 cancellation artefact)
  const ic = sw.makeIC('ws5');
  const day1 = sw.run(ic.state, DT, 144);
  const f32 = (x) => Float64Array.from(Float32Array.from(x));
  const st = { zeta: f32(day1.zeta), delta: f32(day1.delta), phi: f32(day1.phi), t: 0 };
  const bufs = mkBufs();
  const sch = createSpectralSWE(device, { bufs, nx: nlon, ny: nlat, precip, precipRateScale: RS });
  const { SF, offs, buffers: B } = sch.debug;
  sch.debug.loadCase({ PhiBar: sw.PhiBar, phisSpec: sw.phisSpec, phisGrid: sw.phisGrid, fGrid: sw.fGrid });
  sch.debug.loadState(st);
  sch.setLambda(LAMBDA);
  sw.setPhiSource(P64, sw.g * LAMBDA * RS);
  check('dispatches per step with lambda != 0 = 20 + 3 source dispatches', sch.dispatchesPerStep === 23, String(sch.dispatchesPerStep));

  { const e = device.createCommandEncoder(); sch.debug.encodeStage0(e, true); device.queue.submit([e.finish()]); }
  const srcG = await readback(device, B.cas, SF, SF + 4);
  check('source spectrum (analysis of g lambda P, (0,0) dropped) vs CPU, rel < 1e-5', rel(srcG, sw.phiSource) < 1e-5, `rel ${rel(srcG, sw.phiSource).toExponential(2)}`);
  check('GPU source (0,0) coefficient exactly 0', srcG[0] === 0 && srcG[1] === 0);
  const ref = sw.tendency(st);
  const dphi = await readback(device, B.work, SF, offs.dbg + 6 * SF);
  const dphiErr = rel(dphi, ref.phi);
  check("one tendency: d Phi'/dt (incl. source) vs CPU, rel < 1e-5", dphiErr < 1e-5, `rel ${dphiErr.toExponential(2)}`);
  // the source part alone: GPU tendency minus CPU unforced tendency should be the source
  sw.setPhiSource(null); const ref0 = sw.tendency(st); sw.setPhiSource(P64, sw.g * LAMBDA * RS);
  const dsrc = Float64Array.from(dphi, (x, i) => x - ref0.phi[i]);
  info(`(GPU d Phi'/dt - CPU unforced d Phi'/dt) vs source: rel ${rel(dsrc, sw.phiSource).toExponential(2)}; |source|/|d Phi'/dt| = ${(Math.max(...sw.phiSource.map(Math.abs)) / Math.max(...ref.phi.map(Math.abs))).toExponential(2)}`);

  sch.debug.loadState(st);
  { const e = device.createCommandEncoder(); sch.debug.encodeStep(e, true); device.queue.submit([e.finish()]); }
  const s1 = await readback(device, B.state, 3 * SF);
  const r1 = sw.rk4Step(st, DT);
  const ez = rel(s1.subarray(0, SF), r1.zeta), ed = rel(s1.subarray(SF, 2 * SF), r1.delta), ep = rel(s1.subarray(2 * SF), r1.phi);
  const e1 = Math.max(ez, ed, ep);
  check('one RK4 step with source (from WS5 day 1): state vs CPU, rel < 1e-5', e1 < 1e-5, `rel zeta ${ez.toExponential(2)} delta ${ed.toExponential(2)} Phi' ${ep.toExponential(2)}`);
  // increment of Phi' due to the source alone: (forced - unforced) GPU vs CPU
  sw.setPhiSource(null); const r10 = sw.rk4Step(st, DT); sw.setPhiSource(P64, sw.g * LAMBDA * RS);
  const bufs0 = mkBufs();
  const sch0 = createSpectralSWE(device, { bufs: bufs0, nx: nlon, ny: nlat });
  sch0.debug.loadCase({ PhiBar: sw.PhiBar, phisSpec: sw.phisSpec, phisGrid: sw.phisGrid, fGrid: sw.fGrid });
  sch0.debug.loadState(st);
  { const e = device.createCommandEncoder(); sch0.debug.encodeStep(e, false); device.queue.submit([e.finish()]); }
  const s10 = await readback(device, sch0.debug.buffers.state, 3 * SF);
  const dG = Float64Array.from(s1.subarray(2 * SF), (x, i) => x - s10[2 * SF + i]);
  const dC = Float64Array.from(r1.phi, (x, i) => x - r10.phi[i]);
  info(`one-step Phi' response to the source (forced - unforced), GPU vs CPU: rel ${rel(dG, dC).toExponential(2)} (difference of two f32 states)`);

  // lambda = 0 with precip bound and non-zero: identical to a scheme without precip
  const bufsZ = mkBufs();
  const schZ = createSpectralSWE(device, { bufs: bufsZ, nx: nlon, ny: nlat, precip, precipRateScale: RS });
  schZ.debug.loadCase({ PhiBar: sw.PhiBar, phisSpec: sw.phisSpec, phisGrid: sw.phisGrid, fGrid: sw.fGrid });
  schZ.debug.loadState(st); sch0.debug.loadState(st);
  schZ.setLambda(1000); schZ.setLambda(0); // toggled back off
  { const e = device.createCommandEncoder(); for (let k = 0; k < 10; k++) { schZ.tick(e, 1); sch0.tick(e, 1); } device.queue.submit([e.finish()]); }
  const zA = await readback(device, schZ.debug.buffers.state, 3 * SF), zB = await readback(device, sch0.debug.buffers.state, 3 * SF);
  check('lambda = 0 (after toggling) with non-zero precip: 10 steps bit-identical to no precip', bitsEq(zA, zB));

  // 1 model day with the source: Phi'_00 exactly 0, mass on the grid
  sch.debug.loadState(st);
  let phi00 = 0;
  for (let d = 0; d < 6; d++) {
    const e = device.createCommandEncoder(); sch.tick(e, 24); device.queue.submit([e.finish()]);
    const s = await readback(device, B.state, 2, 2 * SF);
    phi00 = Math.max(phi00, Math.abs(s[0]), Math.abs(s[1]));
  }
  const sDay = await readback(device, B.state, 3 * SF);
  const rDay = (() => { let s = st; for (let n = 0; n < 144; n++) s = sw.rk4Step(s, DT); return s; })();
  check("GPU 144 steps (1 day) with source: Phi'_00 exactly 0", phi00 === 0, `max |Phi'_00| ${phi00}`);
  const eDay = rel(sDay.subarray(2 * SF), rDay.phi);
  check("GPU vs CPU after 1 more day with source: Phi' rel < 1e-3", eDay < 1e-3, `rel ${eDay.toExponential(2)}`);
  for (const s of [sch, sch0, schZ]) s.destroy();
  [...bufs, ...bufs0, ...bufsZ, precip].forEach((b) => b.destroy());
}

async function flatTests(device) {
  log('\n== 2. flat LF / RK4: imposed precipitation blob (A_eq = 0, no relaxation) ==');
  const nx = 256, ny = 256, n = nx * ny, N = 400, LAMBDA = 2;
  const P = new Float32Array(n);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const r2 = ((i - 64) ** 2 + (j - 160) ** 2) / (12 * 12);
    P[j * nx + i] = 0.01 * Math.exp(-r2) + 0.001;
  }
  let pm = 0; for (const x of P) pm += x; pm /= n;
  const diagData = new Float32Array([0, 0, 1, pm]);
  const precip = device.createBuffer({ label: 'lt-fprecip', size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const diag = device.createBuffer({ label: 'lt-fdiag', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(precip, 0, P); device.queue.writeBuffer(diag, 0, diagData);
  const ic = new Float32Array(6 * n);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) ic[j * nx + i] = Math.exp(-(((i - 128) ** 2 + (j - 128) ** 2) / (25.6 ** 2)));
  const blobK = 160 * nx + 64;

  async function run(factory, layerMode, lambda, withPrecip) {
    const bufs = [0, 1].map(() => device.createBuffer({ label: 'lt-fstate', size: n * 24, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    device.queue.writeBuffer(bufs[0], 0, ic); device.queue.writeBuffer(bufs[1], 0, new Float32Array(6 * n));
    const params = createParams(device, nx, ny, 0.4);
    params.set({ f: 0.05, H: 0.25, H2: 0.25, g_prime: 0.02, nu4: 0.01, A_eq: 0, tau: 0, beta: 0.002, layerMode, lambda });
    params.upload();
    const sch = factory(device, { bufs, paramsBuf: params.buf, nx, ny, ...(withPrecip ? { precip, diag } : {}) });
    for (let s = 0; s < N; s += 50) { const e = device.createCommandEncoder(); sch.tick(e, 50); device.queue.submit([e.finish()]); }
    const st = await readback(device, bufs[sch.readBuf], 6 * n);
    sch.destroy(); params.destroy(); bufs.forEach((b) => b.destroy());
    return st;
  }
  const mean = (a) => { let s = 0; for (let k = 0; k < n; k++) s += a[k]; return s / n; };
  let m0 = 0; for (let k = 0; k < n; k++) m0 += ic[k]; m0 /= n;
  for (const [name, fac] of [['LF', createLaxFriedrichs], ['RK4', createRK4]]) for (const layerMode of [0, 1]) {
    const tag = `${name} ${layerMode ? '2-layer' : '1-layer'}`;
    const a = await run(fac, layerMode, LAMBDA, true);
    const z = await run(fac, layerMode, 0, false);
    const zp = await run(fac, layerMode, 0, true);
    const dmA = mean(a) - m0, dm0 = mean(z) - m0;
    const injected = N * 0.4 * LAMBDA * (0.011 - pm); // what the blob centre would gain without dynamics
    check(`${tag}: lambda=${LAMBDA}: mean(h1) unchanged over ${N} steps (f32 roundoff)`, Math.abs(dmA) < 1e-6,
      `d mean ${dmA.toExponential(2)} (lambda 0: ${dm0.toExponential(2)}; local source integral at centre ${injected.toFixed(3)}, mean h1 ${m0.toExponential(3)})`);
    const dh = a[blobK] - z[blobK];
    let mx = 0; for (let k = 0; k < n; k++) mx = Math.max(mx, Math.abs(a[k] - z[k]));
    check(`${tag}: h1 rises under the blob (vs lambda 0)`, dh > 0 && dh >= 0.5 * mx, `dh1(centre) ${dh.toFixed(4)}, max |dh1| ${mx.toFixed(4)}`);
    check(`${tag}: lambda = 0 with precip bound == no precip (bit-identical)`, bitsEq(zp, z));
    let finite = true; for (const v of a) if (!Number.isFinite(v)) { finite = false; break; }
    check(`${tag}: finite`, finite);
  }
  precip.destroy(); diag.destroy();
}

async function chainTests(device) {
  log('\n== 3. full chain via createSimulation (tracer -> precip, cs_pmean -> diag[3] -> scheme) ==');
  for (const geo of ['flat', 'sphere']) {
    const sim = createSimulation(device, 'bgra8unorm', undefined, geo);
    if (geo === 'sphere') sim.setTestCase('ws5');
    sim.setKEvap(0.05); sim.setQSat(1); sim.setKPrec(2);
    check(`${geo}: lambda 0 -> tracer mean(P) pass off`, sim.tracer.meanNeeded === false);
    sim.setLambda(geo === 'flat' ? 2 : 1000);
    // flat schemes read diag[3], so it turns on with lambda; the sphere drops l = 0 instead (stays off),
    // forced on here only to verify the Gaussian-weighted reduction
    check(`${geo}: lambda != 0 -> tracer mean(P) pass ${geo === 'flat' ? 'on' : 'off'}`, sim.tracer.meanNeeded === (geo === 'flat'));
    if (geo === 'sphere') sim.tracer.setMeanNeeded(true);
    sim.reset();
    const steps = geo === 'flat' ? 2000 : 432; // flat: rain starts ~step 1000 at k_evap 0.05; sphere 3 days
    for (let s = 0; s < steps; s += 20) { const e = device.createCommandEncoder(); sim.tick(e, 20); device.queue.submit([e.finish()]); }
    const n = sim.nx * sim.ny;
    const p = await readback(device, sim.tracer.precip, n), dg = await readback(device, sim.tracer.diag, 4);
    const rows = sim.geometry.tracer.rowInfo;
    let a = 0, w = 0, mx = 0; for (let k = 0; k < n; k++) { const wk = rows[2 * Math.floor(k / sim.nx)]; a += wk * p[k]; w += wk; mx = Math.max(mx, p[k]); }
    const ref = a / w;
    check(`${geo}: diag[3] (cs_pmean) == area-weighted mean precip, rel < 1e-5`, ref > 0 && Math.abs(dg[3] - ref) / ref < 1e-5, `GPU ${dg[3].toPrecision(7)} CPU ${ref.toPrecision(7)} (max P ${mx.toPrecision(3)}, steps ${steps})`);
    const st = await readback(device, latest['state-0'], 6 * n);
    let bad = 0, umax = 0; for (let k = 0; k < 6 * n; k++) if (!Number.isFinite(st[k])) bad++;
    for (let k = n; k < 3 * n; k++) umax = Math.max(umax, Math.abs(st[k]));
    check(`${geo}: state finite with lambda ${sim.lambda}`, bad === 0, `max |u1|,|v1| ${umax.toPrecision(3)}`);
    if (geo === 'sphere') {
      const s = await readback(device, latest['sswe-state'], 2, 2 * 946 * 2);
      check(`sphere sim with lambda ${sim.lambda}: Phi'_00 exactly 0 after ${steps} steps`, s[0] === 0 && s[1] === 0, `(${s[0]}, ${s[1]})`);
    }
    if (geo === 'flat') { // turning the pass off and on again refreshes diag[3] before the next step
      sim.setLambda(0);
      for (let s = 0; s < 40; s += 20) { const e = device.createCommandEncoder(); sim.tick(e, 20); device.queue.submit([e.finish()]); }
      const stale = (await readback(device, sim.tracer.diag, 4))[3];
      sim.setLambda(2);
      const fresh = (await readback(device, sim.tracer.diag, 4))[3], pp = await readback(device, sim.tracer.precip, n);
      let m = 0; for (const x of pp) m += x; m /= n;
      check('flat: enabling lambda refreshes diag[3] immediately', Math.abs(fresh - m) / m < 1e-5, `refreshed ${fresh.toPrecision(7)} vs mean ${m.toPrecision(7)} (stale ${stale.toPrecision(7)})`);
    }
    sim.setGeometry('flat'); // tears down the sphere resources
    check(`${geo}: lambda reset to 0 on geometry switch`, sim.lambda === 0);
  }
}

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  await sphereTests(device);
  await flatTests(device);
  await chainTests(device);
  await device.queue.onSubmittedWorkDone();
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
