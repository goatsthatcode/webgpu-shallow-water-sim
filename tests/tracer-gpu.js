// GPU validation of the T8a/T8b tracer (src/shaders/tracer.wgsl, tracer-sphere.wgsl, tracer-post.wgsl)
// against the float64 reference src/tracer-sl-cpu.js + src/tracer-physics.js. Uses the production path (geometry objects,
// createSweState, createParams, createTracer, createSimulation). Checks:
//   1. one step, flat: random smooth velocity (Courant up to ~1.5) + sources, GPU vs CPU;
//   2. one step, sphere, dt = 600 s and dt = 7200 s (trajectories that cross the poles in one step);
//   3. Williamson case 1 on the GPU (alpha = 0, pi/4, pi/2, 1728 steps) vs the CPU f64 numbers;
//   4. flat translation on the GPU (same test as tests/tracer.test.mjs);
//   4b. (T8b) Williamson 1 with the global mass fixer on, mass drift before/after (off: row above);
//   4c. (T8b) quiescent moisture budget sum(E) - sum(P) = d sum(q), precipitation-rate buffer and the
//       reduction diagnostics vs the CPU reference, q >= 0;
//   5. sim.tick chunking independence on the sphere (30x1 vs 1x30 substeps, bit-identical);
//   6. timing (informational) and no WebGPU validation errors.
//   7. (T18) the T63 / T85 sphere grids (96x256, 128x256) at their dt (400 / 300 s): one step GPU vs CPU (also dt = 7200 s),
//      Williamson 1 (alpha = pi/4) without / with the global mass fixer (mass drift, extrema, error vs T42), quiescent
//      moisture budget with the fixer.
import { geometries } from '../src/geometries/index.js';
import { RESOLUTIONS } from '../src/geometries/sphere.js';
import { createParams } from '../src/params.js';
import { createTracer } from '../src/tracer-state.js';
import { createSimulation } from '../src/sim.js';
import { flatStep, sphereGrid, sphereStep } from '../src/tracer-sl-cpu.js';
import { flatRows, sphereRows, coupledTproxy } from '../src/tracer-physics.js';
import { williamson1, sphereNorms, flatTranslation, flatNorms, fmtNorms, FLAT_T, EARTH_A, W1 } from './tracer-cases.js';
import { fnv1a } from './flat-cases.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };

// CPU f64 reference numbers from `node tests/tracer.test.mjs` (T8a), for the GPU comparison.
const W1_CPU = {
  0:   { l1: 3.626e-1, l2: 2.974e-1, linf: 3.584e-1, max: 633.206, mass: 1.46e-2 },
  0.25: { l1: 3.477e-1, l2: 2.575e-1, linf: 2.845e-1, max: 709.236, mass: 6.69e-2 },
  0.5: { l1: 3.675e-1, l2: 2.936e-1, linf: 3.465e-1, max: 648.266, mass: 4.99e-2 },
};

function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
}
async function readback(device, buf, bytes) {
  const stage = device.createBuffer({ label: 'rb', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap(); stage.destroy();
  return o;
}

// Standalone tracer on a geometry: state buffer with given u, v (blocks 1, 2), params with dt.
function makeRig(device, geoId, { dt, sources, resolution }) {
  const geometry = geometries[geoId](device, resolution ? { resolution } : undefined);
  const { nx, ny } = geometry;
  const swe = geometry.createState();
  const params = createParams(device, nx, ny, dt ?? geometry.dt);
  params.upload();
  const tracer = createTracer(device, geometry, swe, params, sources);
  return {
    geometry, nx, ny, swe, params, tracer,
    setVel(u, v) {
      const n = nx * ny;
      device.queue.writeBuffer(swe.bufs[0], n * 4, Float32Array.from(u));
      device.queue.writeBuffer(swe.bufs[0], 2 * n * 4, Float32Array.from(v));
    },
    setQ(q) { tracer.reset(); device.queue.writeBuffer(tracer.bufs[0], 0, Float32Array.from(q)); },
    run(steps, perEnc = 200) {
      for (let s = 0; s < steps; s += perEnc) {
        const enc = device.createCommandEncoder();
        for (let k = 0; k < Math.min(perEnc, steps - s); k++) tracer.tick(enc, 0);
        device.queue.submit([enc.finish()]);
      }
    },
    async q() { return readback(device, tracer.bufs[tracer.cur], nx * ny * 4); },
    destroy() { tracer.destroy(); swe.destroy(); params.destroy(); geometry.destroy(); },
  };
}

// Deterministic pseudo-random smooth field on a (ny x nx) grid: a few low Fourier modes.
function smoothField(nx, ny, seed, nmodes = 6) {
  let s = seed;
  const rnd = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
  const modes = Array.from({ length: nmodes }, () => [1 + Math.floor(rnd() * 5), 1 + Math.floor(rnd() * 4), rnd() * 6.283, rnd() * 2 - 1]);
  const f = new Float64Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    let v = 0;
    for (const [kx, ky, ph, a] of modes) v += a * Math.cos(2 * Math.PI * (kx * i / nx + ky * j / ny) + ph);
    f[j * nx + i] = v;
  }
  return f;
}

// GPU vs CPU diff, robust to the rare limiter branch flips: max over all cells and the count of
// cells above a threshold (a departure point within f32 roundoff of a cell edge can pick a different
// corner set, which legitimately changes the clamp).
function diffStats(g, c, scale) {
  let mx = 0, big = 0; const d = [];
  for (let k = 0; k < g.length; k++) { const e = Math.abs(g[k] - c[k]) / scale; d.push(e); mx = Math.max(mx, e); if (e > 1e-4) big++; }
  d.sort((a, b) => a - b);
  return { mx, big, p999: d[Math.floor(0.999 * (d.length - 1))] };
}

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  const info = adapter.info ?? {};
  log(`adapter: ${[info.vendor, info.architecture, info.description].filter(Boolean).join(' / ')}`);
  const SRC = { k_evap: 0.01, k_prec: 2, q_sat: 0.5 };

  // 1. flat one step
  {
    const R = makeRig(device, 'flat', { sources: SRC });
    const { nx, ny } = R, n = nx * ny;
    const u = Float32Array.from(smoothField(nx, ny, 11), (x) => 1.2 * x), v = Float32Array.from(smoothField(nx, ny, 23), (x) => 1.2 * x);
    const q = Float32Array.from(smoothField(nx, ny, 37, 10), (x, k) => Math.max(0, 0.3 + 0.2 * x + 0.05 * Math.sin(k * 0.37)));
    let cmax = 0; for (let k = 0; k < n; k++) cmax = Math.max(cmax, (Math.abs(u[k]) + Math.abs(v[k])) * 0.4);
    R.setVel(u, v); R.setQ(q); R.run(1);
    const g = await R.q();
    const c = flatStep(Float64Array.from(q), Float64Array.from(u), Float64Array.from(v), { nx, ny, dt: 0.4, sources: SRC, fixer: true });
    const st = diffStats(g, c, 1);
    check('flat one step GPU vs CPU (max |diff|, q ~ 0.5)', st.mx < 1e-4 || (st.p999 < 1e-6 && st.big < 20),
      `max ${st.mx.toExponential(2)}, p99.9 ${st.p999.toExponential(2)}, cells > 1e-4: ${st.big}; max (|u|+|v|) dt = ${cmax.toFixed(2)}`);
    R.destroy();
  }

  // 2. sphere one step (dt = 600 and dt = 7200 s), tilted solid-body rotation + smooth perturbation
  const G = sphereGrid(64, 128);
  for (const dt of [600, 7200]) {
    const R = makeRig(device, 'sphere', { dt, sources: { k_evap: 0.01, k_prec: 2, q_sat: 0.5 } });
    const { nx, ny } = R, n = nx * ny;
    const w = williamson1(G, Math.PI / 2);
    const pu = smoothField(nx, ny, 5), pv = smoothField(nx, ny, 9);
    const u = Float32Array.from(w.u, (x, k) => 2 * x + 10 * pu[k]), v = Float32Array.from(w.v, (x, k) => 2 * x + 10 * pv[k]);
    const q = Float32Array.from(smoothField(nx, ny, 77, 10), (x, k) => Math.max(0, 0.3 + 0.2 * x + 0.3 * Math.max(0, G.phi[Math.floor(k / nx)] - 1.2)));
    R.setVel(u, v); R.setQ(q); R.run(1);
    const g = await R.q();
    const c = sphereStep(G, Float64Array.from(q), Float64Array.from(u), Float64Array.from(v),
      { dt, a: EARTH_A, fixer: true, sources: { k_evap: 0.01, k_prec: 2, q_sat: 0.5, rateScale: 1 / 3600 } });
    const st = diffStats(g, c, 1);
    let umax = 0; for (let k = 0; k < n; k++) umax = Math.max(umax, Math.hypot(u[k], v[k]));
    check(`sphere one step GPU vs CPU, dt = ${dt} s (max |diff|, q ~ 0.5)`, st.mx < 1e-4 || (st.p999 < 1e-6 && st.big < 20),
      `max ${st.mx.toExponential(2)}, p99.9 ${st.p999.toExponential(2)}, cells > 1e-4: ${st.big}; max |V| ${umax.toFixed(1)} m/s, max displacement ${(umax * dt / 1000).toFixed(0)} km`);
    R.destroy();
  }

  // 2b. (T13c) sphere one step with the temperature-coupled q_sat: Tproxy per cell from the height field (block 0)
  {
    const SRCC = { k_evap: 0.05, k_prec: 2, q_sat: 0.5 };
    const R = makeRig(device, 'sphere', { dt: 600, sources: SRCC });
    const { nx, ny } = R, n = nx * ny, DeltaH = 3000, hMean = 5000;
    const pu = smoothField(nx, ny, 5), pv = smoothField(nx, ny, 9);
    const u = Float32Array.from(pu, (x) => 8 * x), v = Float32Array.from(pv, (x) => 8 * x);
    // h: warm equatorial belt (+-1500 m) plus a non-zonal smooth part; exceeds the +-1.5 clamp range at the poles
    const hf = smoothField(nx, ny, 101, 6);
    const h = Float32Array.from(hf, (x, k) => hMean + 1500 * Math.cos(2 * G.phi[Math.floor(k / nx)]) + 400 * x - 2500 * Math.max(0, Math.abs(G.phi[Math.floor(k / nx)]) - 1.4));
    const q = Float32Array.from(smoothField(nx, ny, 77, 10), (x) => Math.max(0, 0.15 + 0.1 * x));
    R.params.set({ h_ref: hMean }); R.params.upload();
    R.setVel(u, v); device.queue.writeBuffer(R.swe.bufs[0], 0, h);
    const Tcell = Float64Array.from(h, (x) => coupledTproxy(x, hMean, DeltaH));
    const srcCpu = { ...SRCC, rateScale: 1 / 3600 };
    const cpu = (T) => sphereStep(G, Float64Array.from(q), Float64Array.from(u), Float64Array.from(v), { dt: 600, a: EARTH_A, fixer: true, sources: srcCpu, Tcell: T });
    // coupling off: GPU == CPU with the static row profile; on: == CPU with Tcell
    R.setQ(q); R.run(1); const goff = await R.q();
    R.tracer.setCoupling({ on: true, DeltaH }); R.setQ(q); R.run(1); const gon = await R.q();
    const coff = cpu(null), con = cpu(Tcell);
    const so = diffStats(goff, coff, 0.5), sn = diffStats(gon, con, 0.5);
    let dmax = 0; for (let k = 0; k < n; k++) dmax = Math.max(dmax, Math.abs(gon[k] - goff[k]));
    let clamped = 0; for (const t of Tcell) if (Math.abs(t) >= 1.5) clamped++;
    check('sphere one step, coupling off: GPU vs CPU static profile', so.mx < 1e-4 || (so.p999 < 1e-6 && so.big < 20), `max ${so.mx.toExponential(2)}`);
    check('sphere one step, coupling ON: GPU vs CPU per-cell Tproxy (cs_apply_coupled)', sn.mx < 1e-4 || (sn.p999 < 1e-6 && sn.big < 20),
      `max ${sn.mx.toExponential(2)}, p99.9 ${sn.p999.toExponential(2)}, cells > 1e-4: ${sn.big}; clamped cells ${clamped}; coupled-vs-static differ by up to ${dmax.toExponential(2)}`);
    check('coupled step differs from the static one (coupling is actually used)', dmax > 1e-3);
    R.tracer.setCoupling({ on: false }); R.setQ(q); R.run(1); const goff2 = await R.q();
    check('coupling switched off again: bit-identical to the never-coupled step', goff2.every((x, k) => Object.is(x, goff[k])));
    R.destroy();
  }

  // 3. Williamson 1 on the GPU
  for (const ap of [0, 0.25, 0.5]) {
    const R = makeRig(device, 'sphere', { dt: W1.dt, sources: { k_evap: 0, k_prec: 0, q_sat: 1, fixer: false } });
    const c = williamson1(G, ap * Math.PI);
    R.setVel(c.u, c.v); R.setQ(c.q);
    const t0 = performance.now();
    R.run(c.steps);
    const g = await R.q();
    const ms = performance.now() - t0;
    const r = sphereNorms(G, Float64Array.from(g), Float64Array.from(Float32Array.from(c.q)));
    const ref = W1_CPU[ap];
    log(`INFO W1 alpha=${ap}pi GPU f32, ${c.steps} steps: ${fmtNorms(r)} (${ms.toFixed(0)} ms incl. readback)`);
    check(`W1 alpha=${ap}pi: no new extrema (min >= 0, max <= 1000)`, r.min >= 0 && r.max <= 1000);
    check(`W1 alpha=${ap}pi: GPU norms match CPU f64 (|dl2| < 2e-3, |dmax| < 1 m, |dmass| < 2e-3)`,
      Math.abs(r.l2 - ref.l2) < 2e-3 && Math.abs(r.max - ref.max) < 1 && Math.abs(r.mass - ref.mass) < 2e-3,
      `CPU l2 ${ref.l2} max ${ref.max} mass ${ref.mass}`);
    R.destroy();
  }

  // 4. flat translation on the GPU (sources off)
  for (const [u0, v0, steps] of [[0.5, 0.25, 2560], [3.25, 1.625, 394]]) {
    const R = makeRig(device, 'flat', { sources: { k_evap: 0, k_prec: 0, q_sat: 1, fixer: false } });
    const { nx, ny } = R;
    const ic = flatTranslation(FLAT_T, u0, v0);
    R.setVel(ic.u, ic.v); R.setQ(ic.q); R.run(steps);
    const g = await R.q();
    const sx = u0 * 0.4 * steps, sy = v0 * 0.4 * steps;
    const qT = new Float64Array(nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const dx = ((i - nx / 2 - sx) % nx + 1.5 * nx) % nx - nx / 2, dy = ((j - ny / 2 - sy) % ny + 1.5 * ny) % ny - ny / 2;
      qT[j * nx + i] = Math.exp(-(dx * dx + dy * dy) / (2 * FLAT_T.sigma ** 2));
    }
    const r = flatNorms(Float64Array.from(g), qT);
    log(`INFO flat translation GPU, u=(${u0},${v0}), ${steps} steps: ${fmtNorms(r)}`);
    check(`flat translation u=(${u0},${v0}): no new extrema, l2 < 0.25`, r.min >= 0 && r.max <= 1 && r.l2 < 0.25);
    R.destroy();
  }

  // 4b. Williamson 1 with the global mass fixer on (GPU f32 vs CPU f64 numbers from tests/tracer.test.mjs)
  const W1_FIX = { 0: { l2: 3.026e-1, max: 624.073 }, 0.25: { l2: 2.856e-1, max: 664.733 }, 0.5: { l2: 3.119e-1, max: 617.434 } };
  for (const ap of [0, 0.25, 0.5]) {
    const R = makeRig(device, 'sphere', { dt: W1.dt, sources: { k_evap: 0, k_prec: 0, q_sat: 1, fixer: true } });
    const c = williamson1(G, ap * Math.PI);
    R.setVel(c.u, c.v); R.setQ(c.q); R.run(c.steps);
    const g = await R.q();
    const r = sphereNorms(G, Float64Array.from(g), Float64Array.from(Float32Array.from(c.q)));
    const ref = W1_FIX[ap];
    log(`INFO W1 alpha=${ap}pi GPU f32 + mass fixer: ${fmtNorms(r)}  (fixer off: mass drift ${W1_CPU[ap].mass.toExponential(2)})`);
    check(`W1 alpha=${ap}pi + fixer: |mass drift| < 1e-3, q >= 0, max <= 1000`, Math.abs(r.mass) < 1e-3 && r.min >= 0 && r.max <= 1000);
    check(`W1 alpha=${ap}pi + fixer: GPU matches CPU f64 (|dl2| < 2e-3, |dmax| < 1 m)`, Math.abs(r.l2 - ref.l2) < 2e-3 && Math.abs(r.max - ref.max) < 1);
    R.destroy();
  }

  // 4c. T8b physics on the GPU: quiescent flow (u = v = 0), several steps, both geometries.
  //     CPU f64 reference steps from the same f32 initial q; compares q, the precipitation-rate buffer,
  //     the reduction diagnostics, the budget sum(E dt) - sum(P dt) == d sum(q), and q >= 0.
  for (const geo of ['flat', 'sphere']) {
    const sphere = geo === 'sphere';
    const dt = sphere ? 600 : 0.4;
    const src = { k_evap: sphere ? 0.2 : 0.5, k_prec: sphere ? 1 : 1.5, q_sat: 1 };
    const R = makeRig(device, geo, { dt, sources: { ...src, fixer: true } });
    const { nx, ny } = R, n = nx * ny;
    const rows = sphere ? sphereRows(G) : flatRows(ny);
    const q0 = Float32Array.from({ length: n }, (_, k) => 2.5 * Math.abs(Math.sin(k * 0.7311)) ** 2);
    const zero = new Float32Array(n);
    R.setVel(zero, zero); R.setQ(q0);
    const cpuSrc = sphere ? { ...src, rateScale: 1 / 3600 } : src;
    let qc = Float64Array.from(q0), maxDq = 0, maxDp = 0, maxBudget = 0, minQ = Infinity;
    const wsum = (f) => { let t = 0; for (let k = 0; k < n; k++) t += rows.w[Math.floor(k / nx)] * f[k]; return t; };
    let prevTot = wsum(q0);
    for (let step = 0; step < 30; step++) {
      R.run(1);
      const diag = {};
      qc = sphere ? sphereStep(G, qc, new Float64Array(n), new Float64Array(n), { dt, a: EARTH_A, sources: cpuSrc, fixer: true, diag })
                  : flatStep(qc, new Float64Array(n), new Float64Array(n), { nx, ny, dt, sources: cpuSrc, fixer: true, diag });
      const g = await R.q();
      const p = await readback(device, R.tracer.precip, n * 4);
      const dg = await readback(device, R.tracer.diag, 16);
      for (let k = 0; k < n; k++) { maxDq = Math.max(maxDq, Math.abs(g[k] - qc[k])); maxDp = Math.max(maxDp, Math.abs(p[k] - diag.precip[k])); minQ = Math.min(minQ, g[k]); }
      let E = 0, P = 0;
      for (let k = 0; k < n; k++) { const w = rows.w[Math.floor(k / nx)]; E += w * diag.evap[k]; P += w * p[k] * dt * (sphere ? 1 / 3600 : 1); }
      const tot = wsum(g);
      maxBudget = Math.max(maxBudget, Math.abs((tot - prevTot) - (E - P)) / tot);
      prevTot = tot;
      if (step === 29) {
        check(`${geo} quiescent: GPU reduction diag [pre, post, scale] matches CPU (rel 1e-5)`,
          Math.abs(dg[0] - diag.pre) / diag.pre < 1e-5 && Math.abs(dg[1] - diag.post) / diag.post < 1e-5 && Math.abs(dg[2] - 1) < 1e-5,
          `GPU ${[...dg].slice(0, 3).map((x) => x.toPrecision(7))} CPU ${[diag.pre, diag.post, diag.scale].map((x) => x.toPrecision(7))}`);
      }
    }
    check(`${geo} quiescent: q and precipitation-rate buffer match CPU f64 over 30 steps (max |dq| < 1e-5, |dP| < 1e-4)`, maxDq < 1e-5 && maxDp < 1e-4, `max |dq| ${maxDq.toExponential(2)}, |dP| ${maxDp.toExponential(2)}`);
    check(`${geo} quiescent: q >= 0`, minQ >= 0, `min q ${minQ}`);
    check(`${geo} quiescent: budget sum(E dt) - sum(P dt) == d sum(q) (GPU f32, rel 2e-5 of total)`, maxBudget < 2e-5, `max ${maxBudget.toExponential(2)}`);
    R.destroy();
  }

  // 5. chunking independence on the sphere (moisture on), WS5
  {
    const runSim = async (chunk) => {
      const captured = {};
      const orig = device.createBuffer;
      device.createBuffer = (d) => { const b = orig(d); if (d.label) captured[d.label] = b; return b; };
      const sim = createSimulation(device, 'bgra8unorm', undefined, 'sphere');
      device.createBuffer = orig;
      sim.setKEvap(0.01); sim.setKPrec(2); sim.setQSat(0.3);
      sim.setTestCase('ws5');
      for (let s = 0; s < 120; s += chunk) { const e = device.createCommandEncoder(); sim.tick(e, chunk); device.queue.submit([e.finish()]); }
      await device.queue.onSubmittedWorkDone();
      const n = sim.nx * sim.ny;
      const st = await readback(device, captured['state-0'], n * 6 * 4);
      const tr = await readback(device, captured[`tracer-0`], n * 4); // 120 steps: even -> buffer 0
      let qmax = 0, qmin = Infinity; for (const x of tr) { qmax = Math.max(qmax, x); qmin = Math.min(qmin, x); }
      sim.setGeometry('flat'); // tears the sphere resources down
      return { st: fnv1a(st), tr: fnv1a(tr), qmax, qmin, gain: sim.gain };
    };
    const a = await runSim(1), b = await runSim(30);
    check('sphere: sim.tick 120x1 == 4x30 substeps (state + tracer bit-identical)', a.st === b.st && a.tr === b.tr,
      `state ${a.st}/${b.st} tracer ${a.tr}/${b.tr}; q in [${a.qmin.toFixed(4)}, ${a.qmax.toFixed(4)}] after 120 steps (q_sat 0.3)`);
    check('sphere tracer with sources: finite, q >= 0, evaporation active', a.qmin >= 0 && a.qmax > 0 && Number.isFinite(a.qmax));
  }

  // 6. timing (informational)
  {
    const tick = async (R, n) => {
      R.run(20); await device.queue.onSubmittedWorkDone();
      const t0 = performance.now(); R.run(n, n); await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / n * 1000;
    };
    const F = makeRig(device, 'flat', { sources: SRC });
    F.setVel(new Float32Array(F.nx * F.ny).fill(0.5), new Float32Array(F.nx * F.ny).fill(0.3));
    log(`INFO flat tracer step (256x256), throughput over 2000 steps: ${(await tick(F, 2000)).toFixed(1)} us/step`);
    F.destroy();
    const S = makeRig(device, 'sphere', { sources: SRC });
    const c = williamson1(G, Math.PI / 4); S.setVel(c.u, c.v);
    log(`INFO sphere tracer step (T42 64x128), throughput over 2000 steps: ${(await tick(S, 2000)).toFixed(1)} us/step`);
    S.destroy();

    const target = device.createTexture({ size: [700, 350], format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const view = target.createView();
    async function frameTime(sim, n, sub) {
      for (let k = 0; k < 20; k++) { const e = device.createCommandEncoder(); sim.tick(e, sub); sim.render(e, view); device.queue.submit([e.finish()]); }
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let k = 0; k < n; k++) { const e = device.createCommandEncoder(); sim.tick(e, sub); sim.render(e, view); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); }
      return (performance.now() - t0) / n;
    }
    const sim = createSimulation(device, 'bgra8unorm', undefined, 'sphere');
    sim.setMode(6);
    log(`INFO sphere frame with tracer (2 steps + render, submit->done): ${(await frameTime(sim, 200, 2)).toFixed(2)} ms; 30 steps: ${(await frameTime(sim, 100, 30)).toFixed(2)} ms`);
    sim.setGeometry('flat'); sim.setMode(6);
    log(`INFO flat frame with tracer (2 steps + render, submit->done): ${(await frameTime(sim, 100, 2)).toFixed(2)} ms; 30 steps: ${(await frameTime(sim, 50, 30)).toFixed(2)} ms`);
    target.destroy();
  }

  // 7. (T18) other sphere resolutions
  for (const R of RESOLUTIONS.filter((r) => r.id !== 'T42')) {
    const GR = sphereGrid(R.nlat, R.nlon), n = R.nlat * R.nlon;
    log(`-- 7. ${R.id} (${R.nlat}x${R.nlon}, dt ${R.dt} s) --`);
    for (const dt of [R.dt, 7200]) {
      const S = makeRig(device, 'sphere', { dt, resolution: R.id, sources: { k_evap: 0.01, k_prec: 2, q_sat: 0.5 } });
      const w = williamson1(GR, Math.PI / 2), pu = smoothField(S.nx, S.ny, 5), pv = smoothField(S.nx, S.ny, 9);
      const u = Float32Array.from(w.u, (x, k) => 2 * x + 10 * pu[k]), v = Float32Array.from(w.v, (x, k) => 2 * x + 10 * pv[k]);
      const q = Float32Array.from(smoothField(S.nx, S.ny, 77, 10), (x, k) => Math.max(0, 0.3 + 0.2 * x + 0.3 * Math.max(0, GR.phi[Math.floor(k / S.nx)] - 1.2)));
      S.setVel(u, v); S.setQ(q); S.run(1);
      const g = await S.q();
      const c = sphereStep(GR, Float64Array.from(q), Float64Array.from(u), Float64Array.from(v), { dt, a: EARTH_A, fixer: true, sources: { k_evap: 0.01, k_prec: 2, q_sat: 0.5, rateScale: 1 / 3600 } });
      const st = diffStats(g, c, 1);
      check(`${R.id} sphere one step GPU vs CPU, dt = ${dt} s`, S.nx === R.nlon && S.ny === R.nlat && (st.mx < 1e-4 || (st.p999 < 1e-6 && st.big < 20)), `max ${st.mx.toExponential(2)}, p99.9 ${st.p999.toExponential(2)}, cells > 1e-4: ${st.big}`);
      S.destroy();
    }
    for (const fixer of [false, true]) {
      const S = makeRig(device, 'sphere', { dt: R.dt, resolution: R.id, sources: { k_evap: 0, k_prec: 0, q_sat: 1, fixer } });
      const c = williamson1(GR, Math.PI / 4), steps = Math.round(W1.days * 86400 / R.dt);
      S.setVel(c.u, c.v); S.setQ(c.q); S.run(steps);
      const r = sphereNorms(GR, Float64Array.from(await S.q()), Float64Array.from(Float32Array.from(c.q)));
      log(`INFO ${R.id} W1 alpha=0.25pi GPU f32, ${steps} steps, fixer ${fixer ? 'on' : 'off'}: ${fmtNorms(r)}  (T42: l2 ${(fixer ? 2.856e-1 : W1_CPU[0.25].l2).toFixed(3)}, mass ${fixer ? '< 1e-3' : W1_CPU[0.25].mass.toExponential(2)})`);
      check(`${R.id} W1 alpha=0.25pi fixer ${fixer ? 'on' : 'off'}: no new extrema, l2 below the T42 value${fixer ? ', |mass drift| < 1e-4 (f32 sums)' : ''}`,
        r.min >= 0 && r.max <= 1000 && r.l2 < (fixer ? 2.856e-1 : W1_CPU[0.25].l2) && (!fixer || Math.abs(r.mass) < 1e-4), `mass drift ${r.mass.toExponential(2)}`);
      S.destroy();
    }
    { // quiescent budget with sources + fixer (GPU f32 vs CPU f64), 20 steps
      const src = { k_evap: 0.2, k_prec: 1, q_sat: 1 };
      const S = makeRig(device, 'sphere', { dt: R.dt, resolution: R.id, sources: { ...src, fixer: true } });
      const rows = sphereRows(GR), zero = new Float32Array(n);
      const q0 = Float32Array.from({ length: n }, (_, k) => 2.5 * Math.abs(Math.sin(k * 0.7311)) ** 2);
      S.setVel(zero, zero); S.setQ(q0);
      let qc = Float64Array.from(q0), maxDq = 0, maxBudget = 0, minQ = Infinity;
      const wsum = (f) => { let t = 0; for (let k = 0; k < n; k++) t += rows.w[Math.floor(k / R.nlon)] * f[k]; return t; };
      let prevTot = wsum(q0);
      for (let step = 0; step < 20; step++) {
        S.run(1);
        const diag = {};
        qc = sphereStep(GR, qc, new Float64Array(n), new Float64Array(n), { dt: R.dt, a: EARTH_A, sources: { ...src, rateScale: 1 / 3600 }, fixer: true, diag });
        const g = await S.q(), p = await readback(device, S.tracer.precip, n * 4);
        let E = 0, P = 0;
        for (let k = 0; k < n; k++) { const ww = rows.w[Math.floor(k / R.nlon)]; E += ww * diag.evap[k]; P += ww * p[k] * R.dt / 3600; maxDq = Math.max(maxDq, Math.abs(g[k] - qc[k])); minQ = Math.min(minQ, g[k]); }
        const tot = wsum(g); maxBudget = Math.max(maxBudget, Math.abs((tot - prevTot) - (E - P)) / tot); prevTot = tot;
      }
      check(`${R.id} quiescent 20 steps: q matches CPU f64 (< 1e-5), q >= 0, budget sum(E dt) - sum(P dt) == d sum(q) (rel 2e-5)`, maxDq < 1e-5 && minQ >= 0 && maxBudget < 2e-5,
        `max |dq| ${maxDq.toExponential(2)}, budget ${maxBudget.toExponential(2)}`);
      S.destroy();
    }
  }

  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
