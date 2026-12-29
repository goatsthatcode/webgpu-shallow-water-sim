// Browser test for T7c. Checks, on one device:
//  1. After flat -> sphere (running it, switching test cases) -> flat, the flat state after the
//     regression run (tests/flat-cases.js, all 4 cases) is bit-identical to a fresh flat sim.
//  2. No buffers leak across many flat <-> sphere switches (live createBuffer minus destroy counts).
//  3. Sphere sanity per test case: finite, h range plausible, WS2 steady after 1 model day.
//  4. No WebGPU validation errors (uncapturederror), including render passes of both geometries.
//  5. Informational timing: sphere frame (2 steps + render) vs flat frame.
import { createSimulation } from '../src/sim.js';
import { STEPS, PHYSICS, CASES, NX, NY, fnv1a } from './flat-cases.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };

// Track buffers: label -> latest buffer, and live set (destroy() wrapped).
const live = new Set(), latest = {};
function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    const bd = b.destroy.bind(b);
    b.destroy = () => { live.delete(b); bd(); };
    live.add(b); if (d.label) latest[d.label] = b;
    return b;
  };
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
function configure(sim, c) {
  sim.setLayerMode(c.layerMode);
  sim.setSigma(PHYSICS.sigma); sim.setH(PHYSICS.H); sim.setH2(PHYSICS.H2);
  sim.setGPrime(PHYSICS.g_prime); sim.setF(PHYSICS.f); sim.setBeta(PHYSICS.beta);
  sim.setNu4(PHYSICS.nu4); sim.setAEq(PHYSICS.A_eq); sim.setTau(PHYSICS.tau);
  sim.setGain(PHYSICS.gain); sim.setMode(PHYSICS.mode);
  sim.setKEvap(PHYSICS.k_evap); sim.setKPrec(PHYSICS.k_prec); sim.setQSat(PHYSICS.q_sat);
  sim.reset();
}
async function runFlat(device, sim) {
  for (let s = 0; s < STEPS; s += 10) {
    const enc = device.createCommandEncoder(); sim.tick(enc, 10); device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const cells = NX * NY;
  const st = await readback(device, latest['state-0'], cells * 6 * 4);
  const tr = await readback(device, latest['tracer-0'], cells * 4);
  return { state: fnv1a(st), tracer: fnv1a(tr) };
}
async function runSphere(device, sim, steps) {
  for (let s = 0; s < steps; s += 30) {
    const enc = device.createCommandEncoder(); sim.tick(enc, Math.min(30, steps - s)); device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const n = sim.nx * sim.ny;
  return await readback(device, latest['state-0'], n * 6 * 4);
}
const stats = (a) => { let mn = Infinity, mx = -Infinity, bad = 0; for (const v of a) { if (!Number.isFinite(v)) bad++; else { mn = Math.min(mn, v); mx = Math.max(mx, v); } } return { mn, mx, bad }; };

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  const target = device.createTexture({ size: [700, 350], format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const view = target.createView();
  const draw = (sim) => { const e = device.createCommandEncoder(); sim.render(e, view); device.queue.submit([e.finish()]); };

  // 1. state equivalence after sphere round trip
  for (const c of CASES) {
    const fresh = createSimulation(device, 'bgra8unorm', c.scheme);
    configure(fresh, c);
    const ref = await runFlat(device, fresh);

    const sim = createSimulation(device, 'bgra8unorm', c.scheme);
    sim.setGeometry('sphere');
    sim.setGain(PHYSICS.gain); // sliders persist across geometry
    await runSphere(device, sim, 60); draw(sim);
    sim.setTestCase('ws2'); await runSphere(device, sim, 30); draw(sim);
    sim.setGeometry('flat'); sim.setScheme(c.scheme);
    configure(sim, c);
    const got = await runFlat(device, sim);
    check(`flat after sphere == fresh flat [${c.id}] state`, got.state === ref.state, `${got.state} vs ${ref.state}`);
    check(`flat after sphere == fresh flat [${c.id}] tracer`, got.tracer === ref.tracer, `${got.tracer} vs ${ref.tracer}`);
    check(`simTime flat = step*0.4 [${c.id}]`, sim.simTime === sim.step * 0.4);
  }

  // 2. leaks: flat <-> sphere many times, count live buffers when back on each geometry
  const sim = createSimulation(device, 'bgra8unorm');
  const flatBase = live.size;
  sim.setGeometry('sphere'); const sphereBase = live.size;
  sim.setGeometry('flat');
  check('live buffers equal after flat->sphere->flat', live.size === flatBase, `${live.size} vs ${flatBase}`);
  const counts = [];
  for (let k = 0; k < 25; k++) {
    sim.setGeometry('sphere'); sim.setTestCase(['ws2', 'ws5', 'bump', 'ws2-tilt'][k % 4]);
    const e = device.createCommandEncoder(); sim.tick(e, 3); device.queue.submit([e.finish()]); draw(sim);
    counts.push(live.size);
    sim.setGeometry('flat');
    const e2 = device.createCommandEncoder(); sim.tick(e2, 3); device.queue.submit([e2.finish()]); draw(sim);
    counts.push(live.size);
    sim.setScheme(k % 2 ? 'rk4' : 'lax-friedrichs'); // scheme switches must not leak either (flat)
    sim.setScheme('lax-friedrichs');
  }
  await device.queue.onSubmittedWorkDone();
  const sph = counts.filter((_, i) => i % 2 === 0), fl = counts.filter((_, i) => i % 2 === 1);
  check('sphere live buffers constant over 25 switches', sph.every((x) => x === sphereBase), `base ${sphereBase} counts ${[...new Set(sph)]}`);
  check('flat live buffers constant over 25 switches', fl.every((x) => x === flatBase), `base ${flatBase} counts ${[...new Set(fl)]}`);

  // 3. sphere sanity per case
  sim.setGeometry('sphere');
  for (const id of ['ws2', 'ws2-tilt', 'ws5', 'bump']) {
    sim.setTestCase(id);
    const s0 = stats((await runSphere(device, sim, 0)).subarray(0, sim.nx * sim.ny)); // t = 0 output
    const arr = await runSphere(device, sim, 720); // 5 days
    const n = sim.nx * sim.ny, h = stats(arr.subarray(0, n)), zt = stats(arr.subarray(3 * n, 4 * n));
    check(`sphere ${id}: finite after 5 days`, h.bad === 0 && zt.bad === 0, `h [${h.mn.toFixed(1)}, ${h.mx.toFixed(1)}] zeta [${zt.mn.toExponential(2)}, ${zt.mx.toExponential(2)}] t0 h [${s0.mn.toFixed(1)}, ${s0.mx.toFixed(1)}]`);
    if (id === 'ws2' || id === 'ws2-tilt') check(`sphere ${id}: steady (h range change < 1 m)`, Math.abs(h.mn - s0.mn) < 1 && Math.abs(h.mx - s0.mx) < 1);
    check(`sphere ${id}: simTime = 5 days`, Math.abs(sim.simTime - 5 * 86400) < 1e-6, String(sim.simTime));
    draw(sim);
  }

  // 5. timing (informational)
  async function frameTime(sim, n, sub) {
    for (let k = 0; k < 20; k++) { const e = device.createCommandEncoder(); sim.tick(e, sub); sim.render(e, view); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let k = 0; k < n; k++) { const e = device.createCommandEncoder(); sim.tick(e, sub); sim.render(e, view); device.queue.submit([e.finish()]); await device.queue.onSubmittedWorkDone(); }
    return (performance.now() - t0) / n;
  }
  log(`INFO sphere frame (2 steps + render, submit->done): ${(await frameTime(sim, 200, 2)).toFixed(2)} ms; 30 steps: ${(await frameTime(sim, 100, 30)).toFixed(2)} ms`);
  sim.setGeometry('flat');
  log(`INFO flat frame (2 steps + render, submit->done): ${(await frameTime(sim, 100, 2)).toFixed(2)} ms`);

  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
