// Browser test for T12 (moisture on/off switch). Checks, on one device:
//  a. SWE fields (h1,u1,v1,h2,u2,v2; whole state on the sphere) after 200 steps (flat cases of
//     tests/flat-cases.js) / 300 steps (sphere WS5) are BIT-IDENTICAL for moisture off (also with lambda != 0
//     set, which must be ignored) and moisture on with lambda = 0; a lambda != 0 run with moisture on differs
//     (the test is sensitive). Also off-after-on with a stale precip field and lambda != 0.
//  b. No tracer compute pass is encoded while off (counted by pass label) and timing is informational.
//  c. off -> on mid-run keeps running: finite values, tracer / precip / accum zeroed on both transitions.
//  d. No buffer leaks over 25 toggles + geometry switches; no WebGPU validation errors.
import { createSimulation } from '../src/sim.js';
import { PHYSICS, CASES, NX, NY, fnv1a } from './flat-cases.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };

const live = new Set(); const passes = {}; const bufByLabel = {};
function hook(device) {
  const orig = device.createBuffer.bind(device);
  device.createBuffer = (d) => {
    const b = orig(d.label === 'rb' ? d : { ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
    if (d.label) bufByLabel[d.label] = b;
    const bd = b.destroy.bind(b);
    b.destroy = () => { live.delete(b); bd(); };
    live.add(b);
    return b;
  };
  const oenc = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (d) => {
    const e = oenc(d), ob = e.beginComputePass.bind(e);
    e.beginComputePass = (pd) => { const l = pd?.label ?? '?'; passes[l] = (passes[l] ?? 0) + 1; return ob(pd); };
    return e;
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
async function run(device, sim, steps, per) {
  for (let s = 0; s < steps; s += per) {
    const enc = device.createCommandEncoder(); sim.tick(enc, Math.min(per, steps - s)); device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
}
let stateBufs = null;
// hashes of the six state blocks (flat: h1,u1,v1,h2,u2,v2)
const blockHashes = (arr, n) => [0, 1, 2, 3, 4, 5].map(k => fnv1a(arr.subarray(k * n, (k + 1) * n)));
const allFinite = (a) => { for (const v of a) if (!Number.isFinite(v)) return false; return true; };
const maxAbs = (a) => { let m = 0; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
  hook(device);
  const target = device.createTexture({ size: [700, 350], format: 'bgra8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const view = target.createView();
  const draw = (sim) => { const e = device.createCommandEncoder(); sim.render(e, view); device.queue.submit([e.finish()]); };
  // state buffers: the sim's current read buffer, found through the scheme's readBuf
  stateBufs = (sim) => bufByLabel[`state-${sim.readBuf}`];
  const n = NX * NY;

  // ── a. bit-identity, flat ──
  async function flatRun(c, variant) {
    const sim = createSimulation(device, 'bgra8unorm', c.scheme);
    configure(sim, c);
    if (variant === 'off')        { sim.setMoisture(false); }
    if (variant === 'off-lambda') { sim.setMoisture(false); sim.setLambda(0.05); }
    if (variant === 'on-lambda')  { sim.setLambda(0.05); }
    if (variant === 'stale-off' || variant === 'stale-off-lambda') { // moisture runs 100 steps, then off for 100
      await run(device, sim, 100, 10);
      if (variant === 'stale-off-lambda') sim.setLambda(0.05);
      sim.setMoisture(false);
      await run(device, sim, 100, 10);
    } else await run(device, sim, 200, 10);
    const arr = await readback(device, stateBufs(sim), n * 6 * 4);
    const r = blockHashes(arr, n);
    return r;
  }
  for (const c of CASES) {
    const base = await flatRun(c, 'on');
    const off = await flatRun(c, 'off'), offL = await flatRun(c, 'off-lambda'), onL = await flatRun(c, 'on-lambda');
    check(`flat ${c.id}: moisture off == on, lambda 0 (h1,u1,v1,h2,u2,v2)`, base.join() === off.join(), base[0] + (base.join() === off.join() ? '' : ' vs ' + off[0]));
    check(`flat ${c.id}: moisture off with lambda 0.05 set == on, lambda 0 (lambda ignored)`, base.join() === offL.join());
    check(`flat ${c.id}: sensitivity, moisture on lambda 0.05 differs`, base.join() !== onL.join());
    const s0 = await flatRun(c, 'stale-off'), s1 = await flatRun(c, 'stale-off-lambda');
    check(`flat ${c.id}: stale precip cannot force flow (on 100, lambda set + off 100 == lambda 0)`, s0.join() === s1.join());
  }

  // ── a. bit-identity, sphere WS5 ──
  async function sphereRun(variant, steps = 300) {
    const sim = createSimulation(device, 'bgra8unorm', undefined, 'sphere');
    sim.setTestCase('ws5');
    if (variant === 'off')       sim.setMoisture(false);
    if (variant === 'off-lambda') { sim.setMoisture(false); sim.setLambda(500); }
    if (variant === 'on-lambda')  sim.setLambda(500);
    await run(device, sim, steps, 30);
    const arr = await readback(device, stateBufs(sim), sim.nx * sim.ny * 6 * 4);
    return fnv1a(arr);
  }
  const sb = await sphereRun('on'), so = await sphereRun('off'), sol = await sphereRun('off-lambda'), sl = await sphereRun('on-lambda');
  check('sphere WS5 300 steps: moisture off == on, lambda 0 (whole state)', sb === so, `${sb} vs ${so}`);
  check('sphere WS5: moisture off with lambda 500 set == on, lambda 0', sb === sol, `${sb} vs ${sol}`);
  check('sphere WS5: sensitivity, moisture on lambda 500 differs', sb !== sl);

  // ── b. pass counts / timing ──
  async function passCount(geom, on) {
    const sim = createSimulation(device, 'bgra8unorm', undefined, geom);
    sim.setMoisture(on);
    for (const k in passes) delete passes[k];
    const t0 = performance.now();
    await run(device, sim, 200, 10);
    const ms = performance.now() - t0;
    return { tracer: passes['tracer'] ?? 0, total: Object.values(passes).reduce((a, b) => a + b, 0), ms };
  }
  for (const geom of ['flat', 'sphere']) {
    const on = await passCount(geom, true), off = await passCount(geom, false);
    check(`${geom}: 200 steps, moisture on encodes 200 tracer passes`, on.tracer === 200, `got ${on.tracer}`);
    check(`${geom}: 200 steps, moisture off encodes 0 tracer passes`, off.tracer === 0, `got ${off.tracer}; total passes on ${on.total} off ${off.total}`);
    check(`${geom}: moisture off encodes only the 20 scheme passes (one per 10-step tick)`, off.total === 20, `got ${off.total}`);
    log(`INFO ${geom} 200 steps submit->done: on ${on.ms.toFixed(0)} ms, off ${off.ms.toFixed(0)} ms`);
  }

  // ── c. toggle mid-run ──
  for (const geom of ['flat', 'sphere']) {
    const sim = createSimulation(device, 'bgra8unorm', undefined, geom);
    if (geom === 'flat') { sim.setKEvap(0.05); sim.setQSat(0.5); }
    else { sim.setTestCase('ws5'); sim.setKEvap(0.05); sim.setQSat(0.1); }
    sim.setLambda(geom === 'flat' ? 0.02 : 300);
    const cells = sim.nx * sim.ny;
    const tr = async () => ({ q: await readback(device, sim.tracer.bufs[sim.tracer.cur], cells * 4), p: await readback(device, sim.tracer.precip, cells * 4), a: await readback(device, sim.tracer.accum, cells * 4) });
    await run(device, sim, geom === 'flat' ? 150 : 900, 30);
    let t = await tr();
    check(`${geom} toggle: moisture on builds q / precip / accum`, maxAbs(t.q) > 0 && maxAbs(t.p) > 0 && maxAbs(t.a) > 0, `max q ${maxAbs(t.q).toExponential(2)} P ${maxAbs(t.p).toExponential(2)} acc ${maxAbs(t.a).toExponential(2)}`);
    sim.setDisplayMode(7);
    sim.setMoisture(false);
    check(`${geom} toggle: off falls back to mode 0, mode 7 unavailable`, sim.mode === 0 && !sim.isModeAvailable(7) && sim.isModeAvailable(0));
    sim.setDisplayMode(6);
    check(`${geom} toggle: setDisplayMode(6) while off is clamped to 0`, sim.mode === 0);
    check(`${geom} toggle: hiddenControls gains lambda/evap/prec/qsat while off`, ['lambda-slider', 'evap-slider', 'prec-slider', 'qsat-slider'].every(i => sim.hiddenControls.includes(i)));
    t = await tr();
    check(`${geom} toggle: tracer / precip / accum zeroed on off`, maxAbs(t.q) === 0 && maxAbs(t.p) === 0 && maxAbs(t.a) === 0);
    await run(device, sim, 60, 10); draw(sim);
    t = await tr();
    check(`${geom} toggle: still zero after 60 steps off (no tracer work)`, maxAbs(t.q) === 0 && maxAbs(t.p) === 0 && maxAbs(t.a) === 0);
    sim.setMoisture(true);
    check(`${geom} toggle: on restores moisture controls, mode 6 allowed`, !sim.hiddenControls.includes('lambda-slider') && sim.isModeAvailable(6));
    t = await tr();
    check(`${geom} toggle: tracer zero right after on`, maxAbs(t.q) === 0 && maxAbs(t.p) === 0 && maxAbs(t.a) === 0);
    await run(device, sim, 150, 10); sim.setDisplayMode(6); draw(sim);
    t = await tr();
    const st = await readback(device, stateBufs(sim), cells * 6 * 4);
    check(`${geom} toggle: runs on after on, finite state, tracer rebuilt`, allFinite(st) && allFinite(t.q) && maxAbs(t.q) > 0, `finite state ${allFinite(st)} q ${allFinite(t.q)} max q ${maxAbs(t.q).toExponential(2)} max|state| ${maxAbs(st).toExponential(2)}`);
  }
  // geometry switch keeps the flag
  {
    const sim = createSimulation(device, 'bgra8unorm');
    sim.setMoisture(false);
    sim.setGeometry('sphere');
    check('geometry switch preserves moisture off', sim.moisture === false && sim.hiddenControls.includes('lambda-slider'));
    sim.setGeometry('flat');
    check('geometry switch back: still off, flat hides moisture controls', sim.moisture === false && sim.hiddenControls.includes('evap-slider') && sim.hiddenControls.includes('omega-slider'));
  }

  // ── d. leaks ──
  {
    const sim = createSimulation(device, 'bgra8unorm');
    const flatBase = live.size;
    sim.setGeometry('sphere'); const sphBase = live.size;
    sim.setGeometry('flat');
    const fl = [], sp = [];
    for (let k = 0; k < 25; k++) {
      sim.setMoisture(k % 2 === 1); await run(device, sim, 4, 2); draw(sim); sim.setLambda(k % 3 ? 0.02 : 0);
      sim.setMoisture(k % 2 === 0); await run(device, sim, 4, 2);
      sim.setMoisture(k % 3 !== 0);
      fl.push(live.size);
      sim.setGeometry('sphere'); await run(device, sim, 4, 2); draw(sim); sim.setMoisture(k % 2 === 0);
      sp.push(live.size);
      sim.setGeometry('flat');
    }
    await device.queue.onSubmittedWorkDone();
    check('flat live buffers constant over 25 toggles + switches', fl.every(x => x === flatBase), `base ${flatBase} counts ${[...new Set(fl)]}`);
    check('sphere live buffers constant over 25 toggles + switches', sp.every(x => x === sphBase), `base ${sphBase} counts ${[...new Set(sp)]}`);
  }
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
