import { createSimulation } from '../src/sim.js';
import { STEPS, PHYSICS, CASES, FIELDS, NX, NY, summarize, compare } from './flat-cases.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const generate = params.get('mode') === 'generate';

async function readback(device, buf, bytes) {
  const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap(); stage.destroy();
  return out;
}

async function runCase(device, c) {
  // sim.js does not expose its buffers; capture them by label as they are created.
  const captured = {};
  const orig = device.createBuffer.bind(device);
  device.createBuffer = d => {
    const b = orig({ ...d, usage: d.usage | GPUBufferUsage.COPY_SRC }); // add COPY_SRC for readback only
    if (d.label) captured[d.label] = b;
    return b;
  };
  const sim = createSimulation(device, 'bgra8unorm', c.scheme);
  device.createBuffer = orig;

  sim.setLayerMode(c.layerMode);
  sim.setSigma(PHYSICS.sigma); sim.setH(PHYSICS.H); sim.setH2(PHYSICS.H2);
  sim.setGPrime(PHYSICS.g_prime); sim.setF(PHYSICS.f); sim.setBeta(PHYSICS.beta);
  sim.setNu4(PHYSICS.nu4); sim.setAEq(PHYSICS.A_eq); sim.setTau(PHYSICS.tau);
  sim.setGain(PHYSICS.gain); sim.setMode(PHYSICS.mode);
  sim.setKEvap(PHYSICS.k_evap); sim.setKPrec(PHYSICS.k_prec); sim.setQSat(PHYSICS.q_sat);
  sim.reset();

  // tick() uploads params once per call; use chunks of 10 substeps like a few UI frames.
  const CHUNK = 10;
  for (let s = 0; s < STEPS; s += CHUNK) {
    const enc = device.createCommandEncoder();
    sim.tick(enc, CHUNK);
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();

  // STEPS is even -> both the SWE ping-pong and tracer ping-pong are back on index 0.
  const cells = NX * NY;
  const state  = await readback(device, captured['state-0'], cells * 6 * 4);
  const tracer = await readback(device, captured['tracer-0'], cells * 4);
  const res = {};
  FIELDS.slice(0, 6).forEach((f, k) => { res[f] = summarize(state.subarray(k * cells, (k + 1) * cells)); });
  res.tracer = summarize(tracer);
  return res;
}

async function main() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no adapter');
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', e => errors.push(e.error.message));

  const info = adapter.info ?? {};
  const run = {
    meta: { steps: STEPS, grid: [NX, NY], dt: 0.4, physics: PHYSICS,
            gpu: [info.vendor, info.architecture, info.description].filter(Boolean).join(' / ') },
    cases: {},
  };
  for (const c of CASES) {
    $('status').textContent = `running ${c.id}...`;
    run.cases[c.id] = await runCase(device, c);
  }
  if (errors.length) throw new Error('GPU errors: ' + errors.slice(0, 3).join(' | '));
  $('result').textContent = JSON.stringify(run);

  if (generate) {
    const json = JSON.stringify(run, null, 1);
    $('report').textContent = 'Generated snapshot. Save as tests/flat-snapshot.json (node scripts/check-flat.mjs --update does this automatically).\n';
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([json], { type: 'application/json' }));
    a.download = 'flat-snapshot.json'; a.textContent = 'download flat-snapshot.json';
    document.body.appendChild(a);
    $('status').textContent = 'DONE (generated)';
    return;
  }

  const snapUrl = new URL('./flat-snapshot.json', import.meta.url);
  const r = await fetch(snapUrl);
  if (!r.ok) throw new Error('tests/flat-snapshot.json not found (' + r.status + '); generate it first');
  const snap = await r.json();
  const cmp = compare(snap, run);
  $('report').textContent = cmp.lines.join('\n') + `\n\nmax abs diff: ${cmp.maxAbsDiff.toExponential(3)}\n` +
    (cmp.ok ? 'PASS: bit-exact match' : 'FAIL');
  $('status').className = cmp.ok ? 'ok' : 'bad';
  $('status').textContent = 'DONE ' + (cmp.ok ? 'PASS' : 'FAIL');
}

main().catch(e => { console.error(e); $('status').className = 'bad'; $('status').textContent = 'DONE ERROR: ' + e.message; });
