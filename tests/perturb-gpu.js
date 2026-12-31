// GPU checks of click-to-perturb (T20): sim.perturb(lon, lat, amp) -> scheme.addPhiSpec (src/schemes/spectral-swe.js,
// src/spectral/swe-perturb.wgsl). Everything through the real simulation object (src/sim.js), manual test case.
//   1. injection at a known place, T42 + T63 + T85: grid h anomaly = the CPU Gaussian (minus its mean) to < 1% of the amplitude,
//      peak at the clicked cell, area-mean h unchanged to f32 roundoff, nothing is stepped yet (the grid reflects it at once)
//   2. evolution: 1 model day after an injection matches the float64 CPU solver (swe-sphere-cpu.js) within f32 tolerance, T42 + T63
//   3. linearity: two clicks add (A then B == A + B, A twice == 2 A), a negative click mirrors a positive one
//   4. forcing on (static + moving sun), moisture on / off: injection adds exactly the bump to the running state, run stays finite
//   5. never-clicked runs are untouched (same trajectory as a sim that never had the perturb code path), no pipeline created
//   6. 25 inject + resolution-switch cycles: no buffer leak, no validation error
import { createSimulation } from '../src/sim.js';
import { perturbSpec, perturbGrid, perturbSHT } from '../src/perturb.js';
import { createSWESphereCPU } from '../src/spectral/swe-sphere-cpu.js';
import { RESOLUTIONS } from '../src/geometries/sphere.js';
import { gaussLegendre } from '../src/spectral/legendre-cpu.js';

const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; };
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; log(`${ok ? 'PASS' : 'FAIL'}  ${name} ${extra}`); };
const live = new Set(), latest = {}, errors = [];
function hook(device) {
  device.addEventListener('uncapturederror', (e) => errors.push(e.error.message));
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
const hash = (a) => { const u = new Uint32Array(a.buffer, a.byteOffset, a.length); let h = 2166136261; for (const x of u) { h ^= x; h = Math.imul(h, 16777619) >>> 0; } return h.toString(16); };
const g = 9.80616, DEPTH = 5000;

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  hook(device);
  log(`adapter: ${[adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(' / ')}`);
  const mk = (res = 'T42') => {
    const sim = createSimulation(device, 'bgra8unorm', undefined, 'sphere');
    if (res !== 'T42') sim.setResolution(res);
    sim.setTestCase('manual'); sim.setMoisture(false);
    return sim;
  };
  const grid = (sim) => { const R = RESOLUTIONS.find(r => r.id === sim.resolution); return { ...R, NG: R.nlat * R.nlon }; };
  const hGrid = async (sim) => { const G = grid(sim); return readback(device, latest[`state-${sim.readBuf}`], G.NG * 4); }; // block 0 = h
  const run = async (sim, n) => {
    for (let s = 0; s < n; s += 30) { const e = device.createCommandEncoder(); sim.tick(e, Math.min(30, n - s)); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
  };
  const areaMean = (G, h) => { const { w } = gaussLegendre(G.nlat); let m = 0; for (let j = 0; j < G.nlat; j++) { let s = 0; for (let i = 0; i < G.nlon; i++) s += h[j * G.nlon + i]; m += w[j] * s / G.nlon; } return m; };
  const maxAbs = (a) => a.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  const finite = (a) => a.every(Number.isFinite);

  // ---- 1. injection: place, amplitude, mass
  for (const res of ['T42', 'T63', 'T85']) {
    const sim = mk(res), G = grid(sim);
    const h0 = await hGrid(sim), mean0 = areaMean(G, h0);
    check(`${res}: manual start = resting layer of depth 5000 m (max |h - 5000| = ${maxAbs(h0.map(x => x - DEPTH)).toExponential(1)})`, maxAbs(h0.map(x => x - DEPTH)) < 1e-2);
    for (const [lon, lat, amp] of [[200, 30, 100], [20, -50, -150], [0, 0, 100]]) {
      sim.reset();
      const ok = sim.perturb({ lon, lat, amp });
      const h1 = await hGrid(sim), mean1 = areaMean(G, h1);
      const sht = perturbSHT(G.T, G.nlat, G.nlon);
      const ref = perturbGrid({ nlat: G.nlat, nlon: G.nlon, mu: sht.mu, lon, lat, sigma: sim.sigma, amp });
      const { spec, mean } = perturbSpec({ T: G.T, nlat: G.nlat, nlon: G.nlon, lon, lat, sigma: sim.sigma, amp });
      let e = 0, imax = 0, best = -1; // GPU anomaly vs the CPU Gaussian (the removed mean added back = the uniform shift)
      for (let k = 0; k < ref.length; k++) {
        const a = h1[k] - DEPTH; e = Math.max(e, Math.abs(a - (ref[k] - mean)));
        if (Math.abs(a) > best) { best = Math.abs(a); imax = k; }
      }
      const jmax = Math.floor(imax / G.nlon), imx = imax % G.nlon, plon = 360 * imx / G.nlon, plat = Math.asin(sht.mu[jmax]) * 180 / Math.PI;
      const dlon = Math.abs(((plon - lon + 540) % 360) - 180), dlat = Math.abs(plat - lat);
      check(`${res}: inject ${amp} m at (${lon}E, ${lat}): returns true, grid == CPU Gaussian - mean, max err ${(100 * e / Math.abs(amp)).toFixed(3)}% of amp`, ok && e / Math.abs(amp) < 0.01);
      check(`${res}:   peak ${best.toFixed(1)} m (analytic ${Math.abs(amp)}, minus mean ${mean.toFixed(2)}) at (${plon.toFixed(1)}E, ${plat.toFixed(1)}), within one cell (${(360 / G.nlon).toFixed(2)} deg) of the click`,
        Math.abs(best - Math.abs(amp)) < 0.03 * Math.abs(amp) && dlon <= 360 / G.nlon + 1e-6 && dlat <= 180 / G.nlat + 1);
      check(`${res}:   area-mean h unchanged: ${(mean1 - mean0).toExponential(2)} m (f32 roundoff; tol 2e-3)`, Math.abs(mean1 - mean0) < 2e-3);
      check(`${res}:   sign: ${amp > 0 ? 'bump' : 'depression'} (h at the clicked place ${amp > 0 ? '>' : '<'} depth)`, amp > 0 ? best > 0 && h1[imax] > DEPTH : h1[imax] < DEPTH);
    }
  }
  check('no validation errors so far', errors.length === 0, errors.slice(0, 2).join(' | '));

  // ---- 2. evolution vs the CPU float64 solver, 1 model day
  for (const res of ['T42', 'T63']) {
    const sim = mk(res), G = grid(sim), dt = sim.geometry.dt, n = Math.round(86400 / dt);
    const lon = 200, lat = 30, amp = 100;
    sim.reset(); sim.perturb({ lon, lat, amp });
    await run(sim, n);
    const hG = await hGrid(sim);
    const sw = createSWESphereCPU({ T: G.T, nlat: G.nlat, nlon: G.nlon, filter: { K: 1 / (3 * 3600), p: 4 } });
    const ic = sw.makeIC('rest', { depth: DEPTH });
    const { spec } = perturbSpec({ T: G.T, nlat: G.nlat, nlon: G.nlon, lon, lat, sigma: sim.sigma, amp });
    let st = ic.state; for (let i = 0; i < spec.length; i++) st.phi[i] += spec[i];
    for (let s = 0; s < n; s++) st = sw.rk4Step(st, dt);
    const hC = sw.heightGrid(st);
    let e = 0, m = 0; for (let k = 0; k < hC.length; k++) { e = Math.max(e, Math.abs(hG[k] - hC[k])); m = Math.max(m, Math.abs(hC[k] - DEPTH)); }
    check(`${res}: after 1 model day (${n} steps) the GPU h matches the CPU solver: max |diff| ${e.toExponential(2)} m vs max anomaly ${m.toFixed(1)} m (${(100 * e / m).toFixed(4)}%)`, e / m < 2e-3 && finite(hG));
    check(`${res}:   the field has radiated (anomaly ${m.toFixed(1)} m < ${amp} m, finite, mean ${areaMean(G, hG).toFixed(4)})`, m < amp && m > 5 && Math.abs(areaMean(G, hG) - DEPTH) < 2e-3);
  }

  // ---- 3. linearity
  {
    const sim = mk(), G = grid(sim), pert = async (list) => { sim.reset(); for (const p of list) sim.perturb(p); return (await hGrid(sim)).map(x => x - DEPTH); };
    const A = { lon: 100, lat: 20, amp: 100 }, B = { lon: 250, lat: -40, amp: 60 };
    const a = await pert([A]), b = await pert([B]), ab = await pert([A, B]), ba = await pert([B, A]), aa = await pert([A, A]), a2 = await pert([{ ...A, amp: 200 }]), an = await pert([{ ...A, amp: -100 }]);
    const d = (x, y) => x.reduce((m, v, i) => Math.max(m, Math.abs(v - y[i])), 0);
    check(`linear: A then B == A + B (max |diff| ${d(ab, a.map((v, i) => v + b[i])).toExponential(1)} m, f32 noise)`, d(ab, a.map((v, i) => v + b[i])) < 0.02);
    check(`linear: order does not matter (${d(ab, ba).toExponential(1)} m)`, d(ab, ba) < 0.02);
    check(`linear: A twice == one click of twice the amplitude (${d(aa, a2).toExponential(1)} m)`, d(aa, a2) < 0.02);
    check(`linear: negative click mirrors the positive one (${d(an, a.map(v => -v)).toExponential(1)} m)`, d(an, a.map(v => -v)) < 0.02);
  }

  // ---- 4. forcing, moisture
  {
    const sim = mk(), G = grid(sim);
    sim.setForcingEnabled(true); sim.setTauRad(2);
    await run(sim, 60);
    const before = await hGrid(sim);
    sim.perturb({ lon: 40, lat: 10, amp: 100 });
    const after = await hGrid(sim);
    const sht = perturbSHT(G.T, G.nlat, G.nlon), { mean } = perturbSpec({ T: G.T, nlat: G.nlat, nlon: G.nlon, lon: 40, lat: 10, sigma: sim.sigma, amp: 100 });
    const ref = perturbGrid({ nlat: G.nlat, nlon: G.nlon, mu: sht.mu, lon: 40, lat: 10, sigma: sim.sigma, amp: 100 });
    let e = 0; for (let k = 0; k < ref.length; k++) e = Math.max(e, Math.abs(after[k] - before[k] - (ref[k] - mean)));
    check(`forcing on (zonal-mean, tau_rad 2 d), mid-run: the injection adds the bump to the forced state (max err ${(e).toFixed(3)} m = ${e.toFixed(2)}% of amp)`, e < 1.0 && sim.forcingEnabled);
    await run(sim, 144);
    const h = await hGrid(sim);
    check('forcing on: 1 day after, finite', finite(h));
    // moving sun
    sim.setForcingMode('point-sun'); sim.setDiurnal(true);
    await run(sim, 30); sim.perturb({ lon: 300, lat: -20, amp: -100 }); await run(sim, 72);
    check('forcing on, moving sun (diurnal): inject + run finite', finite(await hGrid(sim)) && sim.diurnalActive);
    sim.setForcingEnabled(false);
    // moisture on
    sim.setMoisture(true); sim.reset();
    await run(sim, 30); sim.perturb({ lon: 90, lat: 45, amp: 100 }); await run(sim, 144);
    const q = await readback(device, sim.tracer.bufs[sim.tracer.cur], G.NG * 4);
    check('moisture on: inject + 1 day finite h and q', finite(await hGrid(sim)) && finite(q));
  }

  // ---- 5. untouched when never used: trajectory of a sim that clicked and was reset == one that never clicked; a fresh sim creates no perturb buffer
  {
    const s1 = mk(); await run(s1, 100); const h1 = await hGrid(s1);
    const nPert = () => [...live].filter(b => b.label === 'sswe-perturb').length;
    const s2 = mk(); const p0 = nPert(); s2.perturb({ lon: 10, lat: 10, amp: 100 }); const p1 = nPert(); s2.perturb({ lon: 50, lat: 10, amp: 100 }); const p2 = nPert(); s2.reset(); await run(s2, 100); const h2 = await hGrid(s2);
    check(`never-clicked trajectory == clicked-then-reset trajectory, 100 steps, bit-identical (hash ${hash(h1)} / ${hash(h2)})`, hash(h1) === hash(h2));
    check(`perturb buffer is lazy: ${p0} before the first click, ${p1} after it, ${p2} after the second (one per scheme, reused)`, p1 === p0 + 1 && p2 === p1);
  }

  // ---- 6. leaks: 25 inject + resolution-switch cycles
  {
    const sim = mk(); const counts = {};
    for (let c = 0; c < 25; c++) {
      const id = c % 2 ? 'T63' : 'T42';
      sim.setResolution(id);
      sim.perturb({ lon: (c * 37) % 360, lat: ((c * 23) % 160) - 80, amp: c % 3 ? 100 : -100 });
      if (c % 5 === 0) await run(sim, 10);
      (counts[id] ??= []).push(live.size);
    }
    await device.queue.onSubmittedWorkDone();
    log(`      live buffers per cycle, T42: ${counts.T42.join(' ')}; T63: ${counts.T63.join(' ')}`);
    const stable = (a) => a.slice(1).every(x => x === a[1]) ;
    check('25 inject + resolution switches: live buffer count constant per resolution (no leak)', stable(counts.T42) && stable(counts.T63));
    check('finite after the cycles', finite(await hGrid(sim)));
  }
  check('no WebGPU validation errors in the whole run', errors.length === 0, errors.slice(0, 3).join(' | '));
  log(failed ? `RESULT: FAIL (${failed})` : 'RESULT: PASS');
}
main().catch((e) => { log('EXCEPTION ' + (e.stack || e)); log('RESULT: FAIL (exception)'); });
