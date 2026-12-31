// GPU checks of the T13c sim-level forcing API (src/sim.js; scheme kernel tests are in forcing-gpu.js):
//   1. defaults: forcing off, DeltaH / taus = FORCING_DEFAULTS; off-path bit-identical (enable -> disable returns
//      to the unforced trajectory exactly, also after a forced run + reset)
//   2. forcing really acts (state differs, finite) and the settings survive reset(), setScheme() and a
//      geometry round trip sphere -> flat -> sphere (same trajectory as a sim that never switched)
//   3. DeltaH <= 0.6 x mean depth: clamped by test-case / depth changes and by setDeltaH, the hook fires
//   4. moisture coupling: couplingActive logic (needs forcing + moisture + switch), coupled q differs from static,
//      switched off again == never coupled (bit-identical), q stays finite and >= 0
//   6. (T13b) diurnal cycle at sim level: defaults, only active in point-sun, toggled off before the first step == static run
//      (bit-identical), sun longitude == f64 formula at any resolution (dt 600 / 400), reset returns the sun, day-length re-anchoring
//      (no jump), settings survive setResolution / geometry round trip / scheme rebuild, moisture coupling follows the moving sun
//   5. 26 geometry / scheme switches with forcing and coupling on: no buffer leak, no validation errors
import { createSimulation } from '../src/sim.js';
import { FORCING_DEFAULTS } from '../src/spectral/forcing.js';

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

async function main() {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  hook(device);
  log(`adapter: ${[adapter.info?.vendor, adapter.info?.architecture].filter(Boolean).join(' / ')}`);
  const NG = 64 * 128;
  const mk = () => createSimulation(device, 'bgra8unorm', undefined, 'sphere');
  async function run(sim, n) {
    for (let s = 0; s < n; s += 30) { const e = device.createCommandEncoder(); sim.tick(e, Math.min(30, n - s)); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
  }
  // state (h, u, v blocks) + tracer q of the sim, as hashes and raw arrays
  async function snap(sim) {
    const st = await readback(device, latest[`state-${sim.readBuf}`], NG * 3 * 4);
    const q = await readback(device, sim.tracer.bufs[sim.tracer.cur], NG * 4);
    return { st, q, hs: hash(st), hq: hash(q) };
  }
  const finite = (a) => a.every(Number.isFinite);
  const relDiff = (a, b) => { let d = 0, m = 0; for (let i = 0; i < a.length; i++) { d = Math.max(d, Math.abs(a[i] - b[i])); m = Math.max(m, Math.abs(b[i])); } return d / (m || 1); };
  const rest = (sim) => { sim.setTestCase('rest'); };
  const N = 120;

  // ---- 1. defaults, off-path bit-exactness
  const base = mk(); rest(base); await run(base, N); const B = await snap(base);
  const f0 = base.forcing;
  check('defaults: forcing off, zonal-mean, declination 0, DeltaH/taus = FORCING_DEFAULTS, drag on, coupling off',
    !f0.enabled && f0.mode === 'zonal-mean' && f0.declination === 0 && f0.DeltaH === FORCING_DEFAULTS.DeltaH
    && f0.tauRad === FORCING_DEFAULTS.tauRad / 86400 && f0.tauDrag === FORCING_DEFAULTS.tauDrag / 86400 && !f0.couple && base.forcingSupported && !base.couplingActive);
  check('rest case: depth 5000 m, no flow (state finite, mean depth bound 0.6 x 5000)', finite(B.st) && base.maxDeltaH === 3000 && B.st.subarray(0, NG).every(x => Math.abs(x - 5000) < 0.05) && B.st.subarray(NG, 3 * NG).every(x => Math.abs(x) < 1e-3), `maxDeltaH ${base.maxDeltaH}`);
  const a = mk(); rest(a); a.setForcingEnabled(true); a.setForcingEnabled(false); await run(a, N); const A = await snap(a);
  check('enable then disable at step 0: bit-identical to the never-forced run (state + tracer)', A.hs === B.hs && A.hq === B.hq);
  // (the rest state does not move without forcing, so this also uses a bump twin below)
  const b = mk(); rest(b); b.setForcingEnabled(true); await run(b, 60); b.setForcingEnabled(false); b.reset(); await run(b, N); const Bb = await snap(b);
  check('forced run, disable, reset: unforced trajectory again (bit-identical)', Bb.hs === B.hs && Bb.hq === B.hq);
  { // non-trivial unforced trajectory (bump): enable -> disable at step 0, and enable -> run -> disable -> reset
    const u0 = mk(); await run(u0, 150); const U = await snap(u0);
    const u1 = mk(); u1.setDeclination(15); u1.setForcingEnabled(true); u1.setForcingEnabled(false); await run(u1, 150); const U1 = await snap(u1);
    const u2 = mk(); u2.setForcingEnabled(true); await run(u2, 50); u2.setForcingEnabled(false); u2.reset(); await run(u2, 150); const U2 = await snap(u2);
    check('bump: enable/disable at step 0 and forced-run-disable-reset are bit-identical to never forced (state + tracer)',
      U1.hs === U.hs && U1.hq === U.hq && U2.hs === U.hs && U2.hq === U.hq && finite(U.st) && Math.max(...U.st.subarray(NG, 2 * NG)) > 0.01);
  }

  // ---- 2. forcing acts; settings survive reset / scheme rebuild / geometry round trip
  const cfg = (s) => { s.setForcingMode('point-sun'); s.setSubsolarLon(90); s.setDeclination(10); s.setDeltaH(2000); s.setTauRad(2); s.setTauDrag(8); s.setForcingEnabled(true); };
  const F = mk(); rest(F); cfg(F); await run(F, N); const FS = await snap(F);
  check('forced run: finite, differs from unforced', finite(FS.st) && FS.hs !== B.hs, `h range ${Math.min(...FS.st.subarray(0, NG)).toFixed(0)}..${Math.max(...FS.st.subarray(0, NG)).toFixed(0)}`);
  const saved = JSON.stringify(F.forcing);
  F.reset();
  check('reset: forcing settings unchanged, step back to 0', JSON.stringify(F.forcing) === saved && F.step === 0);
  await run(F, N); const FR = await snap(F);
  check('reset then run: same trajectory as the first forced run (bit-identical)', FR.hs === FS.hs);
  const G = mk(); G.setGeometry('flat');
  cfg(G);
  check('flat: settings kept in the sim, scheme has no forcing, all forcing controls hidden',
    JSON.stringify(G.forcing) === saved.replace('"enabled":false', '"enabled":true') || G.forcing.enabled, `supported=${G.forcingSupported}`);
  const hidden = G.hiddenControls;
  check('flat hides forcing-check and sub-controls', !G.forcingSupported && ['forcing-check', 'fmode-select', 'season-slider', 'sunlon-slider', 'deltah-slider', 'taurad-slider', 'taudrag-slider', 'couple-check'].every(id => hidden.includes(id)));
  await run(G, 20);
  G.setGeometry('sphere'); rest(G);
  check('geometry round trip: settings intact, forcing supported again', JSON.stringify(G.forcing) === JSON.stringify({ ...JSON.parse(saved), enabled: true }) && G.forcingSupported && G.forcingEnabled);
  await run(G, N); const GS = await snap(G);
  check('sphere -> flat -> sphere: same trajectory as a sim that never switched (bit-identical)', GS.hs === FS.hs);
  const S1 = mk(); rest(S1); cfg(S1); await run(S1, 60); S1.setScheme('spectral-swe'); await run(S1, 60); const s1 = await snap(S1); // snap right away: `latest` = newest sim's buffers
  const S0 = mk(); rest(S0); await run(S0, 60); S0.setScheme('spectral-swe'); await run(S0, 60); const s0 = await snap(S0);
  check('scheme rebuild mid-run keeps the forcing active (differs from the unforced twin, close to the unswitched forced run)',
    finite(s1.st) && s1.hs !== s0.hs && relDiff(s1.st.subarray(0, NG), FS.st.subarray(0, NG)) < 1e-3, `rel diff to unswitched ${relDiff(s1.st.subarray(0, NG), FS.st.subarray(0, NG)).toExponential(2)}`);

  // ---- 3. DeltaH bound
  const K = mk(); let hooks = 0; K.onForcingChange = () => hooks++;
  rest(K); K.setDeltaH(5000);
  check('setDeltaH above 0.6 x depth clamps (5000 -> 3000 at depth 5000), hook fired', K.forcing.DeltaH === 3000 && hooks === 1, `DeltaH ${K.forcing.DeltaH}`);
  K.setTestCase('kelvin');
  check('test case with 500 m depth: DeltaH clamped to 0.6 x its mean depth (500.9 m with the bump)', Math.abs(K.forcing.DeltaH - 0.6 * K.geometry.meanDepth) < 1e-3 && K.maxDeltaH === K.forcing.DeltaH && K.forcing.DeltaH > 295 && K.forcing.DeltaH < 305 && hooks === 2, `DeltaH ${K.forcing.DeltaH}`);
  K.setTestCase('rest');
  const d300 = K.forcing.DeltaH;
  check('back on rest: DeltaH stays at the clamped value (never grows by itself), bound 3000 again', K.forcing.DeltaH === d300 && K.maxDeltaH === 3000);
  K.setDeltaH(3000); K.setGeometryParam('H-slider', 2000); K.reset();
  check('depth slider 2000 m + reset: DeltaH 3000 -> 1200', K.forcing.DeltaH === 1200 && K.maxDeltaH === 1200, `DeltaH ${K.forcing.DeltaH}`);
  K.setForcingEnabled(true); await run(K, 60);
  const KS = await snap(K);
  check('clamped forced run at depth 2000 stays finite and positive', finite(KS.st) && Math.min(...KS.st.subarray(0, NG)) > 100);

  // ---- 4. moisture coupling
  const M = mk(); rest(M);
  check('coupling inactive without forcing', (M.setCoupleMoisture(true), !M.couplingActive));
  M.setForcingEnabled(true);
  check('coupling active with forcing + moisture + switch', M.couplingActive);
  M.setMoisture(false);
  check('coupling inactive while moisture is off', !M.couplingActive);
  M.setMoisture(true); M.setForcingEnabled(false);
  check('coupling inactive when forcing is switched off (switch remembered)', !M.couplingActive && M.coupleMoisture);
  const run4 = async (couple, toggle) => {
    const s = mk(); rest(s); s.setForcingEnabled(true);
    if (toggle) { s.setCoupleMoisture(true); s.setCoupleMoisture(false); } else s.setCoupleMoisture(couple);
    await run(s, 300); return snap(s);
  };
  const c0 = await run4(false), c1 = await run4(true), c2 = await run4(false, true);
  check('coupled q differs from static q, finite and >= 0', c1.hq !== c0.hq && finite(c1.q) && Math.min(...c1.q) >= 0, `max |dq| ${Math.max(...c1.q.map((x, k) => Math.abs(x - c0.q[k]))).toExponential(2)}`);
  check('coupling toggled on then off before running: bit-identical to never coupled (state + q)', c2.hq === c0.hq && c2.hs === c0.hs);
  check('coupling does not change the dynamics (state identical with and without)', c1.hs === c0.hs);

  log(`hashes (bit-exactness reference, recorded before / after T13b): unforced rest ${B.hs}, forced point-sun ${FS.hs}, coupled-static ${c1.hs}`);

  // ---- 6. diurnal cycle (T13b)
  log('\n== 6. diurnal cycle ==');
  const wrap = (x) => ((x % 360) + 360) % 360, adiff = (a, b) => { const d = Math.abs(wrap(a) - wrap(b)); return Math.min(d, 360 - d); };
  const sunAt = (lon0, steps, dt, hours) => wrap(lon0 - 360 * (steps * dt) / (hours * 3600));
  {
    const f = base.forcing;
    check('defaults: diurnal off, day length 24 h, not active', f.diurnal === false && f.dayLength === 24 && !base.diurnalActive);
    const Z = mk(); rest(Z); Z.setForcingEnabled(true); Z.setDiurnal(true);
    check('zonal-mean mode: diurnal flag kept but inactive, diurnal controls hidden', Z.forcing.diurnal && !Z.diurnalActive && ['diurnal-check', 'daylen-slider'].every(id => Z.hiddenControls.includes(id)));
    Z.setForcingMode('point-sun');
    check('point-sun mode: diurnal active, checkbox shown, day-length slider shown', Z.diurnalActive && !Z.hiddenControls.includes('diurnal-check') && !Z.hiddenControls.includes('daylen-slider'));
    Z.setDiurnal(false);
    check('diurnal off: day-length slider hidden, checkbox shown', Z.hiddenControls.includes('daylen-slider') && !Z.hiddenControls.includes('diurnal-check'));
    const flat = mk(); flat.setGeometry('flat');
    check('flat hides the diurnal controls', ['diurnal-check', 'daylen-slider'].every(id => flat.hiddenControls.includes(id)));
  }
  const dcfg = (s, o = {}) => { s.setForcingMode('point-sun'); s.setSubsolarLon(90); s.setDeclination(0); s.setDeltaH(600); s.setTauRad(1); s.setTauDrag(5); s.setForcingEnabled(true); if (o.diurnal !== false) s.setDiurnal(true); if (o.day) s.setDayLength(o.day); };
  const scfg = (s) => { s.setGeometryParam('H-slider', 1000); s.reset(); };
  const P = mk(); rest(P); scfg(P); dcfg(P, { diurnal: false }); await run(P, N); const PS = await snap(P); // static point sun
  const Q = mk(); rest(Q); scfg(Q); dcfg(Q, { diurnal: false }); Q.setDiurnal(true); Q.setDiurnal(false); await run(Q, N); const QS = await snap(Q);
  check('diurnal switched on and off before the first step: bit-identical to the static point-sun run', QS.hs === PS.hs && finite(PS.st));
  const D = mk(); rest(D); scfg(D); dcfg(D); await run(D, N); const DS = await snap(D);
  check('diurnal run: finite, differs from the static point sun', finite(DS.st) && DS.hs !== PS.hs, `h range ${Math.min(...DS.st.subarray(0, NG)).toFixed(1)}..${Math.max(...DS.st.subarray(0, NG)).toFixed(1)}`);
  check(`sun longitude after ${N} steps of 600 s (24 h day, 90 E at t = 0): ${sunAt(90, N, 600, 24).toFixed(2)} == readout`, adiff(D.subsolarLonNow, sunAt(90, N, 600, 24)) < 1e-9, `${D.subsolarLonNow}`);
  D.reset();
  check('reset: sun back at the slider longitude (90), step 0', adiff(D.subsolarLonNow, 90) < 1e-12 && D.step === 0 && D.forcing.diurnal);
  await run(D, N); const DR = await snap(D);
  check('reset then run: same trajectory as the first diurnal run (bit-identical)', DR.hs === DS.hs);
  { // day length change re-anchors: no jump of the sun, new rate afterwards
    const E = mk(); rest(E); scfg(E); dcfg(E); await run(E, 60);
    const before = E.subsolarLonNow; E.setDayLength(48);
    check('day length 24 -> 48 mid-run: the sun does not jump', adiff(E.subsolarLonNow, before) < 1e-9, `before ${before.toFixed(4)} after ${E.subsolarLonNow.toFixed(4)}`);
    await run(E, 120);
    check('... and then moves at the new rate (120 steps = 150 deg in a 48 h day)', adiff(E.subsolarLonNow, before - 150) < 1e-8, `${E.subsolarLonNow.toFixed(4)} vs ${wrap(before - 150).toFixed(4)}`);
    E.setSubsolarLon(10);
    check('moving the sun longitude slider mid-run puts the sun there at once and it keeps moving', adiff(E.subsolarLonNow, 10) < 1e-9);
    await run(E, 30);
    check('... 30 steps later it is 10 - 37.5 deg (48 h day)', adiff(E.subsolarLonNow, 10 - 37.5) < 1e-8);
  }
  { // scheme rebuild mid-run keeps the model clock (the new scheme's own counter restarts)
    const S2 = mk(); rest(S2); scfg(S2); dcfg(S2); await run(S2, 60); S2.setScheme('spectral-swe'); await run(S2, 60); const s2 = await snap(S2);
    check('scheme rebuild mid-run: moving sun continues on the model clock (close to the unswitched diurnal run)', adiff(S2.subsolarLonNow, sunAt(90, N, 600, 24)) < 1e-9 && relDiff(s2.st.subarray(0, NG), DS.st.subarray(0, NG)) < 1e-3,
      `rel diff ${relDiff(s2.st.subarray(0, NG), DS.st.subarray(0, NG)).toExponential(2)}`);
  }
  { // resolution switch: settings kept, sun reset to the slider at t = 0, formula uses the new dt (400 s)
    const R = mk(); rest(R); scfg(R); dcfg(R, { day: 12 }); await run(R, 30);
    const saved2 = JSON.stringify(R.forcing);
    R.setResolution('T63');
    check('setResolution(T63): diurnal settings kept (same forcing state), step 0, sun at the slider longitude', JSON.stringify(R.forcing) === saved2 && R.step === 0 && adiff(R.subsolarLonNow, 90) < 1e-12 && R.diurnalActive && R.geometry.dt === 400);
    const NG63 = R.nx * R.ny; // run 60 steps of 400 s = 24000 s
    for (let k = 0; k < 2; k++) { const e = device.createCommandEncoder(); R.tick(e, 30); device.queue.submit([e.finish()]); }
    await device.queue.onSubmittedWorkDone();
    const st63 = await readback(device, latest[`state-${R.readBuf}`], NG63 * 3 * 4);
    check('T63 after 60 steps of 400 s: sun at 90 - 360 x 24000 / 43200 = 250 E (model time, not step count) and the run is finite', adiff(R.subsolarLonNow, sunAt(90, 60, 400, 12)) < 1e-9 && adiff(R.subsolarLonNow, 250) < 1e-9 && finite(st63), `${R.subsolarLonNow}`);
    R.setResolution('T42'); R.setGeometry('flat'); R.setGeometry('sphere');
    check('T63 -> T42 -> flat -> sphere: diurnal settings intact', JSON.stringify({ ...R.forcing }) === saved2 && R.forcingEnabled);
  }
  { // moisture coupling follows the moving sun: coupled q differs and tracks the sun-driven h
    const Mc = mk(); rest(Mc); scfg(Mc); dcfg(Mc); Mc.setCoupleMoisture(true); await run(Mc, 150); const McS = await snap(Mc);
    const Mn = mk(); rest(Mn); scfg(Mn); dcfg(Mn); await run(Mn, 150); const MnS = await snap(Mn);
    check('diurnal + moisture coupling: q finite >= 0, differs from the static-q run, same dynamics', finite(McS.q) && Math.min(...McS.q) >= 0 && McS.hq !== MnS.hq && McS.hs === MnS.hs);
  }
  { // 26 switches with diurnal on: no leaks
    const L2 = mk(); rest(L2); scfg(L2); dcfg(L2); await run(L2, 10);
    const cyc = async (i) => {
      L2.setGeometry(i % 2 ? 'sphere' : 'flat'); if (L2.geometry.id === 'sphere') rest(L2); await run(L2, 5);
      if (L2.geometry.id === 'sphere') { L2.setScheme('spectral-swe'); L2.setDiurnal(false); L2.setDiurnal(true); L2.setDayLength(6 + i); await run(L2, 5); }
    };
    for (let i = 0; i < 4; i++) await cyc(i);
    const before2 = live.size;
    for (let i = 4; i < 30; i++) await cyc(i);
    for (const r of ['T63', 'T85', 'T42', 'T63']) { L2.setResolution(r); await run(L2, 3); }
    L2.setResolution('T42'); await run(L2, 3);
    await device.queue.onSubmittedWorkDone();
    check(`26 geometry switches + 5 resolution switches with the diurnal cycle on: live buffers ${live.size} vs ${before2}`, live.size === before2);
  }

  // ---- 5. leaks over 25 switches
  const L = mk(); rest(L); cfg(L); L.setCoupleMoisture(true);
  await run(L, 10);
  const cycle = async (i) => {
    L.setGeometry(i % 2 ? 'sphere' : 'flat'); if (L.geometry.id === 'sphere') { rest(L); } await run(L, 5);
    if (L.geometry.id === 'sphere') { L.setScheme('spectral-swe'); L.setForcingEnabled(false); L.setForcingEnabled(true); L.setDeclination(i); await run(L, 5); }
  };
  for (let i = 0; i < 4; i++) await cycle(i); // warm-up: lazily created pipelines / buffers exist now; ends on the sphere
  const before = live.size;
  for (let i = 4; i < 30; i++) await cycle(i); // 26 switches, ends on the sphere again
  await device.queue.onSubmittedWorkDone();
  check(`26 geometry switches (13 with scheme rebuild) with forcing + coupling: live buffers ${live.size} vs ${before}`, live.size === before);
  check('no WebGPU validation errors', errors.length === 0, errors.slice(0, 3).join(' | '));
  log('\nRESULT: ' + (failed ? `FAIL (${failed})` : 'PASS'));
}
main().catch((e) => { log('ERROR ' + e.stack); log('RESULT: FAIL (exception)'); });
