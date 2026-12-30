// Verification of the flat GFD demo presets (T11b): gravity-waves, geostrophic-adjustment, equatorial-kelvin,
// rossby-waves (src/geometries/flat.js). Each preset is applied exactly as main.js does (slider ids -> sim setters,
// then scheme / layers / moisture / display / gain), run headless, and checked against linear theory.
//   node /tmp/t7b/run-page.mjs 'tests/flat-demos.html' 900            all four
//   node /tmp/t7b/run-page.mjs 'tests/flat-demos.html?only=kelvin' 900
//   ...?explore=1&scheme=rk4&f=0&beta=0.004&H=0.25&sigma=0.05&tau=2000&steps=3000&every=250   raw run (rows printed)
// The flat model is linear: every diagnostic below is a linear-wave diagnostic.
import { createSimulation } from '../src/sim.js';

const out = document.getElementById('out');
const log = s => { out.textContent += s + '\n'; };
out.textContent = '';
const q = new URLSearchParams(location.search);
const N = 256, CELLS = N * N, DT = 0.4;

const SETTERS = {
  'f-slider': 'setF', 'beta-slider': 'setBeta', 'Aeq-slider': 'setAEq', 'tau-slider': 'setTau', 'H-slider': 'setH',
  'H2-slider': 'setH2', 'gp-slider': 'setGPrime', 'nu4-slider': 'setNu4', 'evap-slider': 'setKEvap',
  'prec-slider': 'setKPrec', 'qsat-slider': 'setQSat', 'sigma-slider': 'setSigma', 'lambda-slider': 'setLambda',
};
const SLIDER_STEP = { // from index.html (min, step): preset values must sit on the slider grid
  'f-slider': [0, 0.005, 0.2], 'beta-slider': [0, 0.002, 0.05], 'Aeq-slider': [0, 0.05, 1], 'tau-slider': [20, 20, 2000],
  'H-slider': [0.02, 0.01, 1], 'H2-slider': [0.02, 0.01, 1], 'gp-slider': [0, 0.01, 0.5], 'nu4-slider': [0, 0.005, 0.1],
  'sigma-slider': [0.03, 0.01, 0.2], 'speed-slider': [1, 1, 30], 'gain-slider': [1, 1, 40], 'evap-slider': [0, 0.001, 0.05],
  'prec-slider': [0, 0.1, 5], 'qsat-slider': [0.1, 0.1, 2], 'lambda-slider': [0, 0.005, 0.1],
};

async function readback(device, buf, offsetFloats, nFloats) {
  const stage = device.createBuffer({ size: nFloats * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, offsetFloats * 4, stage, 0, nFloats * 4);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(stage.getMappedRange().slice(0));
  stage.unmap(); stage.destroy();
  return o;
}

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU unavailable');
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener('uncapturederror', e => errors.push(e.error.message));

  // Build a sim in the state a preset leaves the page in. `over` = slider-id -> value overrides (tests only).
  function makeSim(presetId, over = {}, schemeOver) {
    const captured = {};
    const origBuf = device.createBuffer.bind(device);
    device.createBuffer = d => { const b = origBuf({ ...d, usage: d.usage | GPUBufferUsage.COPY_SRC }); if (d.label) captured[d.label] = b; return b; };
    let sim;
    try { sim = createSimulation(device, 'bgra8unorm', 'lax-friedrichs'); } finally { device.createBuffer = origBuf; }
    const p = sim.geometry.presets.find(x => x.id === presetId);
    if (!p) throw new Error('no preset ' + presetId);
    sim.setMoisture(p.moisture ?? true);
    sim.setLayerMode(p.layers === 1 ? 0 : 1);
    const sch = schemeOver ?? p.scheme; if (sch) sim.setScheme(sch);
    for (const [sid, v] of Object.entries({ ...p.values, ...over })) {
      if (sid === 'speed-slider') continue;
      const fn = SETTERS[sid]; if (!fn) throw new Error('preset uses unknown slider id ' + sid);
      sim[fn](v);
    }
    if (p.display !== undefined) sim.setDisplayMode(p.display);
    if (p.gain !== undefined) sim.setGain(p.gain);
    sim.reset();
    return { sim, p, buf: captured['state-0'] };
  }
  const advance = async (sim, n) => {
    for (let t = 0; t < n; t += 50) {
      const enc = device.createCommandEncoder();
      sim.tick(enc, Math.min(50, n - t));
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
  };
  // h1, u1, v1 (state must be at an even step so the ping-pong buffer index is 0)
  const readState = async (buf) => {
    const a = await readback(device, buf, 0, 3 * CELLS);
    return { h: a.subarray(0, CELLS), u: a.subarray(CELLS, 2 * CELLS), v: a.subarray(2 * CELLS, 3 * CELLS) };
  };
  const finite = a => { for (let k = 0; k < a.length; k++) if (!Number.isFinite(a[k])) return false; return true; };
  const maxAbs = a => { let m = 0; for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k])); return m; };
  const results = [];
  const check = (name, ok, detail) => { results.push(ok); log(`${ok ? 'PASS' : 'FAIL'} ${name}: ${detail}`); };

  // ---- preset schema sanity ------------------------------------------------------------------------------
  {
    const { sim } = makeSim('default');
    const ids = ['default', 'moisture-demo', 'basic-swe', 'gravity-waves', 'geostrophic-adjustment', 'equatorial-kelvin', 'rossby-waves'];
    let ok = true, msg = [];
    for (const id of ids) {
      const p = sim.geometry.presets.find(x => x.id === id);
      if (!p) { ok = false; msg.push('missing ' + id); continue; }
      if (typeof p.description !== 'string' || p.description.length < 40) { ok = false; msg.push(id + ': description'); }
      for (const [sid, v] of Object.entries(p.values)) {
        const st = SLIDER_STEP[sid];
        if (!st) { ok = false; msg.push(`${id}: unknown slider ${sid}`); continue; }
        const k = (v - st[0]) / st[1];
        if (v < st[0] - 1e-9 || v > st[2] + 1e-9 || Math.abs(k - Math.round(k)) > 1e-6) { ok = false; msg.push(`${id}: ${sid}=${v} off grid`); }
      }
    }
    check('preset schema (ids exist, descriptions, values on slider grid)', ok, ok ? ids.length + ' presets' : msg.join('; '));
  }

  const only = q.get('only');
  const want = k => !only || only.split(',').includes(k);

  // ---- explore: raw run printing max|h|, max|u| ---------------------------------------------------------
  if (q.get('explore')) {
    const over = {};
    const map = { f: 'f-slider', beta: 'beta-slider', H: 'H-slider', sigma: 'sigma-slider', tau: 'tau-slider', nu4: 'nu4-slider', H2: 'H2-slider' };
    for (const [k, sid] of Object.entries(map)) if (q.has(k)) over[sid] = +q.get(k);
    const { sim, buf } = makeSim(q.get('preset') ?? 'gravity-waves', over, q.get('scheme') ?? undefined);
    const steps = +(q.get('steps') ?? 3000), every = +(q.get('every') ?? 250);
    log('explore ' + JSON.stringify(over) + ' scheme=' + sim.scheme);
    for (let s = 0; s <= steps; s += every) {
      if (s) await advance(sim, every);
      const st = await readState(buf);
      let sw = 0, sx = 0, sy = 0, mx = 0;
      for (let j = 64; j < 192; j++) for (let i = 64; i < 192; i++) { const w = Math.max(st.h[j * N + i], 0); sw += w; sx += w * (i - 128); sy += w * (j - 128); mx = Math.max(mx, w); }
      log(`step ${s} t=${(s * DT).toFixed(0)} max|h|=${maxAbs(st.h).toExponential(3)} max|u|=${maxAbs(st.u).toExponential(3)} finite=${finite(st.h)} centroid(h+, box 128)=(${(sx / sw).toFixed(1)}, ${(sy / sw).toFixed(1)}) max h in box ${mx.toFixed(3)}`);
    }
    log('RESULT: ' + (errors.length ? 'FAIL ' + errors[0] : 'PASS (explore)'));
    return;
  }

  // ---- 1. gravity-waves: ring radius = c t, isotropy -----------------------------------------------------
  if (want('gravity')) {
    const { sim, p, buf } = makeSim('gravity-waves');
    const H = p.values['H-slider'], c = Math.sqrt(H), sig = p.values['sigma-slider'] * N;
    log(`-- gravity-waves: scheme=${sim.scheme} H=${H} c=${c} sigma=${sig.toFixed(1)} cells`);
    const cx = N / 2, cy = N / 2;
    let prev = 0, allOk = true; const rr = [];
    for (const steps of [250, 400, 550]) { // t = 100, 160, 220: ring at ~60-120 cells (< 128, before it wraps)
      await advance(sim, steps - prev); prev = steps;
      const { h } = await readState(buf);
      // radial profile (1-cell bins) of the azimuthal mean; ring radius = location of the max of the mean profile
      const prof = new Float64Array(128), cnt = new Float64Array(128);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const r = Math.hypot(i - cx, j - cy), b = Math.round(r); if (b < 128) { prof[b] += h[j * N + i]; cnt[b]++; }
      }
      let rb = 0, mb = -1e9;
      for (let b = 8; b < 127; b++) { const v = prof[b] / cnt[b]; if (v > mb) { mb = v; rb = b; } }
      const y0 = prof[rb - 1] / cnt[rb - 1], y1 = prof[rb] / cnt[rb], y2 = prof[rb + 1] / cnt[rb + 1];
      const rpk = rb + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2);
      // isotropy: ring radius along +x, -x, +y, -y rays
      const rays = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([dx, dy]) => {
        let best = 0, bv = -1e9;
        for (let r = 8; r < 120; r++) { const v = h[(cy + dy * r) * N + (cx + dx * r)]; if (v > bv) { bv = v; best = r; } }
        return best;
      });
      rr.push({ t: steps * DT, r: rpk });
      const ok = (steps > 400 || Math.max(...rays) - Math.min(...rays) <= 2) && finite(h);
      allOk = allOk && ok;
      log(`   t=${steps * DT}: ring peak radius ${rpk.toFixed(1)} (c*t = ${(c * steps * DT).toFixed(1)}), axis rays ${rays}, ring peak ${mb.toFixed(4)}`);
    }
    // the peak of a thick (sigma ~ 25) 2D ring sits at c t + a constant offset (~ sigma/3); the SPEED is the clean check
    const speed = (rr[1].r - rr[0].r) / (rr[1].t - rr[0].t); // 3rd sample (r~124) is inside the self-interference zone, shown for information only
    log(`   ring-peak speed ${speed.toFixed(4)} vs c ${c} (ratio ${(speed / c).toFixed(4)}), offset r - c t = ${(rr[0].r - c * rr[0].t).toFixed(1)}`);
    allOk = allOk && Math.abs(speed / c - 1) < 0.03;
    check('gravity-waves ring expands at c, isotropic', allOk, 'speed within 3% of sqrt(H); four axis rays agree within 2 cells');
  }

  // ---- 2. geostrophic-adjustment --------------------------------------------------------------------------
  // theory: linear PV conservation -> balanced h^ = h0^/(1 + k^2 L_R^2); centre value by radial quadrature (infinite plane)
  const retTheory = (sig, LR) => {
    let s = 0; const dk = 1e-4;
    for (let k = dk / 2; k < 40 / sig; k += dk) s += k * Math.exp(-k * k * sig * sig / 4) / (1 + k * k * LR * LR) * dk;
    return sig * sig / 2 * s;
  };
  if (want('adjust')) {
    const base = makeSim('geostrophic-adjustment');
    const v = base.p.values, f = v['f-slider'], H = v['H-slider'], c = Math.sqrt(H), LR = c / f;
    log(`-- geostrophic-adjustment: scheme=${base.sim.scheme} f=${f} H=${H} c=${c} L_R=${LR} cells, preset sigma=${v['sigma-slider']} (${(v['sigma-slider'] * N).toFixed(1)} cells)`);
    const T = 200, steps = T / DT; // ring at 100 cells (radius < 128): centre has had 10 inertial periods (2 pi/f = 126)
    const sigmas = [0.03, 0.06, 0.1, 0.2];
    const ret = {};
    for (const sg of sigmas) {
      for (const tau of [0, v['tau-slider']]) { // tau 0 = relaxation off (slider cannot; setter can): clean physics
        const { sim, buf } = makeSim('geostrophic-adjustment', { 'sigma-slider': sg, 'tau-slider': tau });
        await advance(sim, steps);
        const { h } = await readState(buf);
        let s = 0, n = 0;
        for (let j = 128 - 3; j <= 128 + 3; j++) for (let i = 128 - 3; i <= 128 + 3; i++) if (Math.hypot(i - 128, j - 128) <= 3) { s += h[j * N + i]; n++; }
        ret[`${sg}/${tau}`] = s / n;
      }
      const th = retTheory(sg * N, LR);
      log(`   sigma=${sg} (${(sg * N).toFixed(1)} cells, sigma/L_R=${(sg * N / LR).toFixed(2)}): retained h(centre r<=3)/h0 at t=${T}: measured ${ret[`${sg}/0`].toFixed(3)} (tau off), ${ret[`${sg}/${v['tau-slider']}`].toFixed(3)} (preset tau; e^(-t/tau)=${Math.exp(-T / v['tau-slider']).toFixed(3)}); theory ${th.toFixed(3)}`);
      ret[`th${sg}`] = th;
    }
    const small = ret['0.03/0'], large = ret['0.2/0'], mid = ret['0.1/0'];
    const okTheory = sigmas.every(sg => Math.abs(ret[`${sg}/0`] - ret[`th${sg}`]) < 0.06 + 0.1 * ret[`th${sg}`]);
    check('adjustment retention matches balanced-state theory (tau off)', okTheory, 'tolerance 0.06 + 10% (finite domain, ring/inertial oscillations, 3-cell averaging)');
    check('small bump radiates away, large bump stays', small < 0.35 && large > 0.8 && small < mid && mid < large, `small ${small.toFixed(2)} < 0.35, large ${large.toFixed(2)} > 0.8, monotonic in sigma (mid ${mid.toFixed(2)})`);
    // preset sigma run: balanced vortex has the right ring structure (cyclostrophic nonsense excluded): max |u| ~ geostrophic
    const { sim, buf } = makeSim('geostrophic-adjustment');
    await advance(sim, steps);
    const st = await readState(buf);
    check('preset run finite, no GPU errors', finite(st.h) && errors.length === 0, `max|h|=${maxAbs(st.h).toFixed(3)} max|u|=${maxAbs(st.u).toFixed(4)}`);
  }

  // ---- 3. equatorial-kelvin -----------------------------------------------------------------------------------
  if (want('kelvin')) {
    const { sim, p, buf } = makeSim('equatorial-kelvin');
    const v = p.values, H = v['H-slider'], beta = v['beta-slider'], c = Math.sqrt(H), Req = Math.sqrt(c / beta);
    const LAP = N / c / DT; // steps per lap at speed c
    log(`-- equatorial-kelvin: scheme=${sim.scheme} H=${H} c=${c} beta=${beta} f=${v['f-slider']} sigma=${(v['sigma-slider'] * N).toFixed(1)} cells, R_eq=${Req.toFixed(2)}, lap=${LAP.toFixed(0)} steps (t=${(N / c).toFixed(0)})`);
    const J0 = N / 2;
    const STEPS = +(q.get('ksteps') ?? 3000), EVERY = 100;
    let xk = null; const track = [];
    let seamMax = [], bandMax = [], eqMax = [], okFinite = true;
    let lapProfile = null; const early = [];
    for (let s = EVERY; s <= STEPS; s += EVERY) {
      await advance(sim, EVERY);
      const st = await readState(buf), h = st.h;
      if (!finite(h)) { okFinite = false; log(`   non-finite at step ${s}`); break; }
      const row = i => h[J0 * N + ((i % N) + N) % N];
      // eastward tracker: first (step 300 = t 120, pulse at ~ +60) global max of the row east of centre, then continuity
      if (xk === null) {
        if (s === 300) { let b = 0, bv = -1e9; for (let d = 20; d < 120; d++) { if (row(J0 + d) > bv) { bv = row(J0 + d); b = d; } } xk = J0 + b; }
      } else {
        const lo = Math.round(xk) + 1, hi = Math.round(xk + c * EVERY * DT * 1.6);
        let b = lo, bv = -1e9; for (let i = lo; i <= hi; i++) if (row(i) > bv) { bv = row(i); b = i; }
        // parabolic refinement
        const y0 = row(b - 1), y1 = row(b), y2 = row(b + 1);
        xk = b + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2);
      }
      // quantities: equatorial amplitude at tracked peak, polar/seam band amplitude, band 40<|y|<128 (excl. seam), seam rows
      let sm = 0, bm = 0;
      for (let j = 0; j < N; j++) { const y = Math.abs(j - J0); for (let i = 0; i < N; i++) { const a = Math.abs(h[j * N + i]); if (y >= 100) sm = Math.max(sm, a); else if (y >= 40) bm = Math.max(bm, a); } }
      seamMax.push(sm); bandMax.push(bm);
      if (xk !== null) {
        const ib = Math.round(xk) % N, amp = row(ib);
        track.push({ s, t: s * DT, x: xk, amp });
        if (s === 400 || s === 600) { // before the Kelvin pulse meets the westward waves that wrapped round the domain (step ~640)
          early.push({ s, ib, amp, prof: Array.from({ length: 81 }, (_, k) => h[(J0 - 40 + k) * N + ib]), uh: st.u[J0 * N + ib] / amp,
                       vmax: Math.max(...Array.from({ length: 7 }, (_, k) => Math.abs(st.v[(J0 - 3 + k) * N + ib]))) });
        }
        if (q.get('kdbg') && s % 200 === 0) {
          const pr = [0, 5, 10, 15, 20, 30].map(d => ((h[(J0 + d) * N + ib] + h[(J0 - d) * N + ib]) / 2 / h[J0 * N + ib]).toFixed(3)).join(' ');
          log(`   dbg step ${s} peak i=${ib} h=${amp.toFixed(3)} u/h=${(st.u[J0 * N + ib] / amp).toFixed(3)} max|v|(rows+-3)=${maxAbs(Array.from({ length: 7 * 3 }, (_, k) => st.v[(J0 - 3 + (k % 7)) * N + ((ib + Math.floor(k / 7) - 1 + N) % N)]))} xsec ${pr}`);
        }
        if (s === Math.round(LAP / EVERY) * EVERY || (!lapProfile && s >= LAP)) { // cross-section through the peak at ~ one lap
          lapProfile = { s, ib, prof: Array.from({ length: 81 }, (_, k) => h[(J0 - 40 + k) * N + ib]), amp };
        }
      }
      eqMax.push(maxAbs(h));
    }
    // regression of unwrapped x vs t (the tracker is continuity-based so xk is already unwrapped from the continuity window)
    const T = track.map(r => r.t), X = track.map(r => r.x);
    const n = T.length, mt = T.reduce((a, b) => a + b) / n, mx = X.reduce((a, b) => a + b) / n;
    let sxy = 0, sxx = 0; for (let k = 0; k < n; k++) { sxy += (T[k] - mt) * (X[k] - mx); sxx += (T[k] - mt) ** 2; }
    const speed = sxy / sxx;
    const lapsDone = (X[n - 1] - X[0]) / N;
    log('   tracked eastward peak (step, t, x unwrapped, h at peak):');
    log('   ' + track.filter((_, k) => k % 3 === 0).map(r => `${r.s}:${r.x.toFixed(1)}:${r.amp.toFixed(4)}`).join('  '));
    log(`   fitted eastward speed ${speed.toFixed(4)} vs c ${c} -> measured/theory ${(speed / c).toFixed(4)}; total eastward travel ${(X[n - 1] - X[0]).toFixed(0)} cells after t=${T[0]}..${T[n - 1]}; passes of the periodic seam in x: ${((X[n - 1]) / N).toFixed(2)} laps from origin at 128 (x_end=${X[n - 1].toFixed(0)})`);
    check('Kelvin eastward speed = sqrt(H) (|ratio-1| < 3%)', Math.abs(speed / c - 1) < 0.03, `ratio ${(speed / c).toFixed(4)}`);
    const a0 = track[0].amp, aLap = track.find(r => r.x >= track[0].x + N)?.amp;
    check('Kelvin peak wraps the periodic x domain >= 1 lap and the tracked peak keeps >= 50% of its t=120 value (peak includes superposed waves after the first crossing)', aLap !== undefined && aLap / a0 > 0.5, aLap === undefined ? 'did not complete a lap' : `amp after one lap / amp at t=120: ${(aLap / a0).toFixed(3)} (preset tau decay alone e^(-${(N / c).toFixed(0)}/${v['tau-slider']})=${Math.exp(-N / c / v['tau-slider']).toFixed(3)})`);
    {
      // meridional structure of the Kelvin pulse before the first crossing with the westward waves (steps 400, 600)
      const fitW = pr => { const mid = 40; let sy4 = 0, sl = 0;
        for (let d = 1; d <= Math.min(20, Math.round(2 * Req)); d++) { const r = (pr[mid + d] + pr[mid - d]) / 2 / pr[mid]; if (r > 0.02) { sy4 += d ** 4; sl += d * d * (-Math.log(r)); } }
        return 1 / Math.sqrt(2 * sl / sy4); }; // -ln r = y^2/(2 W^2)
      let okW = true;
      for (const e of early) {
        const W = fitW(e.prof);
        log(`   step ${e.s}: peak i=${e.ib} h=${e.amp.toFixed(4)}  u/h at peak ${e.uh.toFixed(3)} (Kelvin: g/c = ${(1 / c).toFixed(3)}),  max|v| within 3 rows ${e.vmax.toExponential(1)}`);
        log(`      h(y)/h(0), y=0,5,10,15,20,30: ` + [0, 5, 10, 15, 20, 30].map(d => ((e.prof[40 + d] + e.prof[40 - d]) / 2 / e.prof[40]).toFixed(3)).join(' ') + `   Kelvin theory exp(-beta y^2/(2c)): ` + [0, 5, 10, 15, 20, 30].map(d => Math.exp(-beta * d * d / (2 * c)).toFixed(3)).join(' '));
        log(`      fitted width W ${W.toFixed(2)} vs R_eq = sqrt(c/beta) ${Req.toFixed(2)} (ratio ${(W / Req).toFixed(3)})`);
        okW = okW && Math.abs(W / Req - 1) < 0.1 && Math.abs(e.uh * c - 1) < 0.05 && e.vmax < 0.02 * e.amp;
      }
      check('Kelvin structure before first wrap-around crossing: width = sqrt(c/beta) within 10%, u = (g/c) h within 5%, v ~ 0', okW && early.length === 2, 'steps 400 and 600');
      const dec = early[1].amp / early[0].amp, thd = Math.exp(-200 * DT / v['tau-slider']);
      check('Kelvin amplitude decay t=160 -> 240 matches tau relaxation alone (within 3%)', Math.abs(dec / thd - 1) < 0.03, `ratio ${dec.toFixed(4)} vs e^(-80/tau) ${thd.toFixed(4)}`);
    }
    // seam contamination: largest |h| anywhere with |y| >= 100 (rows 28.. and ..228: 28 rows from the seam), and 40 <= |y| < 100
    const lapIdx = Math.round(LAP / EVERY) - 1;
    log(`   max|h| per 100 steps over the whole run: ` + eqMax.filter((_, k) => k % 3 === 2).map(x => x.toFixed(3)).join(' '));
    log(`   max|h| in |y|>=100 band (near seam): ` + seamMax.filter((_, k) => k % 3 === 2).map(x => x.toExponential(1)).join(' '));
    log(`   max|h| in 40<=|y|<100 band:          ` + bandMax.filter((_, k) => k % 3 === 2).map(x => x.toExponential(1)).join(' '));
    check('Kelvin run stays finite and bounded (max|h| <= initial 1)', okFinite && Math.max(...eqMax) <= 1.0 && errors.length === 0, `steps ${STEPS}, max|h| over run ${Math.max(...eqMax).toFixed(3)}`);
    check('seam band |y|>=100 max|h| at 1 lap << equatorial peak (< 10%)', Math.max(...seamMax.slice(0, lapIdx + 1)) < 0.1 * aLap, `seam max over steps 0..${(lapIdx + 1) * EVERY} ${Math.max(...seamMax.slice(0, lapIdx + 1)).toExponential(2)}, Kelvin peak ${aLap.toFixed(4)}`);
  }

  // ---- 4. rossby-waves ----------------------------------------------------------------------------------------
  if (want('rossby')) {
    const { sim, p, buf } = makeSim('rossby-waves');
    const v = p.values, f = v['f-slider'], beta = v['beta-slider'], H = v['H-slider'], c = Math.sqrt(H), LR = c / f, sig = v['sigma-slider'] * N;
    log(`-- rossby-waves: scheme=${sim.scheme} f0=${f} beta=${beta} H=${H} c=${c} L_R=${LR.toFixed(2)} sigma=${sig.toFixed(1)} cells`);
    const STEPS = +(q.get('rsteps') ?? 4000), EVERY = 200, J0 = N / 2;
    const BAND = 24; // rows J0 +- BAND averaged (f_eff = f +- beta*BAND)
    const modes = [1, 2, 3, 4];
    const phase = Object.fromEntries(modes.map(m => [m, []]));
    const cent = []; // x centroid of the (positive) h anomaly near the centre
    const fmt = [];
    let okFinite = true;
    for (let s = 0; s <= STEPS; s += EVERY) {
      if (s) await advance(sim, EVERY);
      const { h } = await readState(buf);
      if (!finite(h)) { okFinite = false; break; }
      const rowavg = new Float64Array(N);
      for (let j = J0 - BAND; j <= J0 + BAND; j++) for (let i = 0; i < N; i++) rowavg[i] += h[j * N + i] / (2 * BAND + 1);
      for (const m of modes) {
        let re = 0, im = 0; for (let i = 0; i < N; i++) { re += rowavg[i] * Math.cos(2 * Math.PI * m * i / N); im -= rowavg[i] * Math.sin(2 * Math.PI * m * i / N); }
        phase[m].push({ s, t: s * DT, ph: Math.atan2(im, re), amp: Math.hypot(re, im) * 2 / N });
      }
      // centroid of rowavg^+ within +-64 of the centre
      let sw = 0, sx = 0; for (let d = -64; d <= 64; d++) { const w = Math.max(rowavg[J0 + d], 0); sw += w; sx += w * d; }
      cent.push({ t: s * DT, dx: sx / sw });
    }
    // phase of e^{-i k x} DFT coefficient: wave cos(k(x - x0)) -> coefficient phase = -k x0 ... unwrap, speed = d(x0)/dt = -(d ph/dt)/k * (-1)
    const res = {};
    log('   mode m (k=2 pi m/256): fitted westward speed (cells/time, + = westward) from the phase of the row-averaged (|y|<=' + BAND + ') h, steps from t=' + (800 * DT).toFixed(0) + ' onwards; theory beta/(k^2+L_R^-2) [ky=0]; with ky from the bump width');
    for (const m of modes) {
      const k = 2 * Math.PI * m / N;
      const arr = phase[m].filter(r => r.s >= 800); // let the adjustment (gravity waves, inertial oscillations) finish
      // unwrap
      let up = arr.map(r => r.ph); for (let i = 1; i < up.length; i++) { while (up[i] - up[i - 1] > Math.PI) up[i] -= 2 * Math.PI; while (up[i] - up[i - 1] < -Math.PI) up[i] += 2 * Math.PI; }
      const tt = arr.map(r => r.t), n = tt.length, mt = tt.reduce((a, b) => a + b) / n, mu = up.reduce((a, b) => a + b) / n;
      let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (tt[i] - mt) * (up[i] - mu); sxx += (tt[i] - mt) ** 2; }
      const dph = sxy / sxx; // d(phase)/dt ; DFT phase of cos(k(x-x0)) is -k x0 -> x0' = -dph/k ; westward speed = dph/k
      const west = dph / k;
      const th0 = beta / (k * k + 1 / (LR * LR));
      const ky = 1 / sig; // Gaussian bump meridional scale
      const th1 = beta / (k * k + ky * ky * 2 + 1 / (LR * LR)); // exp(-y^2/sig^2) has rms wavenumber sqrt(2)/sig
      res[m] = { west, th0, th1, ampRatio: arr[arr.length - 1].amp / arr[0].amp, drift: west * (STEPS * DT) };
      log(`   m=${m} k=${k.toFixed(4)} (wavelength ${(N / m).toFixed(0)}): measured ${west.toFixed(4)}  theory(ky=0) ${th0.toFixed(4)} (err ${(100 * (west / th0 - 1)).toFixed(1)}%)  theory(ky~sqrt2/sigma) ${th1.toFixed(4)} (err ${(100 * (west / th1 - 1)).toFixed(1)}%)  amplitude ratio late/early ${res[m].ampRatio.toFixed(2)}`);
    }
    const c0 = cent.filter(r => r.t >= 800 * DT);
    log('   centroid x-offset of h anomaly (cells) vs t: ' + cent.filter((_, k) => k % 2 === 0).map(r => `${r.t.toFixed(0)}:${r.dx.toFixed(1)}`).join('  '));
    // pass criterion: ky=0 theory within 12% for the longest waves (the row average is not an exact normal mode: f varies
    // by +-beta*band and the seam; see log), all modes westward; the preset's visible drift of the pattern
    const m1 = res[1], m2 = res[2];
    check('Rossby phase propagates WESTWARD for all tracked modes', modes.every(m => res[m].west > 0), modes.map(m => res[m].west.toFixed(4)).join(' '));
    check('Rossby phase speed m=1,2,3 within 12% of beta/(k^2+L_R^-2)', modes.slice(0, 3).every(m => Math.abs(res[m].west / res[m].th0 - 1) < 0.12), 'errors ' + modes.slice(0, 3).map(m => (100 * (res[m].west / res[m].th0 - 1)).toFixed(1) + '%').join(', ') + ' (ky=0 theory; row-averaged band is not an exact normal mode, see notes)');
    const drift = c0[c0.length - 1].dx - c0[0].dx;
    const c800 = cent.find(r => r.t >= 800);
    check('h anomaly centroid has drifted westward by >= 0.75 sigma at t=800', okFinite && c800.dx < -0.75 * sig, `centroid shift ${c800.dx.toFixed(1)} cells at t=${c800.t} (sigma ${sig.toFixed(1)}); at t=${c0[c0.length - 1].t}: ${c0[c0.length - 1].dx.toFixed(1)}`);
    check('Rossby run finite, no GPU errors', okFinite && errors.length === 0, errors[0] ?? 'ok');
  }

  if (errors.length) { results.push(false); log('GPU errors: ' + errors.slice(0, 3).join(' | ')); }
  window.__results = results;
  const bad = results.filter(x => !x).length;
  log(`RESULT: ${bad ? 'FAIL' : 'PASS'} (${results.length - bad}/${results.length} checks)`);
}
main().catch(e => { console.error(e); log('RESULT: ERROR ' + e.message + '\n' + e.stack); });
