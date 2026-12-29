// Long-run grid-scale diagnostic for the flat model (T14). Run headless, e.g.
//   node /tmp/t7b/run-page.mjs 'tests/flat-longrun.html?steps=30000' 900
// Query keys (defaults = the page's initial state, index.html / flat 'default' preset):
//   scheme=lax-friedrichs|rk4  layers=1|2  steps (even)  every (even, readback interval)
//   f beta H H2 gp nu4 Aeq tau sigma kevap kprec qsat lambda   (slider values)
//   preset=default|jets|rossby|moist   (README recipes 3/4 and the flat 'moisture-demo' preset; scheme is
//                                       NOT taken from the preset, set it with scheme=)
//   bound (PASS if max|h1| stays finite and below it for the whole run; default 5)
//   patch=name[,name]  string patches applied to the LF shader source (experiments, see PATCHES)
//   ab=1               A/B: pre-fix kernel (patch prefix) vs current, per-field max abs diff every `every` steps
import { createSimulation } from '../src/sim.js';
import { fft } from '../src/spectral/fft-cpu.js';

const out = document.getElementById('out');
const log = s => { out.textContent += s + '\n'; };
out.textContent = '';
const q = new URLSearchParams(location.search);

const PRESETS = {
  default: { f: 0, beta: 0, Aeq: 0.3, tau: 300, H: 0.25, H2: 0.25, gp: 0.02, nu4: 0.01, kevap: 0.01, kprec: 2,
             qsat: 1, sigma: 0.1, lambda: 0 },
  jets:    { f: 0.05, beta: 0, Aeq: 0.4, tau: 250 },               // README recipe 3 (f 0.05-0.08, tau 200-300)
  rossby:  { f: 0.05, beta: 0.01, Aeq: 0.4, tau: 200 },            // README recipe 4 (beta 0.010-0.020)
  moist:   { f: 0.03, beta: 0.002, Aeq: 0.3, tau: 1500, H: 0.08, H2: 0.08, kevap: 0.003, sigma: 0.2 }, // flat 'moisture-demo'
};
const P = { ...PRESETS.default, ...(PRESETS[q.get('preset') ?? 'default']) };
for (const k of Object.keys(PRESETS.default)) if (q.has(k)) P[k] = +q.get(k);
const scheme = q.get('scheme') ?? 'lax-friedrichs';
const layers = +(q.get('layers') ?? 2);
const STEPS = +(q.get('steps') ?? 30000);
const EVERY = +(q.get('every') ?? 1000);
const BOUND = +(q.get('bound') ?? 5);
if (STEPS % 2 || EVERY % 2) throw new Error('steps and every must be even');

// Experimental source patches for the LF kernel (label 'lf-compute'): [from, to] pairs.
const PATCHES = {
  // relaxation evaluated on the LF-averaged h1 instead of the centre value
  relaxavg: [['-(h1_c - h1_eq) / params.tau', '-(h1_avg - h1_eq) / params.tau']],
  // relaxation removed entirely
  norelax:  [['let dh1_relax = select(0.0, -(h1_c - h1_eq) / params.tau, params.tau > 0.0);', 'let dh1_relax = 0.0;']],
  // Coriolis on LF-averaged velocities
  coravg:   [['params.dt * f_eff * v1_c', 'params.dt * f_eff * v1_avg'], ['params.dt * f_eff * u1_c', 'params.dt * f_eff * u1_avg'],
             ['params.dt * f_eff * v2_c', 'params.dt * f_eff * v2_avg'], ['params.dt * f_eff * u2_c', 'params.dt * f_eff * u2_avg']],
  // experiment only (not adopted): Coriolis as an exact rotation by f_eff*dt applied after the LF update,
  // instead of forward Euler on centre values (|1 + i f dt| > 1 for every mode with |a| = 1)
  corrot: [[`  dst[u1o + j*nx + i] = u1_avg
                       - g * c * ((h1_r + h2_r) - (h1_l + h2_l))
                       + params.dt * f_eff * v1_c;
  dst[v1o + j*nx + i] = v1_avg
                       - g * c * ((h1_u + h2_u) - (h1_d + h2_d))
                       - params.dt * f_eff * u1_c;`, `  let th = params.dt * f_eff; let cr = cos(th); let sr = sin(th);
  let us1 = u1_avg - g * c * ((h1_r + h2_r) - (h1_l + h2_l));
  let vs1 = v1_avg - g * c * ((h1_u + h2_u) - (h1_d + h2_d));
  dst[u1o + j*nx + i] = cr * us1 + sr * vs1;
  dst[v1o + j*nx + i] = -sr * us1 + cr * vs1;`], [`    dst[u2o + j*nx + i] = u2_avg
                         - g * c * ((h1_r + h2_r) - (h1_l + h2_l))
                         - params.g_prime * c * (h2_r - h2_l)
                         + params.dt * f_eff * v2_c;
    dst[v2o + j*nx + i] = v2_avg
                         - g * c * ((h1_u + h2_u) - (h1_d + h2_d))
                         - params.g_prime * c * (h2_u - h2_d)
                         - params.dt * f_eff * u2_c;`, `    let us2 = u2_avg - g * c * ((h1_r + h2_r) - (h1_l + h2_l)) - params.g_prime * c * (h2_r - h2_l);
    let vs2 = v2_avg - g * c * ((h1_u + h2_u) - (h1_d + h2_d)) - params.g_prime * c * (h2_u - h2_d);
    dst[u2o + j*nx + i] = cr * us2 + sr * vs2;
    dst[v2o + j*nx + i] = -sr * us2 + cr * vs2;`]],
  // undo the T14 fix (back to the pre-fix centre-value relaxation), for before/after comparisons
  prefix:   [['-(h1_avg - h1_eq) / params.tau', '-(src[h1o + j*nx + i] - h1_eq) / params.tau']],
};
const patches = (q.get('patch') ?? '').split(',').filter(Boolean);

function fieldStats(a) {
  let m = 0, nonFinite = 0;
  for (let k = 0; k < a.length; k++) { const v = a[k]; if (!Number.isFinite(v)) nonFinite++; else if (Math.abs(v) > m) m = Math.abs(v); }
  return { max: m, nonFinite };
}

// Mode amplitudes of a 256x256 field (|Fhat|/N^2, so a pure (-1)^(i+j)*A field gives A at (pi,pi)).
function spectrum(a, N) {
  const re = new Float64Array(N * N), im = new Float64Array(N * N);
  for (let j = 0; j < N; j++) {
    const r = fft(a.subarray(j * N, (j + 1) * N), new Float64Array(N));
    re.set(r.re, j * N); im.set(r.im, j * N);
  }
  const colR = new Float64Array(N), colI = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) { colR[j] = re[j * N + i]; colI[j] = im[j * N + i]; }
    const r = fft(colR, colI);
    for (let j = 0; j < N; j++) { re[j * N + i] = r.re[j]; im[j * N + i] = r.im[j]; }
  }
  const amp = (k, l) => Math.hypot(re[l * N + k], im[l * N + k]) / (N * N);
  const h = N / 2;
  // largest amplitude in the grid-scale corner |k|,|l| >= 3N/8 (wavenumber >= 3pi/4) excluding (pi,pi) itself
  let cmax = 0, ck = 0, cl = 0;
  for (let l = 0; l < N; l++) for (let k = 0; k < N; k++) {
    const kk = Math.min(k, N - k), ll = Math.min(l, N - l);
    if (kk < 3 * N / 8 || ll < 3 * N / 8 || (k === h && l === h)) continue;
    const v = amp(k, l); if (v > cmax) { cmax = v; ck = k; cl = l; }
  }
  return { pp: amp(h, h), p0: amp(h, 0), zp: amp(0, h), corner: cmax, cornerAt: [ck, cl] };
}

async function readback(device, buf, bytes) {
  const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, stage, 0, bytes);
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

  // Builds a sim whose LF kernel has the given source patches; returns { sim, state } (state = 'state-0' buffer).
  function makeSim(patchList) {
    const captured = {};
    const origBuf = device.createBuffer.bind(device);
    const origMod = device.createShaderModule.bind(device);
    device.createBuffer = d => {
      const b = origBuf({ ...d, usage: d.usage | GPUBufferUsage.COPY_SRC });
      if (d.label) captured[d.label] = b;
      return b;
    };
    device.createShaderModule = d => {
      if (d.label === 'lf-compute' && patchList.length) {
        let code = d.code;
        for (const name of patchList) for (const [from, to] of PATCHES[name] ?? [['@@unknown patch ' + name, '']]) {
          if (!code.includes(from)) throw new Error(`patch ${name}: source text not found: ${from}`);
          code = code.split(from).join(to);
        }
        return origMod({ ...d, code });
      }
      return origMod(d);
    };
    let sim;
    try { sim = createSimulation(device, 'bgra8unorm', scheme); }
    finally { device.createBuffer = origBuf; device.createShaderModule = origMod; }
    sim.setLayerMode(layers === 1 ? 0 : 1);
    sim.setSigma(P.sigma); sim.setH(P.H); sim.setH2(P.H2); sim.setGPrime(P.gp); sim.setF(P.f); sim.setBeta(P.beta);
    sim.setNu4(P.nu4); sim.setAEq(P.Aeq); sim.setTau(P.tau);
    sim.setKEvap(P.kevap); sim.setKPrec(P.kprec); sim.setQSat(P.qsat); sim.setLambda(P.lambda);
    sim.reset();
    return { sim, state: captured['state-0'] };
  }
  const advance = async (sim, n) => {
    for (let t = 0; t < n; t += 50) {
      const enc = device.createCommandEncoder();
      sim.tick(enc, Math.min(50, n - t));
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
  };
  const N = 256, cells = N * N;

  // ab=1: run the pre-fix kernel (patch 'prefix') and the current kernel side by side; at each readback
  // report per-field max|current - prefix| and max|field| (resolved-scale impact of the T14 fix).
  if (q.get('ab')) {
    const A = makeSim(['prefix', ...patches]), B = makeSim(patches);
    const names = ['h1', 'u1', 'v1', 'h2', 'u2', 'v2'];
    log(`A/B: prefix vs current, scheme=${scheme} layers=${layers} params=${JSON.stringify(P)}`);
    log('  step  ' + names.map(n => `${n}: maxdiff / max|field|`.padEnd(30)).join(''));
    for (let s = EVERY; s <= STEPS; s += EVERY) {
      await advance(A.sim, EVERY); await advance(B.sim, EVERY);
      const a = await readback(device, A.state, cells * 24), b = await readback(device, B.state, cells * 24);
      let line = String(s).padStart(6) + '  ';
      names.forEach((n, k) => {
        let d = 0, m = 0;
        for (let c = k * cells; c < (k + 1) * cells; c++) { d = Math.max(d, Math.abs(a[c] - b[c])); m = Math.max(m, Math.abs(a[c])); }
        line += `${d.toExponential(2)} / ${m.toExponential(2)}`.padEnd(30);
      });
      log(line);
    }
    log(errors.length ? 'RESULT: FAIL GPU errors: ' + errors[0] : 'RESULT: PASS (A/B report)');
    return;
  }

  const { sim, state: stateBuf } = makeSim(patches);
  log(`scheme=${scheme} layers=${layers} steps=${STEPS} patch=[${patches}] params=${JSON.stringify(P)}`);
  log('  step    max|h1|    max|u1|    max|h2|   A(pi,pi)h1  A(pi,0)h1  A(0,pi)h1  cornerMax h1 @(k,l)   A(pi,pi)h2  A(pi,pi)u1');

  const rows = [];
  let ok = true;
  for (let s = 0; s <= STEPS; s += EVERY) {
    if (s > 0) await advance(sim, EVERY);
    const st = await readback(device, stateBuf, cells * 6 * 4);
    const h1 = st.subarray(0, cells), u1 = st.subarray(cells, 2 * cells), h2 = st.subarray(3 * cells, 4 * cells);
    const sh = fieldStats(h1), su = fieldStats(u1), s2 = fieldStats(h2);
    const sp = sh.nonFinite ? null : spectrum(h1, N);
    const sp2 = s2.nonFinite ? null : spectrum(h2, N), spu = su.nonFinite ? null : spectrum(u1, N);
    const row = { step: s, h1: sh.max, u1: su.max, h2: s2.max, nonFinite: sh.nonFinite + su.nonFinite + s2.nonFinite,
                  pp: sp?.pp, p0: sp?.p0, zp: sp?.zp, corner: sp?.corner, cornerAt: sp?.cornerAt, pp2: sp2?.pp, ppu: spu?.pp };
    rows.push(row);
    if (row.nonFinite || !(sh.max < BOUND)) ok = false;
    const e = v => v === undefined ? '       nan' : v.toExponential(3).padStart(10);
    log(`${String(s).padStart(6)} ${e(row.h1)} ${e(row.u1)} ${e(row.h2)}   ${e(row.pp)} ${e(row.p0)} ${e(row.zp)}  ${e(row.corner)} @(${row.cornerAt ?? '-'})  ${e(row.pp2)} ${e(row.ppu)}`);
    if (row.nonFinite) break;
  }
  if (errors.length) { ok = false; log('GPU errors: ' + errors.slice(0, 3).join(' | ')); }
  window.__rows = rows;
  log(`RESULT: ${ok ? 'PASS' : 'FAIL'} (max|h1| ${ok ? 'stayed' : 'did not stay'} finite and < ${BOUND})`);
}

main().catch(e => { console.error(e); log('RESULT: ERROR ' + e.message); });
