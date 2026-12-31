// Spectral shallow-water scheme on the sphere (T7b): GPU port of src/spectral/swe-sphere-cpu.js
// (vorticity-divergence form, spectral transform method, classical RK4 + integrating-factor
// hyperdiffusion filter once per step). Kernels: src/spectral/swe-sphere.wgsl (math and layouts
// documented there and in swe-sphere-cpu.js).
//
// createSpectralSWE(device, ctx) -> { tick(encoder, substeps), readBuf, setCur(c), destroy(), ... }
//   ctx: { bufs, nx, ny }  (as passed by sim.js; paramsBuf/metricBuf are ignored) plus optional
//        precip (tracer precipitation-rate grid buffer, NG f32; latent heating; a zero dummy if absent),
//        precipRateScale (1/s per unit of the precip rate's time unit; default 1, sphere tracer 1/3600),
//        T (default floor((nx-1)/3)), dt (s, default 600), a, g (default SPHERE_EARTH),
//        filter ({K, p} | null; default K = 1/(3 h), p = 4, same as the T7a CPU solver).
//   nx = nlon (power of two), ny = nlat (Gaussian rows, j = 0 southernmost).
//
// Shared state buffer bufs[0] (6 blocks of nx*ny f32, block b at float offset b*nx*ny, row-major
// [j*nlon + i]):
//   INPUT  (read on setCur(0), written by the geometry's IC upload):
//     block 0 = free-surface height h (m), 1 = u (m/s), 2 = v (m/s),
//     block 4 = surface height h_s (m; 0 if no topography), 5 = Coriolis parameter f (1/s, full grid,
//     e.g. 2 Omega sin(phi), or the rotated f for Williamson case 2 with alpha != 0).
//   OUTPUT (written after every tick and after setCur(0)):
//     block 0 = h (m) = (PhiBar + Phi')/g + h_s(T-truncated), 1 = u, 2 = v, 3 = zeta (1/s, diagnostic).
//   Blocks 4 and 5 are never written by the scheme. bufs[1] is not used. readBuf is always 0.
// setCur(0): (re)initialize the spectral state by analysing the grid IC in bufs[0] (this is what
//   sim.reset() calls after uploadIC; it is also called once by the constructor, because sim.js does
//   not call setCur after building a scheme). PhiBar = area mean of g (h - h_s) (computed on the GPU).
// refreshCoriolis(): re-read f (block 5) into the scheme's cached copy without touching the state
//   (f is cached at setCur(0); rewriting block 5 alone has no effect until this is called).
// setLambda(lambda): latent heating (T8d), lambda = metres of depth per unit q precipitated. While
//   lambda != 0 each step first analyses g lambda precipRateScale P (P = ctx.precip, the tracer's
//   rate from the previous tracer step) with the (0,0) coefficient dropped and adds it to d Phi'/dt in
//   all 4 stages: d Phi'/dt += g lambda (P/s - area mean). Phi'_00 (mass) is unaffected. lambda = 0
//   records no extra dispatches and uses the unmodified T7b fwd_tend pipelines (override LATENT = false),
//   so results are bit-identical; the LATENT pipelines are compiled on the first lambda != 0.
// setForcing({ enabled, tauRad, tauDrag, phiEqSpec }): radiative relaxation + linear drag (T13a;
//   docs/SPEC-T13-forcing.md, CPU reference swe-sphere-cpu.js applyForcing). Partial updates: omitted keys
//   keep their previous value. tauRad / tauDrag in s (<= 0, null or Infinity = that process off);
//   phiEqSpec = spectral Phi_eq' (m^2/s^2) in the triangular interleaved layout (length debug.SF; f64 or
//   f32 array, e.g. from src/spectral/forcing.js buildPhiEqSpec({ T, nlat, nlon, ... })) or a callback
//   ({ T, nlat, nlon, a, g }) -> such an array; its (0,0) coefficient is set to 0 (mass conserved).
//   While enabled and at least one tau is finite, each step records ONE extra dispatch after the last RK4
//   stage (after the filter, before the synthesis of s_{n+1}) of a separate, lazily compiled shader module
//   (swe-forcing.wgsl): Phi' -= kr (Phi' - Phi_eq'), zeta, delta -= kd (zeta, delta), k = 1 - e^{-dt/tau}.
//   Otherwise nothing extra is recorded and the T7b pipelines run unchanged (bit-identical). Each call
//   re-uploads the 2 rate floats; a new phiEqSpec uploads SF floats. Takes effect from the next recorded step.
//   forcingEnabled (getter) = whether the forcing dispatch is currently recorded; forcing = current settings.
//   Diurnal cycle (T13b): setForcing({ diurnal: { enabled, dayLength (s), lon0 (rad) } }) with phiEqSpec = the point-sun
//   spectrum for subsolar longitude 0 (forcing.js; with the sun at lon0 at t = 0 and moving WEST, lonS(t) = lon0 - 2 pi
//   t/dayLength). While enabled the forcing dispatch is the separate kernel swe-forcing-diurnal.wgsl (lazily compiled) which
//   rotates the spectrum, c_l^m e^{-i m lonS}, from a per-step table of (cos, sin)(m lonS) made in float64 from the ABSOLUTE
//   model time of the step midpoint (n + 1/2) dt (no accumulation, no f32 argument error). Step index n: tick(encoder,
//   substeps, step0) takes the index of the first recorded step (sim.js passes its step counter, so the sun follows the
//   model clock across scheme rebuilds); without step0 an internal counter (steps recorded since setCur(0)) is used.
//   Each recorded step writes its table into a ring of 4096 slots (queue.writeBuffer at record time) that the kernel reads
//   with a dynamic offset: any number of substeps per encoder (<= 4096) is exact. Diurnal off = the static kernel and
//   the unchanged step lists (bit-identical to before T13b).
// addPhiSpec(spec) (T20 click-to-perturb; docs/SPEC-T20-perturb.md): Phi' += spec (spectral, m^2/s^2, triangular interleaved
//   layout, length debug.SF, f64 or f32) between two steps, the (0,0) coefficient skipped (mass untouched); then the state is
//   re-synthesised and the output grid rewritten, so the next frame / the next step see it. Own lazily compiled module
//   (swe-perturb.wgsl) and buffer, own command buffer on device.queue (queue order: after every earlier tick, before the next).
//   Never called = nothing is created and nothing changes in the step lists (bit-identical).
// setCur(1): ignored (there is no second buffer; sim.setScheme passes the previous scheme's readBuf,
//   which is always 0 on the sphere).
//
// Cost per RK4 step (T42): 20 compute dispatches in ONE compute pass per tick (+1 output dispatch per
// tick); all buffers, pipelines and bind groups are created once. The stage-1 synthesis is reused from
// the previous step's end-of-step synthesis (which is also what the output kernel reads).
//
// RK4: src/shaders/blend.wgsl is NOT reused: it is bound to the flat Params uniform (length
// width*height*6, flat dt) and would add 4 dispatches + 4 full passes over the state per step. The RK4
// stage combination is instead fused into the spectral tendency kernel (fwd_tend: each thread owns one
// coefficient and has its tendency in registers), and the filter into the last stage.
// setCur(0) submits its own command buffer on device.queue (queue order keeps it after uploadIC's
// writeBuffer and before the next tick's submit).
//
// .debug (validation only, used by tests/swe-sphere-gpu.html, tests/forcing-gpu.html): buffers, offs,
//   loadCase, loadState, encodeStage0, encodeStep (includes the forcing dispatch while forcing is on;
//   keep=true writes per-stage spectral intermediates to the work buffer at offs.dbg: per stage 7 fields
//   divEta, curlEta, divPhi, keSpec, dzeta, ddelta, dphi), encodeForcing (the forcing step alone),
//   forcingBuffer (getter), dispatches.

import sweWGSL from '../spectral/swe-sphere.wgsl?raw';
import forcingWGSL from '../spectral/swe-forcing.wgsl?raw';
import perturbWGSL from '../spectral/swe-perturb.wgsl?raw';
import forcingDiurnalWGSL from '../spectral/swe-forcing-diurnal.wgsl?raw';
import { sunLon, rotationTable } from '../spectral/forcing.js';
import { createFFT } from '../spectral/fft.js';
import { buildLegendre, triSize, specOffset } from '../spectral/legendre-cpu.js';
import { validateSHT } from '../spectral/sht-cpu.js';

// Same constants as swe-sphere-cpu.js EARTH (not imported, to keep the CPU solver out of the bundle).
export const SPHERE_EARTH = { a: 6.37122e6, Omega: 7.292e-5, g: 9.80616 };
export const SPECTRAL_SWE_DEFAULTS = { dt: 600, filter: { K: 1 / (3 * 3600), p: 4 } };

export function createSpectralSWE(device, ctx) {
  const { bufs, nx, ny } = ctx;
  const nlon = nx, nlat = ny;
  const T = ctx.T ?? Math.floor((nlon - 1) / 3);
  validateSHT({ T, nlat, nlon });
  if (nlat % 2) throw new Error('spectral-swe: nlat must be even (north/south folding in swe-sphere.wgsl)');
  const dt = ctx.dt ?? SPECTRAL_SWE_DEFAULTS.dt;
  const a = ctx.a ?? SPHERE_EARTH.a, g = ctx.g ?? SPHERE_EARTH.g;
  const filter = ctx.filter === undefined ? SPECTRAL_SWE_DEFAULTS.filter : ctx.filter;

  const L = buildLegendre(T, nlat);
  const ntri = triSize(T), SF = 2 * ntri, NG = nlat * nlon, NBINS = nlon / 2 + 1, FSPEC = nlat * NBINS * 2;
  const SLOT = Math.ceil(3 * SF / 64) * 64; // work-buffer slot stride (floats), 256-byte aligned
  const fft = createFFT(device, { n: nlon, batch: 5 * nlat, wg: Math.min(256, Math.max(64, nlon / 2)) });

  // ---------------------------------------------------------------- buffers (created once)
  const owned = [];
  const mkBuf = (label, floats, data) => {
    const b = device.createBuffer({ label: 'sswe-' + label, size: Math.max(16, floats * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (data) device.queue.writeBuffer(b, 0, data);
    owned.push(b);
    return b;
  };
  const tab = new Float32Array(2 * L.P.length);
  for (let i = 0; i < L.P.length; i++) { tab[2 * i] = L.P[i]; tab[2 * i + 1] = L.H[i]; }
  const consts = new Float32Array(4 * (nlat + ntri));
  const cosphi = Float64Array.from(L.mu, (x) => Math.sqrt(1 - x * x));
  for (let j = 0; j < nlat; j++) {
    const w = L.w[j], c = cosphi[j];
    consts.set([w / nlon, w / (a * c * nlon), nlon / (a * c), nlon], 4 * j);
  }
  for (let m = 0; m <= T; m++) for (let l = m; l <= T; l++) {
    const i = specOffset(T, m) + l - m, lap = -l * (l + 1) / (a * a);
    const filt = filter ? Math.exp(-dt * filter.K * Math.pow(l * (l + 1) / (T * (T + 1)), filter.p)) : 1;
    consts.set([lap, l === 0 ? 0 : 1 / lap, filt, m], 4 * (nlat + i));
  }
  const B = {
    tab: mkBuf('tab', tab.length, tab),
    consts: mkBuf('consts', consts.length, consts),
    state: mkBuf('state', 3 * SF),           // s_n  [zeta | delta | phi']
    work: mkBuf('work', 3 * SLOT + 4 * 7 * SF), // [stage A | stage B | acc | debug intermediates]
    cas: mkBuf('case', 2 * SF + 4),          // [Phi_s spectral (T-truncated g h_s) | PhiBar, 3 pad | latent source spectral]
    phisGrid: mkBuf('phisGrid', NG),         // synthesis of Phi_s
    fgrid: mkBuf('fgrid', NG),
    specIn: mkBuf('specIn', 4 * FSPEC),      // FFT spectra of u, v, zeta, phi' (bins > T stay zero)
    gridG: mkBuf('gridG', 4 * NG),           // grid u, v, zeta, phi'
    gridP: mkBuf('gridP', 5 * NG),           // grid eta u, eta v, phi' u, phi' v, KE
    specOut: mkBuf('specOut', 5 * FSPEC),
  };
  const offs = { A: 0, B: SLOT, acc: 2 * SLOT, dbg: 3 * SLOT }; // float offsets in B.work
  const prm = device.createBuffer({ label: 'sswe-prm', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(prm, 0, new Float32Array([dt, g, 0, 0]));
  owned.push(prm);
  const precipBuf = ctx.precip ?? mkBuf('precip-dummy', NG);
  const precipRateScale = ctx.precipRateScale ?? 1;
  let lambda = 0;
  // radiative forcing (T13a): settings, lazily created buffer [Phi_eq' (SF) | kr, kd, 0, 0] and dispatch
  const forcing = { enabled: false, tauRad: Infinity, tauDrag: Infinity, diurnal: { enabled: false, dayLength: 86400, lon0: 0 } };
  let forcK = { kRad: 0, kDrag: 0 }, forcBuf = null, forcDisp = null;
  let perturbBuf = null, perturbDisp = null; // click-to-perturb (T20), created on the first addPhiSpec
  // diurnal cycle (T13b): ring of per-step rotation tables + the dispatch reading the slot at `diurnalOffset`
  const RING = 4096, ROT_STRIDE = Math.ceil(2 * (T + 1) / 64) * 64; // floats per slot, 256-byte aligned
  let rotBuf = null, diurnalDisp = null, diurnalOffset = 0, ringPos = 0, stepCount = 0;
  const rot32 = new Float32Array(2 * (T + 1));

  // ---------------------------------------------------------------- pipelines + bind groups
  const module = device.createShaderModule({
    label: 'swe-sphere',
    code: `const TRUNC: u32 = ${T}u;\nconst NLAT: u32 = ${nlat}u;\nconst NLON: u32 = ${nlon}u;\nconst SLOT: u32 = ${SLOT}u;\n` + sweWGSL,
  });
  const pipe = (entryPoint, constants) => device.createComputePipeline({ label: entryPoint, layout: 'auto', compute: { module, entryPoint, constants } });
  // entries: binding -> GPUBuffer | { buffer, offset, size }
  const bind = (p, entries) => device.createBindGroup({
    layout: p.getBindGroupLayout(0),
    entries: Object.entries(entries).map(([binding, r]) => ({ binding: +binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })),
  });
  // A "dispatch" = closure recording one dispatch into an open compute pass (bind group made once).
  const disp = (p, entries, x, y = 1) => { const bg = bind(p, entries); return (pass) => { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(x, y); }; };
  const specWG = [Math.ceil(ntri / 64)], gridWG = Math.ceil(NG / 256);
  const slot = (o) => ({ buffer: B.work, offset: o * 4, size: 3 * SF * 4 });

  const pInv = pipe('inv_leg'), pPw = pipe('pointwise'), pIcPw = pipe('ic_pw'), pIcLeg = pipe('ic_leg'), pOut = pipe('write_out');
  const inv = (src) => disp(pInv, { 0: B.tab, 1: B.consts, 3: src, 4: B.specIn }, Math.ceil(nlat / 64), T + 1);
  const D = {
    invS: inv(B.state), invA: inv(slot(offs.A)), invB: inv(slot(offs.B)),
    fftI: fft.record('inverse', B.specIn, B.gridG, 4 * nlat),
    pw: disp(pPw, { 5: B.gridG, 6: B.fgrid, 7: B.gridP }, gridWG),
    fftF: fft.record('forward', B.gridP, B.specOut, 5 * nlat),
    out: disp(pOut, { 2: prm, 5: B.gridG, 11: B.cas, 17: B.phisGrid, 18: bufs[0] }, gridWG),
    icPw: disp(pIcPw, { 2: prm, 12: bufs[0], 13: B.gridP, 14: B.fgrid }, gridWG),
    icFft: fft.record('forward', B.gridP, B.specOut, 4 * nlat),
    icLeg: disp(pIcLeg, { 0: B.tab, 1: B.consts, 8: B.specOut, 15: B.state, 16: B.cas }, ...specWG),
    // latent-heating source (T8d): P -> gridP field 0 -> FFT -> case buffer [SRC..] (storage bindings: 2 / 4)
    srcPw: disp(pipe('src_pw'), { 2: prm, 19: precipBuf, 13: B.gridP }, gridWG),
    srcFft: fft.record('forward', B.gridP, B.specOut, nlat),
    srcLeg: disp(pipe('src_leg'), { 0: B.tab, 1: B.consts, 8: B.specOut, 16: B.cas }, ...specWG),
  };
  const srcList = [D.srcPw, D.srcFft, D.srcLeg]; // prepended to each step while lambda != 0
  const mkFwd = (keep, latent = false) => [0, 1, 2, 3].map((s) => disp(pipe('fwd_tend', { STAGE: s, KEEP: keep ? 1 : 0, LATENT: latent ? 1 : 0 }), {
    0: B.tab, 1: B.consts, 2: prm, 8: B.specOut, 9: B.state, 10: B.work, 11: B.cas,
  }, Math.ceil(ntri / 16))); // 16 coefficients per workgroup (JSPLIT = 4 in swe-sphere.wgsl)
  const fwd = mkFwd(false);
  // fwd_tend variants: [keep][latent]; lambda = 0 uses the plain T7b pipelines, the others are built lazily
  const fwdVar = [[fwd, null], [null, null]];
  const getFwd = (keep, latent) => (fwdVar[+keep][+latent] ??= mkFwd(keep, latent));

  // One RK4 step. Precondition: gridG = synthesis of state (kept by the previous step / init).
  const stepList = (F) => [
    D.pw, D.fftF, F[0],                       // k1 (grid of s_n reused)
    D.invB, D.fftI, D.pw, D.fftF, F[1],       // k2 of stage B
    D.invA, D.fftI, D.pw, D.fftF, F[2],       // k3 of stage A
    D.invB, D.fftI, D.pw, D.fftF, F[3],       // k4 of stage B, update + filter s_n in place
    D.invS, D.fftI,                           // synthesis of s_{n+1}: output + next step's k1 grid
  ];
  const prodStep = stepList(fwd);
  let prodStepSrc = null; // [...srcList, ...stepList(latent fwd_tend)], built on the first lambda != 0
  const latentOn = () => lambda !== 0;
  const forcingOn = () => forcing.enabled && (forcK.kRad !== 0 || forcK.kDrag !== 0);
  const diurnalOn = () => forcingOn() && forcing.diurnal.enabled;
  // forcing variants of the step lists: the forcing dispatch goes after F[3] (s_n updated + filtered)
  // and before D.invS (synthesis of s_{n+1}), i.e. index 18 of stepList; [latent] cached lazily
  const withForcing = (list, fd = forcDisp) => [...list.slice(0, 18), fd, ...list.slice(18)];
  const prodForc = [null, null], prodDiurnal = [null, null]; // [latent]; the diurnal lists use the moving-sun dispatch
  const prodList = () => {
    if (!forcingOn()) return latentOn() ? (prodStepSrc ??= [...srcList, ...stepList(getFwd(false, true))]) : prodStep;
    const lt = latentOn();
    if (forcing.diurnal.enabled) {
      ensureDiurnal();
      return (prodDiurnal[+lt] ??= lt ? [...srcList, ...withForcing(stepList(getFwd(false, true)), diurnalDisp)] : withForcing(prodStep, diurnalDisp));
    }
    return (prodForc[+lt] ??= lt ? [...srcList, ...withForcing(stepList(getFwd(false, true)))] : withForcing(prodStep));
  };
  const debugStep = (keep) => {
    const l = stepList(getFwd(keep, latentOn()));
    if (diurnalOn()) ensureDiurnal();
    return [...(latentOn() ? srcList : []), ...(forcingOn() ? withForcing(l, diurnalOn() ? diurnalDisp : forcDisp) : l)];
  };

  function ensureForcing() {
    if (forcBuf) return;
    forcBuf = mkBuf('forcing', SF + 4);
    const fmod = device.createShaderModule({ label: 'swe-forcing', code: `const TRUNC: u32 = ${T}u;\n` + forcingWGSL });
    const fp = device.createComputePipeline({ label: 'apply_forcing', layout: 'auto', compute: { module: fmod, entryPoint: 'apply_forcing' } });
    forcDisp = disp(fp, { 0: B.state, 1: forcBuf }, ...specWG);
  }
  // moving-sun kernel: explicit bind group layout (dynamic offset on the rotation table), own module + pipeline
  function ensureDiurnal() {
    ensureForcing();
    if (diurnalDisp) return;
    rotBuf = mkBuf('forcing-rot', RING * ROT_STRIDE);
    const S = GPUShaderStage.COMPUTE;
    const bgl = device.createBindGroupLayout({ label: 'diurnal-bgl', entries: [
      { binding: 0, visibility: S, buffer: { type: 'storage' } },
      { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: S, buffer: { type: 'read-only-storage', hasDynamicOffset: true, minBindingSize: 8 * (T + 1) } },
      { binding: 3, visibility: S, buffer: { type: 'read-only-storage' } },
    ] });
    const dmod = device.createShaderModule({ label: 'swe-forcing-diurnal', code: `const TRUNC: u32 = ${T}u;\nconst NLAT: u32 = ${nlat}u;\n` + forcingDiurnalWGSL });
    const dp = device.createComputePipeline({ label: 'apply_forcing_diurnal', layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      compute: { module: dmod, entryPoint: 'apply_forcing_diurnal' } });
    const bg = device.createBindGroup({ layout: bgl, entries: [
      { binding: 0, resource: { buffer: B.state } }, { binding: 1, resource: { buffer: forcBuf } },
      { binding: 2, resource: { buffer: rotBuf, offset: 0, size: 8 * (T + 1) } }, { binding: 3, resource: { buffer: B.consts } },
    ] });
    diurnalDisp = (pass) => { pass.setPipeline(dp); pass.setBindGroup(0, bg, [diurnalOffset]); pass.dispatchWorkgroups(...specWG); };
  }
  // Prepare the sun position of step n (index since t = 0): write its table into the next ring slot and aim the dispatch at it.
  function prepareStep(n) {
    const t = (n + 0.5) * dt; // midpoint of the step t_n .. t_n + dt; exact in f64 for any step count
    const tab = rotationTable(T, sunLon(t, { lon0: forcing.diurnal.lon0, dayLength: forcing.diurnal.dayLength }));
    for (let i = 0; i < tab.length; i++) rot32[i] = tab[i];
    const slot = ringPos++ % RING;
    diurnalOffset = slot * ROT_STRIDE * 4;
    device.queue.writeBuffer(rotBuf, diurnalOffset, rot32);
  }
  const kOf = (tau) => (tau > 0 && Number.isFinite(tau) ? -Math.expm1(-dt / tau) : 0);
  function setForcing(opts = {}) {
    if (opts.enabled !== undefined) forcing.enabled = !!opts.enabled;
    if (opts.tauRad !== undefined) forcing.tauRad = opts.tauRad ?? Infinity;
    if (opts.tauDrag !== undefined) forcing.tauDrag = opts.tauDrag ?? Infinity;
    if (opts.diurnal) {
      const d = opts.diurnal, c = forcing.diurnal;
      if (d.enabled !== undefined) c.enabled = !!d.enabled;
      if (d.dayLength !== undefined) c.dayLength = d.dayLength;
      if (d.lon0 !== undefined) c.lon0 = d.lon0;
      if (!(c.dayLength > 0)) throw new Error('setForcing: diurnal.dayLength must be > 0 (s)');
    }
    const needBuf = forcing.enabled || opts.phiEqSpec != null;
    if (needBuf) ensureForcing();
    if (opts.phiEqSpec != null) {
      let eq = opts.phiEqSpec;
      if (typeof eq === 'function') eq = eq({ T, nlat, nlon, a, g });
      if (eq.length !== SF) throw new Error(`setForcing: phiEqSpec length ${eq.length} != ${SF}`);
      const e32 = Float32Array.from(eq); e32[0] = 0; e32[1] = 0;
      device.queue.writeBuffer(forcBuf, 0, e32);
    }
    const k = { kRad: kOf(forcing.tauRad), kDrag: kOf(forcing.tauDrag) };
    if (forcBuf) device.queue.writeBuffer(forcBuf, SF * 4, new Float32Array([k.kRad, k.kDrag, 0, 0]));
    forcK = k;
  }

  function encodeList(encoder, list, label) {
    const pass = encoder.beginComputePass({ label });
    for (const d of list) d(pass);
    pass.end();
  }

  function init() {
    const enc = device.createCommandEncoder({ label: 'sswe-init' });
    encodeList(enc, [D.icPw, D.icFft, D.icLeg], 'sswe-analyse-ic');
    // Phi_s grid = synthesis of the truncated mountain: run the state synthesis on a scratch
    // state (stage A) holding (0, 0, Phi_s), then keep its 4th output field.
    enc.clearBuffer(B.work, offs.A * 4, 3 * SF * 4);
    enc.copyBufferToBuffer(B.cas, 0, B.work, (offs.A + 2 * SF) * 4, SF * 4);
    encodeList(enc, [D.invA, D.fftI], 'sswe-synth-phis');
    enc.copyBufferToBuffer(B.gridG, 3 * NG * 4, B.phisGrid, 0, NG * 4);
    encodeList(enc, [D.invS, D.fftI, D.out], 'sswe-synth-ic');
    device.queue.submit([enc.finish()]);
  }
  init();

  const debug = {
    T, nlat, nlon, a, g, dt, ntri, SF, NG, SLOT, offs, buffers: B,
    dispatches: { ...D, fwd }, // recorded dispatch closures (profiling)
    // install case constants exactly (bypassing the GPU IC analysis), e.g. from the CPU solver
    loadCase({ PhiBar, phisSpec, phisGrid, fGrid }) {
      const c = new Float32Array(SF + 4); c.set(phisSpec); c[SF] = PhiBar;
      device.queue.writeBuffer(B.cas, 0, c);
      device.queue.writeBuffer(B.phisGrid, 0, Float32Array.from(phisGrid));
      device.queue.writeBuffer(B.fgrid, 0, Float32Array.from(fGrid));
    },
    loadState({ zeta, delta, phi }) {
      const s = new Float32Array(3 * SF); s.set(zeta, 0); s.set(delta, SF); s.set(phi, 2 * SF);
      device.queue.writeBuffer(B.state, 0, s);
      const enc = device.createCommandEncoder(); encodeList(enc, [D.invS, D.fftI], 'sswe-load'); device.queue.submit([enc.finish()]);
    },
    // one tendency evaluation of state (= RK4 stage 1); keep: intermediates -> work[dbg + 0..7*SF)
    encodeStage0(encoder, keep = true) {
      const F = getFwd(keep, latentOn());
      encodeList(encoder, [...(latentOn() ? srcList : []), D.pw, D.fftF, F[0]], 'sswe-stage0');
    },
    encodeStep(encoder, keep = true) {
      if (diurnalOn()) { ensureDiurnal(); prepareStep(stepCount++); }
      encodeList(encoder, debugStep(keep), 'sswe-step');
    },
    encodeOutput(encoder) { encodeList(encoder, [D.out], 'sswe-out'); },
    // the forcing split step alone on the state (validation of the kernel in isolation; creates the
    // forcing resources if needed). Does not resynthesize the grid.
    encodeForcing(encoder) { ensureForcing(); encodeList(encoder, [forcDisp], 'sswe-forcing'); },
    get forcingBuffer() { return forcBuf; },
  };

  return {
    tick(encoder, substeps = 1, step0) {
      const list = prodList(); // before the pass: may lazily create pipelines
      const moving = list.includes(diurnalDisp) && diurnalDisp != null;
      if (moving && substeps > RING) throw new Error(`spectral-swe: at most ${RING} substeps per tick with the diurnal cycle`);
      const n0 = step0 ?? stepCount;
      const pass = encoder.beginComputePass({ label: 'spectral-swe' });
      for (let s = 0; s < substeps; s++) {
        if (moving) prepareStep(n0 + s);
        for (const d of list) d(pass);
      }
      stepCount += substeps;
      D.out(pass);
      pass.end();
    },
    get readBuf() { return 0; },
    addPhiSpec(spec) {
      if (spec.length !== SF) throw new Error(`addPhiSpec: spectrum length ${spec.length} != ${SF}`);
      if (!perturbDisp) {
        perturbBuf = mkBuf('perturb', SF);
        const pm = device.createShaderModule({ label: 'swe-perturb', code: `const TRUNC: u32 = ${T}u;\n` + perturbWGSL });
        const pp = device.createComputePipeline({ label: 'add_phi', layout: 'auto', compute: { module: pm, entryPoint: 'add_phi' } });
        perturbDisp = disp(pp, { 0: B.state, 1: perturbBuf }, ...specWG);
      }
      const p32 = Float32Array.from(spec); p32[0] = 0; p32[1] = 0;
      device.queue.writeBuffer(perturbBuf, 0, p32);
      const enc = device.createCommandEncoder({ label: 'sswe-perturb' });
      encodeList(enc, [perturbDisp, D.invS, D.fftI, D.out], 'sswe-perturb');
      device.queue.submit([enc.finish()]);
    },
    // Latent heating (see header). Takes effect from the next recorded step.
    setLambda(v) {
      lambda = v;
      device.queue.writeBuffer(prm, 8, new Float32Array([g * v * precipRateScale]));
    },
    get lambda() { return lambda; },
    setForcing,
    get forcingEnabled() { return forcingOn(); },
    get forcing() { return { ...forcing, diurnal: { ...forcing.diurnal }, ...forcK }; },
    get diurnalEnabled() { return diurnalOn(); },
    // The scheme caches f in its own grid buffer (copied from bufs[0] block 5 only at setCur(0)).
    // Call after rewriting block 5 to change f mid-run without resetting the state. ic_pw also
    // writes gridP, which is scratch (rewritten by the first pointwise pass of every step).
    refreshCoriolis() {
      const enc = device.createCommandEncoder({ label: 'sswe-refresh-f' });
      encodeList(enc, [D.icPw], 'sswe-refresh-f');
      device.queue.submit([enc.finish()]);
    },
    setCur(c) {
      // Only buffer 0 exists for this scheme; setCur(1) (scheme switch from a ping-pong scheme
      // with readBuf 1) cannot happen on the sphere and is ignored.
      if (c === 0) { init(); stepCount = 0; }
    },
    destroy() { for (const b of owned) b.destroy(); fft.destroy(); },
    get dispatchesPerStep() { return prodList().length; },
    dispatchesPerTick(substeps = 1) { return substeps * this.dispatchesPerStep + 1; },
    T, dt, debug,
  };
}
