import { withParams } from './params.js';
import postWGSL from './shaders/tracer-post.wgsl?raw';
import { GAMMA, RH_CRIT, K_COUPLE, T_OFFSET, COUPLE_LIM } from './tracer-physics.js';

const WG_SIZE = 8; // matches @workgroup_size(8, 8) in tracer.wgsl / tracer-sphere.wgsl

// Passive moisture tracer: ping-pong buffers, params, pipeline, and tick.
// `swe` is the shared SWE state ({ bufs }); `params` is from createParams.
//
// Geometry-specific parts come from geometry.tracer (docs/SPEC-T8-tracers.md):
//   wgsl       advection + source kernel (entry cs_main, @workgroup_size(8, 8); bindings below)
//   rateScale  converts the slider rates (k_evap, k_prec) to per unit model time (flat 1;
//              sphere 1/3600 s^-1, i.e. per model hour)
//   rowInfo    Float32Array(2 ny): per-row (area weight, temperature proxy) from
//              tracer-physics.js rowInfoF32(flatRows / sphereRows); the weights drive the mass fixer's
//              totals and the proxy sets q_sat(T) (geometry-specific, see tracer-physics.js)
//   radius     sphere radius in m (sphere only; 0 otherwise)
//   table      optional Float32Array bound at binding 5 (sphere: Gaussian row table from
//              sphereGrid().rowTable); a 16-byte dummy otherwise
// Bindings of the advection kernel: 0 Params, 1 SWE state (read), 2 q source, 3 q destination,
// 4 TracerParams, 5 table.
//
// One tick = three dispatches in one compute pass (+2 for mean(P) while needed):
//   advect  (cfg.wgsl)             q^n -> q* (semi-Lagrangian, no sources)
//   reduce  (tracer-post.wgsl)     area-weighted totals of q^n and q*, diag = [pre, post, scale, mean P]
//   apply   (tracer-post.wgsl)     q^{n+1} = sources(scale * q*), in place in the destination buffer,
//                                  and the precipitation rate for this step into `precip`
//   pmean   (tracer-post.wgsl, cs_pmean_part + cs_pmean_final)  area-weighted global mean of `precip` -> diag[3] (T8d latent heating:
//                                  the flat schemes read it on the next step). Only while setMeanNeeded(true)
//                                  (sim: flat scheme and lambda != 0); turning it on refreshes diag[3] at once
//                                  from the current precip, so the next scheme step never sees a stale mean.
// Post bindings: 0 Params, 1 TracerParams, 2 q^n (read), 3 q* / q^{n+1}, 4 precip, 5 diag, 6 rowInfo,
// 7 accum (running sum of dP = precip * dt * rateScale, i.e. total precipitated q per cell; zero after reset),
// 8 mean(P) partial sums (T8d). 6 storage bindings (WebGPU limit 8 per stage).
//
// Temperature coupling (T13c, geometries with tracer.coupling, i.e. the sphere): setCoupling({ on, DeltaH }) switches
// the apply pass to cs_apply_coupled (own pipeline + bind group layout = the post layout with the SWE state at
// binding 9 instead of the mean(P) buffer, so 7 storage buffers; compiled on first use), where q_sat uses
// Tproxy = clamp(T_OFFSET + (h - h_ref)/(K_COUPLE DeltaH)) from block 0 of the state buffer. While off, nothing changes.
//
// Exposed buffers: bufs (q ping-pong, `cur` = latest), precip (one f32 per cell, rate = precipitated q
// per slider time unit during the last tick (flat per model time, sphere per model hour); rewritten
// every tick, zero after reset; for display and the T8d latent-heating feedback), accum (display-only running
// total of precipitated q per cell), diag (4 f32 as above; diag[3] = area-weighted mean of precip, 0 after reset).
export function createTracer(device, geometry, swe, params, initial) {
  const C = GPUShaderStage.COMPUTE;
  const { nx, ny } = geometry;
  const cfg = geometry.tracer;
  const cellCount = nx * ny;

  const bufs = [0, 1].map(i => device.createBuffer({
    label: `tracer-${i}`, size: cellCount * 4, // one f32 per cell
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  }));
  const tparamsBuf = device.createBuffer({
    label: 'tracer-params', size: 48, // 8 floats + 4 coupling floats read by cs_apply_coupled (tracer-post.wgsl)
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const table = cfg.table ?? new Float32Array(4);
  const tableBuf = device.createBuffer({
    label: 'tracer-table', size: Math.max(16, table.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(tableBuf, 0, table);

  const precip = device.createBuffer({
    label: 'tracer-precip', size: cellCount * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const accum = device.createBuffer({
    label: 'tracer-accum', size: cellCount * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const diag = device.createBuffer({
    label: 'tracer-diag', size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const pmPart = device.createBuffer({ label: 'tracer-pmean-part', size: 2 * 64 * 4, usage: GPUBufferUsage.STORAGE });
  const rowInfo = cfg.rowInfo;
  const rowInfoBuf = device.createBuffer({
    label: 'tracer-rows', size: Math.max(16, rowInfo.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(rowInfoBuf, 0, rowInfo);

  const tscratch = new Float32Array(12);
  let fixerOn = 1;
  let coupleOn = 0, coupleInv = 0;
  function setParams({ k_evap, k_prec, q_sat, fixer }) {
    if (fixer !== undefined) fixerOn = fixer ? 1 : 0;
    tscratch.set([k_evap, k_prec, q_sat, cfg.rateScale ?? 1, cfg.radius ?? 0, GAMMA, RH_CRIT, fixerOn,
                  coupleOn, coupleInv, COUPLE_LIM, T_OFFSET]);
    device.queue.writeBuffer(tparamsBuf, 0, tscratch);
  }
  setParams(initial);

  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: C, buffer: { type: 'uniform' } },
    { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: C, buffer: { type: 'storage' } },
    { binding: 4, visibility: C, buffer: { type: 'uniform' } },
    { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
  ]});

  const bglPost = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: C, buffer: { type: 'uniform' } },
    { binding: 1, visibility: C, buffer: { type: 'uniform' } },
    { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: C, buffer: { type: 'storage' } },
    { binding: 4, visibility: C, buffer: { type: 'storage' } },
    { binding: 5, visibility: C, buffer: { type: 'storage' } },
    { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 7, visibility: C, buffer: { type: 'storage' } },
    { binding: 8, visibility: C, buffer: { type: 'storage' } }, // mean(P) partial sums (T8d)
  ]});
  const postModule = device.createShaderModule({ label: 'tracer-post', code: withParams(postWGSL) });
  const postPipeline = (entryPoint) => device.createComputePipeline({
    label: 'tracer-' + entryPoint,
    layout: device.createPipelineLayout({ bindGroupLayouts: [bglPost] }),
    compute: { module: postModule, entryPoint },
  });
  const reducePipeline = postPipeline('cs_reduce');
  const applyPipeline  = postPipeline('cs_apply');
  const pmeanPartPipeline  = postPipeline('cs_pmean_part');
  const pmeanFinalPipeline = postPipeline('cs_pmean_final');
  const NPART = 64; // = NPART in tracer-post.wgsl
  const encodeMean = (pass) => {
    pass.setPipeline(pmeanPartPipeline);  pass.dispatchWorkgroups(NPART);
    pass.setPipeline(pmeanFinalPipeline); pass.dispatchWorkgroups(1);
  };

  const pipeline = device.createComputePipeline({
    label: 'tracer',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: {
      module: device.createShaderModule({ label: 'tracer', code: withParams(cfg.wgsl) }),
      entryPoint: 'cs_main',
    },
  });

  // bgs[tracerCur][sweCur]: reads q from bufs[tc], velocity from swe.bufs[sc],
  // writes q to bufs[1-tc].
  const bgs = [0, 1].map(tc => [0, 1].map(sc => device.createBindGroup({
    label: `tracer-tc${tc}-sc${sc}`, layout: bgl, entries: [
      { binding: 0, resource: { buffer: params.buf } },
      { binding: 1, resource: { buffer: swe.bufs[sc] } },
      { binding: 2, resource: { buffer: bufs[tc] } },
      { binding: 3, resource: { buffer: bufs[1 - tc] } },
      { binding: 4, resource: { buffer: tparamsBuf } },
      { binding: 5, resource: { buffer: tableBuf } },
    ],
  })));

  // postBgs[tc]: q^n = bufs[tc], q* / q^{n+1} = bufs[1 - tc].
  const postBgs = [0, 1].map(tc => device.createBindGroup({
    label: `tracer-post-tc${tc}`, layout: bglPost, entries: [
      { binding: 0, resource: { buffer: params.buf } },
      { binding: 1, resource: { buffer: tparamsBuf } },
      { binding: 2, resource: { buffer: bufs[tc] } },
      { binding: 3, resource: { buffer: bufs[1 - tc] } },
      { binding: 4, resource: { buffer: precip } },
      { binding: 5, resource: { buffer: diag } },
      { binding: 6, resource: { buffer: rowInfoBuf } },
      { binding: 7, resource: { buffer: accum } },
      { binding: 8, resource: { buffer: pmPart } },
    ],
  }));

  // T13c coupling: lazily created on first setCoupling({ on: true }).
  let coupled = null; // { pipeline, bgs[tc][sc] }
  function ensureCoupled() {
    if (coupled) return coupled;
    const layout = device.createBindGroupLayout({ entries: [0, 1, 2, 3, 4, 5, 6, 7, 9].map(b => ({
      binding: b, visibility: C,
      buffer: { type: b === 0 || b === 1 ? 'uniform' : [2, 6, 9].includes(b) ? 'read-only-storage' : 'storage' },
    })) });
    const pipeline = device.createComputePipeline({
      label: 'tracer-cs_apply_coupled',
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: postModule, entryPoint: 'cs_apply_coupled' },
    });
    const bgs = [0, 1].map(tc => [0, 1].map(sc => device.createBindGroup({
      label: `tracer-post-coupled-tc${tc}-sc${sc}`, layout, entries: [
        { binding: 0, resource: { buffer: params.buf } },
        { binding: 1, resource: { buffer: tparamsBuf } },
        { binding: 2, resource: { buffer: bufs[tc] } },
        { binding: 3, resource: { buffer: bufs[1 - tc] } },
        { binding: 4, resource: { buffer: precip } },
        { binding: 5, resource: { buffer: diag } },
        { binding: 6, resource: { buffer: rowInfoBuf } },
        { binding: 7, resource: { buffer: accum } },
        { binding: 9, resource: { buffer: swe.bufs[sc] } },
      ],
    })));
    return (coupled = { pipeline, bgs });
  }

  let cur = 0;
  let meanNeeded = false;
  let lastParams = initial;

  return {
    bufs, precip, accum, diag,
    get cur() { return cur; },
    setParams(p) { lastParams = { ...lastParams, ...p }; setParams(lastParams); },
    // T13c: DeltaH in metres (the forcing's equinox contrast). Ignored (stays off) for geometries without cfg.coupling.
    setCoupling({ on, DeltaH = 3000 }) {
      on = !!on && !!cfg.coupling;
      coupleOn = on ? 1 : 0;
      coupleInv = on ? 1 / (K_COUPLE * Math.max(DeltaH, 1)) : 0;
      if (on) ensureCoupled();
      setParams(lastParams);
    },
    get coupled() { return coupleOn === 1; },
    // Latent heating (T8d): dispatch the mean(P) pair every tick only while some scheme reads diag[3].
    setMeanNeeded(on) {
      if (on && !meanNeeded) { // refresh now (own submission, queued before the next frame)
        const enc = device.createCommandEncoder({ label: 'tracer-pmean-refresh' });
        const pass = enc.beginComputePass({ label: 'tracer-pmean' });
        pass.setBindGroup(0, postBgs[cur]); // reads only precip + rowInfo, writes pm_part + diag[3]
        encodeMean(pass);
        pass.end();
        device.queue.submit([enc.finish()]);
      }
      meanNeeded = !!on;
    },
    get meanNeeded() { return meanNeeded; },
    tick(encoder, sweCur) {
      const pass = encoder.beginComputePass({ label: 'tracer' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bgs[cur][sweCur]);
      pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
      pass.setPipeline(reducePipeline);
      pass.setBindGroup(0, postBgs[cur]);
      pass.dispatchWorkgroups(1);
      if (coupleOn) {
        pass.setPipeline(coupled.pipeline);
        pass.setBindGroup(0, coupled.bgs[cur][sweCur]);
        pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
        pass.setBindGroup(0, postBgs[cur]); // restore the default layout for the mean(P) pair
      } else {
        pass.setPipeline(applyPipeline);
        pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
      }
      if (meanNeeded) encodeMean(pass);
      pass.end();
      cur = 1 - cur;
    },
    reset() {
      device.queue.writeBuffer(bufs[0], 0, new Float32Array(cellCount));
      device.queue.writeBuffer(bufs[1], 0, new Float32Array(cellCount));
      device.queue.writeBuffer(precip, 0, new Float32Array(cellCount));
      device.queue.writeBuffer(accum, 0, new Float32Array(cellCount));
      device.queue.writeBuffer(diag, 0, new Float32Array(4));
      cur = 0;
    },
    destroy() { bufs.forEach(b => b.destroy()); tparamsBuf.destroy(); tableBuf.destroy();
      precip.destroy(); accum.destroy(); diag.destroy(); rowInfoBuf.destroy(); pmPart.destroy(); },
  };
}
