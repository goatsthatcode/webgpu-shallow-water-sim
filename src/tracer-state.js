import { withParams } from './params.js';
import postWGSL from './shaders/tracer-post.wgsl?raw';
import { GAMMA, RH_CRIT } from './tracer-physics.js';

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
// One tick = three dispatches in one compute pass:
//   advect  (cfg.wgsl)             q^n -> q* (semi-Lagrangian, no sources)
//   reduce  (tracer-post.wgsl)     area-weighted totals of q^n and q*, diag = [pre, post, scale, 0]
//   apply   (tracer-post.wgsl)     q^{n+1} = sources(scale * q*), in place in the destination buffer,
//                                  and the precipitation rate for this step into `precip`
// Post bindings: 0 Params, 1 TracerParams, 2 q^n (read), 3 q* / q^{n+1}, 4 precip, 5 diag, 6 rowInfo,
// 7 accum (running sum of dP = precip * dt * rateScale, i.e. total precipitated q per cell; zero after reset).
//
// Exposed buffers: bufs (q ping-pong, `cur` = latest), precip (one f32 per cell, rate = precipitated q
// per slider time unit during the last tick (flat per model time, sphere per model hour); rewritten
// every tick, zero after reset; for display and the T8d latent-heating feedback), accum (display-only running
// total of precipitated q per cell), diag (4 f32 as above).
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
    label: 'tracer-params', size: 32,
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
  const rowInfo = cfg.rowInfo;
  const rowInfoBuf = device.createBuffer({
    label: 'tracer-rows', size: Math.max(16, rowInfo.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(rowInfoBuf, 0, rowInfo);

  const tscratch = new Float32Array(8);
  let fixerOn = 1;
  function setParams({ k_evap, k_prec, q_sat, fixer }) {
    if (fixer !== undefined) fixerOn = fixer ? 1 : 0;
    tscratch.set([k_evap, k_prec, q_sat, cfg.rateScale ?? 1, cfg.radius ?? 0, GAMMA, RH_CRIT, fixerOn]);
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
  ]});
  const postModule = device.createShaderModule({ label: 'tracer-post', code: withParams(postWGSL) });
  const postPipeline = (entryPoint) => device.createComputePipeline({
    label: 'tracer-' + entryPoint,
    layout: device.createPipelineLayout({ bindGroupLayouts: [bglPost] }),
    compute: { module: postModule, entryPoint },
  });
  const reducePipeline = postPipeline('cs_reduce');
  const applyPipeline  = postPipeline('cs_apply');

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
    ],
  }));

  let cur = 0;

  return {
    bufs, precip, accum, diag,
    get cur() { return cur; },
    setParams,
    tick(encoder, sweCur) {
      const pass = encoder.beginComputePass({ label: 'tracer' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bgs[cur][sweCur]);
      pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
      pass.setPipeline(reducePipeline);
      pass.setBindGroup(0, postBgs[cur]);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(applyPipeline);
      pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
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
      precip.destroy(); accum.destroy(); diag.destroy(); rowInfoBuf.destroy(); },
  };
}
