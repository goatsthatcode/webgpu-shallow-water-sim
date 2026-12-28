import { withParams } from './params.js';

const WG_SIZE = 8; // matches @workgroup_size(8, 8) in tracer.wgsl / tracer-sphere.wgsl

// Passive moisture tracer: ping-pong buffers, params, pipeline, and tick.
// `swe` is the shared SWE state ({ bufs }); `params` is from createParams.
//
// Geometry-specific parts come from geometry.tracer (docs/SPEC-T8-tracers.md):
//   wgsl       advection + source kernel (entry cs_main, @workgroup_size(8, 8); bindings below)
//   rateScale  converts the slider rates (e_evap, k_prec) to per unit model time (flat 1;
//              sphere 1/3600 s^-1, i.e. per model hour)
//   radius     sphere radius in m (sphere only; 0 otherwise)
//   table      optional Float32Array bound at binding 5 (sphere: Gaussian row table from
//              sphereGrid().rowTable); a 16-byte dummy otherwise
// Bindings: 0 Params, 1 SWE state (read), 2 q source, 3 q destination, 4 TracerParams, 5 table.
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

  const tscratch = new Float32Array(8);
  function setParams({ e_evap, k_prec, q_sat }) {
    tscratch.set([e_evap, k_prec, q_sat, cfg.rateScale ?? 1, cfg.radius ?? 0, 0, 0, 0]);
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

  let cur = 0;

  return {
    bufs,
    get cur() { return cur; },
    setParams,
    tick(encoder, sweCur) {
      const pass = encoder.beginComputePass({ label: 'tracer' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bgs[cur][sweCur]);
      pass.dispatchWorkgroups(Math.ceil(nx / WG_SIZE), Math.ceil(ny / WG_SIZE));
      pass.end();
      cur = 1 - cur;
    },
    reset() {
      device.queue.writeBuffer(bufs[0], 0, new Float32Array(cellCount));
      device.queue.writeBuffer(bufs[1], 0, new Float32Array(cellCount));
      cur = 0;
    },
    destroy() { bufs.forEach(b => b.destroy()); tparamsBuf.destroy(); tableBuf.destroy(); },
  };
}
