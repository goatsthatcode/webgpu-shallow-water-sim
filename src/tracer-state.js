import tracerWGSL from './shaders/tracer.wgsl?raw';
import { withParams } from './params.js';

const WG_SIZE = 8; // matches @workgroup_size(8, 8) in tracer.wgsl

// Passive moisture tracer: ping-pong buffers, params, pipeline, and tick.
// `swe` is the shared SWE state ({ bufs }); `params` is from createParams.
export function createTracer(device, geometry, swe, params, initial) {
  const C = GPUShaderStage.COMPUTE;
  const { nx, ny } = geometry;
  const cellCount = nx * ny;

  const bufs = [0, 1].map(i => device.createBuffer({
    label: `tracer-${i}`, size: cellCount * 4, // one f32 per cell
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  }));
  const tparamsBuf = device.createBuffer({
    label: 'tracer-params', size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const tscratch = new Float32Array(4);
  function setParams({ e_evap, k_prec, q_sat }) {
    tscratch[0] = e_evap;
    tscratch[1] = k_prec;
    tscratch[2] = q_sat;
    tscratch[3] = 0;
    device.queue.writeBuffer(tparamsBuf, 0, tscratch);
  }
  setParams(initial);

  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: C, buffer: { type: 'uniform' } },
    { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
    { binding: 3, visibility: C, buffer: { type: 'storage' } },
    { binding: 4, visibility: C, buffer: { type: 'uniform' } },
  ]});

  const pipeline = device.createComputePipeline({
    label: 'tracer',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: {
      module: device.createShaderModule({ label: 'tracer', code: withParams(tracerWGSL) }),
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
      pass.dispatchWorkgroups(nx / WG_SIZE, ny / WG_SIZE);
      pass.end();
      cur = 1 - cur;
    },
    reset() {
      device.queue.writeBuffer(bufs[0], 0, new Float32Array(cellCount));
      device.queue.writeBuffer(bufs[1], 0, new Float32Array(cellCount));
      cur = 0;
    },
    destroy() { bufs.forEach(b => b.destroy()); tparamsBuf.destroy(); },
  };
}
