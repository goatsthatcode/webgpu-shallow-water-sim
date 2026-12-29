import computeWGSL from '../shaders/compute.wgsl?raw';
import { withParams } from '../params.js';
import { latentSourceBuffers } from './latent.js';

const WG = 8;

// ctx: { bufs, paramsBuf, metricBuf, nx, ny, precip?, diag? }  (metricBuf not yet bound by this scheme)
//   precip / diag: the tracer's precipitation-rate and diag buffers (latent heating, Params.lambda;
//   diag[3] = mean precip). Without them (standalone tests) zero dummies are bound: no source.
export function createLaxFriedrichs(device, { bufs, paramsBuf, nx, ny, precip, diag }) {
  const src = latentSourceBuffers(device, nx * ny, precip, diag);
  const pipeline = device.createComputePipeline({
    label: 'lf', layout: 'auto',
    compute: {
      module: device.createShaderModule({ label: 'lf-compute', code: withParams(computeWGSL) }),
      entryPoint: 'cs_main',
    },
  });
  const layout = pipeline.getBindGroupLayout(0);

  const bg = [
    device.createBindGroup({ label: 'lf A→B', layout, entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: bufs[0] } },
      { binding: 2, resource: { buffer: bufs[1] } },
      ...src.entries,
    ]}),
    device.createBindGroup({ label: 'lf B→A', layout, entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: bufs[1] } },
      { binding: 2, resource: { buffer: bufs[0] } },
      ...src.entries,
    ]}),
  ];

  let cur = 0;

  return {
    tick(encoder, substeps) {
      const pass = encoder.beginComputePass({ label: 'lf' });
      pass.setPipeline(pipeline);
      for (let s = 0; s < substeps; s++) {
        pass.setBindGroup(0, bg[cur]);
        pass.dispatchWorkgroups(nx / WG, ny / WG);
        cur = 1 - cur;
      }
      pass.end();
    },
    get readBuf() { return cur; },
    needsPrecipMean: true, // reads tracer diag[3] for the latent-heating source (sim.syncLatent)
    setCur(c)    { cur = c; },
    destroy()    { src.destroy(); },
  };
}
