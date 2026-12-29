import { withParams } from './params.js';

// Fullscreen-quad renderer (scheme-agnostic). Shader comes from geometry.renderConfig.
export function createRenderer(device, canvasFormat, geometry, swe, tracer, params) {
  const module   = device.createShaderModule({ label: 'render', code: withParams(geometry.renderConfig.wgsl) });
  const pipeline = device.createRenderPipeline({
    label: 'render', layout: 'auto',
    vertex:    { module, entryPoint: 'vs' },
    fragment:  { module, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const layout = pipeline.getBindGroupLayout(0);

  // bgs[sweBuf][tracerBuf] — 4 combinations for independent ping-pong
  const bgs = [0, 1].map(s => [0, 1].map(t => device.createBindGroup({
    label: `render-s${s}-t${t}`, layout, entries: [
      { binding: 0, resource: { buffer: params.buf } },
      { binding: 1, resource: { buffer: swe.bufs[s] } },
      { binding: 2, resource: { buffer: tracer.bufs[t] } },
      { binding: 3, resource: { buffer: tracer.precip } },
      { binding: 4, resource: { buffer: tracer.accum } },
    ],
  })));

  return {
    destroy() {}, // no owned buffers; pipeline/bind groups are GC'd
    draw(encoder, view, sweCur) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view,
          clearValue: { r: 0.03, g: 0.18, b: 0.42, a: 1.0 },
          loadOp: 'clear', storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bgs[sweCur][tracer.cur]);
      pass.draw(6);
      pass.end();
    },
  };
}
