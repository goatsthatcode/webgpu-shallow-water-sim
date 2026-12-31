import { withParams } from './params.js';

// Fullscreen-quad renderer (scheme-agnostic). Shader comes from geometry.renderConfig, or, for
// geometries with several views (geometry.views = [{ id, wgsl, aspect, ... }], sphere: map + globe), one
// pipeline per view; all views share one bind group layout (Params, state, tracer, precip, accum, a
// 80-byte View uniform owned by the renderer, and the geometry's metricBuf). Flat has no views and keeps
// the original layout:'auto' path, bit for bit.
export function createRenderer(device, canvasFormat, geometry, swe, tracer, params) {
  return geometry.views
    ? createMultiViewRenderer(device, canvasFormat, geometry, swe, tracer, params)
    : createSingleRenderer(device, canvasFormat, geometry, swe, tracer, params);
}

function createSingleRenderer(device, canvasFormat, geometry, swe, tracer, params) {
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
    setView() {},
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

function createMultiViewRenderer(device, canvasFormat, geometry, swe, tracer, params) {
  const F = GPUShaderStage.FRAGMENT;
  const bgl = device.createBindGroupLayout({
    label: 'render-views',
    entries: [
      { binding: 0, visibility: F, buffer: { type: 'uniform' } },
      { binding: 1, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 5, visibility: F, buffer: { type: 'uniform' } },
      { binding: 6, visibility: F, buffer: { type: 'read-only-storage' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const pipelines = {};
  for (const v of geometry.views) {
    const module = device.createShaderModule({ label: `render-${v.id}`, code: withParams(v.wgsl) });
    pipelines[v.id] = device.createRenderPipeline({
      label: `render-${v.id}`, layout,
      vertex:    { module, entryPoint: 'vs' },
      fragment:  { module, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list' },
    });
  }
  const viewBuf = device.createBuffer({
    label: 'render-view', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const bgs = [0, 1].map(s => [0, 1].map(t => device.createBindGroup({
    label: `render-s${s}-t${t}`, layout: bgl, entries: [
      { binding: 0, resource: { buffer: params.buf } },
      { binding: 1, resource: { buffer: swe.bufs[s] } },
      { binding: 2, resource: { buffer: tracer.bufs[t] } },
      { binding: 3, resource: { buffer: tracer.precip } },
      { binding: 4, resource: { buffer: tracer.accum } },
      { binding: 5, resource: { buffer: viewBuf } },
      { binding: 6, resource: { buffer: geometry.metricBuf } },
    ],
  })));

  const viewScratch = new Float32Array(20); // 16-float View + sun marker (zeros = off)
  let current = geometry.defaultView ?? geometry.views[0].id;
  return {
    destroy() { viewBuf.destroy(); },
    setView(id) {
      if (!pipelines[id]) throw new Error(`unknown view '${id}'`);
      current = id;
    },
    // viewData: Float32Array(16 or 20) View uniform (src/camera.js viewUniform), written before the pass.
    draw(encoder, view, sweCur, viewData) {
      viewScratch.fill(0); viewScratch.set(viewData);
      device.queue.writeBuffer(viewBuf, 0, viewScratch);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view,
          clearValue: { r: 0.012, g: 0.014, b: 0.024, a: 1.0 },
          loadOp: 'clear', storeOp: 'store',
        }],
      });
      pass.setPipeline(pipelines[current]);
      pass.setBindGroup(0, bgs[sweCur][tracer.cur]);
      pass.draw(6);
      pass.end();
    },
  };
}
