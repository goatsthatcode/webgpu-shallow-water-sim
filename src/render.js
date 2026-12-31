import { withParams } from './params.js';
import { withPalette } from './palettes.js';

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
  // Two variants of the same shader (see paletteStubWGSL in src/palettes.js): the default palette (compiled at
  // startup, byte-identical to the pre-T16 renderer) and the selectable palettes (compiled on first use).
  function makeVariant(usePalette) {
    const module   = device.createShaderModule({ label: usePalette ? 'render-palettes' : 'render',
      code: withPalette(withParams(geometry.renderConfig.wgsl), usePalette) });
    const pipeline = device.createRenderPipeline({
      label: usePalette ? 'render-palettes' : 'render', layout: 'auto',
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
    return { pipeline, bgs };
  }
  const variants = [makeVariant(false), null];

  return {
    destroy() {}, // no owned buffers; pipelines/bind groups are GC'd
    setView() {},
    // palette: Params.palette index (0 = default); the same value must be in the params buffer (sim.js stages both).
    draw(encoder, view, sweCur, _viewData, palette = 0) {
      const v = palette === 0 ? variants[0] : (variants[1] ??= makeVariant(true));
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view,
          clearValue: { r: 0.03, g: 0.18, b: 0.42, a: 1.0 },
          loadOp: 'clear', storeOp: 'store',
        }],
      });
      pass.setPipeline(v.pipeline);
      pass.setBindGroup(0, v.bgs[sweCur][tracer.cur]);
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
  // pipelines[id] = [default-palette pipeline (startup), selectable-palette pipeline (compiled on first use)];
  // the default one is compiled from the stub in src/palettes.js so its output is byte-identical to pre-T16.
  const makePipeline = (v, usePalette) => {
    const module = device.createShaderModule({ label: `render-${v.id}${usePalette ? '-palettes' : ''}`, code: withPalette(withParams(v.wgsl), usePalette) });
    return device.createRenderPipeline({
      label: `render-${v.id}${usePalette ? '-palettes' : ''}`, layout,
      vertex:    { module, entryPoint: 'vs' },
      fragment:  { module, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list' },
    });
  };
  const pipelines = {};
  for (const v of geometry.views) pipelines[v.id] = [makePipeline(v, false), null];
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
    draw(encoder, view, sweCur, viewData, palette = 0) {
      viewScratch.fill(0); viewScratch.set(viewData);
      device.queue.writeBuffer(viewBuf, 0, viewScratch);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view,
          clearValue: { r: 0.012, g: 0.014, b: 0.024, a: 1.0 },
          loadOp: 'clear', storeOp: 'store',
        }],
      });
      const pl = pipelines[current];
      pass.setPipeline(palette === 0 ? pl[0] : (pl[1] ??= makePipeline(geometry.views.find(v => v.id === current), true)));
      pass.setBindGroup(0, bgs[sweCur][tracer.cur]);
      pass.draw(6);
      pass.end();
    },
  };
}
