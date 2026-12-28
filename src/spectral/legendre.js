// WebGPU Legendre transform (latitude half of the spherical harmonic transform).
// Conventions, math and buffer layouts are defined in legendre-cpu.js (header);
// summary:
//   Grid-side buffer ("Fourier-latitude"): f32, interleaved (re,im), index
//     (m*nlat + j) for m=0..T, j=0..nlat-1 (j south->north, mu_j = sin(phi_j)).
//     Size: (T+1)*nlat*2 floats.
//   Spectral buffer: f32, interleaved (re,im), triangular, index
//     specOffset(m) + (l-m), specOffset(m) = m(T+1) - m(m-1)/2.
//     Size: (T+1)(T+2) floats.
//   Weights sum to 1; Pbar orthonormal under that sum; no Condon-Shortley phase.
//   forward : grid-side -> spectral   (c = sum_j w_j F Pbar)
//   inverse : spectral  -> grid-side  (F = sum_l c Pbar)
//   inverseH: spectral  -> grid-side using H_l^m = (1-mu^2) dPbar/dmu
//             (for vector synthesis, wired up later in the SHT).
//   forwardH: grid-side -> spectral   (c = sum_j w_j/(1-mu_j^2) F H)   [T7b]
//   forwardDivCurl(enc, A, B, div, curl): fused vector analysis with weights wq = w/(1-mu^2):
//             div = sum_j wq [i m A Pbar - B H],  curl = sum_j wq [i m B Pbar + A H]   [T7b]
//             (A, B = Fourier-latitude arrays of u cos(phi), v cos(phi), pre-scaled by 1/a.)
// Tables are uploaded once as f32 storage buffers; exposed as .buffers.
// Buffers passed in need STORAGE usage. Each call encodes one compute pass.

import legendreWGSL from './legendre.wgsl?raw';
import { buildLegendre, triSize } from './legendre-cpu.js';

export { gaussLegendre, specOffset, specIndex, triSize } from './legendre-cpu.js';

export function createLegendre(device, { T, nlat }) {
  if (nlat < (3 * T + 1) / 2) console.warn(`legendre: nlat=${nlat} < (3T+1)/2 -- aliasing in quadratic terms`);
  const L = buildLegendre(T, nlat);
  const mk = (arr) => {
    const f = Float32Array.from(arr);
    const buf = device.createBuffer({ size: f.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    new Float32Array(buf.getMappedRange()).set(f);
    buf.unmap();
    return buf;
  };
  const buffers = { P: mk(L.P), H: mk(L.H), w: mk(L.w), wq: mk(Float64Array.from(L.mu, (x, j) => L.w[j] / (1 - x * x))) };

  const module = device.createShaderModule({
    code: `const TRUNC: u32 = ${T}u;\nconst NLAT: u32 = ${nlat}u;\n` + legendreWGSL,
  });
  // Explicit layout: with 'auto', an entry point that doesn't use a binding (inverse
  // never reads wts) would drop it from the layout and bind-group creation fails.
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const mkPipe = (entryPoint) => device.createComputePipeline({ layout, compute: { module, entryPoint } });
  const pipes = { forward: mkPipe('forward'), inverse: mkPipe('inverse') };
  const R = { type: 'read-only-storage' }, W = { type: 'storage' };
  const dcBgl = device.createBindGroupLayout({
    entries: [[0, R], [1, R], [4, R], [5, R], [6, R], [7, W], [8, W]]
      .map(([binding, buffer]) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer })),
  });
  const dcPipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [dcBgl] }), compute: { module, entryPoint: 'forward_divcurl' },
  });

  function run(encoder, name, table, inBuf, outBuf, gx, weights = 'w') {
    const pipe = pipes[name];
    const bg = device.createBindGroup({
      layout: bgl,
      entries: [buffers[table], buffers[weights], inBuf, outBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(gx / 64), T + 1);
    pass.end();
  }

  return {
    T, nlat, ntri: triSize(T),
    gridFloats: (T + 1) * nlat * 2,
    specFloats: triSize(T) * 2,
    mu: L.mu, w: L.w,
    buffers,
    forward:  (encoder, inBuf, outBuf) => run(encoder, 'forward', 'P', inBuf, outBuf, T + 1),
    inverse:  (encoder, inBuf, outBuf) => run(encoder, 'inverse', 'P', inBuf, outBuf, nlat),
    inverseH: (encoder, inBuf, outBuf) => run(encoder, 'inverse', 'H', inBuf, outBuf, nlat),
    forwardH: (encoder, inBuf, outBuf) => run(encoder, 'forward', 'H', inBuf, outBuf, T + 1, 'wq'),
    forwardDivCurl(encoder, A, B, div, curl) {
      const bg = device.createBindGroup({
        layout: dcBgl,
        entries: [[0, buffers.P], [1, buffers.wq], [4, buffers.H], [5, A], [6, B], [7, div], [8, curl]]
          .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(dcPipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil((T + 1) / 64), T + 1);
      pass.end();
    },
    destroy() { for (const b of Object.values(buffers)) b.destroy(); },
  };
}
