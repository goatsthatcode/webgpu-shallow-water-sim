// Batched 1D real FFT along the longitude axis (WebGPU).
//
// createFFT(device, { n, batch }) -> { forward(encoder, inBuf, outBuf), inverse(encoder, inBuf, outBuf), destroy() }
//
// n: power of two, 64..512. batch: number of rows (one per latitude ring).
// Buffers are f32 storage buffers (usage STORAGE; add COPY_SRC/COPY_DST as needed by caller).
//
// Real (grid) layout:     batch * n floats, row-major: real[row * n + lon].
// Spectral layout:        batch * (n/2 + 1) complex values, interleaved (re, im) f32:
//                         spec[(row * (n/2+1) + k) * 2 + {0,1}], k = 0..n/2.
//                         Bytes: batch*(n/2+1)*8.
// forward:  real -> spec, X[k] = sum_x x[x] exp(-2*pi*i*k*x/n), unnormalized.
// inverse:  spec -> real, x[x] = (1/n) * sum_k X[k] exp(+2*pi*i*k*x/n) over the full Hermitian
//           spectrum (bins n-k are conj of bin k). Imag parts of bins 0 and n/2 are ignored.
// Commands are recorded into the caller's encoder (one compute pass each); in/out must differ.
import shaderSrc from './fft.wgsl?raw';

export function createFFT(device, { n, batch }) {
  if (n < 64 || n > 512 || (n & (n - 1))) throw new Error('createFFT: n must be a power of two in [64, 512]');
  const logn = Math.log2(n);
  const m = n / 2 + 1;

  const tw = new Float32Array(n); // n/2 vec2
  for (let j = 0; j < n / 2; j++) {
    tw[2 * j] = Math.cos(2 * Math.PI * j / n);
    tw[2 * j + 1] = Math.sin(2 * Math.PI * j / n);
  }
  const twBuf = device.createBuffer({ size: tw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(twBuf, 0, tw);

  const module = device.createShaderModule({ code: shaderSrc });
  const mk = (entryPoint) => device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint, constants: { N: n, LOGN: logn } },
  });
  const fwdPipe = mk('forward_main');
  const invPipe = mk('inverse_main');

  function run(pipe, encoder, inBuf, outBuf) {
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: twBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(batch);
    pass.end();
  }

  return {
    n, batch, specFloats: batch * m * 2, realFloats: batch * n,
    forward: (encoder, inBuf, outBuf) => run(fwdPipe, encoder, inBuf, outBuf),
    inverse: (encoder, inBuf, outBuf) => run(invPipe, encoder, inBuf, outBuf),
    destroy() { twBuf.destroy(); },
  };
}
