// WebGPU spherical harmonic transform: longitude FFT (fft.js) + Legendre (legendre.js)
// glued by small pack/unpack kernels (sht.wgsl). Math, grid, spectral layout and the
// vector-synthesis conventions are documented in sht-cpu.js (the float64 reference);
// summary:
//   createSHT(device, { T, nlat, nlon, a = 1 }) ->
//     { analysis(enc, gridBuf, specBuf), synthesis(enc, specBuf, gridBuf),
//       synthesisUV(enc, psiSpec, chiSpec, uBuf, vBuf),
//       analysisDivCurl(enc, uBuf, vBuf, divSpec, curlSpec),
//       laplacian(enc, inSpec, outSpec), invLaplacian(enc, inSpec, outSpec),
//       laplacianInPlace(enc, spec), invLaplacianInPlace(enc, spec),
//       vortDiv(enc, psiSpec, chiSpec, zetaSpec, deltaSpec),
//       gridFloats, specFloats, mu, w, phi, cosphi, lon, destroy() }
//   Grid buffers: f32 [j*nlon + i], j=0 south, nlat*nlon floats.
//   Spectral buffers: f32 interleaved (re,im), triangular specOffset(m)+(l-m), specFloats = (T+1)(T+2).
//   Field = sum_{m=-T..T} c_l^m Pbar_l^m e^{imλ} (c^{-m}=conj c^m); Pbar orthonormal, weights sum 1,
//   no Condon-Shortley phase. m=0 coefficients must be real (imag ignored by the FFT inverse).
//   synthesisUV: u = (1/(a cosφ)) ∂χ/∂λ − (1/a) ∂ψ/∂φ ;  v = (1/(a cosφ)) ∂ψ/∂λ + (1/a) ∂χ/∂φ.
//   analysisDivCurl: grid PHYSICAL (u, v) -> spectral div, curl (same as sht-cpu.js): with U = u cosφ,
//     V = v cosφ:  div = 1/(a(1-μ²)) ∂U/∂λ + 1/a ∂V/∂μ,  curl = 1/(a(1-μ²)) ∂V/∂λ - 1/a ∂U/∂μ
//     (∂/∂μ integrated by parts onto H; Legendre forwardDivCurl with weights w/(1-μ²); the cosφ/a
//     factor is applied per row in the Fourier domain).
//   zeta = ∇²ψ, delta = ∇²χ (∇² = −l(l+1)/a² per coefficient; inverse maps l=0 -> 0).
//   Buffers need STORAGE usage; every call records compute passes into the caller's encoder.
//   Input and output buffers of a call must be different buffers (except *InPlace).
//   Float32 throughout on GPU: expect ~1e-6 relative errors.
import shaderSrc from './sht.wgsl?raw';
import { createFFT } from './fft.js';
import { createLegendre } from './legendre.js';
import { validateSHT } from './sht-cpu.js';
import { triSize } from './legendre-cpu.js';

export function createSHT(device, { T, nlat, nlon, a = 1 }) {
  validateSHT({ T, nlat, nlon });
  const fft = createFFT(device, { n: nlon, batch: nlat });
  const leg = createLegendre(device, { T, nlat });
  const nbins = nlon / 2 + 1, ntri = triSize(T);
  const flFloats = leg.gridFloats, fftSpecFloats = nlat * nbins * 2;

  const mkBuf = (floats, data) => {
    const b = device.createBuffer({ size: floats * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (data) device.queue.writeBuffer(b, 0, Float32Array.from(data));
    return b;
  };
  const scratch = [];
  const tmp = (floats) => { const b = mkBuf(floats); scratch.push(b); return b; };
  const fl = [tmp(flFloats), tmp(flFloats), tmp(flFloats), tmp(flFloats), tmp(flFloats), tmp(flFloats)];
  const fs = tmp(fftSpecFloats);

  const mu = leg.mu, cosphi = Float64Array.from(mu, (x) => Math.sqrt(1 - x * x));
  const phi = Float64Array.from(mu, Math.asin);
  const lon = Float64Array.from({ length: nlon }, (_, i) => 2 * Math.PI * i / nlon);
  const invcos = mkBuf(nlat, Float64Array.from(cosphi, (c) => 1 / (a * c)));
  const cosOverA = mkBuf(nlat, Float64Array.from(cosphi, (c) => c / a));
  const lapT = new Float64Array(ntri), invLapT = new Float64Array(ntri);
  for (let m = 0, i = 0; m <= T; m++) for (let l = m; l <= T; l++, i++) {
    lapT[i] = -l * (l + 1) / (a * a); invLapT[i] = l === 0 ? 0 : 1 / lapT[i];
  }
  const lapBuf = mkBuf(ntri, lapT), invLapBuf = mkBuf(ntri, invLapT);

  const module = device.createShaderModule({
    code: `const TRUNC: u32 = ${T}u;\nconst NLAT: u32 = ${nlat}u;\nconst NLON: u32 = ${nlon}u;\n` + shaderSrc,
  });
  const pipe = (entryPoint) => device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
  const P = { pack: pipe('pack_fwd'), packScaled: pipe('pack_fwd_scaled'), unpack: pipe('unpack_inv'), uv: pipe('uv_combine'), scale: pipe('scale'), scaleIP: pipe('scale_inplace') };

  function dispatch(enc, pipeline, bindings, threads) {
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: Object.entries(bindings).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })),
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(threads / 64));
    pass.end();
  }
  const pack = (enc, src, dst) => dispatch(enc, P.pack, { 0: src, 1: dst }, nlat * (T + 1));
  const unpack = (enc, src, dst) => dispatch(enc, P.unpack, { 2: src, 3: dst }, nlat * nbins);

  const analysis = (enc, grid, spec) => { fft.forward(enc, grid, fs); pack(enc, fs, fl[0]); leg.forward(enc, fl[0], spec); };
  const synthesis = (enc, spec, grid) => { leg.inverse(enc, spec, fl[0]); unpack(enc, fl[0], fs); fft.inverse(enc, fs, grid); };
  function synthesisUV(enc, psi, chi, uBuf, vBuf) {
    leg.inverse(enc, chi, fl[0]); leg.inverse(enc, psi, fl[1]);
    leg.inverseH(enc, psi, fl[2]); leg.inverseH(enc, chi, fl[3]);
    dispatch(enc, P.uv, { 4: fl[0], 5: fl[1], 6: fl[2], 7: fl[3], 8: fl[4], 9: fl[5], 10: invcos }, nlat * (T + 1));
    unpack(enc, fl[4], fs); fft.inverse(enc, fs, uBuf);
    unpack(enc, fl[5], fs); fft.inverse(enc, fs, vBuf);
  }
  function analysisDivCurl(enc, uBuf, vBuf, div, curl) {
    fft.forward(enc, uBuf, fs); dispatch(enc, P.packScaled, { 0: fs, 1: fl[0], 14: cosOverA }, nlat * (T + 1));
    fft.forward(enc, vBuf, fs); dispatch(enc, P.packScaled, { 0: fs, 1: fl[1], 14: cosOverA }, nlat * (T + 1));
    leg.forwardDivCurl(enc, fl[0], fl[1], div, curl);
  }
  const scale = (enc, tab, src, dst) => dispatch(enc, P.scale, { 11: tab, 12: src, 13: dst }, ntri);
  const scaleIP = (enc, tab, io) => dispatch(enc, P.scaleIP, { 11: tab, 15: io }, ntri);

  return {
    T, nlat, nlon, a, ntri, gridFloats: nlat * nlon, specFloats: 2 * ntri,
    mu, w: leg.w, phi, cosphi, lon, legendre: leg, fft,
    analysis, synthesis, synthesisUV, analysisDivCurl,
    laplacian: (enc, i, o) => scale(enc, lapBuf, i, o),
    invLaplacian: (enc, i, o) => scale(enc, invLapBuf, i, o),
    laplacianInPlace: (enc, io) => scaleIP(enc, lapBuf, io),
    invLaplacianInPlace: (enc, io) => scaleIP(enc, invLapBuf, io),
    vortDiv(enc, psi, chi, zeta, delta) { scale(enc, lapBuf, psi, zeta); scale(enc, lapBuf, chi, delta); },
    destroy() { fft.destroy(); leg.destroy(); for (const b of [...scratch, invcos, cosOverA, lapBuf, invLapBuf]) b.destroy(); },
  };
}
