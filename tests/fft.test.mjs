// Run: node tests/fft.test.mjs
import { dft, fft, rfft, irfft } from '../src/spectral/fft-cpu.js';

let failed = 0;
function check(name, err, tol) {
  const ok = err <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}: max err ${err.toExponential(3)} (tol ${tol.toExponential(0)})`);
}
let seed = 12345;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
const randArr = (n) => Float64Array.from({ length: n }, rnd);
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
const f32 = (a) => Float64Array.from(Float32Array.from(a));

for (const n of [64, 128, 256]) {
  const re = randArr(n), im = randArr(n);
  const a = fft(re, im), b = dft(re, im);
  check(`radix2 vs DFT forward n=${n}`, Math.max(maxDiff(a.re, b.re), maxDiff(a.im, b.im)), 1e-10);
  const ai = fft(re, im, true), bi = dft(re, im, true);
  check(`radix2 vs DFT inverse n=${n}`, Math.max(maxDiff(ai.re, bi.re), maxDiff(ai.im, bi.im)), 1e-12);
}

for (const n of [64, 128, 256, 512]) {
  const x = randArr(n);
  check(`real round-trip n=${n} (f64)`, maxDiff(irfft(rfft(x), n), x), 1e-12);
  // f32 semantics: quantize input and spectrum to f32
  check(`real round-trip n=${n} (f32-quantized spectrum)`, maxDiff(irfft(f32(rfft(f32(x))), n), x), 1e-4);

  // Parseval: sum|x|^2 = (1/n) sum_{k=0}^{n-1} |X_k|^2, using half-spectrum with doubled interior bins
  const c = rfft(x), m = n / 2 + 1;
  let e = 0; for (let i = 0; i < n; i++) e += x[i] * x[i];
  let s = 0;
  for (let k = 0; k < m; k++) {
    const p = c[2 * k] ** 2 + c[2 * k + 1] ** 2;
    s += (k === 0 || k === n / 2) ? p : 2 * p;
  }
  check(`Parseval n=${n}`, Math.abs(e - s / n) / e, 1e-12);

  // Half-spectrum agrees with naive DFT
  const d = dft(x, new Float64Array(n));
  let md = 0;
  for (let k = 0; k < m; k++) md = Math.max(md, Math.abs(c[2 * k] - d.re[k]), Math.abs(c[2 * k + 1] - d.im[k]));
  check(`rfft vs naive DFT n=${n}`, md, 1e-10);
}

for (const [n, k0] of [[64, 5], [128, 17], [256, 1], [256, 128], [512, 31]]) {
  const x = Float64Array.from({ length: n }, (_, i) => Math.cos(2 * Math.PI * k0 * i / n));
  const c = rfft(x);
  let err = 0;
  for (let k = 0; k <= n / 2; k++) {
    const expRe = k === k0 ? (k0 === n / 2 ? n : n / 2) : 0;
    err = Math.max(err, Math.abs(c[2 * k] - expRe), Math.abs(c[2 * k + 1]));
  }
  check(`single mode cos k=${k0} n=${n}`, err, 1e-9);
}

console.log(failed ? `\n${failed} check(s) FAILED` : '\nAll checks passed');
process.exit(failed ? 1 : 0);
