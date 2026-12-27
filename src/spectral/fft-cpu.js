// CPU reference FFTs (float64). Complex data is passed as separate re/im arrays.
// Convention: X[k] = sum_x x[x] * exp(-2*pi*i*k*x/n)  (forward, unnormalized)
//             inverse divides by n.

export function dft(re, im, inverse = false) {
  const n = re.length, sgn = inverse ? 1 : -1;
  const or = new Float64Array(n), oi = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let sr = 0, si = 0;
    for (let x = 0; x < n; x++) {
      const a = sgn * 2 * Math.PI * ((k * x) % n) / n;
      const c = Math.cos(a), s = Math.sin(a);
      sr += re[x] * c - im[x] * s;
      si += re[x] * s + im[x] * c;
    }
    or[k] = inverse ? sr / n : sr;
    oi[k] = inverse ? si / n : si;
  }
  return { re: or, im: oi };
}

// Radix-2 iterative decimation-in-time FFT (bit-reversal + butterflies).
export function fft(re, im, inverse = false) {
  const n = re.length;
  if (n & (n - 1)) throw new Error('fft: n must be a power of two');
  const r = Float64Array.from(re), i = Float64Array.from(im);
  for (let a = 1, b = 0; a < n; a++) { // bit reversal permutation
    let bit = n >> 1;
    for (; b & bit; bit >>= 1) b ^= bit;
    b ^= bit;
    if (a < b) { [r[a], r[b]] = [r[b], r[a]]; [i[a], i[b]] = [i[b], i[a]]; }
  }
  const sgn = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    for (let s = 0; s < n; s += len) {
      for (let j = 0; j < half; j++) {
        const ang = sgn * 2 * Math.PI * j / len;
        const wr = Math.cos(ang), wi = Math.sin(ang);
        const p = s + j, q = p + half;
        const tr = r[q] * wr - i[q] * wi, ti = r[q] * wi + i[q] * wr;
        r[q] = r[p] - tr; i[q] = i[p] - ti;
        r[p] += tr; i[p] += ti;
      }
    }
  }
  if (inverse) for (let k = 0; k < n; k++) { r[k] /= n; i[k] /= n; }
  return { re: r, im: i };
}

// Real -> half spectrum. Returns interleaved Float64Array of length 2*(n/2+1).
export function rfft(x) {
  const n = x.length, m = n / 2 + 1;
  const { re, im } = fft(x, new Float64Array(n));
  const out = new Float64Array(2 * m);
  for (let k = 0; k < m; k++) { out[2 * k] = re[k]; out[2 * k + 1] = im[k]; }
  return out;
}

// Half spectrum (interleaved, n/2+1 bins) -> real signal of length n, 1/n normalized.
// Imag parts of bins 0 and n/2 are ignored (Hermitian symmetry).
export function irfft(c, n) {
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let k = 0; k <= n / 2; k++) {
    re[k] = c[2 * k]; im[k] = (k === 0 || k === n / 2) ? 0 : c[2 * k + 1];
    if (k > 0 && k < n / 2) { re[n - k] = re[k]; im[n - k] = -im[k]; }
  }
  return fft(re, im, true).re;
}

// Batched helpers: rows laid out contiguously.
export function rfftBatch(x, n, batch) {
  const m = n / 2 + 1, out = new Float64Array(batch * 2 * m);
  for (let b = 0; b < batch; b++) out.set(rfft(x.subarray(b * n, (b + 1) * n)), b * 2 * m);
  return out;
}
export function irfftBatch(c, n, batch) {
  const m = n / 2 + 1, out = new Float64Array(batch * n);
  for (let b = 0; b < batch; b++) out.set(irfft(c.subarray(b * 2 * m, (b + 1) * 2 * m), n), b * n);
  return out;
}
