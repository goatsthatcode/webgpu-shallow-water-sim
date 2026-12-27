// Plain-JS float64 reference for the latitude (Legendre) half of the spherical
// harmonic transform. No browser/WebGPU dependencies; runs under node.
//
// CONVENTIONS (shared with legendre.js / legendre.wgsl)
//   mu_j = sin(phi_j), Gauss-Legendre nodes, ascending (j=0 is the southernmost).
//   Weights are normalized to sum to 1 (i.e. standard GL weights / 2), so
//       sum_j w_j Pbar_l^m(mu_j) Pbar_l'^m(mu_j) = delta_ll'
//   and Pbar_0^0 = 1, Pbar_1^0 = sqrt(3) mu.  No Condon-Shortley phase.
//   Pbar is the "4pi / geodesy-style" normalization: (1/2) int_-1^1 Pbar^2 dmu = 1.
//   Forward:  c_l^m = sum_j w_j F_m(mu_j) Pbar_l^m(mu_j)
//   Inverse:  F_m(mu_j) = sum_{l=m}^{T} c_l^m Pbar_l^m(mu_j)
//   H_l^m = (1-mu^2) dPbar_l^m/dmu = -l e_{l+1} Pbar_{l+1}^m + (l+1) e_l Pbar_{l-1}^m,
//   e_l = sqrt((l^2-m^2)/(4l^2-1)).  inverseH uses H in place of Pbar.
//
// LAYOUTS (all complex data interleaved re,im)
//   Triangular spectral array, m = 0..T, l = m..T:
//     specOffset(T,m) = m(T+1) - m(m-1)/2 ;  index of (l,m) = specOffset(m) + (l-m)
//     complex length ntri = (T+1)(T+2)/2 ; float length 2*ntri.
//   Grid-side Fourier array: index (m*nlat + j), float offset 2*(m*nlat+j),
//     length (T+1)*nlat complex.
//   Tables P, H (Float64Array or Float32Array): block for m starts at
//     nlat*specOffset(m); inside, element (j,k=l-m) is at j*(T-m+1)+k.
//   Weights w: length nlat.

export function specOffset(T, m) { return m * (T + 1) - (m * (m - 1)) / 2; }
export function triSize(T) { return ((T + 1) * (T + 2)) / 2; }
export function specIndex(T, l, m) { return specOffset(T, m) + (l - m); }

// Gauss-Legendre nodes (ascending) and weights summing to 1.
export function gaussLegendre(n) {
  const x = new Float64Array(n), w = new Float64Array(n);
  for (let i = 0; i < Math.ceil(n / 2); i++) {
    let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5)), dp = 1;
    for (let it = 0; it < 100; it++) {
      let p0 = 1, p1 = z;
      for (let k = 2; k <= n; k++) { const p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
      const pn = n === 1 ? z : p1, pn1 = n === 1 ? 1 : p0;
      dp = n * (z * pn - pn1) / (z * z - 1);
      const dz = pn / dp; z -= dz;
      if (Math.abs(dz) < 1e-16) break;
    }
    // recompute derivative at converged root
    let p0 = 1, p1 = z;
    for (let k = 2; k <= n; k++) { const p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
    dp = n * (z * (n === 1 ? z : p1) - (n === 1 ? 1 : p0)) / (z * z - 1);
    const wi = 2 / ((1 - z * z) * dp * dp) / 2; // halved: weights sum to 1
    x[i] = -z; x[n - 1 - i] = z; w[i] = wi; w[n - 1 - i] = wi;
  }
  return { mu: x, w };
}

// Tables at arbitrary points mu (length n). Returns {P,H} in the layout above
// with nlat = n.
export function legendreTables(T, mu) {
  const n = mu.length, ntri = triSize(T);
  const P = new Float64Array(n * ntri), H = new Float64Array(n * ntri);
  const col = new Float64Array(T + 2); // Pbar_l^m for l = m..T+1 at fixed (j,m), index l-m
  for (let m = 0; m <= T; m++) {
    const nl = T - m + 1, base = n * specOffset(T, m);
    for (let j = 0; j < n; j++) {
      const x = mu[j], s = Math.sqrt(Math.max(0, 1 - x * x));
      let pmm = 1;
      for (let k = 1; k <= m; k++) pmm *= Math.sqrt((2 * k + 1) / (2 * k)) * s;
      col[0] = pmm;
      col[1] = Math.sqrt(2 * m + 3) * x * pmm;
      for (let l = m + 2; l <= T + 1; l++) {
        const a = Math.sqrt((4 * l * l - 1) / (l * l - m * m));
        const b = Math.sqrt(((l - 1) * (l - 1) - m * m) / (4 * (l - 1) * (l - 1) - 1));
        col[l - m] = a * (x * col[l - m - 1] - b * col[l - m - 2]);
      }
      const e = (l) => (l <= m ? 0 : Math.sqrt((l * l - m * m) / (4 * l * l - 1)));
      for (let k = 0; k < nl; k++) {
        const l = m + k;
        P[base + j * nl + k] = col[k];
        H[base + j * nl + k] = -l * e(l + 1) * col[k + 1] + (l + 1) * e(l) * (k > 0 ? col[k - 1] : 0);
      }
    }
  }
  return { P, H };
}

export function buildLegendre(T, nlat, { f32 = false } = {}) {
  const { mu, w } = gaussLegendre(nlat);
  let { P, H } = legendreTables(T, mu);
  let wq = w;
  if (f32) { P = Float64Array.from(Float32Array.from(P)); H = Float64Array.from(Float32Array.from(H)); wq = Float64Array.from(Float32Array.from(w)); }
  return { T, nlat, mu, w: wq, P, H, ntri: triSize(T) };
}

// F: grid-side Fourier array -> c: spectral array.
export function forwardCPU(L, F, c = new Float64Array(2 * L.ntri)) {
  const { T, nlat, w, P } = L;
  for (let m = 0; m <= T; m++) {
    const nl = T - m + 1, base = nlat * specOffset(T, m), co = specOffset(T, m);
    for (let k = 0; k < nl; k++) {
      let re = 0, im = 0;
      for (let j = 0; j < nlat; j++) {
        const p = w[j] * P[base + j * nl + k], fi = 2 * (m * nlat + j);
        re += p * F[fi]; im += p * F[fi + 1];
      }
      c[2 * (co + k)] = re; c[2 * (co + k) + 1] = im;
    }
  }
  return c;
}

// c -> grid-side Fourier array. table: 'P' (default) or 'H'.
export function inverseCPU(L, c, out = new Float64Array(2 * (L.T + 1) * L.nlat), table = 'P') {
  const { T, nlat } = L, tab = L[table];
  for (let m = 0; m <= T; m++) {
    const nl = T - m + 1, base = nlat * specOffset(T, m), co = specOffset(T, m);
    for (let j = 0; j < nlat; j++) {
      let re = 0, im = 0;
      for (let k = 0; k < nl; k++) {
        const p = tab[base + j * nl + k];
        re += p * c[2 * (co + k)]; im += p * c[2 * (co + k) + 1];
      }
      out[2 * (m * nlat + j)] = re; out[2 * (m * nlat + j) + 1] = im;
    }
  }
  return out;
}
