// Plain-JS float64 reference for the full spherical harmonic transform
// (longitude FFT + Legendre). No browser/WebGPU dependencies; runs under node.
//
// GRID
//   nlon = n (power of two) equally spaced longitudes lambda_i = 2*pi*i/nlon.
//   nlat Gaussian latitudes, mu_j = sin(phi_j) ascending (j=0 southernmost).
//   Grid field layout: row-major  f[j*nlon + i].
//   Triangular truncation T. Dealiasing requirements (validated, throws):
//       nlon >= 3T+1,   nlat >= (3T+1)/2.
//
// SPECTRAL REPRESENTATION (a real field f)
//   f(lambda,mu) = sum_{m=-T}^{T} sum_{l=|m|}^{T} c_l^m Pbar_l^m(mu) e^{i m lambda},
//   c_l^{-m} = conj(c_l^m) (only m >= 0 is stored; Im c_l^0 is ignored/zero).
//   So c_l^m is the *complex amplitude* of e^{i m lambda}: a field 2*Pbar*cos(m lambda)
//   has c = 1 (m>0), and c_0^0 is the global (area-weighted) mean.
//   Pbar: orthonormal under weights summing to 1, no Condon-Shortley phase
//   (see legendre-cpu.js). Spectral layout: triangular, interleaved (re,im),
//   index specOffset(T,m)+(l-m), length (T+1)(T+2) floats.
//   Analysis = FFT row (X = FFT(f)), F_m = X[m]/nlon, then Legendre forward.
//
// VECTOR SYNTHESIS (planet radius a, default 1)
//   Streamfunction psi and velocity potential chi (spectral):
//       u = 1/(a cos(phi)) d chi/d lambda  -  1/a d psi/d phi
//       v = 1/(a cos(phi)) d psi/d lambda  +  1/a d chi/d phi
//   (V = k x grad psi + grad chi; zeta = lap psi, delta = lap chi, a-scaled.)
//   With d/dphi = cos(phi) d/dmu and H = (1-mu^2) dPbar/dmu = cos^2(phi) dPbar/dmu:
//       d f/d phi = (1/cos phi) * sum f_lm H_l^m e^{im lambda}
//   hence   u cos(phi) = (1/a) [ i m chi_P  - psi_H ],  v cos(phi) = (1/a) [ i m psi_P + chi_H ]
//   where X_P / X_H are the per-m Legendre inverse sums with Pbar / H. These
//   Fourier-latitude arrays are divided by cos(phi_j) (Gaussian nodes avoid the
//   poles) and then inverse-FFT'd. Solid body rotation: psi = -a u0 sin(phi)
//   (= -a u0/sqrt3 Pbar_1^0) gives u = u0 cos(phi), v = 0.
//
// SPECTRAL HELPERS
//   laplacian:    c_l^m *= -l(l+1)/a^2.   invLaplacian: divides; l=0 -> 0.
//   vortDiv(psi,chi) -> {zeta: lap psi, delta: lap chi}.
//   analysisDivCurl(u,v) (CPU only): grid (u,v) -> spectral {div, curl} via
//       div  = 1/(a(1-mu^2)) dU/dlambda + 1/a dV/dmu,   U=u cos, V=v cos
//       curl = 1/(a(1-mu^2)) dV/dlambda - 1/a dU/dmu
//     with dmu integrated by parts onto H:  c = (1/a) sum_j w_j/(1-mu_j^2) [ i m A_m Pbar - B_m H ].

import { buildLegendre, forwardCPU, inverseCPU, specOffset, triSize } from './legendre-cpu.js';
import { rfft, irfft } from './fft-cpu.js';

export function validateSHT({ T, nlat, nlon }) {
  if (!Number.isInteger(T) || T < 1) throw new Error('SHT: T must be a positive integer');
  if (nlon < 2 || (nlon & (nlon - 1))) throw new Error(`SHT: nlon=${nlon} must be a power of two`);
  if (nlon < 3 * T + 1) throw new Error(`SHT: nlon=${nlon} < 3T+1=${3 * T + 1} (aliasing)`);
  if (nlat < (3 * T + 1) / 2) throw new Error(`SHT: nlat=${nlat} < (3T+1)/2=${(3 * T + 1) / 2} (aliasing)`);
}

export function createSHTCPU({ T, nlat, nlon, a = 1, f32Tables = false }) {
  validateSHT({ T, nlat, nlon });
  const L = buildLegendre(T, nlat, { f32: f32Tables });
  const ntri = L.ntri, nfl = (T + 1) * nlat, M = nlon / 2 + 1;
  const mu = L.mu, cosphi = Float64Array.from(mu, (x) => Math.sqrt(1 - x * x));
  const phi = Float64Array.from(mu, Math.asin);
  const lon = Float64Array.from({ length: nlon }, (_, i) => 2 * Math.PI * i / nlon);

  // eigenvalues per triangular index
  const lapEig = new Float64Array(ntri), invLapEig = new Float64Array(ntri);
  for (let m = 0; m <= T; m++) for (let l = m; l <= T; l++) {
    const i = specOffset(T, m) + l - m;
    lapEig[i] = -l * (l + 1) / (a * a);
    invLapEig[i] = l === 0 ? 0 : 1 / lapEig[i];
  }

  // grid -> Fourier-latitude array (m*nlat+j)
  function gridToFL(f) {
    const F = new Float64Array(2 * nfl);
    for (let j = 0; j < nlat; j++) {
      const X = rfft(f.subarray(j * nlon, (j + 1) * nlon));
      for (let m = 0; m <= T; m++) { F[2 * (m * nlat + j)] = X[2 * m] / nlon; F[2 * (m * nlat + j) + 1] = X[2 * m + 1] / nlon; }
    }
    return F;
  }
  function flToGrid(F, out = new Float64Array(nlat * nlon)) {
    const c = new Float64Array(2 * M);
    for (let j = 0; j < nlat; j++) {
      c.fill(0);
      for (let m = 0; m <= T; m++) { c[2 * m] = F[2 * (m * nlat + j)] * nlon; c[2 * m + 1] = F[2 * (m * nlat + j) + 1] * nlon; }
      out.set(irfft(c, nlon), j * nlon);
    }
    return out;
  }

  const analysis = (grid) => forwardCPU(L, gridToFL(grid));
  const synthesis = (spec) => flToGrid(inverseCPU(L, spec));

  function synthesisUV(psi, chi) {
    const chiP = inverseCPU(L, chi), psiP = inverseCPU(L, psi);
    const psiH = inverseCPU(L, psi, undefined, 'H'), chiH = inverseCPU(L, chi, undefined, 'H');
    const U = new Float64Array(2 * nfl), V = new Float64Array(2 * nfl);
    for (let m = 0; m <= T; m++) for (let j = 0; j < nlat; j++) {
      const o = 2 * (m * nlat + j), s = 1 / (a * cosphi[j]);
      U[o] = s * (-m * chiP[o + 1] - psiH[o]);     U[o + 1] = s * (m * chiP[o] - psiH[o + 1]);
      V[o] = s * (-m * psiP[o + 1] + chiH[o]);     V[o + 1] = s * (m * psiP[o] + chiH[o + 1]);
    }
    return { u: flToGrid(U), v: flToGrid(V) };
  }

  const scale = (c, eig) => { const o = new Float64Array(c.length); for (let i = 0; i < ntri; i++) { o[2 * i] = c[2 * i] * eig[i]; o[2 * i + 1] = c[2 * i + 1] * eig[i]; } return o; };
  const laplacian = (c) => scale(c, lapEig);
  const invLaplacian = (c) => scale(c, invLapEig);
  const vortDiv = (psi, chi) => ({ zeta: laplacian(psi), delta: laplacian(chi) });

  function analysisDivCurl(u, v) {
    const Ug = new Float64Array(u.length), Vg = new Float64Array(v.length);
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) { Ug[j * nlon + i] = u[j * nlon + i] * cosphi[j]; Vg[j * nlon + i] = v[j * nlon + i] * cosphi[j]; }
    const UF = gridToFL(Ug), VF = gridToFL(Vg);
    const proj = (A, B) => { // c = (1/a) sum_j w/(1-mu^2) [ i m A Pbar - B H ]
      const c = new Float64Array(2 * ntri);
      for (let m = 0; m <= T; m++) {
        const nl = T - m + 1, base = nlat * specOffset(T, m), co = specOffset(T, m);
        for (let k = 0; k < nl; k++) {
          let re = 0, im = 0;
          for (let j = 0; j < nlat; j++) {
            const q = L.w[j] / (1 - mu[j] * mu[j]) / a, p = L.P[base + j * nl + k], h = L.H[base + j * nl + k], o = 2 * (m * nlat + j);
            re += q * (-m * A[o + 1] * p - B[o] * h);
            im += q * (m * A[o] * p - B[o + 1] * h);
          }
          c[2 * (co + k)] = re; c[2 * (co + k) + 1] = im;
        }
      }
      return c;
    };
    const negU = UF.map((x) => -x);
    return { div: proj(UF, VF), curl: proj(VF, negU) };
  }

  return { T, nlat, nlon, a, ntri, specFloats: 2 * ntri, gridSize: nlat * nlon, legendre: L, mu, phi, cosphi, lon,
    lapEig, invLapEig, analysis, synthesis, synthesisUV, laplacian, invLaplacian, vortDiv, analysisDivCurl };
}
