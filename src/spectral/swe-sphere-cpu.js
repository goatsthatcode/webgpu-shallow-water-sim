// Plain-JS float64 reference solver: single-layer shallow water on the sphere,
// vorticity-divergence form, spectral transform method, explicit RK4.
// No browser/WebGPU dependencies; runs under node. Oracle for the T7b GPU port.
//
// CONVENTIONS (all transforms from sht-cpu.js; see its header)
//   a = radius, Omega = rotation rate, mu = sin(phi), f = 2 Omega mu (a grid field sw.fGrid,
//   because Williamson case 2 with alpha != 0 needs the rotated f; see makeIC).
//   Prognostic spectral state (triangular T, interleaved re/im, length 2*ntri):
//     zeta  = relative vorticity,  delta = divergence,
//     phi   = Phi' where Phi = PhiBar + Phi' is the geopotential of the FLUID DEPTH
//             (g * h*, h* = h - h_s).  PhiBar is a constant (we use the area mean of
//             the initial Phi, so Phi'_00 = 0 at t = 0 and Phi' is small; good for f32).
//   Free-surface height h = (PhiBar + Phi')/g + h_s.   Phi_s = g h_s (spectral, truncated).
//
// EQUATIONS (verified by tests/swe-sphere.test.mjs)
//   psi = lap^-1 zeta, chi = lap^-1 delta;  (u, v) = synthesisUV(psi, chi)  (physical m/s)
//   eta = zeta + f;  KE = (u^2 + v^2)/2
//   d zeta /dt = - div(eta u, eta v)
//   d delta/dt = + curl(eta u, eta v) - lap(Phi' + Phi_s + KE)
//   d Phi' /dt = - PhiBar delta - div(Phi' u, Phi' v)
//   div/curl via sht.analysisDivCurl(Flambda, Fphi), which takes the PHYSICAL vector
//   components on the grid and multiplies by cos(phi) internally.
//   The scalar term is assembled spectrally: analysis(KE) + Phi' + Phi_s (Phi' and
//   Phi_s are already spectral; avoids a synthesis/analysis round trip of Phi').
//   Optional latent-heating source (T8d, off by default): d Phi'/dt += S, S = analysis(g lambda P)
//   with the (l=0, m=0) coefficient dropped, i.e. g lambda (P - area mean P), P in 1/s. Set with
//   sw.setPhiSource(Pgrid, g*lambda) (null / scale 0 clears it). S_00 = 0 exactly, so Phi'_00 (mass)
//   is untouched; S is held fixed during a step (the precipitation field is lagged).
//
// TIME STEPPING
//   Classical RK4 on the spectral state (zeta, delta, phi), then (operator split, once
//   per step) the spectral hyperdiffusion filter
//     c_l^m *= exp(-dt * K * (l(l+1)/(T(T+1)))^p)    applied to zeta, delta, phi.
//   l = 0 factor is exactly 1 (mass untouched).
//   Optional radiative relaxation + linear drag (T13a, off by default; src/spectral/forcing.js and
//   docs/SPEC-T13-forcing.md), operator split AFTER the filter, once per step, exact exponentials:
//     Phi' <- Phi_eq' + (Phi' - Phi_eq') e^{-dt/tau_rad},   zeta, delta <- e^{-dt/tau_drag} (zeta, delta)
//   written as Phi' -= k_rad (Phi' - Phi_eq'), zeta -= k_drag zeta, k = 1 - e^{-dt/tau} = -expm1(-dt/tau)
//   (same arithmetic form as the GPU kernel swe-forcing.wgsl).
//   Phi_eq' is a spectral array with (0,0) = 0, so Phi'_00 (mass) is untouched. Off (forcing null, or both
//   taus non-positive / infinite) = no arithmetic at all, i.e. bit-identical to the unforced solver.
//
// API
//   const sw = createSWESphereCPU({ T, nlat, nlon, a, Omega, g, filter: {K, p} | null, linear });
//   sw.makeIC(caseId, opts) -> { state, PhiBar, phisSpec, grid:{h,u,v,hs}, hExact? }
//       caseId: 'ws2' (opts.alpha), 'ws5', 'mode' (single harmonic in Phi': opts {l,m,amp,PhiBar}),
//       'rest' (no flow, flat surface, opts.depth m).
//       Also installs the case constants (sw.PhiBar, sw.phisSpec, sw.phisGrid) in the solver.
//   sw.tendency(state, keep=false) -> dstate   (keep: dstate.stages = grid/spectral intermediates)
//   sw.rk4Step(state, dt, keep=false) -> new state (filter applied); keep: .stages = {k1..k4, s2..s4, unfiltered}
//   sw.applyFilter(state, dt) -> new state
//   sw.setPhiSource(Pgrid | null, scale) -> source spectrum (or null); see EQUATIONS
//   sw.setForcing({ tauRad, tauDrag, PhiEqSpec } | null) -> the installed forcing (or null); also the
//       constructor option `forcing`. tau in s (<= 0 / null / Infinity = that process off), PhiEqSpec =
//       spectral Phi_eq' (forcing.js equilibriumPhiSpec; (0,0) is forced to 0; default zeros).
//       Diurnal cycle (T13b): optional `diurnal: { dayLength (s), lon0 (rad) }`; PhiEqSpec is then the point-sun spectrum for
//       lonS = 0 and each split step uses it rotated to lonS(t) = lon0 - 2 pi t/dayLength at the step MIDPOINT
//       (forcing.js sunLon / rotateSpec). Without `diurnal` nothing changes (bit-identical static forcing).
//   sw.applyForcing(state, dt, forcing = sw.forcing) -> new state (the split step used by rk4Step)
//   sw.heightGrid(state) -> free-surface h on the grid (m)
//   sw.diagnostics(state) -> { mass, energy, enstrophy, hmin, hmax, ... }
//   state = { zeta, delta, phi, t }  (Float64Array spectra, t in seconds)

import { createSHTCPU } from './sht-cpu.js';
import { specIndex, forwardCPU, inverseCPU, specOffset } from './legendre-cpu.js';
import { forcingFactors, sunLon, rotateSpec } from './forcing.js';

// ---------------------------------------------------------------------------
// Fast transforms: numerically equivalent re-implementation of the four sht-cpu.js
// transforms used per stage (same Legendre tables, same formulas), with precomputed FFT
// twiddles, two real latitude rows packed per complex FFT and reusable buffers. ~4x
// faster than the reference FFT (which recomputes trig per butterfly). The test suite
// checks it against createSHTCPU to roundoff. Same return conventions as sht-cpu.js.

export function createFastSHT(S) {
  const { T, nlat, nlon, a, mu, cosphi, ntri } = S, L = S.legendre, n = nlon, nfl = (T + 1) * nlat;
  if (nlat % 2) throw new Error('createFastSHT: nlat must be even');
  const logn = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < logn; b++) r |= ((i >> b) & 1) << (logn - 1 - b); rev[i] = r; }
  const twr = new Float64Array(n / 2), twi = new Float64Array(n / 2); // exp(-2 pi i k/n)
  for (let k = 0; k < n / 2; k++) { twr[k] = Math.cos(2 * Math.PI * k / n); twi[k] = -Math.sin(2 * Math.PI * k / n); }
  const re = new Float64Array(n), im = new Float64Array(n);
  function fftInPlace(sgn) { // sgn -1 forward (exp(-i)), +1 inverse (unnormalized)
    for (let i = 0; i < n; i++) { const r = rev[i]; if (i < r) { let t = re[i]; re[i] = re[r]; re[r] = t; t = im[i]; im[i] = im[r]; im[r] = t; } }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, step = n / len;
      for (let s0 = 0; s0 < n; s0 += len) for (let j = 0; j < half; j++) {
        const wr = twr[j * step], wi = sgn < 0 ? twi[j * step] : -twi[j * step];
        const p = s0 + j, q = p + half;
        const tr = re[q] * wr - im[q] * wi, ti = re[q] * wi + im[q] * wr;
        re[q] = re[p] - tr; im[q] = im[p] - ti; re[p] += tr; im[p] += ti;
      }
    }
  }
  // grid (row-major) -> Fourier-latitude array F[2*(m*nlat+j)], F_m = X[m]/nlon
  function gridToFL(f, F = new Float64Array(2 * nfl)) {
    for (let j = 0; j < nlat; j += 2) {
      const o1 = j * n, o2 = o1 + n;
      for (let i = 0; i < n; i++) { re[i] = f[o1 + i]; im[i] = f[o2 + i]; }
      fftInPlace(-1);
      for (let m = 0; m <= T; m++) {
        const k2 = (n - m) % n, zr = re[m], zi = im[m], cr = re[k2], ci = -im[k2];
        const d1 = 2 * (m * nlat + j), d2 = d1 + 2;
        F[d1] = 0.5 * (zr + cr) / n; F[d1 + 1] = 0.5 * (zi + ci) / n;
        F[d2] = 0.5 * (zi - ci) / n; F[d2 + 1] = -0.5 * (zr - cr) / n;
      }
    }
    return F;
  }
  // Fourier-latitude array -> grid; f = sum_m F_m e^{im lam} + c.c. (m=0 real part only)
  function flToGrid(F, out = new Float64Array(nlat * n)) {
    for (let j = 0; j < nlat; j += 2) {
      re.fill(0); im.fill(0);
      for (let m = 0; m <= T; m++) {
        const d1 = 2 * (m * nlat + j), d2 = d1 + 2;
        const ar = F[d1], ai = m === 0 ? 0 : F[d1 + 1], br = F[d2], bi = m === 0 ? 0 : F[d2 + 1];
        // Z = A + iB at +m, conj(A) + i conj(B) at -m
        re[m] = ar - bi; im[m] = ai + br;
        if (m > 0) { re[n - m] = ar + bi; im[n - m] = -ai + br; }
      }
      fftInPlace(+1);
      const o1 = j * n, o2 = o1 + n;
      for (let i = 0; i < n; i++) { out[o1 + i] = re[i]; out[o2 + i] = im[i]; }
    }
    return out;
  }
  const q = Float64Array.from(mu, (x, j) => L.w[j] / (1 - x * x) / a);
  const analysis = (g) => forwardCPU(L, gridToFL(g));
  const synthesis = (c) => flToGrid(inverseCPU(L, c));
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
  function analysisDivCurl(u, v) {
    const Ug = new Float64Array(u.length), Vg = new Float64Array(v.length);
    for (let j = 0; j < nlat; j++) { const c = cosphi[j]; for (let i = 0; i < n; i++) { Ug[j * n + i] = u[j * n + i] * c; Vg[j * n + i] = v[j * n + i] * c; } }
    const A = gridToFL(Ug), B = gridToFL(Vg);
    const div = new Float64Array(2 * ntri), curl = new Float64Array(2 * ntri);
    // div  = sum_j q_j [ i m A P - B H ];  curl = sum_j q_j [ i m B P + A H ]
    for (let m = 0; m <= T; m++) {
      const nl = T - m + 1, base = nlat * specOffset(T, m), co = specOffset(T, m);
      for (let k = 0; k < nl; k++) {
        let dr = 0, di = 0, cr = 0, ci = 0;
        for (let j = 0; j < nlat; j++) {
          const p = L.P[base + j * nl + k] * q[j], h = L.H[base + j * nl + k] * q[j], o = 2 * (m * nlat + j);
          dr += -m * A[o + 1] * p - B[o] * h;  di += m * A[o] * p - B[o + 1] * h;
          cr += -m * B[o + 1] * p + A[o] * h;  ci += m * B[o] * p + A[o + 1] * h;
        }
        div[2 * (co + k)] = dr; div[2 * (co + k) + 1] = di; curl[2 * (co + k)] = cr; curl[2 * (co + k) + 1] = ci;
      }
    }
    return { div, curl };
  }
  return { analysis, synthesis, synthesisUV, analysisDivCurl };
}

export const EARTH = { a: 6.37122e6, Omega: 7.292e-5, g: 9.80616 };
export const DAY = 86400;

export function createSWESphereCPU({
  T = 42, nlat = 64, nlon = 128, a = EARTH.a, Omega = EARTH.Omega, g = EARTH.g,
  filter = null, linear = false, transforms = 'fast', forcing = null,
} = {}) {
  const S0 = createSHTCPU({ T, nlat, nlon, a });
  // S: transform provider. 'fast' (default) overrides the four per-stage transforms with the
  // equivalent createFastSHT versions; 'reference' uses sht-cpu.js unchanged.
  const S = transforms === 'fast' ? { ...S0, ...createFastSHT(S0) } : S0;
  const { ntri, specFloats: nsf, gridSize: ng, mu, cosphi, phi: lat, lon } = S;
  // Coriolis parameter as a full grid field (row-major). Default f = 2 Omega mu; Williamson
  // case 2 with alpha != 0 installs the ROTATED f = 2 Omega (-cos(lam) cos(phi) sin(alpha) + sin(phi) cos(alpha)).
  const fStandard = new Float64Array(nlat * nlon);
  for (let j = 0; j < nlat; j++) fStandard.fill(2 * Omega * mu[j], j * nlon, (j + 1) * nlon);
  const wArea = Float64Array.from(S.legendre.w, (w) => w / nlon); // sums to 1 over the grid

  // l per triangular index, filter exponents
  const lOf = new Int32Array(ntri);
  for (let m = 0; m <= T; m++) for (let l = m; l <= T; l++) lOf[specIndex(T, l, m)] = l;
  const filterRate = new Float64Array(ntri); // multiply by dt for the exponent
  if (filter) for (let i = 0; i < ntri; i++) filterRate[i] = filter.K * Math.pow(lOf[i] * (lOf[i] + 1) / (T * (T + 1)), filter.p);

  const sw = {
    sht: S, T, nlat, nlon, a, Omega, g, filter, linear, wArea, lOf, fGrid: fStandard, fStandard,
    PhiBar: 0, phisSpec: new Float64Array(nsf), phisGrid: new Float64Array(ng),
    phiSource: null, // latent-heating source spectrum for d Phi'/dt (setPhiSource), null = off
    forcing: null,   // radiative relaxation + drag (setForcing), null = off
  };

  // Radiative relaxation + linear drag (T13a). Stores a normalised copy; null when fully off.
  function setForcing(fc) {
    if (!fc) return (sw.forcing = null);
    const PhiEqSpec = Float64Array.from(fc.PhiEqSpec ?? new Float64Array(nsf));
    if (PhiEqSpec.length !== nsf) throw new Error(`setForcing: PhiEqSpec length ${PhiEqSpec.length} != ${nsf}`);
    PhiEqSpec[0] = 0; PhiEqSpec[1] = 0;
    const f = { tauRad: fc.tauRad ?? Infinity, tauDrag: fc.tauDrag ?? Infinity, PhiEqSpec };
    if (fc.diurnal) f.diurnal = { dayLength: fc.diurnal.dayLength, lon0: fc.diurnal.lon0 ?? 0 };
    const { kRad, kDrag } = forcingFactors(1, f.tauRad, f.tauDrag);
    return (sw.forcing = kRad === 0 && kDrag === 0 ? null : f);
  }

  // Latent-heating source (T8d): S = analysis(scale * P) with S_00 = 0 (mean removed exactly).
  function setPhiSource(P, scale = 1) {
    if (!P || scale === 0) return (sw.phiSource = null);
    const src = S.analysis(Float64Array.from(P, (x) => scale * x));
    src[0] = 0; src[1] = 0;
    return (sw.phiSource = src);
  }

  const zeros = () => new Float64Array(nsf);
  const axpy = (y, alpha, x) => { const o = new Float64Array(y.length); for (let i = 0; i < y.length; i++) o[i] = y[i] + alpha * x[i]; return o; };

  // ---------------------------------------------------------------- tendency
  function tendency(s, keep = false) {
    const psi = S.invLaplacian(s.zeta), chi = S.invLaplacian(s.delta);
    const { u, v } = S.synthesisUV(psi, chi);                 // synthesis 1 (vector)
    const zetaG = S.synthesis(s.zeta);                         // synthesis 2
    const phiG = linear ? null : S.synthesis(s.phi);           // synthesis 3
    const etaU = new Float64Array(ng), etaV = new Float64Array(ng);
    const phiU = new Float64Array(ng), phiV = new Float64Array(ng), ke = new Float64Array(ng);
    const fG = sw.fGrid;
    for (let j = 0; j < nlat; j++) {
      for (let i = 0; i < nlon; i++) {
        const k = j * nlon + i;
        const eta = linear ? fG[k] : zetaG[k] + fG[k];
        etaU[k] = eta * u[k]; etaV[k] = eta * v[k];
        if (!linear) {
          phiU[k] = phiG[k] * u[k]; phiV[k] = phiG[k] * v[k];
          ke[k] = 0.5 * (u[k] * u[k] + v[k] * v[k]);
        }
      }
    }
    const dcEta = S.analysisDivCurl(etaU, etaV);              // vector analysis 1
    const dcPhi = linear ? { div: zeros(), curl: zeros() } : S.analysisDivCurl(phiU, phiV); // vector analysis 2
    const keSpec = linear ? zeros() : S.analysis(ke);         // scalar analysis
    const bern = new Float64Array(nsf);
    for (let i = 0; i < nsf; i++) bern[i] = keSpec[i] + s.phi[i] + sw.phisSpec[i];
    const lapBern = S.laplacian(bern);
    const dzeta = new Float64Array(nsf), ddelta = new Float64Array(nsf), dphi = new Float64Array(nsf);
    for (let i = 0; i < nsf; i++) {
      dzeta[i] = -dcEta.div[i];
      ddelta[i] = dcEta.curl[i] - lapBern[i];
      dphi[i] = -sw.PhiBar * s.delta[i] - dcPhi.div[i];
    }
    if (sw.phiSource) for (let i = 0; i < nsf; i++) dphi[i] += sw.phiSource[i];
    const out = { zeta: dzeta, delta: ddelta, phi: dphi };
    if (keep) out.stages = { psi, chi, u, v, zetaG, phiG, etaU, etaV, phiU, phiV, ke,
      divEta: dcEta.div, curlEta: dcEta.curl, divPhi: dcPhi.div, keSpec, bern, lapBern };
    return out;
  }

  const combine = (s, k, h) => ({ zeta: axpy(s.zeta, h, k.zeta), delta: axpy(s.delta, h, k.delta), phi: axpy(s.phi, h, k.phi), t: s.t + h });

  function applyFilter(s, dt) {
    if (!filter) return s;
    const o = { zeta: new Float64Array(nsf), delta: new Float64Array(nsf), phi: new Float64Array(nsf), t: s.t };
    for (let i = 0; i < ntri; i++) {
      const fac = Math.exp(-dt * filterRate[i]);
      for (const q of ['zeta', 'delta', 'phi']) { o[q][2 * i] = s[q][2 * i] * fac; o[q][2 * i + 1] = s[q][2 * i + 1] * fac; }
    }
    return o;
  }

  function applyForcing(s, dt, fc = sw.forcing) {
    if (!fc) return s;
    const { kRad, kDrag } = forcingFactors(dt, fc.tauRad, fc.tauDrag);
    // s.t is the END of the step (rk4Step sets it before calling): the moving sun uses the midpoint s.t - dt/2
    const eq = fc.diurnal ? rotateSpec(T, fc.PhiEqSpec, sunLon(s.t - dt / 2, fc.diurnal)) : fc.PhiEqSpec;
    const o = { zeta: s.zeta, delta: s.delta, phi: s.phi, t: s.t };
    if (kDrag) { o.zeta = Float64Array.from(s.zeta, (x) => x - kDrag * x); o.delta = Float64Array.from(s.delta, (x) => x - kDrag * x); }
    if (kRad) { o.phi = new Float64Array(nsf); for (let i = 0; i < nsf; i++) o.phi[i] = s.phi[i] - kRad * (s.phi[i] - eq[i]); }
    return o;
  }

  function rk4Step(s, dt, keep = false) {
    const k1 = tendency(s, keep);
    const s2 = combine(s, k1, dt / 2), k2 = tendency(s2, keep);
    const s3 = combine(s, k2, dt / 2), k3 = tendency(s3, keep);
    const s4 = combine(s, k3, dt), k4 = tendency(s4, keep);
    const un = { zeta: new Float64Array(nsf), delta: new Float64Array(nsf), phi: new Float64Array(nsf), t: s.t + dt };
    for (const q of ['zeta', 'delta', 'phi']) {
      const o = un[q], a0 = s[q], a1 = k1[q], a2 = k2[q], a3 = k3[q], a4 = k4[q];
      for (let i = 0; i < nsf; i++) o[i] = a0[i] + dt / 6 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]);
    }
    let out = applyFilter(un, dt);
    if (sw.forcing) out = applyForcing(out, dt);
    if (keep) out.stages = { k1, k2, k3, k4, s2, s3, s4, unfiltered: un };
    return out;
  }

  function run(s, dt, nsteps, onStep) {
    for (let n = 0; n < nsteps; n++) { s = rk4Step(s, dt); if (onStep) onStep(s, n + 1); }
    return s;
  }

  // ---------------------------------------------------------------- grid helpers
  function heightGrid(s) {
    const pg = S.synthesis(s.phi), h = new Float64Array(ng);
    for (let k = 0; k < ng; k++) h[k] = (sw.PhiBar + pg[k] + sw.phisGrid[k]) / g;
    return h;
  }
  const integrate = (fgrid) => { let sum = 0; for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) sum += wArea[j] * fgrid[j * nlon + i]; return sum; };

  // Williamson et al. (1992) normalized error norms, I() = area mean (Gaussian quadrature)
  function errorNorms(h, hT) {
    const d1 = new Float64Array(ng), a1 = new Float64Array(ng), d2 = new Float64Array(ng), a2 = new Float64Array(ng);
    let dmax = 0, amax = 0;
    for (let k = 0; k < ng; k++) {
      const d = h[k] - hT[k];
      d1[k] = Math.abs(d); a1[k] = Math.abs(hT[k]); d2[k] = d * d; a2[k] = hT[k] * hT[k];
      dmax = Math.max(dmax, Math.abs(d)); amax = Math.max(amax, Math.abs(hT[k]));
    }
    return { l1: integrate(d1) / integrate(a1), l2: Math.sqrt(integrate(d2) / integrate(a2)), linf: dmax / amax };
  }

  // mass (area mean depth), total energy, potential enstrophy (all per unit area, area-mean)
  function diagnostics(s) {
    const psi = S.invLaplacian(s.zeta), chi = S.invLaplacian(s.delta);
    const { u, v } = S.synthesisUV(psi, chi), zg = S.synthesis(s.zeta), pg = S.synthesis(s.phi);
    const en = new Float64Array(ng), ens = new Float64Array(ng), dep = new Float64Array(ng);
    let hmin = Infinity, hmax = -Infinity, depthMin = Infinity;
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
      const k = j * nlon + i, P = sw.PhiBar + pg[k], Ps = sw.phisGrid[k], eta = zg[k] + sw.fGrid[k];
      // E = h* |V|^2/2 + g (h^2 - h_s^2)/2  = [P |V|^2/2 + ((P+Ps)^2 - Ps^2)/2] / g
      en[k] = (0.5 * P * (u[k] * u[k] + v[k] * v[k]) + 0.5 * ((P + Ps) * (P + Ps) - Ps * Ps)) / g;
      ens[k] = 0.5 * eta * eta / (P / g); // (zeta+f)^2 / (2 h*)
      dep[k] = P / g;
      const h = (P + Ps) / g; hmin = Math.min(hmin, h); hmax = Math.max(hmax, h); depthMin = Math.min(depthMin, P / g);
    }
    return {
      t: s.t, mass: (sw.PhiBar + s.phi[0]) / g, // = area-mean depth (c_00 is the area mean)
      massGrid: integrate(dep), // independent: quadrature of the synthesized depth field
      phi00: s.phi[0], energy: integrate(en), enstrophy: integrate(ens), hmin, hmax, depthMin,
    };
  }

  // ---------------------------------------------------------------- initial conditions
  // Build grid (h free surface, u, v, h_s) then analyse: this mirrors what the GPU
  // scheme does on setCur(0) (analyse the grid IC in bufs[0]).
  function fromGrid({ h, u, v, hs }) {
    const phisSpec = hs ? S.analysis(Float64Array.from(hs, (x) => g * x)) : zeros();
    const phisGrid = S.synthesis(phisSpec);
    const depthPhi = new Float64Array(ng);
    for (let k = 0; k < ng; k++) depthPhi[k] = g * (h[k] - (hs ? hs[k] : 0));
    const P = S.analysis(depthPhi), PhiBar = P[0];
    P[0] = 0; P[1] = 0;
    const dc = S.analysisDivCurl(u, v);
    sw.PhiBar = PhiBar; sw.phisSpec = phisSpec; sw.phisGrid = phisGrid; sw.fGrid = fStandard;
    return { state: { zeta: dc.curl, delta: dc.div, phi: P, t: 0 }, PhiBar, phisSpec, phisGrid };
  }

  function makeIC(caseId, opts = {}) {
    const h = new Float64Array(ng), u = new Float64Array(ng), v = new Float64Array(ng);
    if (caseId === 'ws2' || caseId === 'ws5') {
      const ws5 = caseId === 'ws5';
      const alpha = ws5 ? 0 : (opts.alpha ?? 0);
      const u0 = ws5 ? 20 : 2 * Math.PI * a / (12 * DAY);
      const gh0 = ws5 ? g * 5960 : 2.94e4;
      const hs = ws5 ? new Float64Array(ng) : null;
      const R = Math.PI / 9, lc = 3 * Math.PI / 2, pc = Math.PI / 6;
      for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) {
        const k = j * nlon + i, ph = lat[j], la = lon[i];
        u[k] = u0 * (Math.cos(alpha) * Math.cos(ph) + Math.sin(alpha) * Math.cos(la) * Math.sin(ph));
        v[k] = -u0 * Math.sin(alpha) * Math.sin(la);
        const q = -Math.cos(la) * Math.cos(ph) * Math.sin(alpha) + Math.sin(ph) * Math.cos(alpha);
        h[k] = (gh0 - (a * Omega * u0 + u0 * u0 / 2) * q * q) / g;
        if (ws5) {
          const r = Math.min(R, Math.sqrt((la - lc) ** 2 + (ph - pc) ** 2));
          hs[k] = 2000 * (1 - r / R);
        }
      }
      const fG = new Float64Array(ng);
      for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++)
        fG[j * nlon + i] = 2 * Omega * (-Math.cos(lon[i]) * Math.cos(lat[j]) * Math.sin(alpha) + Math.sin(lat[j]) * Math.cos(alpha));
      const r = fromGrid({ h, u, v, hs });
      sw.fGrid = alpha === 0 ? fStandard : fG;
      return { ...r, grid: { h, u, v, hs }, hExact: ws5 ? null : Float64Array.from(h) };
    }
    if (caseId === 'mode') { // single real harmonic in Phi' at rest (gravity-wave tests)
      const { l, m, amp = 1, PhiBar = 2.94e4 } = opts;
      const phi = zeros(); phi[2 * specIndex(T, l, m)] = amp;
      sw.PhiBar = PhiBar; sw.phisSpec = zeros(); sw.phisGrid = new Float64Array(ng); sw.fGrid = fStandard;
      return { state: { zeta: zeros(), delta: zeros(), phi, t: 0 }, PhiBar, phisSpec: sw.phisSpec };
    }
    if (caseId === 'rest') { // fluid at rest, flat surface, uniform depth opts.depth (m; forcing spin-up, T13a)
      const PhiBar = g * (opts.depth ?? 1000);
      sw.PhiBar = PhiBar; sw.phisSpec = zeros(); sw.phisGrid = new Float64Array(ng); sw.fGrid = fStandard;
      return { state: { zeta: zeros(), delta: zeros(), phi: zeros(), t: 0 }, PhiBar, phisSpec: sw.phisSpec };
    }
    throw new Error(`makeIC: unknown case ${caseId}`);
  }

  if (forcing) setForcing(forcing);
  Object.assign(sw, { setPhiSource, setForcing, applyForcing, tendency, rk4Step, applyFilter, run, makeIC, fromGrid, heightGrid, diagnostics, errorNorms, integrate, filterRate });
  return sw;
}
