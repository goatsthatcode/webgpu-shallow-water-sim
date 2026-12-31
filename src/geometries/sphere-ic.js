// Initial conditions for the sphere geometry, in plain JS (no GPU, runs under node).
// Produces the grid layout the spectral scheme reads on setCur(0) (see src/schemes/spectral-swe.js):
//   6 blocks of nlat*nlon f32, row-major [j*nlon + i], j = 0 southernmost (Gaussian latitudes),
//   lambda_i = 2 pi i / nlon:
//     0 = free-surface h (m), 1 = u (m/s), 2 = v (m/s), 3 = 0 (zeta output block),
//     4 = h_s (m), 5 = Coriolis f (1/s, full grid; rotated for Williamson 2 with alpha != 0).
// Formulas are the Williamson et al. (1992) ones; tests/sphere-ic.test.mjs checks them against
// the float64 CPU solver's makeIC (src/spectral/swe-sphere-cpu.js).
import { gaussLegendre } from '../spectral/legendre-cpu.js';
import { createSHTCPU } from '../spectral/sht-cpu.js';
import { balancedHeight } from '../spectral/balance-cpu.js';

const DAY = 86400;
// Same constants as SPHERE_EARTH (schemes/spectral-swe.js) / EARTH (swe-sphere-cpu.js); duplicated so this
// module stays importable under plain node (the scheme module imports .wgsl). The test cross-checks.
export const SPHERE_EARTH = { a: 6.37122e6, Omega: 7.292e-5, g: 9.80616 };

// terrain (optional): the case has topography h_s != 0; { step, max } in metres = overlay contour spacing and
// peak height (UI caption). The overlay itself reads h_s from the state buffer.
export const TEST_CASES = [
  { id: 'ws2',          label: 'WS2: steady zonal flow' },
  { id: 'ws2-tilt',     label: 'WS2: steady flow, tilted 45°' },
  { id: 'ws5',          label: 'WS5: flow over a mountain', terrain: { step: 500, max: 2000 } },
  { id: 'bump',         label: 'height bump, resting sphere' },
  { id: 'rh4',          label: 'Rossby-Haurwitz wave R=4' },
  { id: 'kelvin',       label: 'equatorial bump (Kelvin wave)' },
  { id: 'galewsky',     label: 'Galewsky jet (barotropic instability)' },
  { id: 'galewsky-sym', label: 'Galewsky jets, both hemispheres' },
  { id: 'rest',         label: 'rest (uniform depth; for radiative forcing)' },
  { id: 'manual',       label: 'manual (click to perturb)' }, // T20: the 'rest' state; bumps are added by clicking (src/perturb.js)
];

// Gaussian bump parameters (case 'bump'): resting rotating sphere, mean depth as WS5.
const BUMP = { H0: 5960, amp: 300, lon: Math.PI, lat: Math.PI / 6, radiusPerSigma: 2 /* rad per unit sigma */ };
// Resting depth (m) of the cases whose depth is a UI parameter (the sphere's H slider), defaults.
// 'rest' (T13c): uniform depth, no flow, no terrain, rotating sphere: the starting point for the radiative
// forcing (spin-up from nothing). 5000 m is the depth FORCING_DEFAULTS (DeltaH 3000 m = 0.6 x depth) is tuned for.
export const CASE_DEPTH = { bump: BUMP.H0, kelvin: 500, rest: 5000, manual: 5000 };
// Width law shared with click-to-perturb (src/perturb.js): e-folding radius = this x the sigma slider, in radians.
export const BUMP_RADIUS_PER_SIGMA = BUMP.radiusPerSigma;

// Rossby-Haurwitz wave on a RESTING sphere (case 'rh4'): psi = a^2 K cos^R(phi) sin(phi) cos(R lambda)
// (Williamson case 6 with the solid-body part omega = 0), height from nonlinear balance. psi is the
// single harmonic P_{R+1}^R, so in the non-divergent barotropic limit the pattern drifts rigidly at
// angular speed -2 Omega / ((R+1)(R+2)) (= -4.86e-6 rad/s, 24 deg/day westward for R = 4).
export const RH = { R: 4, K: 7.848e-6, H0: 8000 };
export const rhAngularSpeed = (Omega = SPHERE_EARTH.Omega, R = RH.R) => -2 * Omega / ((R + 1) * (R + 2));

// Equatorial bump (case 'kelvin'): Gaussian of amplitude 10% of the depth on the equator at lon 180,
// e-folding radius = equatorial deformation radius sqrt(c / beta), c = sqrt(g H), beta = 2 Omega / a
// (Earth's Omega: the shape does not follow the rotation slider). 500 m: c = 70 m/s, radius 1750 km.
export const KELVIN = { ampFrac: 0.10, lon: Math.PI, lat: 0 };
export function kelvinRadius(depth, { a, g, Omega } = SPHERE_EARTH) {
  return Math.sqrt(Math.sqrt(g * depth) / (2 * Omega / a)); // metres
}

// Galewsky, Scott & Polvani (2004) barotropic instability. Jet u(phi) = (umax/en) exp(1/((phi-phi0)(phi-phi1)))
// on phi0 < phi < phi1 (0 elsewhere), en = exp(-4/(phi1-phi0)^2); balanced height with area-mean depth
// 10 km; perturbation h' = hhat cos(phi) exp(-(dlam/alpha)^2) exp(-((phi2-phi)/beta)^2). The paper centres
// the perturbation at lon 0; here it is at `lonc` = 180 deg (centre of the 0..360 map, away from the
// map seam), a pure rotation of the problem. 'galewsky-sym' mirrors jet and perturbation into the south.
export const GALEWSKY = {
  umax: 80, phi0: Math.PI / 7, phi1: Math.PI / 2 - Math.PI / 7, H0: 10000,
  hhat: 120, phi2: Math.PI / 4, alpha: 1 / 3, beta: 1 / 15, lonc: Math.PI,
};
export function galewskyU(phi, sym = false) {
  const { umax, phi0, phi1 } = GALEWSKY;
  const p = sym ? Math.abs(phi) : phi;
  if (p <= phi0 || p >= phi1) return 0;
  const en = Math.exp(-4 / ((phi1 - phi0) * (phi1 - phi0)));
  return umax / en * Math.exp(1 / ((p - phi0) * (p - phi1)));
}
// Galewsky's own balanced height on latitudes phis (rad): g h = g h0 - int_{-pi/2}^{phi} a u (f + u tan(phi)/a) dphi,
// by fine composite trapezoid, h0 chosen so the Gaussian-weighted mean (weights w, summing to 1) is H0.
// Used to cross-check balancedHeight (tests/sphere-demos.test.mjs).
export function galewskyHeightIntegral(phis, w, { sym = false, Omega = SPHERE_EARTH.Omega, a = SPHERE_EARTH.a, g = SPHERE_EARTH.g, N = 200000 } = {}) {
  const dphi = Math.PI / N, F = new Float64Array(N + 1);
  const integrand = (p) => { const u = galewskyU(p, sym); return a * u * (2 * Omega * Math.sin(p) + u * Math.tan(p) / a); };
  let prev = integrand(-Math.PI / 2 + 1e-12);
  for (let n = 1; n <= N; n++) { const cur = integrand(-Math.PI / 2 + n * dphi - (n === N ? 1e-12 : 0)); F[n] = F[n - 1] + 0.5 * dphi * (prev + cur); prev = cur; }
  const h = Float64Array.from(phis, (p) => {
    const x = (p + Math.PI / 2) / dphi, n = Math.min(N - 1, Math.floor(x)), t = x - n;
    return -((1 - t) * F[n] + t * F[n + 1]) / g;
  });
  let mean = 0; for (let j = 0; j < h.length; j++) mean += w[j] * h[j];
  for (let j = 0; j < h.length; j++) h[j] += GALEWSKY.H0 - mean;
  return h;
}

// Transform engines for the balanced ICs, cached per resolution (built on first use).
const shtCache = new Map();
export function sphereSHT(T, nlat, nlon) {
  const key = `${T},${nlat},${nlon}`;
  if (!shtCache.has(key)) shtCache.set(key, createSHTCPU({ T, nlat, nlon, a: SPHERE_EARTH.a }));
  return shtCache.get(key);
}
const BALANCED = new Set(['rh4', 'galewsky', 'galewsky-sym']);

// Returns { data: Float32Array(6*nlat*nlon), meanDepth }, meanDepth = area mean of block 0 (m),
// the reference the renderer subtracts in "h anomaly" mode. sigma only affects 'bump'
// (e-folding radius = 2 sigma radians, i.e. ~1270 km at the default sigma = 0.10).
// omegaScale multiplies Earth's rotation rate everywhere it enters (f, and the balanced h of
// WS2 / WS5 / rh4 / galewsky); depth is the resting depth of 'bump' / 'kelvin' (m; default CASE_DEPTH,
// bumpDepth is the older name, still accepted). T = truncation of the balanced ICs (default the
// largest dealiased one for nlon, i.e. 42 for 128).
// ampFrac overrides the kelvin bump amplitude (fraction of the depth; default KELVIN.ampFrac).
// hhat overrides Galewsky's perturbation amplitude (tests: 0 = unperturbed jet).
export function makeSphereIC(caseId, { nlat, nlon, T = Math.floor((nlon - 1) / 3), sigma = 0.1, omegaScale = 1, depth, bumpDepth, hhat, ampFrac }) {
  const { a, g } = SPHERE_EARTH;
  const Omega = SPHERE_EARTH.Omega * omegaScale;
  const { mu, w } = gaussLegendre(nlat);
  const ng = nlat * nlon;
  const h = new Float64Array(ng), u = new Float64Array(ng), v = new Float64Array(ng);
  const hs = new Float64Array(ng), f = new Float64Array(ng);

  if (!TEST_CASES.some(c => c.id === caseId)) throw new Error(`makeSphereIC: unknown case '${caseId}'`);
  const restDepth = depth ?? bumpDepth ?? CASE_DEPTH[caseId];
  if (BALANCED.has(caseId)) return finish(balancedCase(caseId, { T, nlat, nlon, omegaScale, mu, hhat }), w, nlat, nlon);
  if (caseId === 'kelvin') {
    const r0 = kelvinRadius(restDepth) / a, amp = (ampFrac ?? KELVIN.ampFrac) * restDepth;
    for (let j = 0; j < nlat; j++) {
      const ph = Math.asin(mu[j]);
      for (let i = 0; i < nlon; i++) {
        const k = j * nlon + i, la = 2 * Math.PI * i / nlon;
        const c = Math.sin(ph) * Math.sin(KELVIN.lat) + Math.cos(ph) * Math.cos(KELVIN.lat) * Math.cos(la - KELVIN.lon);
        const d = Math.acos(Math.max(-1, Math.min(1, c)));
        h[k] = restDepth + amp * Math.exp(-(d / r0) * (d / r0));
        f[k] = 2 * Omega * Math.sin(ph);
      }
    }
    return finish({ h, u, v, hs, f }, w, nlat, nlon);
  }
  if (caseId === 'rest' || caseId === 'manual') { // 'manual' (T20) is the same resting state; the user adds the bumps
    for (let j = 0; j < nlat; j++) {
      h.fill(restDepth, j * nlon, (j + 1) * nlon);
      f.fill(2 * Omega * mu[j], j * nlon, (j + 1) * nlon);
    }
    return finish({ h, u, v, hs, f }, w, nlat, nlon);
  }
  const isWS2 = caseId === 'ws2' || caseId === 'ws2-tilt', isWS5 = caseId === 'ws5', isBump = caseId === 'bump';
  const alpha = caseId === 'ws2-tilt' ? Math.PI / 4 : 0;
  const u0 = isWS5 ? 20 : 2 * Math.PI * a / (12 * DAY);
  const gh0 = isWS5 ? g * 5960 : 2.94e4;
  const R = Math.PI / 9, lc = 3 * Math.PI / 2, pc = Math.PI / 6;
  const r0 = BUMP.radiusPerSigma * sigma;

  for (let j = 0; j < nlat; j++) {
    const ph = Math.asin(mu[j]);
    for (let i = 0; i < nlon; i++) {
      const k = j * nlon + i, la = 2 * Math.PI * i / nlon;
      if (isBump) {
        const c = Math.sin(ph) * Math.sin(BUMP.lat) + Math.cos(ph) * Math.cos(BUMP.lat) * Math.cos(la - BUMP.lon);
        const d = Math.acos(Math.max(-1, Math.min(1, c)));
        h[k] = restDepth + BUMP.amp * Math.exp(-(d / r0) * (d / r0));
        f[k] = 2 * Omega * Math.sin(ph);
        continue;
      }
      u[k] = u0 * (Math.cos(alpha) * Math.cos(ph) + Math.sin(alpha) * Math.cos(la) * Math.sin(ph));
      v[k] = -u0 * Math.sin(alpha) * Math.sin(la);
      const q = -Math.cos(la) * Math.cos(ph) * Math.sin(alpha) + Math.sin(ph) * Math.cos(alpha);
      h[k] = (gh0 - (a * Omega * u0 + u0 * u0 / 2) * q * q) / g;
      f[k] = 2 * Omega * q;
      if (isWS5) {
        const r = Math.min(R, Math.sqrt((la - lc) ** 2 + (ph - pc) ** 2));
        hs[k] = 2000 * (1 - r / R);
      }
    }
  }
  return finish({ h, u, v, hs, f }, w, nlat, nlon);
}

function finish(grid, w, nlat, nlon) {
  const { h, u, v, hs, f } = grid, ng = nlat * nlon;
  let meanDepth = 0; // gaussLegendre weights sum to 1 over latitude
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) meanDepth += w[j] * h[j * nlon + i] / nlon;
  const data = new Float32Array(6 * ng); // block 3 stays 0
  data.set(h, 0); data.set(u, ng); data.set(v, 2 * ng); data.set(hs, 4 * ng); data.set(f, 5 * ng);
  return { data, meanDepth, grid };
}

// rh4 / galewsky / galewsky-sym: winds from the analytic formulas, height from balancedHeight (the model's
// own nonlinear balance, src/spectral/balance-cpu.js). u, v written to the IC are the T-truncated
// non-divergent winds the balance used. Galewsky's perturbation is added to h afterwards (unbalanced).
function balancedCase(caseId, { T, nlat, nlon, omegaScale, mu, hhat = GALEWSKY.hhat }) {
  const { a, g } = SPHERE_EARTH, Omega = SPHERE_EARTH.Omega * omegaScale;
  const sht = sphereSHT(T, nlat, nlon), ng = nlat * nlon;
  const f = new Float64Array(ng);
  for (let j = 0; j < nlat; j++) f.fill(2 * Omega * mu[j], j * nlon, (j + 1) * nlon);
  let bal;
  if (caseId === 'rh4') {
    const { R, K, H0 } = RH, psi = new Float64Array(ng);
    for (let j = 0; j < nlat; j++) {
      const c = Math.sqrt(1 - mu[j] * mu[j]);
      for (let i = 0; i < nlon; i++) psi[j * nlon + i] = a * a * K * Math.pow(c, R) * mu[j] * Math.cos(R * 2 * Math.PI * i / nlon);
    }
    bal = balancedHeight(sht, { zeta: sht.laplacian(sht.analysis(psi)), f, meanDepth: H0, g });
  } else {
    const sym = caseId === 'galewsky-sym', u = new Float64Array(ng);
    for (let j = 0; j < nlat; j++) u.fill(galewskyU(Math.asin(mu[j]), sym), j * nlon, (j + 1) * nlon);
    bal = balancedHeight(sht, { u, v: new Float64Array(ng), f, meanDepth: GALEWSKY.H0, g });
    const { phi2, alpha, beta, lonc } = GALEWSKY;
    for (let j = 0; j < nlat; j++) {
      const ph = Math.asin(mu[j]);
      for (let i = 0; i < nlon; i++) {
        let dl = 2 * Math.PI * i / nlon - lonc;
        dl -= 2 * Math.PI * Math.round(dl / (2 * Math.PI)); // (-pi, pi]
        const ex = Math.exp(-((dl / alpha) ** 2));
        let hp = Math.exp(-(((phi2 - ph) / beta) ** 2));
        if (sym) hp += Math.exp(-(((-phi2 - ph) / beta) ** 2));
        bal.h[j * nlon + i] += hhat * Math.cos(ph) * ex * hp;
      }
    }
  }
  return { h: bal.h, u: bal.u, v: bal.v, hs: new Float64Array(ng), f };
}

// Coriolis grid (block 5) alone, for rewriting f at run time when the rotation rate changes:
// f = 2 (omegaScale Omega) sin(phi) for every case except ws2-tilt (Williamson rotated f, alpha = 45 deg).
export function makeCoriolis(caseId, { nlat, nlon, omegaScale = 1 }) {
  const Omega = SPHERE_EARTH.Omega * omegaScale;
  const { mu } = gaussLegendre(nlat);
  const alpha = caseId === 'ws2-tilt' ? Math.PI / 4 : 0;
  const f = new Float32Array(nlat * nlon);
  for (let j = 0; j < nlat; j++) {
    const ph = Math.asin(mu[j]);
    for (let i = 0; i < nlon; i++) {
      const la = 2 * Math.PI * i / nlon;
      const q = caseId === 'bump' ? Math.sin(ph)
        : -Math.cos(la) * Math.cos(ph) * Math.sin(alpha) + Math.sin(ph) * Math.cos(alpha);
      f[j * nlon + i] = 2 * Omega * q;
    }
  }
  return f;
}
