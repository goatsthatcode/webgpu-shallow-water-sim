// Initial conditions for the sphere geometry, in plain JS (no GPU, runs under node).
// Produces the grid layout the spectral scheme reads on setCur(0) (see src/schemes/spectral-swe.js):
//   6 blocks of nlat*nlon f32, row-major [j*nlon + i], j = 0 southernmost (Gaussian latitudes),
//   lambda_i = 2 pi i / nlon:
//     0 = free-surface h (m), 1 = u (m/s), 2 = v (m/s), 3 = 0 (zeta output block),
//     4 = h_s (m), 5 = Coriolis f (1/s, full grid; rotated for Williamson 2 with alpha != 0).
// Formulas are the Williamson et al. (1992) ones; tests/sphere-ic.test.mjs checks them against
// the float64 CPU solver's makeIC (src/spectral/swe-sphere-cpu.js).
import { gaussLegendre } from '../spectral/legendre-cpu.js';

const DAY = 86400;
// Same constants as SPHERE_EARTH (schemes/spectral-swe.js) / EARTH (swe-sphere-cpu.js); duplicated so this
// module stays importable under plain node (the scheme module imports .wgsl). The test cross-checks.
const SPHERE_EARTH = { a: 6.37122e6, Omega: 7.292e-5, g: 9.80616 };

export const TEST_CASES = [
  { id: 'ws2',      label: 'WS2: steady zonal flow' },
  { id: 'ws2-tilt', label: 'WS2: steady flow, tilted 45°' },
  { id: 'ws5',      label: 'WS5: flow over a mountain' },
  { id: 'bump',     label: 'height bump, resting sphere' },
];

// Gaussian bump parameters (case 'bump'): resting rotating sphere, mean depth as WS5.
const BUMP = { H0: 5960, amp: 300, lon: Math.PI, lat: Math.PI / 6, radiusPerSigma: 2 /* rad per unit sigma */ };

// Returns { data: Float32Array(6*nlat*nlon), meanDepth }, meanDepth = area mean of block 0 (m),
// the reference the renderer subtracts in "h anomaly" mode. sigma only affects 'bump'
// (e-folding radius = 2 sigma radians, i.e. ~1270 km at the default sigma = 0.10).
// omegaScale multiplies Earth's rotation rate everywhere it enters (f, and the WS2/WS5 balanced h);
// bumpDepth is the resting depth of the bump case (m).
export function makeSphereIC(caseId, { nlat, nlon, sigma = 0.1, omegaScale = 1, bumpDepth = BUMP.H0 }) {
  const { a, g } = SPHERE_EARTH;
  const Omega = SPHERE_EARTH.Omega * omegaScale;
  const { mu, w } = gaussLegendre(nlat);
  const ng = nlat * nlon;
  const h = new Float64Array(ng), u = new Float64Array(ng), v = new Float64Array(ng);
  const hs = new Float64Array(ng), f = new Float64Array(ng);

  const isWS2 = caseId === 'ws2' || caseId === 'ws2-tilt', isWS5 = caseId === 'ws5', isBump = caseId === 'bump';
  if (!isWS2 && !isWS5 && !isBump) throw new Error(`makeSphereIC: unknown case '${caseId}'`);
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
        h[k] = bumpDepth + BUMP.amp * Math.exp(-(d / r0) * (d / r0));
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
  let meanDepth = 0; // gaussLegendre weights sum to 1 over latitude
  for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) meanDepth += w[j] * h[j * nlon + i] / nlon;

  const data = new Float32Array(6 * ng); // block 3 stays 0
  data.set(h, 0); data.set(u, ng); data.set(v, 2 * ng); data.set(hs, 4 * ng); data.set(f, 5 * ng);
  return { data, meanDepth, grid: { h, u, v, hs, f } };
}

// Coriolis grid (block 5) alone, for rewriting f at run time when the rotation rate changes:
// f = 2 (omegaScale Omega) sin(phi) for the bump, the Williamson rotated f for WS2 / WS5.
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
