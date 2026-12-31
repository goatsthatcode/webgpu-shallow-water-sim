// Click-to-perturb maths (T20): pure JS, no DOM / WebGPU, runs under node (tests/perturb.test.mjs).
// See docs/SPEC-T20-perturb.md.
//
//   perturbSpec({ T, nlat, nlon, lon, lat, sigma, amp })  ->  Float64Array(2 ntri), spectral Phi' (m^2/s^2) of
//       h'(d) = amp exp(-(d / r0)^2),  d = great-circle distance (rad) to (lon, lat) (deg),  r0 = 2 sigma (rad),
//   the SAME width law as the 'bump' initial condition (sphere-ic.js: e-folding radius = BUMP_RADIUS_PER_SIGMA x
//   sigma radians (r0 = 114.6 sigma degrees of arc = 0.2 rad = 1274 km at the default sigma 0.10), times g. The grid Gaussian is analysed with the CPU SHT (cached per
//   resolution) and the (0,0) coefficient is set to EXACTLY 0: the bump is added without changing the area mean, so
//   Phi'_00 (mass) stays 0 and the rest of the layer is lowered by amp x (area fraction) (about 1% of amp at the default
//   width). The perturbation is pure height (no wind): geostrophically unbalanced, so it radiates gravity waves and
//   adjusts (a fraction stays as a balanced vortex when r0 is larger than the Rossby radius).
//   pickMap(u, v)                    canvas fraction (u right, v DOWN, both [0, 1]) -> { lon [0, 360), lat } | null
//   pickGlobe(cam, u, v, aspect)     same, through the globe camera (ray vs unit sphere, camera.js = render-globe.wgsl) | null
import { createSHTCPU } from './spectral/sht-cpu.js';
import { BUMP_RADIUS_PER_SIGMA, SPHERE_EARTH } from './geometries/sphere-ic.js';
import { pixelRay, rayHit, DEG } from './camera.js';

export const PERTURB_AMP = { min: 10, max: 500, step: 10, value: 100 }; // metres, the slider
// Clicks within this cosine of the limb (|n . view dir| < LIMB_COS, i.e. < ~3 degrees of grazing incidence) are rejected:
// the surface position there changes by tens of degrees per pixel.
export const LIMB_COS = 0.05;

export const perturbRadius = (sigma) => BUMP_RADIUS_PER_SIGMA * sigma; // e-folding radius, rad

// Great-circle distance (rad) between (lon1, lat1) and (lon2, lat2), radians; clamped acos (as sphere-ic.js).
export function greatCircle(lon1, lat1, lon2, lat2) {
  const c = Math.sin(lat1) * Math.sin(lat2) + Math.cos(lat1) * Math.cos(lat2) * Math.cos(lon1 - lon2);
  return Math.acos(Math.max(-1, Math.min(1, c)));
}

// The Gaussian bump on the model grid (row-major [j nlon + i], j = 0 southernmost Gaussian row), metres.
export function perturbGrid({ nlat, nlon, mu, lon, lat, sigma, amp }) {
  const r0 = perturbRadius(sigma), lo = lon * DEG, la = lat * DEG;
  const out = new Float64Array(nlat * nlon);
  for (let j = 0; j < nlat; j++) {
    const ph = Math.asin(mu[j]);
    for (let i = 0; i < nlon; i++) {
      const d = greatCircle(2 * Math.PI * i / nlon, ph, lo, la);
      out[j * nlon + i] = amp * Math.exp(-(d / r0) * (d / r0));
    }
  }
  return out;
}

const shtCache = new Map(); // one transform engine per resolution, built on the first click
export function perturbSHT(T, nlat, nlon, a = SPHERE_EARTH.a) {
  const key = `${T}/${nlat}/${nlon}/${a}`;
  if (!shtCache.has(key)) shtCache.set(key, createSHTCPU({ T, nlat, nlon, a }));
  return shtCache.get(key);
}

// Spectral Phi' of the perturbation (see header). { spec, mean } : mean = the area mean of the Gaussian grid (m) that was
// removed (the (0,0) coefficient), for diagnostics.
export function perturbSpec({ T, nlat, nlon, lon, lat, sigma, amp, g = SPHERE_EARTH.g, a = SPHERE_EARTH.a }) {
  const sht = perturbSHT(T, nlat, nlon, a);
  const grid = perturbGrid({ nlat, nlon, mu: sht.mu, lon, lat, sigma, amp });
  const spec = sht.analysis(grid);
  const mean = spec[0];
  const out = new Float64Array(spec.length);
  for (let i = 2; i < spec.length; i++) out[i] = g * spec[i]; // [0], [1] = the (0,0) coefficient stay exactly 0
  return { spec: out, mean };
}

const lon360 = (lon) => ((lon % 360) + 360) % 360;

// Map view: x = longitude 0..360 left to right, y = latitude +90 (top) .. -90 (bottom), linear in latitude (render-sphere.wgsl).
export function pickMap(u, v) {
  if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return null;
  return { lon: lon360(u * 360), lat: 90 - v * 180 };
}

// Globe view: (u, v) canvas fractions (v down) -> NDC (x right, y up) -> ray (camera.js pixelRay, the formula of
// render-globe.wgsl) -> near intersection with the unit sphere. null: outside the disc, or within LIMB_COS of the limb.
export function pickGlobe(cam, u, v, aspect = 1, { limbCos = LIMB_COS } = {}) {
  if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return null;
  const ray = pixelRay(cam, 2 * u - 1, 1 - 2 * v, aspect);
  const hit = rayHit(ray);
  if (!hit) return null;
  const facing = -(hit.point[0] * ray.dir[0] + hit.point[1] * ray.dir[1] + hit.point[2] * ray.dir[2]); // cos(angle to the surface normal)
  if (facing < limbCos) return null;
  return { lon: lon360(hit.lon), lat: hit.lat };
}

