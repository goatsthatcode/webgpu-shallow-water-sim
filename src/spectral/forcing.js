// Radiative forcing for the spherical shallow-water model (T13a; docs/SPEC-T13-forcing.md).
// Plain JS (float64), no browser/WebGPU dependencies: used by the CPU reference (swe-sphere-cpu.js),
// the tests, and the UI (builds the equilibrium spectrum handed to spectral-swe.js setForcing).
//
// PHYSICS (operator split, applied once per step after the RK4 update and the hyperdiffusion filter):
//   d Phi'/dt = ... - (Phi' - Phi_eq')/tau_rad,   d zeta/dt = ... - zeta/tau_drag,   d delta/dt = ... - delta/tau_drag
//   integrated exactly over dt (unconditionally stable for any tau > 0):
//   Phi' <- Phi_eq' + (Phi' - Phi_eq') e^{-dt/tau_rad},   (zeta, delta) <- e^{-dt/tau_drag} (zeta, delta).
//
// INSOLATION (Q in units of the solar constant S0, angles in RADIANS):
//   'zonal-mean'  diurnally averaged top-of-atmosphere insolation for declination delta:
//       Q = (1/pi) (h0 sin(lat) sin(delta) + cos(lat) cos(delta) sin(h0)),
//       h0 = sunset hour angle = acos(-tan(lat) tan(delta)), with h0 = 0 where -tan tan >= 1 (polar night,
//       Q = 0) and h0 = pi where -tan tan <= -1 (polar day, Q = sin(lat) sin(delta)).
//   'point-sun'   fixed sun (tidally locked day side), subsolar point (delta, lonS):
//       Q = max(0, sin(lat) sin(delta) + cos(lat) cos(delta) cos(lon - lonS)).
//
// NORMALISATION (documented choice): Qhat = (Q - areaMean(Q)) / Qref with a FIXED, mode-dependent reference
//   Qref = equinox (delta = 0) peak-to-trough range of Q:  1/pi for 'zonal-mean' (equator 1/pi, poles 0),
//          1 for 'point-sun' (subsolar 1, night side 0; the range is 1 for every delta).
//   Phi_eq' = g DeltaH Qhat, so DeltaH (m) is the equilibrium height contrast at equinox (equator minus pole
//   for 'zonal-mean', subsolar point minus night side for 'point-sun'). Qref does not depend on delta, so the
//   seasonal change of the contrast is physical (at the solstice the summer pole receives 0.55 S0 > 1/pi S0:
//   the 'zonal-mean' contrast grows to 1.73 DeltaH, see tests/forcing.test.mjs).
//   The mean is removed by analysing g DeltaH Q / Qref and setting the (l=0, m=0) coefficient to 0 (the (0,0)
//   coefficient IS the Gaussian-quadrature area mean), so Phi_eq'_00 = 0 exactly and the relaxation never
//   changes Phi'_00 (mass). Im of the m = 0 coefficients is set to 0 (real field).
//   T-truncation: Q has kinks (polar-night edge at solstice, terminator for 'point-sun'), so the truncated
//   Phi_eq' rings slightly (Gibbs); harmless for a relaxation target.
//
// API
//   dailyMeanInsolation(lat, delta) -> Q;   pointSunInsolation(lat, lon, delta, lonS) -> Q
//   insolationGrid(sht, { mode, declination, subsolarLon }) -> Float64Array grid (row-major [j*nlon + i])
//   equilibriumPhiSpec(sht, { mode, declination, subsolarLon, DeltaH, g }) -> Float64Array spectral Phi_eq'
//   buildPhiEqSpec({ T, nlat, nlon, a, mode, declination, subsolarLon, DeltaH, g }) -> Float64Array, same,
//     with a cached createSHTCPU at (T, nlat, nlon) (what the UI calls; pass scheme.T, nlat, nlon)
//   forcingFactors(dt, tauRad, tauDrag) -> { kRad, kDrag } = 1 - exp(-dt/tau) (0 = off for tau <= 0 / null / Infinity)
//   (the step is written Phi' <- Phi' - kRad (Phi' - Phi_eq'), zeta <- zeta - kDrag zeta: same as above)
//   DIURNAL CYCLE (T13b, 'point-sun' only): the sun's longitude is a function of ABSOLUTE model time,
//     lonS(t) = lon0 - 2 pi t/dayLength   (westward: the sun moves west across the surface, like Earth),
//   evaluated in float64 with the turn count reduced first, never accumulated (no drift for any dt or run length).
//   Phi_eq'(t) = the spectrum built once for lonS = 0, rotated by lonS(t): c_l^m <- c_l^m e^{-i m lonS}.
//   The split step of the step from t_n to t_n + dt uses the MIDPOINT t_n + dt/2 (second order in dt).
//   sunLon(t, { lon0, dayLength }) -> lonS in [0, 2 pi);  rotationTable(T, lonS) -> Float64Array(2 (T+1)) of
//   (cos(m lonS), sin(m lonS)), m = 0..T (computed per m in f64: what the GPU gets);  rotateSpec(T, spec, lonS) -> rotated copy
//   FORCING_DEFAULTS (see docs/SPEC-T13-forcing.md 'T13a results' for how they were chosen)

import { createSHTCPU } from './sht-cpu.js';

export const FORCING_DEFAULTS = {
  mode: 'zonal-mean', declination: 0, subsolarLon: Math.PI, DeltaH: 3000, // m (for mean depths ~ 5000 m; keep DeltaH <~ 0.6 x depth)
  tauRad: 10 * 86400, tauDrag: 20 * 86400, // s
};
export const DEG = Math.PI / 180;

export function dailyMeanInsolation(lat, delta) {
  const x = -Math.tan(lat) * Math.tan(delta);
  const h0 = x >= 1 ? 0 : x <= -1 ? Math.PI : Math.acos(x);
  return (h0 * Math.sin(lat) * Math.sin(delta) + Math.cos(lat) * Math.cos(delta) * Math.sin(h0)) / Math.PI;
}

export function pointSunInsolation(lat, lon, delta, lonS) {
  return Math.max(0, Math.sin(lat) * Math.sin(delta) + Math.cos(lat) * Math.cos(delta) * Math.cos(lon - lonS));
}

export const QREF = { 'zonal-mean': 1 / Math.PI, 'point-sun': 1 };

export function insolationGrid(sht, { mode = FORCING_DEFAULTS.mode, declination = 0, subsolarLon = FORCING_DEFAULTS.subsolarLon } = {}) {
  const { nlat, nlon, phi: lat, lon } = sht, Q = new Float64Array(nlat * nlon);
  if (mode === 'zonal-mean') {
    for (let j = 0; j < nlat; j++) Q.fill(dailyMeanInsolation(lat[j], declination), j * nlon, (j + 1) * nlon);
  } else if (mode === 'point-sun') {
    for (let j = 0; j < nlat; j++) for (let i = 0; i < nlon; i++) Q[j * nlon + i] = pointSunInsolation(lat[j], lon[i], declination, subsolarLon);
  } else throw new Error(`forcing: unknown insolation mode '${mode}'`);
  return Q;
}

export function equilibriumPhiSpec(sht, { mode = FORCING_DEFAULTS.mode, declination = 0, subsolarLon = FORCING_DEFAULTS.subsolarLon,
  DeltaH = FORCING_DEFAULTS.DeltaH, g = 9.80616 } = {}) {
  const Q = insolationGrid(sht, { mode, declination, subsolarLon });
  const s = g * DeltaH / QREF[mode];
  for (let k = 0; k < Q.length; k++) Q[k] *= s;
  const spec = sht.analysis(Q);
  spec[0] = 0; spec[1] = 0; // drop the area mean: Phi_eq'_00 = 0 exactly
  for (let l = 0; l <= sht.T; l++) spec[2 * l + 1] = 0; // m = 0 block (indices 0..T): real
  return spec;
}

const shtCache = new Map();
export function buildPhiEqSpec({ T, nlat, nlon, a = 6.37122e6, ...opts }) {
  const key = `${T}/${nlat}/${nlon}/${a}`;
  let sht = shtCache.get(key);
  if (!sht) shtCache.set(key, (sht = createSHTCPU({ T, nlat, nlon, a })));
  return equilibriumPhiSpec(sht, opts);
}

// k = 1 - exp(-dt/tau) via expm1 (accurate for tau >> dt); 0 = process off (tau <= 0, null, Infinity, NaN)
const kOf = (dt, tau) => (tau > 0 && Number.isFinite(tau) ? -Math.expm1(-dt / tau) : 0);
export function forcingFactors(dt, tauRad, tauDrag) { return { kRad: kOf(dt, tauRad), kDrag: kOf(dt, tauDrag) }; }

// ---------------------------------------------------------------- diurnal cycle (T13b)
const TWO_PI = 2 * Math.PI;
// Subsolar longitude (rad, [0, 2 pi)) at model time t (s): lon0 - 2 pi t / dayLength (dayLength in s). The fractional
// number of turns is taken first, so the error is ~1e-16 turns however long the run is.
export function sunLon(t, { lon0 = 0, dayLength = 86400 } = {}) {
  const turns = t / dayLength;
  let x = lon0 - TWO_PI * (turns - Math.floor(turns));
  x -= TWO_PI * Math.floor(x / TWO_PI);
  return x >= TWO_PI ? 0 : x; // x can round to 2 pi from below
}

// (cos(m lonS), sin(m lonS)) for m = 0..T, interleaved. Each entry is evaluated directly in f64 (m lonS <= 85 x 2 pi,
// f64 error ~1e-13 rad), unlike an in-kernel f32 cos(m * lonS) whose argument alone carries ~3e-5 rad of rounding at T85.
export function rotationTable(T, lonS, out = new Float64Array(2 * (T + 1))) {
  for (let m = 0; m <= T; m++) { out[2 * m] = Math.cos(m * lonS); out[2 * m + 1] = Math.sin(m * lonS); }
  return out;
}

// Phi_eq' of the point sun at longitude lonS from the one for lonS = 0: coefficient (l, m) times e^{-i m lonS}
// (spectral layout: m-major triangle, interleaved re/im; f = sum c e^{i m lambda}, so f(lambda - lonS) has c e^{-i m lonS}).
export function rotateSpec(T, spec, lonS, out = new Float64Array(spec.length)) {
  const tab = rotationTable(T, lonS);
  let i = 0;
  for (let m = 0; m <= T; m++) {
    const c = tab[2 * m], s = tab[2 * m + 1];
    for (let l = m; l <= T; l++, i += 2) { out[i] = spec[i] * c + spec[i + 1] * s; out[i + 1] = spec[i + 1] * c - spec[i] * s; }
  }
  return out;
}
