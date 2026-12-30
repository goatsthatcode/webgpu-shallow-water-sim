// Moisture physics shared by both geometries (docs/SPEC-T8-tracers.md, design decision 2, stage T8b).
// Plain JS, no GPU: the constants are uploaded to the WGSL kernel (src/shaders/tracer-post.wgsl) by
// src/tracer-state.js and the float64 reference (src/tracer-sl-cpu.js, tests) uses the same functions.
//
// Saturation specific humidity (Clausius-Clapeyron-like):
//     q_sat(x) = q_sat0 * exp(GAMMA * Tproxy(x))
// Tproxy in [-1, 1], warm tropics / cold poles, and the SAME shape on both geometries:
//     flat   Tproxy(j) = -cos(2 pi j / ny)   (the shape of the flat thermal-equilibrium profile h_eq;
//                                              j = ny/2 is the "equator", j = 0 the "pole")
//     sphere Tproxy(phi) = cos(2 phi)        (= the flat formula with phi = pi j/ny - pi/2)
// An h-anomaly term was NOT added: the profile is static, so q_sat is smooth, cheap and cannot couple
// moisture back into the dynamics before T8d (latent-heating feedback) wants that on purpose.
//
// GAMMA = 1: q_sat(equator)/q_sat(pole) = exp(2 GAMMA) = 7.4 (target 5-10x). The slider scales q_sat0,
// which is the value at Tproxy = 0 (the 45 degree latitude circle / the quarter-domain rows):
// q_sat is q_sat0 * 0.135 at the poles, q_sat0 * 2.72 at the equator.
//
// Bulk evaporation:  E = k_evap * max(0, q_sat - q)       (relaxation to saturation, never above)
// Precipitation:     P = k_prec * max(0, q - RH_CRIT * q_sat)
// Both are applied once per tracer step in the stable, limited form (k dt capped at 1, so q neither
// overshoots q_sat by evaporation nor drops below RH_CRIT*q_sat by precipitation, for any k dt):
//     q1 = q + min(1, k_evap dt) * max(0, q_sat - q)
//     dP = min(1, k_prec dt)     * max(0, q1 - RH_CRIT q_sat)       (= min(P dt, q1 - RH_CRIT q_sat))
//     q' = q1 - dP
// dt is in the slider's time unit: flat = model time unit, sphere = model hours (rateScale 1/3600 per s).
// The precipitation-rate buffer holds dP / dt (q per slider-time unit; flat: per model time, sphere:
// per model hour).
export const GAMMA = 1.0;
export const RH_CRIT = 0.9;

// Coupled temperature proxy (T13c, sphere with radiative forcing): the height field IS the temperature of the
// single layer, so Tproxy = T_OFFSET + (h - hMean) / (K_COUPLE DeltaH), clamped to +-COUPLE_LIM, replaces the static
// cos(2 phi). hMean = area-mean h, DeltaH = the forcing's equinox equator-pole contrast (m).
// K_COUPLE / T_OFFSET (docs/SPEC-T13-forcing.md 'T13c'): at equinox with the defaults the zonal-mean h' is
// +367 m at the equator and -1733 m at the poles in the spun-up state (day 90; -2241/+643 m for the equilibrium
// field), i.e. an equator-pole range of 2099 m (2884 m), against the static proxy's range 2 (+1 / -1). With
// K_COUPLE = 0.4 the range is 1.75 (2.40): within -12% (+20%) of 2. The mean-free h' puts the tropics only at +0.31
// (the area mean sits close to the broad tropical plateau), which would halve q_sat at the equator against the
// static profile, so T_OFFSET = 0.6 shifts it: equator +0.91 / pole -0.84 (spun-up), +1.14 / -1.27 (equilibrium).
export const K_COUPLE = 0.4;
export const T_OFFSET = 0.6;
export const COUPLE_LIM = 1.5;
export const coupledTproxy = (h, hMean, DeltaH, k = K_COUPLE) =>
  Math.max(-COUPLE_LIM, Math.min(COUPLE_LIM, T_OFFSET + (h - hMean) / (k * Math.max(DeltaH, 1))));

const TAU = 2 * Math.PI;
export const flatTproxy = (j, ny) => -Math.cos(TAU * j / ny);
export const sphereTproxy = (phi) => Math.cos(2 * phi);
export const qSat = (q_sat0, Tp) => q_sat0 * Math.exp(GAMMA * Tp);

// Per-row data: area weight w (flat 1; sphere Gaussian weight) and temperature proxy T.
export function flatRows(ny) {
  return { w: new Float64Array(ny).fill(1), T: Float64Array.from({ length: ny }, (_, j) => flatTproxy(j, ny)) };
}
export function sphereRows(G) {
  return { w: Float64Array.from(G.w), T: Float64Array.from(G.phi, sphereTproxy) };
}
// Interleaved (w, T) f32 pairs uploaded as the row table of the post kernels.
export function rowInfoF32(rows) {
  const out = new Float32Array(2 * rows.w.length);
  rows.w.forEach((w, j) => { out[2 * j] = w; out[2 * j + 1] = rows.T[j]; });
  return out;
}

// One cell. dtr = dt * rateScale (dimensionless k dt scale), q_sat0 = slider value.
// Returns { q, evap, prec } with evap, prec the (positive) amounts moved during the step.
export function moistureSources(qa, Tp, { k_evap, k_prec, q_sat }, dtr) {
  const qs = qSat(q_sat, Tp);
  const evap = Math.min(1, k_evap * dtr) * Math.max(0, qs - qa);
  const q1 = qa + evap;
  const prec = Math.min(1, k_prec * dtr) * Math.max(0, q1 - RH_CRIT * qs);
  return { q: Math.max(0, q1 - prec), evap, prec };
}

// Sources + mass fixer applied to an advected field, shared by flatStep and sphereStep.
//   rows: { w, T } per row; qOld/qAdv: fields before/after advection; opts.sources null = pure advection.
//   Tcell: optional per-cell temperature proxy (nx*ny, T13c coupling) replacing rows.T[j].
//   fixer: multiplicative rescale so sum(w q) after advection equals the pre-advection total.
// Fills diag (if given) with { pre, post, scale, precip (Float64Array, per dtr), evap, precSum, evapSum }.
export function finishStep(rows, nx, ny, qOld, qAdv, { sources = null, fixer = false, dt = 1, diag = null, Tcell = null }) {
  let pre = 0, post = 0;
  for (let j = 0; j < ny; j++) {
    let a = 0, b = 0;
    for (let i = 0; i < nx; i++) { a += qOld[j * nx + i]; b += qAdv[j * nx + i]; }
    pre += rows.w[j] * a; post += rows.w[j] * b;
  }
  const scale = fixer && post > 0 ? pre / post : 1;
  const out = new Float64Array(nx * ny);
  const precip = diag ? new Float64Array(nx * ny) : null;
  const evapA = diag ? new Float64Array(nx * ny) : null;
  const dtr = dt * (sources?.rateScale ?? 1);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const k = j * nx + i, qa = qAdv[k] * scale;
    if (!sources) { out[k] = qa; continue; }
    const r = moistureSources(qa, Tcell ? Tcell[k] : rows.T[j], sources, dtr);
    out[k] = r.q;
    if (diag) { precip[k] = r.prec / dtr; evapA[k] = r.evap; }
  }
  if (diag) Object.assign(diag, { pre, post, scale, precip, evap: evapA });
  return out;
}
