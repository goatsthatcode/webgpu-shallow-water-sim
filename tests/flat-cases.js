// Shared by the browser page (tests/flat-snapshot.html) and the node runner
// (scripts/check-flat.mjs). Pure JS, no DOM / WebGPU.

export const STEPS = 200; // must be even: both ping-pong buffers end on index 0

// Fixed physics for the regression run (all values are exactly what is passed
// to the sim setters; GRID 256x256, dt 0.4, dx 1 are constants inside sim.js).
export const PHYSICS = {
  sigma: 0.10, H: 0.25, H2: 0.25, g_prime: 0.02, f: 0.05, beta: 0.002,
  nu4: 0.01, A_eq: 0.3, tau: 300, gain: 5, mode: 0,
  k_evap: 0.05, k_prec: 2.0, q_sat: 0.5, // fast evaporation so cells reach RH_crit*q_sat and precip fires in 200 steps
};

export const CASES = [
  { id: 'lf-1layer',  scheme: 'lax-friedrichs', layerMode: 0 },
  { id: 'lf-2layer',  scheme: 'lax-friedrichs', layerMode: 1 },
  { id: 'rk4-1layer', scheme: 'rk4',            layerMode: 0 },
  { id: 'rk4-2layer', scheme: 'rk4',            layerMode: 1 },
];

export const FIELDS = ['h1', 'u1', 'v1', 'h2', 'u2', 'v2', 'tracer'];
export const NX = 256, NY = 256;

// 20 fixed sample cells: centre, 4 around it, equator row, a pole-row/wrap-edge
// set, plus deterministic LCG-scattered points.
export function samplePoints() {
  const pts = [[128, 128], [129, 128], [128, 129], [127, 128], [128, 127],
               [0, 0], [255, 255], [0, 128], [128, 0], [255, 128]];
  let s = 12345;
  const rnd = () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
  while (pts.length < 20) pts.push([Math.floor(rnd() * NX), Math.floor(rnd() * NY)]);
  return pts;
}

// FNV-1a over the raw 32-bit words of a Float32Array (bit-exact).
export function fnv1a(f32) {
  const u = new Uint32Array(f32.buffer, f32.byteOffset, f32.length);
  let h = 0x811c9dc5;
  for (let k = 0; k < u.length; k++) {
    h ^= u[k];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

export function summarize(f32) {
  let sum = 0, sumAbs = 0, min = Infinity, max = -Infinity, nonFinite = 0;
  for (let k = 0; k < f32.length; k++) {
    const v = f32[k];
    if (!Number.isFinite(v)) { nonFinite++; continue; }
    sum += v; sumAbs += Math.abs(v);
    if (v < min) min = v; if (v > max) max = v;
  }
  const samples = samplePoints().map(([i, j]) => f32[j * NX + i]);
  return { fnv1a: fnv1a(f32), sum, sumAbs, min, max, nonFinite, samples };
}

// Compare two result objects {meta, cases:{id:{field:summary}}}.
// Returns {ok, exact, maxAbsDiff, lines}.
export function compare(snap, run) {
  const lines = []; let maxAbsDiff = 0, exact = true, ok = true;
  for (const c of CASES) {
    const a = snap.cases?.[c.id], b = run.cases?.[c.id];
    if (!a || !b) { ok = false; lines.push(`${c.id}: MISSING`); continue; }
    for (const fld of FIELDS) {
      const x = a[fld], y = b[fld];
      let d = 0;
      for (let k = 0; k < x.samples.length; k++) d = Math.max(d, Math.abs(x.samples[k] - y.samples[k]));
      for (const key of ['sum', 'sumAbs', 'min', 'max']) d = Math.max(d, Math.abs(x[key] - y[key]));
      const same = x.fnv1a === y.fnv1a && x.nonFinite === y.nonFinite;
      if (!same) exact = false;
      maxAbsDiff = Math.max(maxAbsDiff, d);
      lines.push(`${same ? 'OK  ' : 'DIFF'} ${c.id.padEnd(10)} ${fld.padEnd(6)} hash ${x.fnv1a}${same ? '' : ' != ' + y.fnv1a}  maxAbsDiff(samples+stats)=${d.toExponential(3)}`);
    }
  }
  return { ok: ok && exact, exact, maxAbsDiff, lines };
}
