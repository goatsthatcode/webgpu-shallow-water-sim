(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const s of document.querySelectorAll('link[rel="modulepreload"]'))o(s);new MutationObserver(s=>{for(const i of s)if(i.type==="childList")for(const a of i.addedNodes)a.tagName==="LINK"&&a.rel==="modulepreload"&&o(a)}).observe(document,{childList:!0,subtree:!0});function n(s){const i={};return s.integrity&&(i.integrity=s.integrity),s.referrerPolicy&&(i.referrerPolicy=s.referrerPolicy),s.crossOrigin==="use-credentials"?i.credentials="include":s.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function o(s){if(s.ep)return;s.ep=!0;const i=n(s);fetch(s.href,i)}})();const Mn=`// Fullscreen quad renderer. Seven display modes:
//   0 — h1 anomaly:            (h1 − h_eq)·gain
//   1 — vorticity layer 1:     ζ1 = (∂v1/∂x − ∂u1/∂y)·gain
//   2 — raw h1:                h1·gain
//   3 — h2 interface:          h2·gain
//   4 — barotropic vorticity:  (H·ζ1 + H2·ζ2)/(H+H2)·gain
//   5 — baroclinic vorticity:  (ζ1 − ζ2)·gain
//   6 — tracer q:              2·(q/q_sat_eq)·gain/5 − 1   (moisture; same mapping as render-sphere.wgsl)
//   7 — precipitation rate:    (P/(q_sat_eq·P_REF))·gain/5   (dark ocean blue = dry, bright = raining)
//   8 — accumulated precip:    (A/(q_sat_eq·ACC_REF))·gain/5 (A = total precipitated q since reset)
// q_sat_eq = Params.q_sat (equatorial saturation humidity, set by sim.js). Modes 6-8 use the SAME
// constants and gain semantics as render-sphere.wgsl (GAIN_REF = 5 is the tracer-mode default gain).

@group(0) @binding(0) var<uniform>        params: Params;
@group(0) @binding(1) var<storage, read>  field:  array<f32>;
@group(0) @binding(2) var<storage, read>  tracer: array<f32>;
@group(0) @binding(3) var<storage, read>  precip: array<f32>;   // precipitation rate of the last tick
@group(0) @binding(4) var<storage, read>  accum:  array<f32>;   // accumulated precipitation

const PI: f32 = 3.14159265358979;
// Moisture display scales, identical in render-sphere.wgsl (keep in sync). Rates are per slider time
// unit (flat per model time, sphere per model hour; both default k_evap = 0.01), as in tracer-state.js.
const GAIN_REF: f32 = 5.0;    // moisture-mode default gain: colour range = 0..q_sat_eq at this gain
const P_REF: f32    = 0.006;  // precip rate (fraction of q_sat_eq per slider time unit) that maps to colour 1 at gain 5;
                              // sphere WS5 at 10 d: p99 ~1.1, max ~2; flat demo: max ~0.4 (flat default gain for mode 7 is 8)
const ACC_REF: f32  = 2.0;    // accumulated precip (fraction of q_sat_eq) that maps to colour 1 at gain 5

struct VertOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VertOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
  );
  let p = corners[vi];
  var out: VertOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv  = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

fn colormap(t: f32) -> vec3f {
  let trough = vec3f(0.08, 0.02, 0.35);
  let base   = vec3f(0.03, 0.18, 0.42);
  let crest  = vec3f(0.72, 0.96, 0.98);
  if (t < 0.0) { return mix(base, trough, clamp(-t, 0.0, 1.0)); }
  return mix(base, crest, clamp(t, 0.0, 1.0));
}

@fragment
fn fs(in: VertOut) -> @location(0) vec4f {
  let nx = params.width;
  let ny = params.height;
  let i  = u32(clamp(in.uv.x, 0.0, 0.9999) * f32(nx));
  let j  = u32(clamp(in.uv.y, 0.0, 0.9999) * f32(ny));

  let il = (i + nx - 1u) % nx;  let ir = (i + 1u)      % nx;
  let jd = (j + ny - 1u) % ny;  let ju = (j + 1u)      % ny;

  let h1o = 0u;
  let u1o = nx * ny;
  let v1o = 2u * nx * ny;
  let h2o = 3u * nx * ny;
  let u2o = 4u * nx * ny;
  let v2o = 5u * nx * ny;

  var val: f32;

  if params.mode == 1u {
    // Layer 1 vorticity
    let dv_dx = field[v1o + j*nx + ir] - field[v1o + j*nx + il];
    let du_dy = field[u1o + ju*nx + i] - field[u1o + jd*nx + i];
    val = (dv_dx - du_dy) * 0.5 * params.gain;
  } else if params.mode == 2u {
    val = field[h1o + j*nx + i] * params.gain;
  } else if params.mode == 3u {
    val = field[h2o + j*nx + i] * params.gain;
  } else if params.mode == 4u {
    // Barotropic vorticity: depth-weighted mean of ζ1 and ζ2
    let z1_dv = field[v1o + j*nx + ir] - field[v1o + j*nx + il];
    let z1_du = field[u1o + ju*nx + i] - field[u1o + jd*nx + i];
    let z1    = (z1_dv - z1_du) * 0.5;
    let z2_dv = field[v2o + j*nx + ir] - field[v2o + j*nx + il];
    let z2_du = field[u2o + ju*nx + i] - field[u2o + jd*nx + i];
    let z2    = (z2_dv - z2_du) * 0.5;
    val = (params.H * z1 + params.H2 * z2) / (params.H + params.H2) * params.gain;
  } else if params.mode == 5u {
    // Baroclinic vorticity: ζ1 − ζ2
    let z1_dv = field[v1o + j*nx + ir] - field[v1o + j*nx + il];
    let z1_du = field[u1o + ju*nx + i] - field[u1o + jd*nx + i];
    let z1    = (z1_dv - z1_du) * 0.5;
    let z2_dv = field[v2o + j*nx + ir] - field[v2o + j*nx + il];
    let z2_du = field[u2o + ju*nx + i] - field[u2o + jd*nx + i];
    let z2    = (z2_dv - z2_du) * 0.5;
    val = (z1 - z2) * params.gain;
  } else if params.mode == 6u {
    // Tracer / moisture: q / q_sat_eq, 0 (dry) → −1 indigo, q_sat_eq/2 → 0 ocean blue,
    // q_sat_eq → +1 seafoam at the default gain 5; higher gain stretches the low-moisture range.
    val = 2.0 * tracer[j*nx + i] / max(params.q_sat, 0.001) * (params.gain / GAIN_REF) - 1.0;
  } else if params.mode == 7u {
    // linear: dry = 0 = ocean blue, heavy rain = 1 = seafoam; the faint drizzle that sits at RH_crit in
    // the saturated tropics stays dark (raise the gain to see it)
    val = max(precip[j*nx + i], 0.0) / (P_REF * max(params.q_sat, 0.001)) * (params.gain / GAIN_REF);
  } else if params.mode == 8u {
    val = accum[j*nx + i] / (ACC_REF * max(params.q_sat, 0.001)) * (params.gain / GAIN_REF);
  } else {
    // Mode 0: h1 anomaly relative to thermal equilibrium
    let h    = field[h1o + j*nx + i];
    let h_eq = -params.A_eq * cos(2.0 * PI * f32(j) / f32(ny));
    val = (h - h_eq) * params.gain;
  }

  return vec4f(colormap(clamp(val, -1.0, 1.0)), 1.0);
}
`,Gn=`// Passive moisture tracer, FLAT geometry (doubly periodic torus, dx = 1): semi-Lagrangian advection
// with quasi-monotone bicubic interpolation by the layer-1 velocity, then (tracer-post.wgsl) mass fixer and sources.
// Float64 reference, operation by operation: flatStep() in src/tracer-sl-cpu.js.
//
// State layout of the SWE buffer: [h1 | u1 | v1 | h2 | u2 | v2], each block nx·ny floats (A-grid:
// u, v collocated with q).
//
// Advection (docs/SPEC-T8-tracers.md, decision 1):
//   departure point x_d = x − alpha, alpha from a two-iteration midpoint trajectory
//     alpha = dt·u(x);  2×: alpha = dt·u(x − alpha/2)   (u bilinearly interpolated, torus wrap)
//   q* = bicubic Lagrange interpolation of q^n at x_d (4×4 points), clamped to [min, max] of the
//   4 corners of the cell containing x_d (quasi-monotone: no new extrema, no negatives).
//   Fractions within SNAP of a grid line are snapped onto it, and a point on a grid line is bounded
//   by the corners of every cell containing it (see src/tracer-sl-cpu.js: makes grid-aligned flow
//   deterministic, independent of f32 rounding).
// Unconditionally stable: no CFL clamp (the old upwind scheme silently slowed fast flow).
// The velocity is the one at the new time level (the tracer runs after the SWE step), frozen over dt.
//
// This kernel is advection only. The global mass fixer and the moisture sources (q_sat(T) evaporation,
// RH_crit precipitation, precipitation-rate buffer) run afterwards in src/shaders/tracer-post.wgsl
// (docs/SPEC-T8-tracers.md, T8b). Reference: flatStep() in src/tracer-sl-cpu.js.

struct TracerParams {
  k_evap:     f32,  // evaporation rate coefficient (used by tracer-post.wgsl)
  k_prec:     f32,  // precipitation rate coefficient (tracer-post.wgsl)
  q_sat:      f32,  // q_sat0 (tracer-post.wgsl)
  rate_scale: f32,  // converts the rates above to per unit model time (flat: 1; sphere 1/3600 per s)
  radius:     f32,  // sphere only
  gamma:      f32,  // q_sat temperature exponent (tracer-post.wgsl)
  rh_crit:    f32,  // precipitation threshold fraction of q_sat (tracer-post.wgsl)
  fixer:      f32,  // 1 = global mass fixer on (tracer-post.wgsl)
}

@group(0) @binding(0) var<uniform>             params:  Params;
@group(0) @binding(1) var<storage, read>       swe:     array<f32>;
@group(0) @binding(2) var<storage, read>       q_src:   array<f32>;
@group(0) @binding(3) var<storage, read_write> q_dst:   array<f32>;
@group(0) @binding(4) var<uniform>             tparams: TracerParams;
// binding 5 (geometry table) is in the shared layout but unused on the flat torus.

const PI: f32 = 3.14159265358979;
const SNAP: f32 = 1e-4; // grid-line snapping tolerance (fraction of a cell), as SNAP in tracer-sl-cpu.js

// Integer cell and fraction of coordinate x, snapped to grid lines.
fn splitSnap(x: f32) -> vec2f {
  var i0 = floor(x);
  var f = x - i0;
  if (f < SNAP) { f = 0.0; } else if (f > 1.0 - SNAP) { i0 += 1.0; f = 0.0; }
  return vec2f(i0, f);
}

// Limiter bounds: [min, max] over the corners of every cell containing the departure point
// (columns 1..2 of the 4x4 stencil, or 0..2 when fx == 0; rows likewise with fy).
fn rowBounds(q0: f32, q1: f32, q2: f32, fx: f32) -> vec2f {
  let m = vec2f(min(q1, q2), max(q1, q2));
  return select(m, vec2f(min(m.x, q0), max(m.y, q0)), fx == 0.0);
}

fn wrapi(a: i32, n: i32) -> u32 { return u32(((a % n) + n) % n); }

// Bilinear interpolation of block \`off\` at (x, y) in grid units, periodic.
fn bilin(off: u32, x: f32, y: f32) -> f32 {
  let nx = i32(params.width); let ny = i32(params.height);
  let x0 = floor(x); let y0 = floor(y);
  let fx = x - x0;   let fy = y - y0;
  let ia = wrapi(i32(x0), nx); let ib = wrapi(i32(x0) + 1, nx);
  let ja = wrapi(i32(y0), ny) * u32(nx); let jb = wrapi(i32(y0) + 1, ny) * u32(nx);
  let a = swe[off + ja + ia] * (1.0 - fx) + swe[off + ja + ib] * fx;
  let b = swe[off + jb + ia] * (1.0 - fx) + swe[off + jb + ib] * fx;
  return a * (1.0 - fy) + b * fy;
}

// Cubic Lagrange weights on nodes −1, 0, 1, 2 at offset t in [0, 1).
fn cubicW(t: f32) -> vec4f {
  return vec4f(
    -t * (t - 1.0) * (t - 2.0) / 6.0,
    (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
    -(t + 1.0) * t * (t - 2.0) / 2.0,
    (t + 1.0) * t * (t - 1.0) / 6.0);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  let i  = gid.x;
  let j  = gid.y;
  let nx = params.width;
  let ny = params.height;
  if (i >= nx || j >= ny) { return; }

  let u1o = nx * ny;
  let v1o = 2u * nx * ny;
  let dt  = params.dt / params.dx; // displacement per unit velocity, in cells

  // Departure point: two-iteration midpoint trajectory.
  let xa = f32(i); let ya = f32(j);
  var ax = dt * swe[u1o + j * nx + i];
  var ay = dt * swe[v1o + j * nx + i];
  for (var it = 0; it < 2; it++) {
    let xm = xa - 0.5 * ax; let ym = ya - 0.5 * ay;
    ax = dt * bilin(u1o, xm, ym);
    ay = dt * bilin(v1o, xm, ym);
  }
  let xd = xa - ax; let yd = ya - ay;

  // Quasi-monotone bicubic interpolation of q at the departure point.
  let sx = splitSnap(xd); let sy = splitSnap(yd);
  let wx = cubicW(sx.y); var wy = cubicW(sy.y);
  let ix = i32(sx.x); let iy = i32(sy.x);
  let NX = i32(nx); let NY = i32(ny);
  let c0 = wrapi(ix - 1, NX); let c1 = wrapi(ix, NX); let c2 = wrapi(ix + 1, NX); let c3 = wrapi(ix + 2, NX);
  var raw = 0.0;
  var lo = 3.4e38; var hi = -3.4e38;
  let b0 = select(1, 0, sy.y == 0.0); // first stencil row inside the bounds
  for (var b = 0; b < 4; b++) {
    let row = wrapi(iy - 1 + b, NY) * nx;
    let q0 = q_src[row + c0]; let q1 = q_src[row + c1]; let q2 = q_src[row + c2]; let q3 = q_src[row + c3];
    raw += wy[b] * (wx.x * q0 + wx.y * q1 + wx.z * q2 + wx.w * q3);
    if (b >= b0 && b <= 2) { let rb = rowBounds(q0, q1, q2, sx.y); lo = min(lo, rb.x); hi = max(hi, rb.y); }
  }
  let qa = clamp(raw, lo, hi);

  q_dst[j * nx + i] = qa; // advected only; fixer + sources: tracer-post.wgsl
}
`,Nn=`// Two-layer Lax-Friedrichs SWE with Coriolis, beta-plane, and Newtonian relaxation.
//
// State layout: [h1 | u1 | v1 | h2 | u2 | v2] — each block is nx·ny floats.
//
// LF spatial averaging replaces center values with 4-neighbor averages before
// subtracting flux divergence. Numerical diffusion dx²/(4dt)·∇² is baked in;
// explicit ν₄ is NOT applied (would push |G|>1 at Nyquist → blowup).
//
// Relaxation is evaluated on the LF-averaged h1 (h1_avg), not the centre value (T14). The 4-point
// average maps the (π,π) checkerboard mode to −1× itself and the centred differences do not see it, so
// a damping source on the centre value gives G = −1 − dt/τ: |G| = 1 + dt/τ, growth ×3.79 per 1000 steps
// at the default τ = 300 (grid-scale h1 checkerboard from ~step 14000). On h1_avg the source gives
// G = a·(1 − dt/τ) (a = LF average symbol, |a| ≤ 1), which damps every mode. At resolved scales the
// change is dt/τ·(h1_avg − h1) = dt/τ·∇²h1/4, smaller than LF's own diffusion by the factor dt/τ.
// Coriolis still uses centre values: at (π,π) both forms give |G| = √(1 + (f dt)²), the same as the
// uniform inertial oscillation (forward-Euler rotation), so changing it would not help there.
//
// Stability limit: c_bt·dt·(1/dx+1/dy) ≤ 1  where  c_bt = √(H+H2).
//
// Latent heating (T8d, docs/SPEC-T8-tracers.md decision 4): h1 += dt·λ·(P − mean P), with P the
// tracer's precipitation rate (q per model time unit) from the previous tracer step and mean P its
// global mean (tracer-post.wgsl cs_pmean_part/_final -> pdiag[3]). Pure redistribution: sum over cells ≈ 0 (f32).
// Added as a separate final term so that λ = 0 leaves h1 bit-identical (x + 0·finite = x).

@group(0) @binding(0) var<uniform>             params: Params;
@group(0) @binding(1) var<storage, read>       src:    array<f32>;
@group(0) @binding(2) var<storage, read_write> dst:    array<f32>;
@group(0) @binding(3) var<storage, read>       precip: array<f32>;  // tracer precipitation rate (lagged)
@group(0) @binding(4) var<storage, read>       pdiag:  array<f32>;  // tracer diag; [3] = mean precip

const g:  f32 = 1.0;
const PI: f32 = 3.14159265358979;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  let i  = gid.x;
  let j  = gid.y;
  let nx = params.width;
  let ny = params.height;
  if (i >= nx || j >= ny) { return; }

  let il = (i + nx - 1u) % nx;  let ir = (i + 1u)      % nx;
  let jd = (j + ny - 1u) % ny;  let ju = (j + 1u)      % ny;

  let h1o = 0u;
  let u1o = nx * ny;
  let v1o = 2u * nx * ny;
  let h2o = 3u * nx * ny;
  let u2o = 4u * nx * ny;
  let v2o = 5u * nx * ny;

  // Center values (for Coriolis)
  let u1_c = src[u1o + j*nx + i];
  let v1_c = src[v1o + j*nx + i];
  let u2_c = src[u2o + j*nx + i];
  let v2_c = src[v2o + j*nx + i];

  // All neighbors
  let h1_r = src[h1o + j*nx + ir];  let h1_l = src[h1o + j*nx + il];
  let h1_u = src[h1o + ju*nx + i];  let h1_d = src[h1o + jd*nx + i];

  let u1_r = src[u1o + j*nx + ir];  let u1_l = src[u1o + j*nx + il];
  let u1_u = src[u1o + ju*nx + i];  let u1_d = src[u1o + jd*nx + i];

  let v1_r = src[v1o + j*nx + ir];  let v1_l = src[v1o + j*nx + il];
  let v1_u = src[v1o + ju*nx + i];  let v1_d = src[v1o + jd*nx + i];

  let h2_r = src[h2o + j*nx + ir];  let h2_l = src[h2o + j*nx + il];
  let h2_u = src[h2o + ju*nx + i];  let h2_d = src[h2o + jd*nx + i];

  let u2_r = src[u2o + j*nx + ir];  let u2_l = src[u2o + j*nx + il];
  let u2_u = src[u2o + ju*nx + i];  let u2_d = src[u2o + jd*nx + i];

  let v2_r = src[v2o + j*nx + ir];  let v2_l = src[v2o + j*nx + il];
  let v2_u = src[v2o + ju*nx + i];  let v2_d = src[v2o + jd*nx + i];

  // LF spatial averages
  let h1_avg = 0.25 * (h1_r + h1_l + h1_u + h1_d);
  let u1_avg = 0.25 * (u1_r + u1_l + u1_u + u1_d);
  let v1_avg = 0.25 * (v1_r + v1_l + v1_u + v1_d);
  let h2_avg = 0.25 * (h2_r + h2_l + h2_u + h2_d);
  let u2_avg = 0.25 * (u2_r + u2_l + u2_u + u2_d);
  let v2_avg = 0.25 * (v2_r + v2_l + v2_u + v2_d);

  let c = params.dt / (2.0 * params.dx);

  let f_eff     = params.f + params.beta * (f32(j) - f32(ny) * 0.5);
  let h1_eq     = -params.A_eq * cos(2.0 * PI * f32(j) / f32(ny));
  let dh1_relax = select(0.0, -(h1_avg - h1_eq) / params.tau, params.tau > 0.0); // on h1_avg: see header (T14)

  // ── Layer 1 ────────────────────────────────────────────────────────────
  let h1_new = h1_avg
               - params.H * c * ((u1_r - u1_l) + (v1_u - v1_d))
               + params.dt * dh1_relax;
  dst[h1o + j*nx + i] = h1_new + params.dt * params.lambda * (precip[j*nx + i] - pdiag[3]);
  dst[u1o + j*nx + i] = u1_avg
                       - g * c * ((h1_r + h2_r) - (h1_l + h2_l))
                       + params.dt * f_eff * v1_c;
  dst[v1o + j*nx + i] = v1_avg
                       - g * c * ((h1_u + h2_u) - (h1_d + h2_d))
                       - params.dt * f_eff * u1_c;

  // ── Layer 2 ────────────────────────────────────────────────────────────
  if params.layerMode == 0u {
    dst[h2o + j*nx + i] = 0.0;
    dst[u2o + j*nx + i] = 0.0;
    dst[v2o + j*nx + i] = 0.0;
  } else {
    dst[h2o + j*nx + i] = h2_avg
                         - params.H2 * c * ((u2_r - u2_l) + (v2_u - v2_d));
    dst[u2o + j*nx + i] = u2_avg
                         - g * c * ((h1_r + h2_r) - (h1_l + h2_l))
                         - params.g_prime * c * (h2_r - h2_l)
                         + params.dt * f_eff * v2_c;
    dst[v2o + j*nx + i] = v2_avg
                         - g * c * ((h1_u + h2_u) - (h1_d + h2_d))
                         - params.g_prime * c * (h2_u - h2_d)
                         - params.dt * f_eff * u2_c;
  }
}
`,In=`// Shared Params uniform struct. Single source of truth for the WGSL side; the JS
// side of the layout lives in src/params.js (SLOTS) and must match slot-for-slot.
// Prepended (string-concatenated) to every shader that binds the params buffer.
//
//   [0]  width u32     [1]  height u32   [2]  dx f32      [3]  dt f32
//   [4]  step u32      [5]  f f32        [6]  H f32 (H1)  [7]  nu4 f32
//   [8]  A_eq f32      [9]  tau f32      [10] beta f32    [11] gain f32 (render)
//   [12] mode u32 (render)  [13] H2 f32  [14] g_prime f32 [15] layerMode u32
//   [16] q_sat f32 (render)  [17] h_ref f32 (sphere render)  [18] lambda f32 (latent heating)
//   [19] reserved
struct Params {
  width:     u32,  // [0]
  height:    u32,  // [1]
  dx:        f32,  // [2]
  dt:        f32,  // [3]
  step:      u32,  // [4]
  f:         f32,  // [5]  base Coriolis
  H:         f32,  // [6]  upper layer mean depth H1
  nu4:       f32,  // [7]  hyperdiffusion coefficient (unused in LF)
  A_eq:      f32,  // [8]  thermal forcing amplitude
  tau:       f32,  // [9]  Newtonian relaxation timescale
  beta:      f32,  // [10] beta-plane parameter
  gain:      f32,  // [11] display gain (render)
  mode:      u32,  // [12] display mode (render)
  H2:        f32,  // [13] lower layer mean depth
  g_prime:   f32,  // [14] reduced gravity
  layerMode: u32,  // [15] 0=single-layer, 1=two-layer
  q_sat:     f32,  // [16] tracer saturation threshold (render normalisation)
  h_ref:     f32,  // [17] sphere render: reference depth in m (area-mean h of the IC); unused elsewhere
  lambda:    f32,  // [18] latent heating (T8d): dh1/dt += lambda (P - mean P) in LF/RK4; 0 = off
  _pad2:     u32,  // [19]
}

`,dn=.4,Rn=20,Nt=Rn*4,Hn={width:[0,"u32"],height:[1,"u32"],dx:[2,"f32"],dt:[3,"f32"],step:[4,"u32"],f:[5,"f32"],H:[6,"f32"],nu4:[7,"f32"],A_eq:[8,"f32"],tau:[9,"f32"],beta:[10,"f32"],gain:[11,"f32"],mode:[12,"u32"],H2:[13,"f32"],g_prime:[14,"f32"],layerMode:[15,"u32"],q_sat:[16,"f32"],h_ref:[17,"f32"],lambda:[18,"f32"]},he=e=>In+e;function On(e,t,n,o=dn){const s=e.createBuffer({label:"params",size:Nt,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),i=new ArrayBuffer(Nt),a=new Uint32Array(i),l=new Float32Array(i);function f(c){for(const[d,p]of Object.entries(c)){const[y,g]=Hn[d];(g==="u32"?a:l)[y]=p}}return f({width:t,height:n,dx:1,dt:o}),{buf:s,set:f,upload(){e.queue.writeBuffer(s,0,i)},destroy(){s.destroy()}}}function fn(e,t,n,o){const s=[],i=(f,c)=>{const d=e.createBuffer({label:f,size:c,usage:GPUBufferUsage.STORAGE});return s.push(d),d},a=n??i("latent-precip-dummy",t*4),l=o??i("latent-diag-dummy",16);return{entries:[{binding:3,resource:{buffer:a}},{binding:4,resource:{buffer:l}}],destroy(){s.forEach(f=>f.destroy())}}}const It=8;function zn(e,{bufs:t,paramsBuf:n,nx:o,ny:s,precip:i,diag:a}){const l=fn(e,o*s,i,a),f=e.createComputePipeline({label:"lf",layout:"auto",compute:{module:e.createShaderModule({label:"lf-compute",code:he(Nn)}),entryPoint:"cs_main"}}),c=f.getBindGroupLayout(0),d=[e.createBindGroup({label:"lf A→B",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:t[1]}},...l.entries]}),e.createBindGroup({label:"lf B→A",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:t[0]}},...l.entries]})];let p=0;return{tick(y,g){const r=y.beginComputePass({label:"lf"});r.setPipeline(f);for(let u=0;u<g;u++)r.setBindGroup(0,d[p]),r.dispatchWorkgroups(o/It,s/It),p=1-p;r.end()},get readBuf(){return p},needsPrecipMean:!0,setCur(y){p=y},destroy(){l.destroy()}}}const Un=`// Two-layer SWE right-hand side: centered differences, no spatial averaging.
// Used by RK4. Lax-Friedrichs uses compute.wgsl.
//
// State layout: [h1 | u1 | v1 | h2 | u2 | v2] — each block is nx·ny floats.
//   Layer 1 = upper (free surface),  Layer 2 = lower (abyssal).
//
// Linearized two-layer SWE (Boussinesq, g=1):
//
//   dh1/dt = -H·(∂u1/∂x + ∂v1/∂y)  − (h1−h_eq)/τ  − ν₄∇⁴h1
//   du1/dt = -g·∂(h1+h2)/∂x + f_eff·v1             − ν₄∇⁴u1
//   dv1/dt = -g·∂(h1+h2)/∂y − f_eff·u1             − ν₄∇⁴v1
//
//   dh2/dt = -H2·(∂u2/∂x + ∂v2/∂y)                − ν₄∇⁴h2
//   du2/dt = -g·∂(h1+h2)/∂x − g'·∂h2/∂x + f_eff·v2 − ν₄∇⁴u2
//   dv2/dt = -g·∂(h1+h2)/∂y − g'·∂h2/∂y − f_eff·u2 − ν₄∇⁴v2
//
// where g' = g·(ρ₂−ρ₁)/ρ₂ is the reduced gravity (internal wave speed
// c₂ = √(g'·H·H2/(H+H2))).  Thermal relaxation applied to upper layer only.
//
// Latent heating (T8d): dh1/dt += λ·(P − mean P), P = tracer precipitation rate (q per model time) from
// the previous tracer step, mean P = pdiag[3] (tracer-post.wgsl cs_pmean_part/_final). P is lagged, so the same
// value is used in all four RK4 stages (constant over the step). Added as a separate final term so
// that λ = 0 leaves the tendency bit-identical.

@group(0) @binding(0) var<uniform>             params: Params;
@group(0) @binding(1) var<storage, read>       src:    array<f32>;
@group(0) @binding(2) var<storage, read_write> dst:    array<f32>;
@group(0) @binding(3) var<storage, read>       precip: array<f32>;  // tracer precipitation rate (lagged)
@group(0) @binding(4) var<storage, read>       pdiag:  array<f32>;  // tracer diag; [3] = mean precip

const g:  f32 = 1.0;
const PI: f32 = 3.14159265358979;

// 13-point biharmonic stencil ∇⁴φ with periodic wrap, dx=1.
fn biharm(off: u32, ci: u32, cj: u32, nx: u32, ny: u32) -> f32 {
  let il  = (ci + nx - 1u) % nx;  let ir  = (ci + 1u)      % nx;
  let il2 = (ci + nx - 2u) % nx;  let ir2 = (ci + 2u)      % nx;
  let jd  = (cj + ny - 1u) % ny;  let ju  = (cj + 1u)      % ny;
  let jd2 = (cj + ny - 2u) % ny;  let ju2 = (cj + 2u)      % ny;

  let c00  = src[off + cj  * nx + ci ];
  let p10  = src[off + cj  * nx + ir ];  let m10  = src[off + cj  * nx + il ];
  let p01  = src[off + ju  * nx + ci ];  let m01  = src[off + jd  * nx + ci ];
  let p20  = src[off + cj  * nx + ir2];  let m20  = src[off + cj  * nx + il2];
  let p02  = src[off + ju2 * nx + ci ];  let m02  = src[off + jd2 * nx + ci ];
  let p11  = src[off + ju  * nx + ir ];  let p1m1 = src[off + jd  * nx + ir ];
  let m11  = src[off + ju  * nx + il ];  let m1m1 = src[off + jd  * nx + il ];

  return 20.0*c00
       - 8.0*(p10 + m10 + p01 + m01)
       + 2.0*(p11 + p1m1 + m11 + m1m1)
       +     (p20 + m20 + p02 + m02);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  let i  = gid.x;
  let j  = gid.y;
  let nx = params.width;
  let ny = params.height;
  if (i >= nx || j >= ny) { return; }

  let il = (i + nx - 1u) % nx;  let ir = (i + 1u)      % nx;
  let jd = (j + ny - 1u) % ny;  let ju = (j + 1u)      % ny;

  let h1o = 0u;
  let u1o = nx * ny;
  let v1o = 2u * nx * ny;
  let h2o = 3u * nx * ny;
  let u2o = 4u * nx * ny;
  let v2o = 5u * nx * ny;

  let inv2dx = 1.0 / (2.0 * params.dx);

  let f_eff = params.f + params.beta * (f32(j) - f32(ny) * 0.5);
  let h1_eq = -params.A_eq * cos(2.0 * PI * f32(j) / f32(ny));

  // Center values
  let h1_c = src[h1o + j*nx + i];
  let u1_c = src[u1o + j*nx + i];
  let v1_c = src[v1o + j*nx + i];
  let u2_c = src[u2o + j*nx + i];
  let v2_c = src[v2o + j*nx + i];

  // Layer 1 divergence
  let u1_r = src[u1o + j*nx + ir];  let u1_l = src[u1o + j*nx + il];
  let v1_u = src[v1o + ju*nx + i];  let v1_d = src[v1o + jd*nx + i];

  // Layer 2 divergence
  let u2_r = src[u2o + j*nx + ir];  let u2_l = src[u2o + j*nx + il];
  let v2_u = src[v2o + ju*nx + i];  let v2_d = src[v2o + jd*nx + i];

  // Height gradients
  let h1_r = src[h1o + j*nx + ir];  let h1_l = src[h1o + j*nx + il];
  let h1_u = src[h1o + ju*nx + i];  let h1_d = src[h1o + jd*nx + i];
  let h2_r = src[h2o + j*nx + ir];  let h2_l = src[h2o + j*nx + il];
  let h2_u = src[h2o + ju*nx + i];  let h2_d = src[h2o + jd*nx + i];

  // Free-surface gradient ∂(h1+h2)/∂x,y  and  interface gradient ∂h2/∂x,y
  let dsurf_dx = (h1_r + h2_r - h1_l - h2_l) * inv2dx;
  let dsurf_dy = (h1_u + h2_u - h1_d - h2_d) * inv2dx;
  let dh2_dx   = (h2_r - h2_l) * inv2dx;
  let dh2_dy   = (h2_u - h2_d) * inv2dx;

  let dh1_relax = select(0.0, -(h1_c - h1_eq) / params.tau, params.tau > 0.0);

  // ── Layer 1 ────────────────────────────────────────────────────────────
  let dh1 = -params.H * ((u1_r - u1_l) + (v1_u - v1_d)) * inv2dx
            + dh1_relax
            - params.nu4 * biharm(h1o, i, j, nx, ny);
  dst[h1o + j*nx + i] = dh1 + params.lambda * (precip[j*nx + i] - pdiag[3]);
  dst[u1o + j*nx + i] = -g * dsurf_dx + f_eff * v1_c
                        - params.nu4 * biharm(u1o, i, j, nx, ny);
  dst[v1o + j*nx + i] = -g * dsurf_dy - f_eff * u1_c
                        - params.nu4 * biharm(v1o, i, j, nx, ny);

  // ── Layer 2 ────────────────────────────────────────────────────────────
  if params.layerMode == 0u {
    dst[h2o + j*nx + i] = 0.0;
    dst[u2o + j*nx + i] = 0.0;
    dst[v2o + j*nx + i] = 0.0;
  } else {
    dst[h2o + j*nx + i] = -params.H2 * ((u2_r - u2_l) + (v2_u - v2_d)) * inv2dx
                          - params.nu4 * biharm(h2o, i, j, nx, ny);
    dst[u2o + j*nx + i] = -g * dsurf_dx - params.g_prime * dh2_dx + f_eff * v2_c
                          - params.nu4 * biharm(u2o, i, j, nx, ny);
    dst[v2o + j*nx + i] = -g * dsurf_dy - params.g_prime * dh2_dy - f_eff * u2_c
                          - params.nu4 * biharm(v2o, i, j, nx, ny);
  }
}
`,Dn=`// RK4 stage blend and accumulate.
//
// Classical RK4:
//   k1 = F(uⁿ)
//   k2 = F(uⁿ + dt/2·k1)
//   k3 = F(uⁿ + dt/2·k2)
//   k4 = F(uⁿ + dt·k3)
//   u^{n+1} = uⁿ + dt/6·(k1 + 2k2 + 2k3 + k4)
//
// Four entry points — one called after each F evaluation:
//
//   cs_stage1:  buf_out = uⁿ + dt/2·k    buf_acc = k          (init)
//   cs_stage2:  buf_out = uⁿ + dt/2·k    buf_acc += 2·k
//   cs_stage3:  buf_out = uⁿ + dt·k      buf_acc += 2·k
//   cs_finalize: buf_out = uⁿ + dt/6·(buf_acc + k)
//
// Operates element-wise over the flat [h1|u1|v1|h2|u2|v2] array — no
// field-layout knowledge needed. Dispatched 1D over all 6·NX·NY elements.

@group(0) @binding(0) var<uniform>             params:  Params;
@group(0) @binding(1) var<storage, read>       buf_n:   array<f32>;
@group(0) @binding(2) var<storage, read>       buf_k:   array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> buf_acc: array<f32>;

@compute @workgroup_size(256)
fn cs_stage1(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= params.width * params.height * 6u) { return; }
  buf_out[idx] = buf_n[idx] + (params.dt * 0.5) * buf_k[idx];
  buf_acc[idx] = buf_k[idx];
}

@compute @workgroup_size(256)
fn cs_stage2(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= params.width * params.height * 6u) { return; }
  buf_out[idx] = buf_n[idx] + (params.dt * 0.5) * buf_k[idx];
  buf_acc[idx] += 2.0 * buf_k[idx];
}

@compute @workgroup_size(256)
fn cs_stage3(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= params.width * params.height * 6u) { return; }
  buf_out[idx] = buf_n[idx] + params.dt * buf_k[idx];
  buf_acc[idx] += 2.0 * buf_k[idx];
}

@compute @workgroup_size(256)
fn cs_finalize(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= params.width * params.height * 6u) { return; }
  buf_out[idx] = buf_n[idx] + (params.dt / 6.0) * (buf_acc[idx] + buf_k[idx]);
}
`,Rt=8,Wn=256;function Vn(e,{bufs:t,paramsBuf:n,nx:o,ny:s,precip:i,diag:a}){const l=fn(e,o*s,i,a),f=o*s*6*4,c=o*s*6,d=Math.ceil(c/Wn),p=e.createBuffer({label:"rk4-k",size:f,usage:GPUBufferUsage.STORAGE}),y=e.createBuffer({label:"rk4-stage",size:f,usage:GPUBufferUsage.STORAGE}),g=e.createBuffer({label:"rk4-acc",size:f,usage:GPUBufferUsage.STORAGE}),r=GPUShaderStage.COMPUTE,u=e.createBindGroupLayout({entries:[{binding:0,visibility:r,buffer:{type:"uniform"}},{binding:1,visibility:r,buffer:{type:"read-only-storage"}},{binding:2,visibility:r,buffer:{type:"storage"}},{binding:3,visibility:r,buffer:{type:"read-only-storage"}},{binding:4,visibility:r,buffer:{type:"read-only-storage"}}]}),w=e.createBindGroupLayout({entries:[{binding:0,visibility:r,buffer:{type:"uniform"}},{binding:1,visibility:r,buffer:{type:"read-only-storage"}},{binding:2,visibility:r,buffer:{type:"read-only-storage"}},{binding:3,visibility:r,buffer:{type:"storage"}},{binding:4,visibility:r,buffer:{type:"storage"}}]}),A=e.createPipelineLayout({bindGroupLayouts:[u]}),P=e.createPipelineLayout({bindGroupLayouts:[w]}),k=e.createShaderModule({label:"rhs",code:he(Un)}),L=e.createShaderModule({label:"blend",code:he(Dn)}),M=e.createComputePipeline({label:"rhs",layout:A,compute:{module:k,entryPoint:"cs_main"}}),z=e.createComputePipeline({label:"rk4-s1",layout:P,compute:{module:L,entryPoint:"cs_stage1"}}),E=e.createComputePipeline({label:"rk4-s2",layout:P,compute:{module:L,entryPoint:"cs_stage2"}}),x=e.createComputePipeline({label:"rk4-s3",layout:P,compute:{module:L,entryPoint:"cs_stage3"}}),m=e.createComputePipeline({label:"rk4-fin",layout:P,compute:{module:L,entryPoint:"cs_finalize"}}),T=[e.createBindGroup({label:"rhs-0",layout:u,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:p}},...l.entries]}),e.createBindGroup({label:"rhs-1",layout:u,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:p}},...l.entries]})],F=e.createBindGroup({label:"rhs-stage",layout:u,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:y}},{binding:2,resource:{buffer:p}},...l.entries]}),C=[e.createBindGroup({label:"blend-0",layout:w,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:p}},{binding:3,resource:{buffer:y}},{binding:4,resource:{buffer:g}}]}),e.createBindGroup({label:"blend-1",layout:w,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:p}},{binding:3,resource:{buffer:y}},{binding:4,resource:{buffer:g}}]})],N=[e.createBindGroup({label:"fin-0",layout:w,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:p}},{binding:3,resource:{buffer:t[1]}},{binding:4,resource:{buffer:g}}]}),e.createBindGroup({label:"fin-1",layout:w,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:p}},{binding:3,resource:{buffer:t[0]}},{binding:4,resource:{buffer:g}}]})];let D=0;const S=[o/Rt,s/Rt];function R(j){const _=D;let v=j.beginComputePass({label:"k1"});v.setPipeline(M),v.setBindGroup(0,T[_]),v.dispatchWorkgroups(S[0],S[1]),v.end(),v=j.beginComputePass({label:"s1"}),v.setPipeline(z),v.setBindGroup(0,C[_]),v.dispatchWorkgroups(d),v.end(),v=j.beginComputePass({label:"k2"}),v.setPipeline(M),v.setBindGroup(0,F),v.dispatchWorkgroups(S[0],S[1]),v.end(),v=j.beginComputePass({label:"s2"}),v.setPipeline(E),v.setBindGroup(0,C[_]),v.dispatchWorkgroups(d),v.end(),v=j.beginComputePass({label:"k3"}),v.setPipeline(M),v.setBindGroup(0,F),v.dispatchWorkgroups(S[0],S[1]),v.end(),v=j.beginComputePass({label:"s3"}),v.setPipeline(x),v.setBindGroup(0,C[_]),v.dispatchWorkgroups(d),v.end(),v=j.beginComputePass({label:"k4"}),v.setPipeline(M),v.setBindGroup(0,F),v.dispatchWorkgroups(S[0],S[1]),v.end(),v=j.beginComputePass({label:"rk4-fin"}),v.setPipeline(m),v.setBindGroup(0,N[_]),v.dispatchWorkgroups(d),v.end(),D=1-D}return{tick(j,_){for(let v=0;v<_;v++)R(j)},get readBuf(){return D},needsPrecipMean:!0,setCur(j){D=j},destroy(){p.destroy(),y.destroy(),g.destroy(),l.destroy()}}}function pn(e,t,n){const o=t.nx*t.ny,s=o*6*4,i=[0,1].map(a=>e.createBuffer({label:`state-${a}`,size:s,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}));return{bufs:i,cellCount:o,fieldBytes:s,uploadIC(a){e.queue.writeBuffer(i[0],0,n(a)),e.queue.writeBuffer(i[1],0,new Float32Array(o*6))},destroy(){i.forEach(a=>a.destroy())}}}const mn=1,$n=.9,Kn=2*Math.PI,Yn=(e,t)=>-Math.cos(Kn*e/t),Xn=e=>Math.cos(2*e);function Jn(e){return{w:new Float64Array(e).fill(1),T:Float64Array.from({length:e},(t,n)=>Yn(n,e))}}function Zn(e){return{w:Float64Array.from(e.w),T:Float64Array.from(e.phi,Xn)}}function gn(e){const t=new Float32Array(2*e.w.length);return e.w.forEach((n,o)=>{t[2*o]=n,t[2*o+1]=e.T[o]}),t}const hn=["evap-slider","qsat-slider","prec-slider","lambda-slider"],bn=[6,7,8],Qn={6:5,7:8,8:5},er=[{id:"default",label:"default",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":.3,"tau-slider":300,"H-slider":.25,"H2-slider":.25,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"sigma-slider":.1,"speed-slider":2,"lambda-slider":0},scheme:"lax-friedrichs",layers:2,display:0,moisture:!0,description:"The page's initial state: a thermal-relaxation setup (A_eq 0.3, tau 300) with the moisture tracer, Lax-Friedrichs, two layers and no rotation. Press play to watch the bump radiate gravity waves while the equatorial warm band relaxes back."},{id:"basic-swe",label:"basic SWE (1 layer, no moisture)",values:{"f-slider":.02,"beta-slider":0,"Aeq-slider":0,"tau-slider":1500,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:0,moisture:!1,description:"Plain one-layer shallow water: weak rotation (f 0.02, deformation radius about 25 cells), no moisture, RK4. Gravity-wave rings spread out and a geostrophically adjusted core stays behind; raise f to shrink the core, raise H to speed the rings up."},{id:"moisture-demo",label:"moisture demo (jets + eddies)",values:{"f-slider":.03,"beta-slider":.002,"Aeq-slider":.3,"tau-slider":1500,"H-slider":.08,"H2-slider":.08,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.003,"prec-slider":2,"qsat-slider":1,"sigma-slider":.2,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:2,display:6,moisture:!0,description:"Two layers with moisture: a wide, balanced height bump on a weak beta-plane whose rotating flow winds the equatorial moisture band into filaments and spirals. k_evap sets how fast the band refills, lambda (latent heating) feeds precipitation back on the flow."},{id:"gravity-waves",label:"gravity waves (no rotation)",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"Non-rotating shallow water: the Gaussian bump splits into an outward ring of gravity waves travelling at c = sqrt(H) = 0.5 cells per time unit, which wraps around the periodic domain and interferes with itself. H sets the speed; try Lax-Friedrichs to see the ring smear."},{id:"geostrophic-adjustment",label:"geostrophic adjustment",values:{"f-slider":.05,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":5,"lambda-slider":0},scheme:"rk4",layers:1,display:1,gain:30,moisture:!1,description:"With rotation the bump radiates a gravity-wave ring but leaves a balanced vortex at its centre (vorticity shown), of radius L_R = sqrt(H)/f = 10 cells. A bump wider than L_R keeps most of its height; a narrow one (smaller sigma, or larger f) mostly radiates away."},{id:"equatorial-kelvin",label:"equatorial Kelvin wave (beta-plane)",values:{"f-slider":0,"beta-slider":.004,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.05,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"f = beta*y vanishes on the middle row (the equator), where the bump sits. An eastward Kelvin wave runs along the equator at c = 0.5, trapped within sqrt(c/beta) = 11 cells and wrapping around the periodic x axis in about 1300 steps, while slower waves go west. Larger beta tightens the trapping."},{id:"rossby-waves",label:"Rossby waves (mid-latitude beta-plane)",values:{"f-slider":.15,"beta-slider":.002,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.5,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:0,gain:3,moisture:!1,description:"Mid-latitude beta-plane (f 0.15, L_R = 4.7 cells): the adjusted bump (h anomaly) drifts steadily WEST, about 30 cells by t = 800, because long Rossby waves travel at beta/(k^2 + L_R^-2), with a train of weaker waves trailing it. Larger beta, or larger H or smaller f (bigger L_R), speeds the westward drift."}],Ht=256,Ae=256;function tr(e){const t=new Float32Array(Ae*4);for(let i=0;i<Ae;i++)t[4*i+0]=1,t[4*i+1]=1,t[4*i+2]=1,t[4*i+3]=0;const n=e.createBuffer({label:"metric",size:t.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(n,0,t);const o={id:"flat",label:"flat (torus)",hiddenControls:["omega-slider"],moistureControls:hn,moistureModes:bn,nx:Ht,ny:Ae,wrapY:!0,dt:dn,supportsTracer:!0,tracer:{wgsl:Gn,rateScale:1,rowInfo:gn(Jn(Ae))},defaultGain:5,defaultGainFor(i){return Qn[i]??5},moistureUnit:"per time unit",latentHeating:{max:.1,step:.005,unit:"h₁ per unit q",digits:3},presets:er,metricBuf:n,schemes:{"lax-friedrichs":zn,rk4:Vn},defaultScheme:"lax-friedrichs",renderConfig:{wgsl:Mn},createState(){return pn(e,o,s)},destroy(){n.destroy()}};function s(i){const a=Ht,l=Ae,f=new Float32Array(a*l*6),c=a/2,d=l/2,p=i*a,y=i*l;for(let g=0;g<l;g++)for(let r=0;r<a;r++){const u=(r-c)/p,w=(g-d)/y;f[g*a+r]=Math.exp(-(u*u+w*w))}return f}return o}const nt=`// Shared display code for the sphere geometry's views (T10): concatenated (after params.wgsl) in
// front of render-sphere.wgsl (equirectangular map) and render-globe.wgsl (ray-cast globe), see
// src/geometries/sphere.js. Holds the bindings, colormap, scales, per-mode value computation,
// the field sampler (nearest / bilinear on the Gaussian grid) and the graticule helpers, so both
// views show exactly the same numbers.
//
// Bindings (src/render.js): 0 = Params, 1 = state buffer (6 blocks), 2 = tracer q (nlat*nlon, same
// row-major layout, written by src/shaders/tracer-sphere.wgsl), 3 = precip, 4 = accumulated precip,
// 5 = View uniform (camera + flags, see struct View), 6 = metric buffer (vec4 per row, .z = cos(phi_j);
// gives the true Gaussian latitudes).
//
// State layout read here (written by src/schemes/spectral-swe.js after every tick), blocks of
// width*height f32 (width = nlon, height = nlat), row-major [j*nlon + i], j = 0 SOUTHERNMOST,
// column i at longitude 2 pi i / nlon:
//   block 0 = h (m, free surface), block 3 = zeta (1/s).
//
// Display modes (Params.mode):
//   0 — h anomaly:  (h − h_ref)   / H_SCALE   · gain/5     h_ref = Params.h_ref = area-mean h of the IC (m)
//   1 — vorticity:  zeta          / ZETA_SCALE · gain/5
//   2 — raw h:      h             / H_RAW      · gain/5    (no reference subtracted)
//   6 — tracer q:   2·(q / q_sat)·gain/5 − 1                (q = 0 dry -> −1 indigo; at the default
//                   gain 5, q = q_sat/2 -> 0 and q >= q_sat -> +1 seafoam; a higher gain stretches
//                   the low-moisture range: at gain 25, q = q_sat/5 already saturates). The dry end
//                   stays at −1 for every gain, so dry air always reads as dry (flat uses the same map).
//   7 — precipitation rate:  P / (q_sat · P_REF) · gain/5   (0 = dry -> ocean blue, bright where it rains;
//                   P = Tracer.precip, q per model hour)
//   8 — accumulated precip:  A / (q_sat · ACC_REF) · gain/5  (A = precipitated q since reset)
// q_sat = Params.q_sat = equatorial saturation humidity (sim.js). Modes 6-8 share constants and gain
// semantics with render.wgsl (flat).
// The colormap saturates at |value| = 1. Scales are FIXED physical constants (not per case) and
// gain is normalised to GAIN_REF = 5 (geometry.defaultGain is 5 for WS2/WS5 and 25 for the bump,
// whose anomaly decays to tens of metres), so gain 5 shows a colour range of
// ±H_SCALE metres / ±ZETA_SCALE per second regardless of the test case. Tuned on Williamson 5.
//
// Sampling (sample_raw): the display value is computed from ONE raw field value per pixel
// (raw_at: h, zeta, q, P or A depending on the mode), then mapped (raw_val) and coloured. Two paths:
//  - nearest (View.misc.x = 0): the original map lookup. The grid rows are Gaussian latitudes, not
//    equally spaced; we treat them as uniform in phi and pick
//    j = clamp(round(((phi + pi/2)/pi)·nlat − 0.5), 0, nlat−1), i = floor(u·nlon). A pixel can show a
//    neighbouring row's value near a row boundary (display error only) and columns are drawn half a cell
//    east of their true longitude (cell i spans [i, i+1)/nlon).
//  - bilinear (View.misc.x = 1): interpolation of the RAW field between the 4 surrounding nodes at their
//    true positions: longitude i·2pi/nlon with wrap, latitude from a binary search over the true
//    Gaussian latitudes (rebuilt from metric[j].z, row order south -> north). Beyond the outermost rows
//    (|phi| > ~88 deg at T42) the value is blended linearly toward the longitudinal MEAN of the outer row
//    at the pole itself, so all meridians converge to one value: no pole pinch or star. (The mean is
//    an nlon-long loop, run only by pixels inside the cap.)

@group(0) @binding(0) var<uniform>        params: Params;
@group(0) @binding(1) var<storage, read>  field:  array<f32>;
@group(0) @binding(2) var<storage, read>  tracer: array<f32>;
@group(0) @binding(3) var<storage, read>  precip: array<f32>;
@group(0) @binding(4) var<storage, read>  accum:  array<f32>;
@group(0) @binding(5) var<uniform>        view:   View;
@group(0) @binding(6) var<storage, read>  metric: array<vec4f>;

// Camera + flags (src/camera.js writes it; 4 x vec4f). The map view only reads misc.x / misc.y.
//   right.xyz, up.xyz, fwd.xyz : camera basis in world coordinates (x toward lon 0, y toward lon 90E, z north)
//   up.w   : tan(fov/2) (vertical)       fwd.w  : camera distance from the centre (sphere radius = 1)
//   misc.x : 1 = bilinear sampling       misc.y : graticule opacity       misc.z : canvas aspect (w/h)
struct View {
  right: vec4f,
  up:    vec4f,
  fwd:   vec4f,
  misc:  vec4f,
}

const PI: f32 = 3.14159265358979;
const H_SCALE: f32    = 700.0;   // m: colour saturation of the h anomaly at gain 5
const ZETA_SCALE: f32 = 3.0e-5;  // 1/s: colour saturation of vorticity at gain 5 (WS2/WS5 |zeta| ~ 1e-5)
const H_RAW: f32      = 6000.0;  // m: raw h of this value maps to colour 1 at gain 5
const GAIN_REF: f32   = 5.0;     // UI default gain
const P_REF: f32      = 0.006;   // keep in sync with render.wgsl
const ACC_REF: f32    = 2.0;

struct VertOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VertOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
  );
  let p = corners[vi];
  var out: VertOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv  = vec2f((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

// Same palette as render.wgsl.
fn colormap(t: f32) -> vec3f {
  let trough = vec3f(0.08, 0.02, 0.35);
  let base   = vec3f(0.03, 0.18, 0.42);
  let crest  = vec3f(0.72, 0.96, 0.98);
  if (t < 0.0) { return mix(base, trough, clamp(-t, 0.0, 1.0)); }
  return mix(base, crest, clamp(t, 0.0, 1.0));
}

// Raw field value of the active mode at grid index k (row-major, j = 0 south).
fn raw_at(k: u32) -> f32 {
  let n = params.width * params.height;
  if params.mode == 1u { return field[3u * n + k]; }
  if params.mode == 6u { return tracer[k]; }
  if params.mode == 7u { return precip[k]; }
  if params.mode == 8u { return accum[k]; }
  return field[k]; // modes 0 and 2 (and any other)
}

// Raw value -> colour-map argument (before clamping to [-1, 1]).
fn raw_val(raw: f32) -> f32 {
  let g = params.gain / GAIN_REF;
  if params.mode == 1u {
    return raw / ZETA_SCALE * g;
  } else if params.mode == 2u {
    return raw / H_RAW * g;
  } else if params.mode == 6u {
    return 2.0 * raw / max(params.q_sat, 0.001) * g - 1.0;
  } else if params.mode == 7u {
    return max(raw, 0.0) / (P_REF * max(params.q_sat, 0.001)) * g;
  } else if params.mode == 8u {
    return raw / (ACC_REF * max(params.q_sat, 0.001)) * g;
  }
  return (raw - params.h_ref) / H_SCALE * g;
}

fn display_color(raw: f32) -> vec3f {
  return colormap(clamp(raw_val(raw), -1.0, 1.0));
}

// True latitude (radians) of Gaussian row j, from the metric buffer (cos(phi_j), south rows first).
fn row_lat(j: u32) -> f32 {
  let c = metric[j].z;
  let s = sqrt(max(1.0 - c * c, 0.0));
  return atan2(select(s, -s, j < params.height / 2u), c);
}

// Raw value on row j at fractional column x in [0, nlon) (linear in longitude, wraps).
fn ring_at(j: u32, x: f32) -> f32 {
  let nlon = params.width;
  let x0 = floor(x);
  let fx = x - x0;
  let i0 = u32(x0) % nlon;
  let i1 = (i0 + 1u) % nlon;
  return mix(raw_at(j * nlon + i0), raw_at(j * nlon + i1), fx);
}

fn ring_mean(j: u32) -> f32 {
  let nlon = params.width;
  var s = 0.0;
  for (var i = 0u; i < nlon; i++) { s += raw_at(j * nlon + i); }
  return s / f32(nlon);
}

// Raw field value at longitude fraction u (u = lon / 2 pi, any real; wraps) and latitude phi (radians).
fn sample_raw(u: f32, phi: f32) -> f32 {
  let nlon = params.width;
  let nlat = params.height;
  if (view.misc.x < 0.5) {
    let i  = min(u32(clamp(u, 0.0, 1.0) * f32(nlon)), nlon - 1u);
    let jf = clamp(round(((phi + 0.5 * PI) / PI) * f32(nlat) - 0.5), 0.0, f32(nlat - 1u));
    return raw_at(u32(jf) * nlon + i);
  }
  let x    = fract(u) * f32(nlon);
  let last = nlat - 1u;
  let latS = row_lat(0u);
  let latN = row_lat(last);
  if (phi <= latS) { // south cap: outer row -> its mean at the pole
    let t = clamp((latS - phi) / (latS + 0.5 * PI), 0.0, 1.0);
    return mix(ring_at(0u, x), ring_mean(0u), t);
  }
  if (phi >= latN) { // north cap
    let t = clamp((phi - latN) / (0.5 * PI - latN), 0.0, 1.0);
    return mix(ring_at(last, x), ring_mean(last), t);
  }
  var lo = 0u;
  var hi = last;
  while (hi - lo > 1u) {
    let mid = (lo + hi) / 2u;
    if (row_lat(mid) <= phi) { lo = mid; } else { hi = mid; }
  }
  let l0 = row_lat(lo);
  let fy = (phi - l0) / (row_lat(hi) - l0);
  return mix(ring_at(lo, x), ring_at(hi, x), fy);
}

// Graticule line coverage for a distance d (degrees) to the nearest line, px = degrees per pixel.
// Map: hard 1.2 px wide line (unchanged since T7c).
fn grid_line(d: f32, px: f32) -> bool { return d < 0.6 * px; }
// Globe: antialiased line, ~1.2 px wide, coverage in 0..1.
fn grid_line_aa(d: f32, px: f32) -> f32 { return clamp(0.5 + (0.6 * px - d) / max(px, 1e-6), 0.0, 1.0); }
`,Ot=`// Equirectangular renderer for the sphere geometry (T7c). Shared code (bindings, colormap, scales,
// display modes, field sampling, graticule helpers) is in sphere-display.wgsl, concatenated in front of
// this file by src/geometries/sphere.js; read its header for the buffer layouts and display modes.
//
// Map: the canvas is 2:1 (view.aspect), x = longitude 0..360 deg left to right, y = latitude
// with NORTH AT THE TOP (uv.y = 0 is the north pole), so the row index is flipped relative to
// the buffer (row 0 = south). Nearest-cell lookup by default, bilinear when View.misc.x = 1.
// A faint graticule (every 30 deg) is drawn for orientation.

@fragment
fn fs(in: VertOut) -> @location(0) vec4f {
  // Graticule distances (derivatives taken in uniform control flow, before any branching).
  let lon_deg = in.uv.x * 360.0;
  let lat_deg = 90.0 - in.uv.y * 180.0;
  let px_lon  = fwidth(lon_deg);
  let px_lat  = fwidth(lat_deg);
  let dlon    = abs(lon_deg - 30.0 * round(lon_deg / 30.0));
  let dlat    = abs(lat_deg - 30.0 * round(lat_deg / 30.0));
  let on_grid = grid_line(dlon, px_lon) || grid_line(dlat, px_lat);

  let phi = (0.5 - in.uv.y) * PI;
  var col = display_color(sample_raw(in.uv.x, phi));
  if (on_grid) { col = mix(col, vec3f(1.0), 0.12); }
  return vec4f(col, 1.0);
}
`,nr=`// Ray-cast globe for the sphere geometry (T10): one fullscreen pass, no geometry. Shared code
// (bindings, display modes, sampler, graticule helpers) is in sphere-display.wgsl, concatenated in
// front of this file by src/geometries/sphere.js.
//
// Per pixel: a pinhole camera (View: basis right/up/fwd, vertical tan(fov/2) = up.w, distance
// D = fwd.w from the centre of the unit sphere, looking at the centre) casts a ray; if it hits the
// sphere the hit point p (|p| = 1; x toward lon 0, y toward 90E, z north) gives
// lon = atan2(p.y, p.x), lat = asin(p.z), and sample_raw() reads the simulation buffers there (bilinear
// by default, see sphere-display.wgsl). East is to the right when north is up, as on the map.
// Look (all analytic, cheap):
//  - edge antialiasing from the ray's closest-approach distance b to the centre (b < 1 hits;
//    coverage = (1 - b)/fwidth(b) + 1/2),
//  - limb darkening: shade = mix(0.30, 1, n.v^0.4)  (exactly 1 at the disc centre, so the centre pixel
//    equals the map colour; tests/globe-gpu.html relies on it),
//  - a thin atmosphere: a blue rim term inside the limb plus an exponential glow outside it,
//  - 30 degree graticule, antialiased, opacity from the camera (fainter when zoomed out), faded near
//    the limb and where meridians converge to less than a few pixels spacing (no pole star).

const SPACE: vec3f = vec3f(0.012, 0.014, 0.024);
const ATMO:  vec3f = vec3f(0.30, 0.55, 1.00);

@fragment
fn fs(in: VertOut) -> @location(0) vec4f {
  let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let th  = view.up.w;
  let D   = view.fwd.w;
  let dir = normalize(view.fwd.xyz + ndc.x * th * view.misc.z * view.right.xyz + ndc.y * th * view.up.xyz);
  let ro  = -view.fwd.xyz * D;

  // Closest approach of the ray to the centre. Everything below is evaluated for every pixel (also
  // misses, at the tangent point) so that the derivatives stay in uniform control flow.
  let tc   = -dot(ro, dir);
  let b    = sqrt(max(D * D - tc * tc, 0.0));
  let t    = tc - sqrt(max(1.0 - b * b, 0.0));
  let p    = normalize(ro + t * dir);
  let aa   = max(fwidth(b), 1e-5);
  let cov  = clamp((1.0 - b) / aa + 0.5, 0.0, 1.0);

  let lon_deg = degrees(atan2(p.y, p.x));
  let lat_deg = degrees(asin(clamp(p.z, -1.0, 1.0)));
  let dlon = abs(lon_deg - 30.0 * round(lon_deg / 30.0)); // continuous across the +-180 seam
  let dlat = abs(lat_deg - 30.0 * round(lat_deg / 30.0));
  let px_lon = fwidth(dlon);
  let px_lat = fwidth(dlat);

  // Outside: space plus the atmosphere glow (continuous with the inside rim term at b = 1).
  let glow = exp(-(max(b, 1.0) - 1.0) * 28.0);
  let outside = SPACE + ATMO * 0.50 * glow;
  if (cov <= 0.0) { return vec4f(outside, 1.0); }

  let nv = clamp(dot(p, -dir), 0.0, 1.0);
  var col = display_color(sample_raw(fract(atan2(p.y, p.x) / (2.0 * PI)), asin(clamp(p.z, -1.0, 1.0))));

  let facing = smoothstep(0.04, 0.30, nv);
  let lon_ok = 1.0 - smoothstep(3.0, 8.0, px_lon);
  let g = max(grid_line_aa(dlon, px_lon) * lon_ok, grid_line_aa(dlat, px_lat));
  col = mix(col, vec3f(1.0), view.misc.y * g * facing);

  col = col * mix(0.30, 1.0, pow(nv, 0.4)) + ATMO * 0.50 * pow(1.0 - nv, 3.0);
  return vec4f(mix(outside, col, cov), 1.0);
}
`,rr=`// Passive moisture tracer, SPHERE geometry (Gaussian lat-lon grid, SI units): semi-Lagrangian
// advection with quasi-monotone cubic interpolation (mass fixer + sources: tracer-post.wgsl).
// Float64 reference, operation by operation: sphereStep() in src/tracer-sl-cpu.js.
//
// Grid: width = nlon (lambda_i = 2 pi i / nlon), height = nlat Gaussian rows, j = 0 southernmost.
// SWE buffer (written by src/schemes/spectral-swe.js after every tick): block 1 = u, block 2 = v (m/s).
// Binding 5 = row table from sphereGrid().rowTable: entry r + 2 for extended row r = -2 .. nlat + 1 is
//   (phi_ext, source row, longitude shift in columns, 0). Rows beyond the poles continue across them:
//   row nlat = row nlat-1 at latitude pi - phi, longitude + pi (nlon/2 columns), row nlat+1 <- nlat-2,
//   row -1 <- row 0 at -pi - phi, row -2 <- row 1.
//
// Advection (docs/SPEC-T8-tracers.md, decision 1):
//   Trajectory in 3D: the arrival point P (unit vector) is moved back along a great circle,
//     rotateBack(P, V, t) = P cos(th) − V̂ sin(th),  th = |V_t| t / a  (V_t = V projected onto P's tangent plane),
//   with a two-iteration midpoint estimate: V = V(P); 2×: M = rotateBack(P, V, dt/2), V = V(M);
//   D = rotateBack(P, V, dt). Velocities are interpolated BILINEARLY as 3D Cartesian vectors
//   u e_lambda + v e_phi (smooth through the poles, unlike u, v), on the extended grid.
//   No lat/lon integration, so trajectories cross the poles without special cases.
//   q* = cubic Lagrange in longitude (uniform, periodic) × cubic Lagrange in latitude (non-uniform,
//   on the 4 extended Gaussian rows), clamped to [min, max] of the 4 corners around D. Fractions within
//   SNAP of a grid line are snapped onto it and a point on a grid line is bounded by the corners of
//   every cell containing it (src/tracer-sl-cpu.js: otherwise f32 rounding picks the limiter's
//   neighbour row in zonal flow).
//
// Advection only. The global mass fixer and the moisture sources (q_sat(T) evaporation, RH_crit
// precipitation, precipitation-rate buffer; rates per model hour via rate_scale) run afterwards in
// src/shaders/tracer-post.wgsl (docs/SPEC-T8-tracers.md, T8b).

struct TracerParams {
  k_evap:     f32,  // evaporation rate coefficient (used by tracer-post.wgsl)
  k_prec:     f32,  // precipitation rate coefficient (tracer-post.wgsl)
  q_sat:      f32,  // q_sat0 (tracer-post.wgsl)
  rate_scale: f32,  // converts the rates above to per unit model time (flat: 1; sphere 1/3600 per s)
  radius:     f32,  // sphere only
  gamma:      f32,  // q_sat temperature exponent (tracer-post.wgsl)
  rh_crit:    f32,  // precipitation threshold fraction of q_sat (tracer-post.wgsl)
  fixer:      f32,  // 1 = global mass fixer on (tracer-post.wgsl)
}

@group(0) @binding(0) var<uniform>             params:  Params;
@group(0) @binding(1) var<storage, read>       swe:     array<f32>;
@group(0) @binding(2) var<storage, read>       q_src:   array<f32>;
@group(0) @binding(3) var<storage, read_write> q_dst:   array<f32>;
@group(0) @binding(4) var<uniform>             tparams: TracerParams;
@group(0) @binding(5) var<storage, read>       rows:    array<vec4f>;

const PI:  f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
const SNAP: f32 = 1e-4; // grid-line snapping tolerance (fraction of a cell), as SNAP in tracer-sl-cpu.js

// Limiter bounds: [min, max] over the corners of every cell containing the departure point
// (columns 1..2 of the 4x4 stencil, or 0..2 when fx == 0; rows likewise with fy).
fn rowBounds(q0: f32, q1: f32, q2: f32, fx: f32) -> vec2f {
  let m = vec2f(min(q1, q2), max(q1, q2));
  return select(m, vec2f(min(m.x, q0), max(m.y, q0)), fx == 0.0);
}

fn wrapi(a: i32, n: i32) -> u32 { return u32(((a % n) + n) % n); }
fn rowPhi(r: i32) -> f32 { return rows[u32(r + 2)].x; }

// Flat index of extended row r, column c (any integer).
fn extIndex(r: i32, c: i32) -> u32 {
  let e = rows[u32(r + 2)];
  let nlon = i32(params.width);
  return u32(e.y) * u32(nlon) + wrapi(c + i32(e.z), nlon);
}

fn cart(lam: f32, phi: f32) -> vec3f {
  let cp = cos(phi);
  return vec3f(cp * cos(lam), cp * sin(lam), sin(phi));
}
fn latlon(p: vec3f) -> vec2f { return vec2f(atan2(p.y, p.x), atan2(p.z, length(p.xy))); }

// 3D velocity (m/s) at grid cell k = j*nlon + i.
fn velCart(k: u32) -> vec3f {
  let nlon = params.width;
  let n = nlon * params.height;
  let lam = TAU * f32(k % nlon) / f32(nlon);
  let ph  = rows[k / nlon + 2u].x;
  let u = swe[n + k];
  let v = swe[2u * n + k];
  let sl = sin(lam); let cl = cos(lam); let sp = sin(ph); let cp = cos(ph);
  return vec3f(-u * sl - v * sp * cl, u * cl - v * sp * sl, v * cp);
}

// phiS = phi snapped onto row r when fy was snapped to 0 (latitude used for the cubic weights).
struct Loc { i0: i32, fx: f32, r: i32, fy: f32, phiS: f32 }

// Column + fraction and bracketing extended row r in [-1, nlat-1]: rowPhi(r) <= phi < rowPhi(r+1),
// both fractions snapped to grid lines.
fn locate(ll: vec2f) -> Loc {
  let nlon = f32(params.width);
  let nlat = i32(params.height);
  var x = ll.x / TAU * nlon;
  x = x - nlon * floor(x / nlon);
  var i0 = i32(floor(x));
  var fx = x - floor(x);
  if (fx < SNAP) { fx = 0.0; } else if (fx > 1.0 - SNAP) { i0 += 1; fx = 0.0; }
  i0 = i32(wrapi(i0, i32(params.width)));
  let phi = ll.y;
  // Gaussian rows are near-uniform: the uniform guess is within one row; refine (bounded loops).
  var r = clamp(i32(floor((phi + 0.5 * PI) / PI * f32(nlat) - 0.5)), -1, nlat - 1);
  for (var k = 0; k < 3; k++) { if (r > -1 && phi < rowPhi(r)) { r -= 1; } }
  for (var k = 0; k < 3; k++) { if (r < nlat - 1 && phi >= rowPhi(r + 1)) { r += 1; } }
  let p0 = rowPhi(r); let p1 = rowPhi(r + 1);
  var fy = clamp((phi - p0) / (p1 - p0), 0.0, 1.0);
  if (fy < SNAP) { fy = 0.0; } else if (fy > 1.0 - SNAP && r < nlat - 1) { r += 1; fy = 0.0; }
  return Loc(i0, fx, r, fy, select(phi, rowPhi(r), fy == 0.0));
}

fn interpVel(ll: vec2f) -> vec3f {
  let L = locate(ll);
  return (1.0 - L.fx) * (1.0 - L.fy) * velCart(extIndex(L.r, L.i0))
       + L.fx * (1.0 - L.fy)         * velCart(extIndex(L.r, L.i0 + 1))
       + (1.0 - L.fx) * L.fy         * velCart(extIndex(L.r + 1, L.i0))
       + L.fx * L.fy                 * velCart(extIndex(L.r + 1, L.i0 + 1));
}

fn rotateBack(P: vec3f, V: vec3f, t: f32) -> vec3f {
  let Vt = V - dot(V, P) * P;
  let s = length(Vt);
  if (s == 0.0) { return P; }
  let th = s * t / tparams.radius;
  return P * cos(th) - Vt * (sin(th) / s);
}

fn cubicW(t: f32) -> vec4f {
  return vec4f(
    -t * (t - 1.0) * (t - 2.0) / 6.0,
    (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
    -(t + 1.0) * t * (t - 2.0) / 2.0,
    (t + 1.0) * t * (t - 1.0) / 6.0);
}

// Lagrange weights at x on 4 distinct nodes.
fn cubicWNonUniform(x: f32, n: vec4f) -> vec4f {
  return vec4f(
    (x - n.y) * (x - n.z) * (x - n.w) / ((n.x - n.y) * (n.x - n.z) * (n.x - n.w)),
    (x - n.x) * (x - n.z) * (x - n.w) / ((n.y - n.x) * (n.y - n.z) * (n.y - n.w)),
    (x - n.x) * (x - n.y) * (x - n.w) / ((n.z - n.x) * (n.z - n.y) * (n.z - n.w)),
    (x - n.x) * (x - n.y) * (x - n.z) / ((n.w - n.x) * (n.w - n.y) * (n.w - n.z)));
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  let j = gid.y;
  let nlon = params.width;
  let nlat = params.height;
  if (i >= nlon || j >= nlat) { return; }
  let k  = j * nlon + i;
  let dt = params.dt;

  // Departure point: two-iteration midpoint trajectory on the sphere.
  let phj = rows[j + 2u].x;
  let P = cart(TAU * f32(i) / f32(nlon), phj);
  var V = velCart(k);
  for (var it = 0; it < 2; it++) {
    V = interpVel(latlon(rotateBack(P, V, 0.5 * dt)));
  }
  let ll = latlon(rotateBack(P, V, dt));

  // Quasi-monotone cubic interpolation at the departure point.
  let L  = locate(ll);
  let wx = cubicW(L.fx);
  var wy = cubicWNonUniform(L.phiS, vec4f(rowPhi(L.r - 1), rowPhi(L.r), rowPhi(L.r + 1), rowPhi(L.r + 2)));
  var raw = 0.0;
  var lo = 3.4e38; var hi = -3.4e38;
  let b0 = select(1, 0, L.fy == 0.0); // first stencil row inside the bounds
  for (var b = 0; b < 4; b++) {
    let r = L.r - 1 + b;
    let q0 = q_src[extIndex(r, L.i0 - 1)]; let q1 = q_src[extIndex(r, L.i0)];
    let q2 = q_src[extIndex(r, L.i0 + 1)]; let q3 = q_src[extIndex(r, L.i0 + 2)];
    raw += wy[b] * (wx.x * q0 + wx.y * q1 + wx.z * q2 + wx.w * q3);
    if (b >= b0 && b <= 2) { let rb = rowBounds(q0, q1, q2, L.fx); lo = min(lo, rb.x); hi = max(hi, rb.y); }
  }
  let qa = clamp(raw, lo, hi);

  q_dst[k] = qa; // advected only; fixer + sources: tracer-post.wgsl
}
`;function ie(e,t){return t*(e+1)-t*(t-1)/2}function qt(e){return(e+1)*(e+2)/2}function He(e){const t=new Float64Array(e),n=new Float64Array(e);for(let o=0;o<Math.ceil(e/2);o++){let s=Math.cos(Math.PI*(o+.75)/(e+.5)),i=1;for(let c=0;c<100;c++){let d=1,p=s;for(let u=2;u<=e;u++){const w=((2*u-1)*s*p-(u-1)*d)/u;d=p,p=w}const y=e===1?s:p,g=e===1?1:d;i=e*(s*y-g)/(s*s-1);const r=y/i;if(s-=r,Math.abs(r)<1e-16)break}let a=1,l=s;for(let c=2;c<=e;c++){const d=((2*c-1)*s*l-(c-1)*a)/c;a=l,l=d}i=e*(s*(e===1?s:l)-(e===1?1:a))/(s*s-1);const f=2/((1-s*s)*i*i)/2;t[o]=-s,t[e-1-o]=s,n[o]=f,n[e-1-o]=f}return{mu:t,w:n}}function ar(e,t){const n=t.length,o=qt(e),s=new Float64Array(n*o),i=new Float64Array(n*o),a=new Float64Array(e+2);for(let l=0;l<=e;l++){const f=e-l+1,c=n*ie(e,l);for(let d=0;d<n;d++){const p=t[d],y=Math.sqrt(Math.max(0,1-p*p));let g=1;for(let u=1;u<=l;u++)g*=Math.sqrt((2*u+1)/(2*u))*y;a[0]=g,a[1]=Math.sqrt(2*l+3)*p*g;for(let u=l+2;u<=e+1;u++){const w=Math.sqrt((4*u*u-1)/(u*u-l*l)),A=Math.sqrt(((u-1)*(u-1)-l*l)/(4*(u-1)*(u-1)-1));a[u-l]=w*(p*a[u-l-1]-A*a[u-l-2])}const r=u=>u<=l?0:Math.sqrt((u*u-l*l)/(4*u*u-1));for(let u=0;u<f;u++){const w=l+u;s[c+d*f+u]=a[u],i[c+d*f+u]=-w*r(w+1)*a[u+1]+(w+1)*r(w)*(u>0?a[u-1]:0)}}}return{P:s,H:i}}function yn(e,t,{f32:n=!1}={}){const{mu:o,w:s}=He(t);let{P:i,H:a}=ar(e,o),l=s;return n&&(i=Float64Array.from(Float32Array.from(i)),a=Float64Array.from(Float32Array.from(a)),l=Float64Array.from(Float32Array.from(s))),{T:e,nlat:t,mu:o,w:l,P:i,H:a,ntri:qt(e)}}function ir(e,t,n=new Float64Array(2*e.ntri)){const{T:o,nlat:s,w:i,P:a}=e;for(let l=0;l<=o;l++){const f=o-l+1,c=s*ie(o,l),d=ie(o,l);for(let p=0;p<f;p++){let y=0,g=0;for(let r=0;r<s;r++){const u=i[r]*a[c+r*f+p],w=2*(l*s+r);y+=u*t[w],g+=u*t[w+1]}n[2*(d+p)]=y,n[2*(d+p)+1]=g}}return n}function Le(e,t,n=new Float64Array(2*(e.T+1)*e.nlat),o="P"){const{T:s,nlat:i}=e,a=e[o];for(let l=0;l<=s;l++){const f=s-l+1,c=i*ie(s,l),d=ie(s,l);for(let p=0;p<i;p++){let y=0,g=0;for(let r=0;r<f;r++){const u=a[c+p*f+r];y+=u*t[2*(d+r)],g+=u*t[2*(d+r)+1]}n[2*(l*i+p)]=y,n[2*(l*i+p)+1]=g}}return n}const sr=2*Math.PI;function or(e,t){const{mu:n,w:o}=He(e),s=Float64Array.from(n,Math.asin),i=c=>{if(c<0){const d=-1-c;return[-Math.PI-s[d],d,t/2]}if(c>=e){const d=2*e-1-c;return[Math.PI-s[d],d,t/2]}return[s[c],c,0]},a=new Float32Array(4*(e+4)),l=[];for(let c=-2;c<=e+1;c++){const d=i(c);l.push(d),a.set([d[0],d[1],d[2],0],4*(c+2))}const f=Float64Array.from({length:t},(c,d)=>sr*d/t);return{nlat:e,nlon:t,mu:n,w:o,phi:s,lam:f,rows:l,rowTable:a,row:c=>l[c+2]}}const lr=`// Spherical shallow-water kernels (T7b): GPU port of the tendency / RK4 / filter of
// swe-sphere-cpu.js (the float64 oracle; equations and conventions are in its header).
// spectral-swe.js prepends:  const TRUNC: u32; const NLAT: u32; const NLON: u32;
//   const SLOT: u32 (float stride of the work-buffer slots, 3*SF rounded up to 64 floats = 256 B).
// Pipeline-overridable: STAGE (0..3, RK4 stage of fwd_tend), KEEP (write intermediates to dbg).
//
// Data layouts (f32):
//   spectral field : interleaved (re,im), triangular specOffset(m)+(l-m), SF = (T+1)(T+2) floats
//   state          : [zeta | delta | phi'] = 3*SF floats (same for stage buffers and acc)
//   work buffer    : slot 0 = stage state A, slot 1 = stage state B, slot 2 = RK4 accumulator,
//                    then (debug) 4 stages x 7 spectral fields at 3*SLOT
//   case buffer    : [Phi_s spectral (SF) | PhiBar, 3 pad | latent source spectral (SF) at SRC = SF + 4]
// Storage bindings per entry point are kept <= 6 (WebGPU default/mobile limit is 8 per stage).
//   grid field     : row-major [j*NLON + i], j = 0 south; NG = NLAT*NLON floats
//   FFT spectrum   : per row NBINS = NLON/2+1 complex bins, [row][bin] interleaved; FSPEC floats
//                    per field. Multi-field buffers stack fields: field f, row j -> FFT row f*NLAT+j.
// The Legendre sums read/write the FFT spectrum layout directly (no separate pack/unpack pass):
//   forward:  F_m(j) = X_j[m]/NLON   (1/NLON folded into the row weights)
//   inverse:  X_j[m] = NLON * F_m(j) for m <= T; bins m > T are zero (never written; buffer
//             created zeroed), Im of bin 0 is ignored by the inverse FFT.
//
// Per RK4 stage (tendency of stage state s):
//   inv_leg  : s -> FFT spectra of u, v (via psi = lap^-1 zeta, chi = lap^-1 delta), zeta, phi'
//   [inverse FFT, 4*NLAT rows]  -> grid u, v, zeta, phi'
//   pointwise: eta = zeta + f;  eta u, eta v, phi' u, phi' v, KE = (u^2+v^2)/2
//   [forward FFT, 5*NLAT rows]
//   fwd_tend : divEta, curlEta, divPhi (vector analysis, weights w/(a cos(phi)) = cos(phi) * w/(a (1-mu^2)),
//              i.e. sht-cpu analysisDivCurl with the cos(phi) premultiply folded into the weight),
//              keSpec (scalar analysis), then
//                d zeta  = -divEta
//                d delta =  curlEta - lap(keSpec + phi' + phis)
//                d phi'  = -PhiBar delta - divPhi  (+ latent source S in the LATENT pipelines)
//              and the RK4 update for this coefficient (fused; see below).
//
// Latent heating (T8d, once per step before stage 1, only recorded while lambda != 0):
//   src_pw   : grid P (tracer precipitation rate) -> FFT input field 0 = prm.src * P,
//              prm.src = g lambda rateScale (m^2/s^3 per unit P; rateScale converts P to per second)
//   [forward FFT, NLAT rows]
//   src_leg  : scalar analysis -> case buffer at SRC, with the (0,0) coefficient set to 0 (mass neutral:
//              = analysis of g lambda (P - area mean P)). Held for all 4 stages (P is lagged, constant).

const NBINS: u32 = NLON / 2u + 1u;
const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;
const NG: u32 = NLAT * NLON;
const FSPEC: u32 = NLAT * NBINS * 2u;
const DBG: u32 = 3u * SLOT;
const SRC: u32 = SF + 4u; // latent source spectrum offset in the case buffer

override STAGE: u32 = 0u;
override KEEP: bool = false;
// LATENT: fwd_tend adds the latent-heating source spectrum (case buffer at SRC) to d phi'/dt. Separate
// pipelines (built only once lambda != 0), so the lambda = 0 pipelines compile exactly the T7b arithmetic.
override LATENT: bool = false;

// src = g * lambda * rateScale (latent-heating source scale, used by src_pw; the LATENT pipelines add it)
struct Prm { dt: f32, g: f32, src: f32, pad1: f32 }

// shared read-only tables
// (Pbar, H) interleaved; legendre.js layout: block for m at NLAT*specOffset(m), (j,k) at j*(T-m+1)+k
@group(0) @binding(0) var<storage, read> tab : array<vec2<f32>>;
// consts[j], j < NLAT (per row): x = w_j/NLON (scalar analysis), y = w_j/(a cos_j NLON) (vector
//   analysis), z = NLON/(a cos_j) (u,v synthesis), w = NLON (scalar synthesis)
// consts[NLAT + c] (per coefficient): x = -l(l+1)/a^2, y = its inverse (0 at l = 0),
//   z = filter factor exp(-dt K (l(l+1)/(T(T+1)))^p), w = m (exact in f32; flat index -> (m, k))
@group(0) @binding(1) var<storage, read> consts : array<vec4<f32>>;
@group(0) @binding(2) var<uniform> prm : Prm;

fn spec_offset(m: u32) -> u32 { return m * (TRUNC + 1u) - (m * (m - 1u)) / 2u; }
// Spectral-side kernels use one thread per triangular coefficient c (1D dispatch ceil(NTRI/64)),
// which keeps all lanes busy (a (k, m) grid would leave ~2/3 of them idle).
fn coef_m(c: u32) -> u32 { return u32(consts[NLAT + c].w); }

// ---------------------------------------------------------------- inverse Legendre (synthesis)
// dispatch (ceil(NLAT/64), TRUNC+1); thread (j, m). Output fields: 0 = u, 1 = v, 2 = zeta, 3 = phi'.
@group(0) @binding(3) var<storage, read> syn_src : array<f32>;
@group(0) @binding(4) var<storage, read_write> syn_dst : array<f32>;
@compute @workgroup_size(64)
fn inv_leg(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let m = gid.y;
  if (j >= NLAT || m > TRUNC) { return; }
  let nl = TRUNC - m + 1u;
  let off = spec_offset(m);
  let base = NLAT * off + j * nl;
  var zP = vec2<f32>(0.0); var fP = vec2<f32>(0.0);
  var psiP = vec2<f32>(0.0); var chiP = vec2<f32>(0.0);
  var psiH = vec2<f32>(0.0); var chiH = vec2<f32>(0.0);
  for (var k = 0u; k < nl; k++) {
    let ph = tab[base + k];
    let il = consts[NLAT + off + k].y;
    let c = 2u * (off + k);
    let z = vec2<f32>(syn_src[c], syn_src[c + 1u]);
    let d = vec2<f32>(syn_src[SF + c], syn_src[SF + c + 1u]);
    let f = vec2<f32>(syn_src[2u * SF + c], syn_src[2u * SF + c + 1u]);
    let ps = z * il;
    let ch = d * il;
    zP += ph.x * z; fP += ph.x * f;
    psiP += ph.x * ps; chiP += ph.x * ch;
    psiH += ph.y * ps; chiH += ph.y * ch;
  }
  let rc = consts[j];
  let mf = f32(m);
  // u cos = (1/a)(i m chiP - psiH),  v cos = (1/a)(i m psiP + chiH)   (sht-cpu.js synthesisUV)
  let u = rc.z * vec2<f32>(-mf * chiP.y - psiH.x, mf * chiP.x - psiH.y);
  let v = rc.z * vec2<f32>(-mf * psiP.y + chiH.x, mf * psiP.x + chiH.y);
  let o = 2u * (j * NBINS + m);
  syn_dst[o] = u.x;                      syn_dst[o + 1u] = u.y;
  syn_dst[FSPEC + o] = v.x;              syn_dst[FSPEC + o + 1u] = v.y;
  syn_dst[2u * FSPEC + o] = rc.w * zP.x; syn_dst[2u * FSPEC + o + 1u] = rc.w * zP.y;
  syn_dst[3u * FSPEC + o] = rc.w * fP.x; syn_dst[3u * FSPEC + o + 1u] = rc.w * fP.y;
}

// ---------------------------------------------------------------- pointwise products
// grid fields in: 0 u, 1 v, 2 zeta, 3 phi';  out: 0 eta u, 1 eta v, 2 phi' u, 3 phi' v, 4 KE.
// dispatch ceil(NG/256)
@group(0) @binding(5) var<storage, read> pw_grid : array<f32>;
@group(0) @binding(6) var<storage, read> pw_f : array<f32>;
@group(0) @binding(7) var<storage, read_write> pw_out : array<f32>;
@compute @workgroup_size(256)
fn pointwise(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= NG) { return; }
  let u = pw_grid[k];
  let v = pw_grid[NG + k];
  let eta = pw_grid[2u * NG + k] + pw_f[k];
  let ph = pw_grid[3u * NG + k];
  pw_out[k] = eta * u;
  pw_out[NG + k] = eta * v;
  pw_out[2u * NG + k] = ph * u;
  pw_out[3u * NG + k] = ph * v;
  pw_out[4u * NG + k] = 0.5 * (u * u + v * v);
}

// ---------------------------------------------------------------- forward Legendre + tendency + RK4
// dispatch ceil(NTRI/16) workgroups of 64 lanes (see JSPLIT); coefficient c = off(m)+k (l = m+k)
// is finished by lane q = 0 of its group, which owns c in all 3 fields.
// RK4 (classical), s_n = fw_sn, stage input s, stage output, A = work slot 0, B = slot 1, acc = slot 2:
//   STAGE 0: s = s_n;  B = s_n + dt/2 k1;  acc = k1
//   STAGE 1: s = B;    A = s_n + dt/2 k2;  acc += 2 k2
//   STAGE 2: s = A;    B = s_n + dt   k3;  acc += 2 k3
//   STAGE 3: s = B;    s_n = filt * (s_n + dt/6 (acc + k4))   (in place; the integrating-factor
//            filter is applied once per step after the full update, operator split, as in the CPU)
// Every thread touches only its own coefficient, so the in-place updates are race-free.
// KEEP: work[DBG + STAGE*7*SF + q*SF + 2c..] for q = divEta, curlEta, divPhi, keSpec, dzeta, ddelta, dphi.
@group(0) @binding(8) var<storage, read> fw_spec : array<f32>;
@group(0) @binding(9) var<storage, read_write> fw_sn : array<f32>;
@group(0) @binding(10) var<storage, read_write> fw_work : array<f32>;
@group(0) @binding(11) var<storage, read> fw_case : array<f32>;

fn stage_in(i: u32) -> vec2<f32> {
  if (STAGE == 0u) { return vec2<f32>(fw_sn[i], fw_sn[i + 1u]); }
  let o = select(SLOT, 0u, STAGE == 2u) + i;
  return vec2<f32>(fw_work[o], fw_work[o + 1u]);
}

fn rk4_update(i: u32, kv: vec2<f32>) {
  let n = vec2<f32>(fw_sn[i], fw_sn[i + 1u]);
  let a = 2u * SLOT + i;
  if (STAGE == 3u) {
    let o = consts[NLAT + i / 2u % NTRI].z * (n + (prm.dt / 6.0) * (vec2<f32>(fw_work[a], fw_work[a + 1u]) + kv));
    fw_sn[i] = o.x; fw_sn[i + 1u] = o.y;
    return;
  }
  let h = select(0.5 * prm.dt, prm.dt, STAGE == 2u);
  let o = n + h * kv;
  let so = select(SLOT, 0u, STAGE == 1u) + i;
  fw_work[so] = o.x; fw_work[so + 1u] = o.y;
  if (STAGE == 0u) {
    fw_work[a] = kv.x; fw_work[a + 1u] = kv.y;
  } else {
    fw_work[a] += 2.0 * kv.x; fw_work[a + 1u] += 2.0 * kv.y;
  }
}

// Latitude sum: even/odd (north/south) folding + split over JSPLIT lanes, reduced in workgroup memory.
//   Gaussian nodes are symmetric (mu_{NLAT-1-j} = -mu_j, same w, cos), and with l = m + k
//   Pbar(-mu) = s Pbar(mu), H(-mu) = -s H(mu), s = (-1)^(l+m) = (-1)^k. So
//   sum_j w P F_j = sum_{j < NLAT/2} w P_j (F_j + s F_jn),  sum_j w H F_j = sum_{j < NLAT/2} w H_j (F_j - s F_jn)
//   (jn = NLAT-1-j): half the table reads, and the hemispheric parts are combined before the
//   multiply-add (less f32 cancellation error in balanced flows). Lane q sums j = q, q+JSPLIT, ...
//   64 lanes = 16 coefficients x 4 latitude groups.
const JSPLIT: u32 = 4u;
const CPW: u32 = 64u / JSPLIT; // coefficients per workgroup
const NH: u32 = NLAT / 2u;
var<workgroup> red : array<array<vec2<f32>, 7>, 64>;

fn latent_add(dp: vec2<f32>, i: u32) -> vec2<f32> {
  if (LATENT) { return dp + vec2<f32>(fw_case[SRC + i], fw_case[SRC + i + 1u]); }
  return dp;
}

fn fl5(j: u32, m: u32, f: u32) -> vec2<f32> {
  let o = f * FSPEC + 2u * (j * NBINS + m);
  return vec2<f32>(fw_spec[o], fw_spec[o + 1u]);
}

@compute @workgroup_size(64)
fn fwd_tend(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let cl = lane % CPW;
  let q = lane / CPW;
  let c = wid.x * CPW + cl;
  let valid = c < NTRI;
  let cc = min(c, NTRI - 1u);
  let m = coef_m(cc);
  let off = spec_offset(m);
  let k = cc - off;
  let nl = TRUNC - m + 1u;
  let base = NLAT * off + k;
  let sg = select(1.0, -1.0, (k & 1u) == 1u);
  var a1p = vec2<f32>(0.0); var b1h = vec2<f32>(0.0); var b1p = vec2<f32>(0.0); var a1h = vec2<f32>(0.0);
  var a2p = vec2<f32>(0.0); var b2h = vec2<f32>(0.0); var kp = vec2<f32>(0.0);
  for (var j = q; j < NH; j += JSPLIT) {
    let jn = NLAT - 1u - j;
    let rc = consts[j];
    let ph = tab[base + j * nl];
    let pd = ph.x * rc.y;
    let hd = ph.y * rc.y;
    let A1 = fl5(j, m, 0u); let A1n = sg * fl5(jn, m, 0u);
    let B1 = fl5(j, m, 1u); let B1n = sg * fl5(jn, m, 1u);
    let A2 = fl5(j, m, 2u); let A2n = sg * fl5(jn, m, 2u);
    let B2 = fl5(j, m, 3u); let B2n = sg * fl5(jn, m, 3u);
    let K = fl5(j, m, 4u);  let Kn = sg * fl5(jn, m, 4u);
    a1p += pd * (A1 + A1n); b1h += hd * (B1 - B1n); b1p += pd * (B1 + B1n); a1h += hd * (A1 - A1n);
    a2p += pd * (A2 + A2n); b2h += hd * (B2 - B2n); kp += (ph.x * rc.x) * (K + Kn);
  }
  red[lane] = array<vec2<f32>, 7>(a1p, b1h, b1p, a1h, a2p, b2h, kp);
  workgroupBarrier();
  if (q != 0u || !valid) { return; }
  for (var r = 1u; r < JSPLIT; r++) {
    let o = red[lane + r * CPW];
    a1p += o[0]; b1h += o[1]; b1p += o[2]; a1h += o[3]; a2p += o[4]; b2h += o[5]; kp += o[6];
  }
  let mf = f32(m);
  let divEta = vec2<f32>(-mf * a1p.y - b1h.x, mf * a1p.x - b1h.y);
  let curlEta = vec2<f32>(-mf * b1p.y + a1h.x, mf * b1p.x + a1h.y);
  let divPhi = vec2<f32>(-mf * a2p.y - b2h.x, mf * a2p.x - b2h.y);
  let i = 2u * c;
  let dS = stage_in(SF + i);
  let pS = stage_in(2u * SF + i);
  let bern = kp + pS + vec2<f32>(fw_case[i], fw_case[i + 1u]);
  let dz = -divEta;
  let dd = curlEta - consts[NLAT + c].x * bern;
  let dp = latent_add(-fw_case[SF] * dS - divPhi, i);
  if (KEEP) {
    let b = DBG + STAGE * 7u * SF + i;
    fw_work[b] = divEta.x;           fw_work[b + 1u] = divEta.y;
    fw_work[b + SF] = curlEta.x;     fw_work[b + SF + 1u] = curlEta.y;
    fw_work[b + 2u * SF] = divPhi.x; fw_work[b + 2u * SF + 1u] = divPhi.y;
    fw_work[b + 3u * SF] = kp.x;     fw_work[b + 3u * SF + 1u] = kp.y;
    fw_work[b + 4u * SF] = dz.x;     fw_work[b + 4u * SF + 1u] = dz.y;
    fw_work[b + 5u * SF] = dd.x;     fw_work[b + 5u * SF + 1u] = dd.y;
    fw_work[b + 6u * SF] = dp.x;     fw_work[b + 6u * SF + 1u] = dp.y;
  }
  rk4_update(i, dz);
  rk4_update(SF + i, dd);
  rk4_update(2u * SF + i, dp);
}

// ---------------------------------------------------------------- initialization from the grid IC
// ic_pw: bufs[0] blocks (0 h free surface m, 1 u, 2 v, 4 h_s m, 5 f 1/s) ->
//   FFT input fields 0 u, 1 v, 2 Phi = g (h - h_s), 3 Phi_s = g h_s;  f copied to the f grid buffer.
// dispatch ceil(NG/256)
@group(0) @binding(12) var<storage, read> ic_bufs : array<f32>;
@group(0) @binding(13) var<storage, read_write> ic_out : array<f32>;
@group(0) @binding(14) var<storage, read_write> ic_f : array<f32>;
@compute @workgroup_size(256)
fn ic_pw(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= NG) { return; }
  let h = ic_bufs[k];
  let hs = ic_bufs[4u * NG + k];
  ic_out[k] = ic_bufs[NG + k];
  ic_out[NG + k] = ic_bufs[2u * NG + k];
  ic_out[2u * NG + k] = prm.g * (h - hs);
  ic_out[3u * NG + k] = prm.g * hs;
  ic_f[k] = ic_bufs[5u * NG + k];
}

// ic_leg: (zeta, delta) = (curl, div)(u, v); Phi, Phi_s analysed; PhiBar = Phi_00 (area mean),
// Phi' = Phi with the (0,0) coefficient zeroed (swe-sphere-cpu.js fromGrid).
// dispatch ceil(NTRI/64), one thread per coefficient
@group(0) @binding(15) var<storage, read_write> in_state : array<f32>;
@group(0) @binding(16) var<storage, read_write> in_case : array<f32>;
@compute @workgroup_size(64)
fn ic_leg(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let m = coef_m(gid.x);
  let off = spec_offset(m);
  let k = gid.x - off;
  let nl = TRUNC - m + 1u;
  let base = NLAT * off + k;
  var ap = vec2<f32>(0.0); var bp = vec2<f32>(0.0); var ah = vec2<f32>(0.0); var bh = vec2<f32>(0.0);
  var fp = vec2<f32>(0.0); var sp = vec2<f32>(0.0);
  for (var j = 0u; j < NLAT; j++) {
    let rc = consts[j];
    let ph = tab[base + j * nl];
    let o = 2u * (j * NBINS + m);
    let A = vec2<f32>(fw_spec[o], fw_spec[o + 1u]);
    let B = vec2<f32>(fw_spec[FSPEC + o], fw_spec[FSPEC + o + 1u]);
    let F = vec2<f32>(fw_spec[2u * FSPEC + o], fw_spec[2u * FSPEC + o + 1u]);
    let S = vec2<f32>(fw_spec[3u * FSPEC + o], fw_spec[3u * FSPEC + o + 1u]);
    ap += (ph.x * rc.y) * A; bp += (ph.x * rc.y) * B; ah += (ph.y * rc.y) * A; bh += (ph.y * rc.y) * B;
    fp += (ph.x * rc.x) * F; sp += (ph.x * rc.x) * S;
  }
  let mf = f32(m);
  let i = 2u * (off + k);
  in_state[i] = -mf * bp.y + ah.x;            in_state[i + 1u] = mf * bp.x + ah.y;            // zeta = curl
  in_state[SF + i] = -mf * ap.y - bh.x;       in_state[SF + i + 1u] = mf * ap.x - bh.y;       // delta = div
  if (m == 0u && k == 0u) {
    in_case[SF] = fp.x;   // PhiBar
    fp = vec2<f32>(0.0);
  }
  in_state[2u * SF + i] = fp.x;               in_state[2u * SF + i + 1u] = fp.y;
  in_case[i] = sp.x;                          in_case[i + 1u] = sp.y;
}

// ---------------------------------------------------------------- output to the shared state buffer
// grid (u, v, zeta, phi') + Phi_s grid -> bufs[0] blocks 0 h = (PhiBar + phi' + Phi_s)/g (m),
// 1 u, 2 v, 3 zeta. Blocks 4, 5 (h_s, f inputs) are left untouched. dispatch ceil(NG/256)
@group(0) @binding(17) var<storage, read> wo_phisg : array<f32>;
@group(0) @binding(18) var<storage, read_write> wo_bufs : array<f32>;
@compute @workgroup_size(256)
fn write_out(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= NG) { return; }
  wo_bufs[k] = (fw_case[SF] + pw_grid[3u * NG + k] + wo_phisg[k]) / prm.g;
  wo_bufs[NG + k] = pw_grid[k];
  wo_bufs[2u * NG + k] = pw_grid[NG + k];
  wo_bufs[3u * NG + k] = pw_grid[2u * NG + k];
}

// ---------------------------------------------------------------- latent-heating source (T8d)
// src_pw: tracer precipitation rate P (grid, slider time unit) -> FFT input field 0 = prm.src * P.
// dispatch ceil(NG/256). Writes ic_out (= gridP scratch, overwritten by the next pointwise pass).
@group(0) @binding(19) var<storage, read> sp_precip : array<f32>;
@compute @workgroup_size(256)
fn src_pw(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= NG) { return; }
  ic_out[k] = prm.src * sp_precip[k];
}

// src_leg: scalar analysis of FFT field 0 -> case buffer [SRC + 2c], (0,0) coefficient dropped.
// dispatch ceil(NTRI/64), one thread per coefficient (same sum as ic_leg's Phi analysis).
@compute @workgroup_size(64)
fn src_leg(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let m = coef_m(gid.x);
  let off = spec_offset(m);
  let k = gid.x - off;
  let nl = TRUNC - m + 1u;
  let base = NLAT * off + k;
  var fp = vec2<f32>(0.0);
  for (var j = 0u; j < NLAT; j++) {
    let o = 2u * (j * NBINS + m);
    fp += (tab[base + j * nl].x * consts[j].x) * vec2<f32>(fw_spec[o], fw_spec[o + 1u]);
  }
  if (gid.x == 0u) { fp = vec2<f32>(0.0); }
  let i = SRC + 2u * gid.x;
  in_case[i] = fp.x; in_case[i + 1u] = fp.y;
}
`,ur=`// Batched real FFT, one workgroup per row. Shared-memory radix-2 Cooley-Tukey (DIT).
// Pipeline-overridable constants: N (row length, pow2, 64..512), LOGN.
// Bindings: 0 = input (read), 1 = output (read_write), 2 = twiddles (read).
//   twiddle[j] = (cos(2*pi*j/N), sin(2*pi*j/N)) for j in 0..N/2-1  (sign applied in shader)
// Layouts: see fft.js header.

override N: u32 = 256u;
override LOGN: u32 = 8u;
override WG: u32 = 256u; // threads per row (createFFT option wg; same arithmetic for any WG)
const MAXN: u32 = 512u;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> tw: array<vec2<f32>>;

var<workgroup> xr: array<f32, MAXN>;
var<workgroup> xi: array<f32, MAXN>;

// In-place FFT on shared arrays; input must already be in bit-reversed order.
// sgn = -1 forward, +1 inverse (unnormalized).
fn butterflies(tid: u32, sgn: f32) {
  workgroupBarrier();
  for (var s: u32 = 1u; s <= LOGN; s++) {
    let len = 1u << s;
    let half = len >> 1u;
    let stride = N / len;
    for (var b: u32 = tid; b < N / 2u; b += WG) {
      let j = b & (half - 1u);
      let i0 = ((b / half) * len) + j;
      let i1 = i0 + half;
      let t = tw[j * stride];
      let wr = t.x;
      let wi = sgn * t.y;
      let tr = xr[i1] * wr - xi[i1] * wi;
      let ti = xr[i1] * wi + xi[i1] * wr;
      let ar = xr[i0];
      let ai = xi[i0];
      xr[i1] = ar - tr; xi[i1] = ai - ti;
      xr[i0] = ar + tr; xi[i0] = ai + ti;
    }
    workgroupBarrier();
  }
}

fn brev(i: u32) -> u32 {
  return reverseBits(i) >> (32u - LOGN);
}

// forward: src = real [batch*N], dst = interleaved complex [batch*(N/2+1)*2]
@compute @workgroup_size(WG)
fn forward_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let row = wid.x;
  for (var i: u32 = tid; i < N; i += WG) {
    xr[brev(i)] = src[row * N + i];
    xi[brev(i)] = 0.0;
  }
  butterflies(tid, -1.0);
  let M = N / 2u + 1u;
  for (var k: u32 = tid; k < M; k += WG) {
    dst[(row * M + k) * 2u] = xr[k];
    dst[(row * M + k) * 2u + 1u] = xi[k];
  }
}

// inverse: src = interleaved complex [batch*(N/2+1)*2], dst = real [batch*N], scaled by 1/N
@compute @workgroup_size(WG)
fn inverse_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let row = wid.x;
  let M = N / 2u + 1u;
  // Rebuild full Hermitian spectrum: X[N-k] = conj(X[k]); Im of bins 0, N/2 ignored.
  for (var k: u32 = tid; k < M; k += WG) {
    let re = src[(row * M + k) * 2u];
    var im = src[(row * M + k) * 2u + 1u];
    if (k == 0u || k == N / 2u) { im = 0.0; }
    xr[brev(k)] = re;
    xi[brev(k)] = im;
    if (k > 0u && k < N / 2u) {
      xr[brev(N - k)] = re;
      xi[brev(N - k)] = -im;
    }
  }
  butterflies(tid, 1.0);
  let inv = 1.0 / f32(N);
  for (var i: u32 = tid; i < N; i += WG) {
    dst[row * N + i] = xr[i] * inv;
  }
}
`;function cr(e,{n:t,batch:n,wg:o=256}){if(t<64||t>512||t&t-1)throw new Error("createFFT: n must be a power of two in [64, 512]");const s=Math.log2(t),i=t/2+1,a=new Float32Array(t);for(let r=0;r<t/2;r++)a[2*r]=Math.cos(2*Math.PI*r/t),a[2*r+1]=Math.sin(2*Math.PI*r/t);const l=e.createBuffer({size:a.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(l,0,a);const f=e.createShaderModule({code:ur}),c=r=>e.createComputePipeline({layout:"auto",compute:{module:f,entryPoint:r,constants:{N:t,LOGN:s,WG:o}}}),d=c("forward_main"),p=c("inverse_main");function y(r,u,w,A){const P=e.createBindGroup({layout:r.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:w}},{binding:1,resource:{buffer:A}},{binding:2,resource:{buffer:l}}]}),k=u.beginComputePass();k.setPipeline(r),k.setBindGroup(0,P),k.dispatchWorkgroups(n),k.end()}function g(r,u,w,A=n){if(A>n)throw new Error("fft.record: rows > batch");const P=r==="forward"?d:p,k=e.createBindGroup({layout:P.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:w}},{binding:2,resource:{buffer:l}}]});return L=>{L.setPipeline(P),L.setBindGroup(0,k),L.dispatchWorkgroups(A)}}return{n:t,batch:n,specFloats:n*i*2,realFloats:n*t,forward:(r,u,w)=>y(d,r,u,w),inverse:(r,u,w)=>y(p,r,u,w),record:g,destroy(){l.destroy()}}}function wn(e,t,n=!1){const o=e.length;if(o&o-1)throw new Error("fft: n must be a power of two");const s=Float64Array.from(e),i=Float64Array.from(t);for(let l=1,f=0;l<o;l++){let c=o>>1;for(;f&c;c>>=1)f^=c;f^=c,l<f&&([s[l],s[f]]=[s[f],s[l]],[i[l],i[f]]=[i[f],i[l]])}const a=n?1:-1;for(let l=2;l<=o;l<<=1){const f=l>>1;for(let c=0;c<o;c+=l)for(let d=0;d<f;d++){const p=a*2*Math.PI*d/l,y=Math.cos(p),g=Math.sin(p),r=c+d,u=r+f,w=s[u]*y-i[u]*g,A=s[u]*g+i[u]*y;s[u]=s[r]-w,i[u]=i[r]-A,s[r]+=w,i[r]+=A}}if(n)for(let l=0;l<o;l++)s[l]/=o,i[l]/=o;return{re:s,im:i}}function dr(e){const t=e.length,n=t/2+1,{re:o,im:s}=wn(e,new Float64Array(t)),i=new Float64Array(2*n);for(let a=0;a<n;a++)i[2*a]=o[a],i[2*a+1]=s[a];return i}function fr(e,t){const n=new Float64Array(t),o=new Float64Array(t);for(let s=0;s<=t/2;s++)n[s]=e[2*s],o[s]=s===0||s===t/2?0:e[2*s+1],s>0&&s<t/2&&(n[t-s]=n[s],o[t-s]=-o[s]);return wn(n,o,!0).re}function vn({T:e,nlat:t,nlon:n}){if(!Number.isInteger(e)||e<1)throw new Error("SHT: T must be a positive integer");if(n<2||n&n-1)throw new Error(`SHT: nlon=${n} must be a power of two`);if(n<3*e+1)throw new Error(`SHT: nlon=${n} < 3T+1=${3*e+1} (aliasing)`);if(t<(3*e+1)/2)throw new Error(`SHT: nlat=${t} < (3T+1)/2=${(3*e+1)/2} (aliasing)`)}function pr({T:e,nlat:t,nlon:n,a:o=1,f32Tables:s=!1}){vn({T:e,nlat:t,nlon:n});const i=yn(e,t,{f32:s}),a=i.ntri,l=(e+1)*t,f=n/2+1,c=i.mu,d=Float64Array.from(c,m=>Math.sqrt(1-m*m)),p=Float64Array.from(c,Math.asin),y=Float64Array.from({length:n},(m,T)=>2*Math.PI*T/n),g=new Float64Array(a),r=new Float64Array(a);for(let m=0;m<=e;m++)for(let T=m;T<=e;T++){const F=ie(e,m)+T-m;g[F]=-T*(T+1)/(o*o),r[F]=T===0?0:1/g[F]}function u(m){const T=new Float64Array(2*l);for(let F=0;F<t;F++){const C=dr(m.subarray(F*n,(F+1)*n));for(let N=0;N<=e;N++)T[2*(N*t+F)]=C[2*N]/n,T[2*(N*t+F)+1]=C[2*N+1]/n}return T}function w(m,T=new Float64Array(t*n)){const F=new Float64Array(2*f);for(let C=0;C<t;C++){F.fill(0);for(let N=0;N<=e;N++)F[2*N]=m[2*(N*t+C)]*n,F[2*N+1]=m[2*(N*t+C)+1]*n;T.set(fr(F,n),C*n)}return T}const A=m=>ir(i,u(m)),P=m=>w(Le(i,m));function k(m,T){const F=Le(i,T),C=Le(i,m),N=Le(i,m,void 0,"H"),D=Le(i,T,void 0,"H"),S=new Float64Array(2*l),R=new Float64Array(2*l);for(let j=0;j<=e;j++)for(let _=0;_<t;_++){const v=2*(j*t+_),H=1/(o*d[_]);S[v]=H*(-j*F[v+1]-N[v]),S[v+1]=H*(j*F[v]-N[v+1]),R[v]=H*(-j*C[v+1]+D[v]),R[v+1]=H*(j*C[v]+D[v+1])}return{u:w(S),v:w(R)}}const L=(m,T)=>{const F=new Float64Array(m.length);for(let C=0;C<a;C++)F[2*C]=m[2*C]*T[C],F[2*C+1]=m[2*C+1]*T[C];return F},M=m=>L(m,g),z=m=>L(m,r),E=(m,T)=>({zeta:M(m),delta:M(T)});function x(m,T){const F=new Float64Array(m.length),C=new Float64Array(T.length);for(let j=0;j<t;j++)for(let _=0;_<n;_++)F[j*n+_]=m[j*n+_]*d[j],C[j*n+_]=T[j*n+_]*d[j];const N=u(F),D=u(C),S=(j,_)=>{const v=new Float64Array(2*a);for(let H=0;H<=e;H++){const V=e-H+1,G=t*ie(e,H),$=ie(e,H);for(let U=0;U<V;U++){let ne=0,re=0;for(let Y=0;Y<t;Y++){const I=i.w[Y]/(1-c[Y]*c[Y])/o,oe=i.P[G+Y*V+U],le=i.H[G+Y*V+U],ee=2*(H*t+Y);ne+=I*(-H*j[ee+1]*oe-_[ee]*le),re+=I*(H*j[ee]*oe-_[ee+1]*le)}v[2*($+U)]=ne,v[2*($+U)+1]=re}}return v},R=N.map(j=>-j);return{div:S(N,D),curl:S(D,R)}}return{T:e,nlat:t,nlon:n,a:o,ntri:a,specFloats:2*a,gridSize:t*n,legendre:i,mu:c,phi:p,cosphi:d,lon:y,lapEig:g,invLapEig:r,analysis:A,synthesis:P,synthesisUV:k,laplacian:M,invLaplacian:z,vortDiv:E,analysisDivCurl:x}}const yt={a:6371220,Omega:7292e-8,g:9.80616},mr={filter:{K:1/(3*3600),p:4}};function gr(e,t){const{bufs:n,nx:o,ny:s}=t,i=o,a=s,l=t.T??Math.floor((i-1)/3);if(vn({T:l,nlat:a,nlon:i}),a%2)throw new Error("spectral-swe: nlat must be even (north/south folding in swe-sphere.wgsl)");const f=t.dt,c=t.a??yt.a,d=t.g??yt.g,p=t.filter===void 0?mr.filter:t.filter,y=yn(l,a),g=qt(l),r=2*g,u=a*i,w=i/2+1,A=a*w*2,P=Math.ceil(3*r/64)*64,k=cr(e,{n:i,batch:5*a,wg:Math.min(256,Math.max(64,i/2))}),L=[],M=(h,B,O)=>{const W=e.createBuffer({label:"sswe-"+h,size:Math.max(16,B*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});return O&&e.queue.writeBuffer(W,0,O),L.push(W),W},z=new Float32Array(2*y.P.length);for(let h=0;h<y.P.length;h++)z[2*h]=y.P[h],z[2*h+1]=y.H[h];const E=new Float32Array(4*(a+g)),x=Float64Array.from(y.mu,h=>Math.sqrt(1-h*h));for(let h=0;h<a;h++){const B=y.w[h],O=x[h];E.set([B/i,B/(c*O*i),i/(c*O),i],4*h)}for(let h=0;h<=l;h++)for(let B=h;B<=l;B++){const O=ie(l,h)+B-h,W=-B*(B+1)/(c*c),X=p?Math.exp(-f*p.K*Math.pow(B*(B+1)/(l*(l+1)),p.p)):1;E.set([W,B===0?0:1/W,X,h],4*(a+O))}const m={tab:M("tab",z.length,z),consts:M("consts",E.length,E),state:M("state",3*r),work:M("work",3*P+4*7*r),cas:M("case",2*r+4),phisGrid:M("phisGrid",u),fgrid:M("fgrid",u),specIn:M("specIn",4*A),gridG:M("gridG",4*u),gridP:M("gridP",5*u),specOut:M("specOut",5*A)},T={A:0,B:P,acc:2*P,dbg:3*P},F=e.createBuffer({label:"sswe-prm",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(F,0,new Float32Array([f,d,0,0])),L.push(F);const C=t.precip??M("precip-dummy",u),N=t.precipRateScale??1;let D=0;const S=e.createShaderModule({label:"swe-sphere",code:`const TRUNC: u32 = ${l}u;
const NLAT: u32 = ${a}u;
const NLON: u32 = ${i}u;
const SLOT: u32 = ${P}u;
`+lr}),R=(h,B)=>e.createComputePipeline({label:h,layout:"auto",compute:{module:S,entryPoint:h,constants:B}}),j=(h,B)=>e.createBindGroup({layout:h.getBindGroupLayout(0),entries:Object.entries(B).map(([O,W])=>({binding:+O,resource:W instanceof GPUBuffer?{buffer:W}:W}))}),_=(h,B,O,W=1)=>{const X=j(h,B);return Fe=>{Fe.setPipeline(h),Fe.setBindGroup(0,X),Fe.dispatchWorkgroups(O,W)}},v=[Math.ceil(g/64)],H=Math.ceil(u/256),V=h=>({buffer:m.work,offset:h*4,size:3*r*4}),G=R("inv_leg"),$=R("pointwise"),U=R("ic_pw"),ne=R("ic_leg"),re=R("write_out"),Y=h=>_(G,{0:m.tab,1:m.consts,3:h,4:m.specIn},Math.ceil(a/64),l+1),I={invS:Y(m.state),invA:Y(V(T.A)),invB:Y(V(T.B)),fftI:k.record("inverse",m.specIn,m.gridG,4*a),pw:_($,{5:m.gridG,6:m.fgrid,7:m.gridP},H),fftF:k.record("forward",m.gridP,m.specOut,5*a),out:_(re,{2:F,5:m.gridG,11:m.cas,17:m.phisGrid,18:n[0]},H),icPw:_(U,{2:F,12:n[0],13:m.gridP,14:m.fgrid},H),icFft:k.record("forward",m.gridP,m.specOut,4*a),icLeg:_(ne,{0:m.tab,1:m.consts,8:m.specOut,15:m.state,16:m.cas},...v),srcPw:_(R("src_pw"),{2:F,19:C,13:m.gridP},H),srcFft:k.record("forward",m.gridP,m.specOut,a),srcLeg:_(R("src_leg"),{0:m.tab,1:m.consts,8:m.specOut,16:m.cas},...v)},oe=[I.srcPw,I.srcFft,I.srcLeg],le=(h,B=!1)=>[0,1,2,3].map(O=>_(R("fwd_tend",{STAGE:O,KEEP:h?1:0,LATENT:B?1:0}),{0:m.tab,1:m.consts,2:F,8:m.specOut,9:m.state,10:m.work,11:m.cas},Math.ceil(g/16))),ee=le(!1),tt=[[ee,null],[null,null]],Se=(h,B)=>{var O,W;return(O=tt[+h])[W=+B]??(O[W]=le(h,B))},Ee=h=>[I.pw,I.fftF,h[0],I.invB,I.fftI,I.pw,I.fftF,h[1],I.invA,I.fftI,I.pw,I.fftF,h[2],I.invB,I.fftI,I.pw,I.fftF,h[3],I.invS,I.fftI],je=Ee(ee);let Oe=null;const ue=()=>D!==0,ze=()=>ue()?Oe??(Oe=[...oe,...Ee(Se(!1,!0))]):je;function te(h,B,O){const W=h.beginComputePass({label:O});for(const X of B)X(W);W.end()}function b(){const h=e.createCommandEncoder({label:"sswe-init"});te(h,[I.icPw,I.icFft,I.icLeg],"sswe-analyse-ic"),h.clearBuffer(m.work,T.A*4,3*r*4),h.copyBufferToBuffer(m.cas,0,m.work,(T.A+2*r)*4,r*4),te(h,[I.invA,I.fftI],"sswe-synth-phis"),h.copyBufferToBuffer(m.gridG,3*u*4,m.phisGrid,0,u*4),te(h,[I.invS,I.fftI,I.out],"sswe-synth-ic"),e.queue.submit([h.finish()])}b();const q={T:l,nlat:a,nlon:i,a:c,g:d,dt:f,ntri:g,SF:r,NG:u,SLOT:P,offs:T,buffers:m,dispatches:{...I,fwd:ee},loadCase({PhiBar:h,phisSpec:B,phisGrid:O,fGrid:W}){const X=new Float32Array(r+4);X.set(B),X[r]=h,e.queue.writeBuffer(m.cas,0,X),e.queue.writeBuffer(m.phisGrid,0,Float32Array.from(O)),e.queue.writeBuffer(m.fgrid,0,Float32Array.from(W))},loadState({zeta:h,delta:B,phi:O}){const W=new Float32Array(3*r);W.set(h,0),W.set(B,r),W.set(O,2*r),e.queue.writeBuffer(m.state,0,W);const X=e.createCommandEncoder();te(X,[I.invS,I.fftI],"sswe-load"),e.queue.submit([X.finish()])},encodeStage0(h,B=!0){const O=Se(B,ue());te(h,[...ue()?oe:[],I.pw,I.fftF,O[0]],"sswe-stage0")},encodeStep(h,B=!0){te(h,[...ue()?oe:[],...Ee(Se(B,ue()))],"sswe-step")},encodeOutput(h){te(h,[I.out],"sswe-out")}};return{tick(h,B=1){const O=h.beginComputePass({label:"spectral-swe"}),W=ze();for(let X=0;X<B;X++)for(const Fe of W)Fe(O);I.out(O),O.end()},get readBuf(){return 0},setLambda(h){D=h,e.queue.writeBuffer(F,8,new Float32Array([d*h*N]))},get lambda(){return D},refreshCoriolis(){const h=e.createCommandEncoder({label:"sswe-refresh-f"});te(h,[I.icPw],"sswe-refresh-f"),e.queue.submit([h.finish()])},setCur(h){h===0&&b()},destroy(){for(const h of L)h.destroy();k.destroy()},get dispatchesPerStep(){return ze().length},dispatchesPerTick(h=1){return h*this.dispatchesPerStep+1},T:l,dt:f,debug:q}}function zt(e,{zeta:t,u:n,v:o,f:s,meanDepth:i,hs:a=null,g:l=9.80616}){const f=e.gridSize,c=e.specFloats;if(!t){if(!n||!o)throw new Error("balancedHeight: need zeta (spectral) or grid u, v");t=e.analysisDivCurl(n,o).curl}const d=e.invLaplacian(t),p=e.synthesisUV(d,new Float64Array(c)),y=e.synthesis(t),g=new Float64Array(f),r=new Float64Array(f),u=new Float64Array(f);for(let E=0;E<f;E++){const x=y[E]+s[E];g[E]=x*p.u[E],r[E]=x*p.v[E],u[E]=.5*(p.u[E]*p.u[E]+p.v[E]*p.v[E])}const w=e.invLaplacian(e.analysisDivCurl(g,r).curl),A=e.analysis(u),P=a?e.analysis(Float64Array.from(a,E=>l*E)):new Float64Array(c),k=new Float64Array(c);for(let E=0;E<c;E++)k[E]=w[E]-A[E]-P[E];k[0]=0,k[1]=0;const L=e.synthesis(k),M=a?e.synthesis(P):null,z=new Float64Array(f);for(let E=0;E<f;E++)z[E]=i+(L[E]+(M?M[E]:0))/l;return{h:z,u:p.u,v:p.v,zeta:t,psi:d}}const hr=86400,be={a:6371220,Omega:7292e-8,g:9.80616},wt=[{id:"ws2",label:"WS2: steady zonal flow"},{id:"ws2-tilt",label:"WS2: steady flow, tilted 45°"},{id:"ws5",label:"WS5: flow over a mountain"},{id:"bump",label:"height bump, resting sphere"},{id:"rh4",label:"Rossby-Haurwitz wave R=4"},{id:"kelvin",label:"equatorial bump (Kelvin wave)"},{id:"galewsky",label:"Galewsky jet (barotropic instability)"},{id:"galewsky-sym",label:"Galewsky jets, both hemispheres"}],we={H0:5960,amp:300,lon:Math.PI,lat:Math.PI/6,radiusPerSigma:2},vt={bump:we.H0,kelvin:500},br={R:4,K:7848e-9,H0:8e3},Ue={ampFrac:.1,lon:Math.PI,lat:0};function yr(e,{a:t,g:n,Omega:o}=be){return Math.sqrt(Math.sqrt(n*e)/(2*o/t))}const We={umax:80,phi0:Math.PI/7,phi1:Math.PI/2-Math.PI/7,H0:1e4,hhat:120,phi2:Math.PI/4,alpha:1/3,beta:1/15,lonc:Math.PI};function wr(e,t=!1){const{umax:n,phi0:o,phi1:s}=We,i=t?Math.abs(e):e;if(i<=o||i>=s)return 0;const a=Math.exp(-4/((s-o)*(s-o)));return n/a*Math.exp(1/((i-o)*(i-s)))}const rt=new Map;function vr(e,t,n){const o=`${e},${t},${n}`;return rt.has(o)||rt.set(o,pr({T:e,nlat:t,nlon:n,a:be.a})),rt.get(o)}const _r=new Set(["rh4","galewsky","galewsky-sym"]);function xr(e,{nlat:t,nlon:n,T:o=Math.floor((n-1)/3),sigma:s=.1,omegaScale:i=1,depth:a,bumpDepth:l,hhat:f,ampFrac:c}){const{a:d,g:p}=be,y=be.Omega*i,{mu:g,w:r}=He(t),u=t*n,w=new Float64Array(u),A=new Float64Array(u),P=new Float64Array(u),k=new Float64Array(u),L=new Float64Array(u);if(!wt.some(S=>S.id===e))throw new Error(`makeSphereIC: unknown case '${e}'`);const M=a??l??vt[e];if(_r.has(e))return at(Pr(e,{T:o,nlat:t,nlon:n,omegaScale:i,mu:g,hhat:f}),r,t,n);if(e==="kelvin"){const S=yr(M)/d,R=(c??Ue.ampFrac)*M;for(let j=0;j<t;j++){const _=Math.asin(g[j]);for(let v=0;v<n;v++){const H=j*n+v,V=2*Math.PI*v/n,G=Math.sin(_)*Math.sin(Ue.lat)+Math.cos(_)*Math.cos(Ue.lat)*Math.cos(V-Ue.lon),$=Math.acos(Math.max(-1,Math.min(1,G)));w[H]=M+R*Math.exp(-($/S)*($/S)),L[H]=2*y*Math.sin(_)}}return at({h:w,u:A,v:P,hs:k,f:L},r,t,n)}const z=e==="ws5",E=e==="bump",x=e==="ws2-tilt"?Math.PI/4:0,m=z?20:2*Math.PI*d/(12*hr),T=z?p*5960:29400,F=Math.PI/9,C=3*Math.PI/2,N=Math.PI/6,D=we.radiusPerSigma*s;for(let S=0;S<t;S++){const R=Math.asin(g[S]);for(let j=0;j<n;j++){const _=S*n+j,v=2*Math.PI*j/n;if(E){const V=Math.sin(R)*Math.sin(we.lat)+Math.cos(R)*Math.cos(we.lat)*Math.cos(v-we.lon),G=Math.acos(Math.max(-1,Math.min(1,V)));w[_]=M+we.amp*Math.exp(-(G/D)*(G/D)),L[_]=2*y*Math.sin(R);continue}A[_]=m*(Math.cos(x)*Math.cos(R)+Math.sin(x)*Math.cos(v)*Math.sin(R)),P[_]=-m*Math.sin(x)*Math.sin(v);const H=-Math.cos(v)*Math.cos(R)*Math.sin(x)+Math.sin(R)*Math.cos(x);if(w[_]=(T-(d*y*m+m*m/2)*H*H)/p,L[_]=2*y*H,z){const V=Math.min(F,Math.sqrt((v-C)**2+(R-N)**2));k[_]=2e3*(1-V/F)}}}return at({h:w,u:A,v:P,hs:k,f:L},r,t,n)}function at(e,t,n,o){const{h:s,u:i,v:a,hs:l,f}=e,c=n*o;let d=0;for(let y=0;y<n;y++)for(let g=0;g<o;g++)d+=t[y]*s[y*o+g]/o;const p=new Float32Array(6*c);return p.set(s,0),p.set(i,c),p.set(a,2*c),p.set(l,4*c),p.set(f,5*c),{data:p,meanDepth:d,grid:e}}function Pr(e,{T:t,nlat:n,nlon:o,omegaScale:s,mu:i,hhat:a=We.hhat}){const{a:l,g:f}=be,c=be.Omega*s,d=vr(t,n,o),p=n*o,y=new Float64Array(p);for(let r=0;r<n;r++)y.fill(2*c*i[r],r*o,(r+1)*o);let g;if(e==="rh4"){const{R:r,K:u,H0:w}=br,A=new Float64Array(p);for(let P=0;P<n;P++){const k=Math.sqrt(1-i[P]*i[P]);for(let L=0;L<o;L++)A[P*o+L]=l*l*u*Math.pow(k,r)*i[P]*Math.cos(r*2*Math.PI*L/o)}g=zt(d,{zeta:d.laplacian(d.analysis(A)),f:y,meanDepth:w,g:f})}else{const r=e==="galewsky-sym",u=new Float64Array(p);for(let L=0;L<n;L++)u.fill(wr(Math.asin(i[L]),r),L*o,(L+1)*o);g=zt(d,{u,v:new Float64Array(p),f:y,meanDepth:We.H0,g:f});const{phi2:w,alpha:A,beta:P,lonc:k}=We;for(let L=0;L<n;L++){const M=Math.asin(i[L]);for(let z=0;z<o;z++){let E=2*Math.PI*z/o-k;E-=2*Math.PI*Math.round(E/(2*Math.PI));const x=Math.exp(-((E/A)**2));let m=Math.exp(-(((w-M)/P)**2));r&&(m+=Math.exp(-(((-w-M)/P)**2))),g.h[L*o+z]+=a*Math.cos(M)*x*m}}}return{h:g.h,u:g.u,v:g.v,hs:new Float64Array(p),f:y}}function kr(e,{nlat:t,nlon:n,omegaScale:o=1}){const s=be.Omega*o,{mu:i}=He(t),a=e==="ws2-tilt"?Math.PI/4:0,l=new Float32Array(t*n);for(let f=0;f<t;f++){const c=Math.asin(i[f]);for(let d=0;d<n;d++){const p=2*Math.PI*d/n,y=e==="bump"?Math.sin(c):-Math.cos(p)*Math.cos(c)*Math.sin(a)+Math.sin(c)*Math.cos(a);l[f*n+d]=2*s*y}}return l}const it=42,ae=64,ye=128,st=600,Sr=86400,Er=3600,jr={bump:25,ws2:5,"ws2-tilt":5,ws5:5,rh4:{0:5,1:2,default:5},kelvin:{0:150,1:40,default:150},galewsky:{0:5,1:2,default:5},"galewsky-sym":{0:5,1:2,default:5}},Ut=(e,t)=>{const n=jr[e]??5;return typeof n=="number"?n:n[t]??n.default},ce="speed-slider",Fr=[{id:"default",label:"default",description:"Page start state: height bump at 30N on a resting rotating sphere, moisture on.",restoreDefaults:!0,testCase:"bump",omega:1,depth:5960,sigma:.1,values:{[ce]:2,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:0,moisture:!0,view:"globe",camera:{lon:0,lat:20,distance:3.2}},{id:"rossby-wave",label:"Rossby wave (Rossby-Haurwitz R=4)",description:"Four highs and four lows drift WEST at ~22 deg/day (theory 24 for a rigid lid; the free surface slows it ~7%): a full lap in ~16 days. The pattern itself is a steady wave, not advected by the wind.",testCase:"rh4",omega:1,values:{[ce]:4},display:0,moisture:!1,view:"globe",camera:{lon:180,lat:50,distance:3.2}},{id:"kelvin-wave",label:"Kelvin wave (equator, 500 m)",description:"Map view of the equator. A 50 m equatorial bump splits: a ~20 m Kelvin crest runs EAST along the equator at about sqrt(gH) = 70 m/s (+6%; one lap in ~6.3 days, it wraps the map edge), slower Rossby waves (two off-equator lobes) drift west at ~1/3 of that. Switch the view to globe to see it face-on.",testCase:"kelvin",omega:1,depth:500,values:{[ce]:2},display:0,gain:150,moisture:!1,view:"map",camera:{lon:180,lat:0,distance:3.2}},{id:"adjustment-small",label:"adjustment: small bump (radiates away)",description:'Bump much smaller than the deformation radius (r0 640 km vs L_R 3300 km): it collapses into gravity waves and almost nothing (~1%) stays. Compare with "adjustment: large bump".',testCase:"bump",omega:1,depth:5960,sigma:.05,values:{[ce]:1},display:0,gain:25,moisture:!1,view:"globe",camera:{lon:180,lat:30,distance:3.2}},{id:"adjustment-large",label:"adjustment: large bump (stays, geostrophic)",description:"Bump much larger than the deformation radius (r0 2550 km vs L_R 960 km at 500 m depth): a weak ring of gravity waves leaves, ~55% of the bump stays as a balanced anticyclone that slowly drifts west. Set Omega to 0 to see it all radiate away.",testCase:"bump",omega:1,depth:500,sigma:.2,values:{[ce]:2},display:0,gain:15,moisture:!1,view:"globe",camera:{lon:160,lat:30,distance:3.2}},{id:"jet-instability",label:"jet instability (Galewsky)",description:"An 80 m/s jet at 45N with a small bump on it: the wave grows and rolls up into a chain of vortices by day 4-6 (vorticity). T42 resolves the roll-up only coarsely.",testCase:"galewsky",omega:1,values:{[ce]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:55,distance:3}},{id:"jets-both",label:"jet instability, both hemispheres",description:"The Galewsky jet mirrored into the south: two jets roll up as mirror images (vorticity has opposite sign in the south).",testCase:"galewsky-sym",omega:1,values:{[ce]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:0,distance:3.2}},{id:"mountain",label:"flow over a mountain (WS5)",description:"A 20 m/s westerly hits a 2 km mountain at 30N, 90W (vorticity): an anticyclone (dark) sits over the mountain and a Rossby wave train spreads downstream (east) and around the globe.",testCase:"ws5",omega:1,values:{[ce]:4},display:1,moisture:!1,view:"globe",camera:{lon:-90,lat:35,distance:3.2}}];function Ar(e){const{a:t,Omega:n}=yt,{mu:o}=He(ae),s=or(ae,ye),i=new Float32Array(ae*4);for(let r=0;r<ae;r++){const u=Math.sqrt(1-o[r]*o[r]);i.set([t*u*2*Math.PI/ye,t*Math.PI/ae,u,2*n*o[r]],4*r)}const a=e.createBuffer({label:"metric",size:i.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(a,0,i);let l="bump",f=0;const c={...vt};let d=1,p=null;const y={id:"sphere",label:"sphere (spectral)",nx:ye,ny:ae,wrapY:!1,dt:st,aspect:2,supportsTracer:!0,tracer:{wgsl:rr,rateScale:1/Er,radius:t,table:s.rowTable,rowInfo:gn(Zn(s))},get defaultGain(){return Ut(l,0)},defaultGainFor(r){return r>=6?5:Ut(l,r)},gainRange:{min:1,max:200},moistureUnit:"per model hour",latentHeating:{max:1500,step:50,unit:"m per unit q",digits:0},presets:Fr,metricBuf:a,schemes:{"spectral-swe":(r,u)=>gr(r,{...u,T:it,dt:st})},defaultScheme:"spectral-swe",renderConfig:{wgsl:nt+Ot},views:[{id:"map",label:"map",aspect:2,smooth:!1,camera:!1,wgsl:nt+Ot},{id:"globe",label:"globe",aspect:1,smooth:!0,camera:!0,wgsl:nt+nr}],defaultView:"globe",moistureControls:hn,moistureModes:bn,get hiddenControls(){const r=["H2-slider","gp-slider","f-slider","beta-slider","Aeq-slider","tau-slider","nu4-slider","layers-group","scheme-select"];return l!=="bump"&&r.push("sigma-slider"),l in c||r.push("H-slider"),r},sliders:{"H-slider":{min:500,max:1e4,step:20,get value(){return c[l]??c.bump},name:"mean depth",hint:"(m, resets run)",title:"Resting depth of the height-bump and equatorial-bump (Kelvin) cases, in metres, remembered per case. Changing it resets the run (like σ). The other cases define their own depths.",fmt:r=>String(Math.round(r)),set(r){l in c&&(c[l]=r)}},"omega-slider":{get value(){return d},fmt:r=>r.toFixed(2),set(r){if(d=r,!p)return;const u=kr(l,{nlat:ae,nlon:ye,omegaScale:d});e.queue.writeBuffer(p.bufs[0],5*ae*ye*4,u)}}},displayModes:[{value:"0",text:"h anomaly (h − mean depth)"},{value:"1",text:"vorticity ζ"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],testCases:wt,get testCase(){return l},setTestCase(r){if(!wt.some(u=>u.id===r))throw new Error(`unknown sphere test case '${r}'`);l=r},restoreDefaults(){Object.assign(c,vt)},paramOverrides(){return{h_ref:f}},formatTime(r){return(r/Sr).toFixed(2)+" d"},statusInfo(){return`T${it} ${l} Ω×${d.toFixed(2)} dt=${st}s`},createState(){return p=pn(e,y,g)},destroy(){a.destroy()}};function g(r){const u=xr(l,{nlat:ae,nlon:ye,T:it,sigma:r,omegaScale:d,depth:c[l]});return f=u.meanDepth,u.data}return y}const _t={flat:tr,sphere:Ar},Lr=`// Tracer post-advection passes, BOTH geometries (docs/SPEC-T8-tracers.md, T8b). Float64 reference:
// finishStep() / moistureSources() in src/tracer-physics.js. The advection kernels (tracer.wgsl,
// tracer-sphere.wgsl) write the advected field q* into q_post; then
//   cs_reduce (one workgroup)  area-weighted totals of the pre-advection field (q_pre) and of q*:
//                              diag = [pre, post, scale, 0], scale = pre / post if the mass fixer is on
//                              (tparams.fixer != 0 and post > 0), else 1. Weights: rowinfo[j].x (flat 1,
//                              sphere Gaussian weight), so the sphere total is the area integral.
//   cs_apply (per cell)        q = scale * q*   (multiplicative: keeps q >= 0, no new extrema other than
//                              the scaling itself), then evaporation toward q_sat and precipitation above
//                              RH_crit * q_sat in the limited form of src/tracer-physics.js. Writes the
//                              precipitation rate (q per slider time unit: dP / (dt rate_scale)) to \`precip\`.
//   cs_pmean_part + cs_pmean_final (after cs_apply, T8d; dispatched only while a scheme reads it, i.e. flat
//                              with lambda != 0, see tracer-state.js setMeanNeeded)  area-weighted global mean of the new precipitation
//                              rate into diag[3]: sum(w P) / sum(w) over all cells (flat: plain mean). Read
//                              by the flat SWE schemes (LF compute.wgsl, RK4 rhs.wgsl) for the latent-heating
//                              source lambda (P - mean P) on the NEXT step (P lagged one tracer step). The
//                              sphere scheme does not use it (it drops the l = 0 coefficient instead).
// diag = [pre, post, scale, mean P]; cs_reduce leaves diag[3] alone (it holds the previous tick's mean P
// until cs_pmean_final of a later tick rewrites it).
// \`accum\` (T8c) adds dP every tick: accumulated precipitation in q units, for the display only.
// q_sat(x) = q_sat0 exp(gamma Tproxy(row)); Tproxy per row is geometry-specific: rowinfo[j].y.

struct TracerParams {
  k_evap:     f32,
  k_prec:     f32,
  q_sat:      f32,  // q_sat0
  rate_scale: f32,
  radius:     f32,
  gamma:      f32,
  rh_crit:    f32,
  fixer:      f32,
}

@group(0) @binding(0) var<uniform>             params:  Params;
@group(0) @binding(1) var<uniform>             tparams: TracerParams;
@group(0) @binding(2) var<storage, read>       q_pre:   array<f32>;
@group(0) @binding(3) var<storage, read_write> q_post:  array<f32>;
@group(0) @binding(4) var<storage, read_write> precip:  array<f32>;
@group(0) @binding(5) var<storage, read_write> diag:    array<f32>;
@group(0) @binding(6) var<storage, read>       rowinfo: array<vec2f>;
@group(0) @binding(7) var<storage, read_write> accum:   array<f32>;  // running total of precipitated q (display only)
@group(0) @binding(8) var<storage, read_write> pm_part: array<f32>;  // mean(P) partial sums, 2 x NPART (T8d)

const RED: u32 = 256u;
var<workgroup> wa: array<f32, 256>;
var<workgroup> wb: array<f32, 256>;

@compute @workgroup_size(256)
fn cs_reduce(@builtin(local_invocation_index) t: u32) {
  let nx = params.width;
  let n  = nx * params.height;
  var a = 0.0; var b = 0.0;
  for (var k = t; k < n; k += RED) {
    let w = rowinfo[k / nx].x;
    a += w * q_pre[k];
    b += w * q_post[k];
  }
  wa[t] = a; wb[t] = b;
  workgroupBarrier();
  for (var s = RED / 2u; s > 0u; s = s >> 1u) {
    if (t < s) { wa[t] += wa[t + s]; wb[t] += wb[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    let pre = wa[0]; let post = wb[0];
    diag[0] = pre; diag[1] = post;
    diag[2] = select(1.0, pre / post, tparams.fixer != 0.0 && post > 0.0);
  }
}

@compute @workgroup_size(8, 8)
fn cs_apply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let j = gid.y;
  let nx = params.width;
  if (i >= nx || j >= params.height) { return; }
  let k = j * nx + i;

  let qa  = q_post[k] * diag[2];
  let qs  = tparams.q_sat * exp(tparams.gamma * rowinfo[j].y);
  let dtr = params.dt * tparams.rate_scale;
  let q1  = qa + min(1.0, tparams.k_evap * dtr) * max(0.0, qs - qa);
  let dp  = min(1.0, tparams.k_prec * dtr) * max(0.0, q1 - tparams.rh_crit * qs);
  q_post[k] = max(0.0, q1 - dp);
  precip[k] = dp / dtr;
  accum[k] += dp;
}

// Two-stage mean(P) (T8d): cs_pmean_part, NPART workgroups (workgroup g sums rows g, g + NPART, ...),
// writes (sum w P, sum w) to pm_part[2g..]; cs_pmean_final (one workgroup) adds the NPART pairs into diag[3].
const NPART: u32 = 64u;
@compute @workgroup_size(256)
fn cs_pmean_part(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wid: vec3u) {
  let nx = params.width;
  var a = 0.0; var b = 0.0;
  for (var j = wid.x; j < params.height; j += NPART) {
    let w = rowinfo[j].x;
    var r = 0.0; var c = 0.0;
    for (var i = t; i < nx; i += RED) { r += precip[j * nx + i]; c += 1.0; }
    a += w * r;
    b += w * c;
  }
  wa[t] = a; wb[t] = b;
  workgroupBarrier();
  for (var s = RED / 2u; s > 0u; s = s >> 1u) {
    if (t < s) { wa[t] += wa[t + s]; wb[t] += wb[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { pm_part[2u * wid.x] = wa[0]; pm_part[2u * wid.x + 1u] = wb[0]; }
}

@compute @workgroup_size(64)
fn cs_pmean_final(@builtin(local_invocation_index) t: u32) {
  wa[t] = pm_part[2u * t]; wb[t] = pm_part[2u * t + 1u];
  workgroupBarrier();
  for (var s = NPART / 2u; s > 0u; s = s >> 1u) {
    if (t < s) { wa[t] += wa[t + s]; wb[t] += wb[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { diag[3] = wa[0] / wb[0]; }
}
`,De=8;function Tr(e,t,n,o,s){const i=GPUShaderStage.COMPUTE,{nx:a,ny:l}=t,f=t.tracer,c=a*l,d=[0,1].map(G=>e.createBuffer({label:`tracer-${G}`,size:c*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})),p=e.createBuffer({label:"tracer-params",size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),y=f.table??new Float32Array(4),g=e.createBuffer({label:"tracer-table",size:Math.max(16,y.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(g,0,y);const r=e.createBuffer({label:"tracer-precip",size:c*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),u=e.createBuffer({label:"tracer-accum",size:c*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),w=e.createBuffer({label:"tracer-diag",size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),A=e.createBuffer({label:"tracer-pmean-part",size:2*64*4,usage:GPUBufferUsage.STORAGE}),P=f.rowInfo,k=e.createBuffer({label:"tracer-rows",size:Math.max(16,P.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(k,0,P);const L=new Float32Array(8);let M=1;function z({k_evap:G,k_prec:$,q_sat:U,fixer:ne}){ne!==void 0&&(M=ne?1:0),L.set([G,$,U,f.rateScale??1,f.radius??0,mn,$n,M]),e.queue.writeBuffer(p,0,L)}z(s);const E=e.createBindGroupLayout({entries:[{binding:0,visibility:i,buffer:{type:"uniform"}},{binding:1,visibility:i,buffer:{type:"read-only-storage"}},{binding:2,visibility:i,buffer:{type:"read-only-storage"}},{binding:3,visibility:i,buffer:{type:"storage"}},{binding:4,visibility:i,buffer:{type:"uniform"}},{binding:5,visibility:i,buffer:{type:"read-only-storage"}}]}),x=e.createBindGroupLayout({entries:[{binding:0,visibility:i,buffer:{type:"uniform"}},{binding:1,visibility:i,buffer:{type:"uniform"}},{binding:2,visibility:i,buffer:{type:"read-only-storage"}},{binding:3,visibility:i,buffer:{type:"storage"}},{binding:4,visibility:i,buffer:{type:"storage"}},{binding:5,visibility:i,buffer:{type:"storage"}},{binding:6,visibility:i,buffer:{type:"read-only-storage"}},{binding:7,visibility:i,buffer:{type:"storage"}},{binding:8,visibility:i,buffer:{type:"storage"}}]}),m=e.createShaderModule({label:"tracer-post",code:he(Lr)}),T=G=>e.createComputePipeline({label:"tracer-"+G,layout:e.createPipelineLayout({bindGroupLayouts:[x]}),compute:{module:m,entryPoint:G}}),F=T("cs_reduce"),C=T("cs_apply"),N=T("cs_pmean_part"),D=T("cs_pmean_final"),S=64,R=G=>{G.setPipeline(N),G.dispatchWorkgroups(S),G.setPipeline(D),G.dispatchWorkgroups(1)},j=e.createComputePipeline({label:"tracer",layout:e.createPipelineLayout({bindGroupLayouts:[E]}),compute:{module:e.createShaderModule({label:"tracer",code:he(f.wgsl)}),entryPoint:"cs_main"}}),_=[0,1].map(G=>[0,1].map($=>e.createBindGroup({label:`tracer-tc${G}-sc${$}`,layout:E,entries:[{binding:0,resource:{buffer:o.buf}},{binding:1,resource:{buffer:n.bufs[$]}},{binding:2,resource:{buffer:d[G]}},{binding:3,resource:{buffer:d[1-G]}},{binding:4,resource:{buffer:p}},{binding:5,resource:{buffer:g}}]}))),v=[0,1].map(G=>e.createBindGroup({label:`tracer-post-tc${G}`,layout:x,entries:[{binding:0,resource:{buffer:o.buf}},{binding:1,resource:{buffer:p}},{binding:2,resource:{buffer:d[G]}},{binding:3,resource:{buffer:d[1-G]}},{binding:4,resource:{buffer:r}},{binding:5,resource:{buffer:w}},{binding:6,resource:{buffer:k}},{binding:7,resource:{buffer:u}},{binding:8,resource:{buffer:A}}]}));let H=0,V=!1;return{bufs:d,precip:r,accum:u,diag:w,get cur(){return H},setParams:z,setMeanNeeded(G){if(G&&!V){const $=e.createCommandEncoder({label:"tracer-pmean-refresh"}),U=$.beginComputePass({label:"tracer-pmean"});U.setBindGroup(0,v[H]),R(U),U.end(),e.queue.submit([$.finish()])}V=!!G},get meanNeeded(){return V},tick(G,$){const U=G.beginComputePass({label:"tracer"});U.setPipeline(j),U.setBindGroup(0,_[H][$]),U.dispatchWorkgroups(Math.ceil(a/De),Math.ceil(l/De)),U.setPipeline(F),U.setBindGroup(0,v[H]),U.dispatchWorkgroups(1),U.setPipeline(C),U.dispatchWorkgroups(Math.ceil(a/De),Math.ceil(l/De)),V&&R(U),U.end(),H=1-H},reset(){e.queue.writeBuffer(d[0],0,new Float32Array(c)),e.queue.writeBuffer(d[1],0,new Float32Array(c)),e.queue.writeBuffer(r,0,new Float32Array(c)),e.queue.writeBuffer(u,0,new Float32Array(c)),e.queue.writeBuffer(w,0,new Float32Array(4)),H=0},destroy(){d.forEach(G=>G.destroy()),p.destroy(),g.destroy(),r.destroy(),u.destroy(),w.destroy(),k.destroy(),A.destroy()}}}function Br(e,t,n,o,s,i){return n.views?Cr(e,t,n,o,s,i):qr(e,t,n,o,s,i)}function qr(e,t,n,o,s,i){const a=e.createShaderModule({label:"render",code:he(n.renderConfig.wgsl)}),l=e.createRenderPipeline({label:"render",layout:"auto",vertex:{module:a,entryPoint:"vs"},fragment:{module:a,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}}),f=l.getBindGroupLayout(0),c=[0,1].map(d=>[0,1].map(p=>e.createBindGroup({label:`render-s${d}-t${p}`,layout:f,entries:[{binding:0,resource:{buffer:i.buf}},{binding:1,resource:{buffer:o.bufs[d]}},{binding:2,resource:{buffer:s.bufs[p]}},{binding:3,resource:{buffer:s.precip}},{binding:4,resource:{buffer:s.accum}}]})));return{destroy(){},setView(){},draw(d,p,y){const g=d.beginRenderPass({colorAttachments:[{view:p,clearValue:{r:.03,g:.18,b:.42,a:1},loadOp:"clear",storeOp:"store"}]});g.setPipeline(l),g.setBindGroup(0,c[y][s.cur]),g.draw(6),g.end()}}}function Cr(e,t,n,o,s,i){const a=GPUShaderStage.FRAGMENT,l=e.createBindGroupLayout({label:"render-views",entries:[{binding:0,visibility:a,buffer:{type:"uniform"}},{binding:1,visibility:a,buffer:{type:"read-only-storage"}},{binding:2,visibility:a,buffer:{type:"read-only-storage"}},{binding:3,visibility:a,buffer:{type:"read-only-storage"}},{binding:4,visibility:a,buffer:{type:"read-only-storage"}},{binding:5,visibility:a,buffer:{type:"uniform"}},{binding:6,visibility:a,buffer:{type:"read-only-storage"}}]}),f=e.createPipelineLayout({bindGroupLayouts:[l]}),c={};for(const g of n.views){const r=e.createShaderModule({label:`render-${g.id}`,code:he(g.wgsl)});c[g.id]=e.createRenderPipeline({label:`render-${g.id}`,layout:f,vertex:{module:r,entryPoint:"vs"},fragment:{module:r,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}})}const d=e.createBuffer({label:"render-view",size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),p=[0,1].map(g=>[0,1].map(r=>e.createBindGroup({label:`render-s${g}-t${r}`,layout:l,entries:[{binding:0,resource:{buffer:i.buf}},{binding:1,resource:{buffer:o.bufs[g]}},{binding:2,resource:{buffer:s.bufs[r]}},{binding:3,resource:{buffer:s.precip}},{binding:4,resource:{buffer:s.accum}},{binding:5,resource:{buffer:d}},{binding:6,resource:{buffer:n.metricBuf}}]})));let y=n.defaultView??n.views[0].id;return{destroy(){d.destroy()},setView(g){if(!c[g])throw new Error(`unknown view '${g}'`);y=g},draw(g,r,u,w){e.queue.writeBuffer(d,0,w);const A=g.beginRenderPass({colorAttachments:[{view:r,clearValue:{r:.012,g:.014,b:.024,a:1},loadOp:"clear",storeOp:"store"}]});A.setPipeline(c[y]),A.setBindGroup(0,p[u][s.cur]),A.draw(6),A.end()}}}const se=Math.PI/180,_n=Math.tan(20*se),Dt=1.25,Wt=8,xt=3.2,Mr=.15,Gr=8,Vt={lon:0,lat:20,roll:0,dist:xt},ve=(e,t,n)=>Math.min(n,Math.max(t,e)),Te=e=>((e+180)%360+360)%360-180,$t=(e,t)=>e[0]*t[0]+e[1]*t[1]+e[2]*t[2];function Nr(e,t){const n=e*se,o=t*se;return[Math.cos(o)*Math.cos(n),Math.cos(o)*Math.sin(n),Math.sin(o)]}function xn(e,t){const n=e*se,o=t*se;return{radial:Nr(e,t),east:[-Math.sin(n),Math.cos(n),0],north:[-Math.sin(o)*Math.cos(n),-Math.sin(o)*Math.sin(n),Math.cos(o)]}}function Pt({lon:e,lat:t,roll:n=0,dist:o}){const{radial:s,east:i,north:a}=xn(e,t),l=n*se,f=Math.cos(l),c=Math.sin(l),d=[0,1,2].map(y=>i[y]*f+a[y]*c),p=[0,1,2].map(y=>a[y]*f-i[y]*c);return{right:d,up:p,fwd:s.map(y=>-y),dist:o}}function Ir(e,{aspect:t=1,interp:n=!1,graticule:o}={}){const{right:s,up:i,fwd:a,dist:l}=Pt(e),f=new Float32Array(16);return f.set(s,0),f.set(i,4),f[7]=_n,f.set(a,8),f[11]=l,f[12]=n?1:0,f[13]=o??Rr(l),f[14]=t,f}function Rr(e){const t=ve((xt*2-e)/(xt*2-1.6),0,1);return .06+.09*t*t*(3-2*t)}function Hr(e={}){const t={...Vt,...e};let n=0,o=0;t.autoRotate=!1,t.dragging=!1;const s={state:t,get lon(){return t.lon},get lat(){return t.lat},get roll(){return t.roll},get dist(){return t.dist},get autoRotate(){return t.autoRotate},set autoRotate(i){t.autoRotate=!!i},reset(){Object.assign(t,Vt),n=o=0},set(i){i.lon!==void 0&&(t.lon=Te(i.lon)),i.lat!==void 0&&(t.lat=ve(i.lat,-90,90)),i.roll!==void 0&&(t.roll=i.roll),i.dist!==void 0&&(t.dist=ve(i.dist,Dt,Wt)),n=o=0},basis:()=>Pt(t),uniform:i=>Ir(t,i),radPerPixel(i){return 2*_n*(t.dist-1)/i},drag(i,a,l){const f=s.radPerPixel(l),{right:c,up:d}=Pt(t),{east:p,north:y}=xn(t.lon,t.lat),g=[0,1,2].map(w=>-i*f*c[w]+a*f*d[w]),r=$t(g,p)/Math.max(Math.cos(t.lat*se),Mr)/se,u=$t(g,y)/se;return t.lon=Te(t.lon+r),t.lat=ve(t.lat+u,-90,90),{dlon:r,dlat:u}},noteDrag(i,a,l){if(l<=0)return;const f=Math.min(1,l/.08);n+=(i/l-n)*f,o+=(a/l-o)*f},startDrag(){t.dragging=!0,n=o=0},endDrag(i=0){t.dragging=!1,(i>.12||Math.hypot(n,o)<5)&&(n=o=0)},rollBy(i){t.roll=Te(t.roll+i)},zoom(i){t.dist=ve(1+(t.dist-1)*i,Dt,Wt)},update(i){if(t.dragging)return!1;let a=!1;if(n!==0||o!==0){t.lon=Te(t.lon+n*i),t.lat=ve(t.lat+o*i,-90,90),(t.lat===90||t.lat===-90)&&(o=0);const l=Math.exp(-3*i);n*=l,o*=l,Math.hypot(n,o)<.5&&(n=o=0),a=!0}return t.autoRotate&&(t.lon=Te(t.lon-Gr*i),a=!0),a}};return s}function Or(e,t,n,o="flat"){let s=0,i=0,a=.25,l=.25,f=.02,c=.1,d=.01,p=.3,y=300,g=0,r=5,u=0,w=1,A=.01,P=2,k=1,L=!0,M=0,z=!0;const E=()=>z?M:0;let x,m,T,F,C,N,D,S,R;const j=Hr();let _=null,v=!1;function H(b){var q;_=((q=x.views)==null?void 0:q.find(h=>h.id===b))??null,v=(_==null?void 0:_.smooth)??!1,_&&D.setView(_.id)}function V(b){var B,O;const q=x.schemes[b];if(!q)throw new Error(`scheme '${b}' not available for geometry '${x.id}'`);const h=q(e,{bufs:F.bufs,paramsBuf:C.buf,metricBuf:x.metricBuf,nx:m,ny:T,precip:N.precip,diag:N.diag,precipRateScale:((B=x.tracer)==null?void 0:B.rateScale)??1});return(O=h.setLambda)==null||O.call(h,E()),h}function G(){Y(),N.setMeanNeeded(E()!==0&&!!S.needsPrecipMean)}function $(b,q){var B;const h=_t[b];if(!h)throw new Error(`unknown geometry '${b}'`);x=h(e),{nx:m,ny:T}=x,F=x.createState(),C=On(e,m,T,x.dt),N=Tr(e,x,F,C,{k_evap:A,k_prec:P,q_sat:k,fixer:L}),D=Br(e,t,x,F,N,C),H(x.defaultView??((B=x.views)==null?void 0:B[0].id)),F.uploadIC(c),N.reset(),r=U(u),R=q&&x.schemes[q]?q:x.defaultScheme,S=V(R),G()}function U(b){var q;return((q=x.defaultGainFor)==null?void 0:q.call(x,b))??x.defaultGain??r}function ne(){var b;S.destroy(),(b=D.destroy)==null||b.call(D),N.destroy(),F.destroy(),C.destroy(),x.destroy()}const re=()=>N.setParams({k_evap:A,k_prec:P,q_sat:k,fixer:L});$(o,n);function Y(){C.set({step:s,f:i,H:a,nu4:d,A_eq:p,tau:y,beta:g,gain:r,mode:u,H2:l,g_prime:f,layerMode:w,lambda:E(),q_sat:k*Math.exp(mn)}),x.paramOverrides&&C.set(x.paramOverrides()),C.upload()}function I(b,q=1){if(Y(),x.supportsTracer===!1){S.tick(b,q),s+=q;return}if(!z){S.tick(b,q),s+=q;return}for(let h=0;h<q;h++)S.tick(b,1),N.tick(b,S.readBuf);s+=q}function oe(b,q){Y(),le(b,q)}function le(b,q){D.draw(b,q,S.readBuf,_&&j.uniform({aspect:_.aspect,interp:v}))}function ee(){s=0,F.uploadIC(c),S.setCur(0),N.reset()}function tt(b){if(!x.setTestCase)throw new Error(`geometry '${x.id}' has no test cases`);x.setTestCase(b),r=U(u),ee()}function Se(b,q){var B,O;const h=(B=x.sliders)==null?void 0:B[b];if(!h)throw new Error(`geometry '${x.id}' has no parameter '${b}'`);h.set(q),(O=S.refreshCoriolis)==null||O.call(S)}function Ee(b){var q;if(!((q=x.views)!=null&&q.some(h=>h.id===b)))throw new Error(`geometry '${x.id}' has no view '${b}'`);H(b)}const je=b=>{var q;return!!((q=x.moistureModes)!=null&&q.includes(b))},Oe=b=>!z&&je(b)?0:b;function ue(b){u=Oe(b),r=U(u)}function ze(b){const q=S.readBuf;S.destroy(),S=V(b),R=b,S.setCur(q),G()}function te(b){if(!_t[b])throw new Error(`unknown geometry '${b}'`);const q=R;return ne(),s=0,M=0,$(b,q),R}return{tick:I,render:le,redraw:oe,reset:ee,setScheme:ze,setGeometry:te,setTestCase:tt,setGeometryParam:Se,setView:Ee,get nx(){return m},get ny(){return T},get geometry(){return x},get views(){return x.views??null},get view(){return(_==null?void 0:_.id)??null},get camera(){return j},get usesCamera(){return!!(_!=null&&_.camera)},get aspect(){return(_==null?void 0:_.aspect)??x.aspect??1},get readBuf(){return S.readBuf},get smooth(){return v},setSmooth(b){v=!!b},get scheme(){return R},get testCase(){return x.testCase},setF(b){i=b},setH(b){a=b},setH2(b){l=b},setGPrime(b){f=b},setSigma(b){c=b},setNu4(b){d=b},setAEq(b){p=b},setTau(b){y=b},setBeta(b){g=b},setGain(b){r=b},setMode(b){u=Oe(b)},setDisplayMode:ue,setLayerMode(b){w=b},setKEvap(b){A=b,re()},setMassFixer(b){L=!!b,re()},setKPrec(b){P=b,re()},setQSat(b){k=b,re()},setLambda(b){var q;M=b,(q=S.setLambda)==null||q.call(S,E()),G()},setMoisture(b){var q;b=!!b,b!==z&&(z=b,N.reset(),(q=S.setLambda)==null||q.call(S,E()),G(),!b&&je(u)&&ue(0))},get moisture(){return z},get hiddenControls(){return[...x.hiddenControls??[],...z?[]:x.moistureControls??[]]},isModeAvailable(b){return z||!je(b)},get step(){return s},get simTime(){return s*x.dt},get f(){return i},get H(){return a},get H2(){return l},get g_prime(){return f},get sigma(){return c},get nu4(){return d},get A_eq(){return p},get tau(){return y},get beta(){return g},get gain(){return r},get mode(){return u},get layerMode(){return w},get k_evap(){return A},get tracer(){return N},get k_prec(){return P},get q_sat(){return k},get lambda(){return M}}}function zr(e,t,{isActive:n,onChange:o}){const s=new Map;let i=0,a=0,l=0,f=0,c={t:-1e9,x:0,y:0};const d=()=>e.getBoundingClientRect(),p=()=>d().height,y=()=>{const[r,u]=[...s.values()];return Math.hypot(r.x-u.x,r.y-u.y)};e.addEventListener("pointerdown",r=>{n()&&(e.setPointerCapture(r.pointerId),s.set(r.pointerId,{x:r.clientX,y:r.clientY}),s.size===1?(t.startDrag(),l=0,f=a=r.timeStamp):s.size===2&&(i=y(),l=1e9),r.preventDefault())}),e.addEventListener("pointermove",r=>{const u=s.get(r.pointerId);if(!u||!n())return;const w=r.clientX-u.x,A=r.clientY-u.y;if(u.x=r.clientX,u.y=r.clientY,s.size===1&&r.shiftKey)l+=Math.abs(w)+Math.abs(A),t.rollBy(w*.4);else if(s.size===1){l+=Math.abs(w)+Math.abs(A);const{dlon:P,dlat:k}=t.drag(w,A,p());t.noteDrag(P,k,(r.timeStamp-a)/1e3),a=r.timeStamp}else if(s.size===2){const P=y();i>0&&P>0&&t.zoom(i/P),i=P}o()});const g=r=>{s.delete(r.pointerId)&&(s.size===0?(t.endDrag((r.timeStamp-a)/1e3),r.type==="pointerup"&&l<8&&r.timeStamp-f<350&&(r.timeStamp-c.t<400&&Math.hypot(r.clientX-c.x,r.clientY-c.y)<30?(t.reset(),c.t=-1e9,o()):c={t:r.timeStamp,x:r.clientX,y:r.clientY})):s.size===1&&(i=0,l=1e9,t.startDrag()))};e.addEventListener("pointerup",g),e.addEventListener("pointercancel",g),e.addEventListener("wheel",r=>{if(!n())return;r.preventDefault();const u=r.deltaMode===1?r.deltaY*16:r.deltaMode===2?r.deltaY*400:r.deltaY;t.zoom(Math.exp(u*.0015)),o()},{passive:!1})}const Ve=document.getElementById("status"),Kt=document.getElementById("pause-btn"),Ur=document.getElementById("reset-btn"),de=document.getElementById("scheme-select"),$e=document.getElementById("geometry-select"),kt=document.getElementById("speed-slider"),Dr=document.getElementById("speed-val"),ot=document.getElementById("sigma-slider"),Yt=document.getElementById("sigma-val"),K=document.getElementById("H-slider"),Ct=document.getElementById("H-val"),ge=document.getElementById("H2-slider"),Wr=document.getElementById("H2-val"),Vr=document.getElementById("cbt-val"),$r=document.getElementById("c1-val"),Ke=document.getElementById("c1-display"),_e=document.getElementById("gp-slider"),Kr=document.getElementById("gp-val"),Yr=document.getElementById("c2-val"),Me=document.getElementById("f-slider"),Xr=document.getElementById("f-val"),Jr=document.getElementById("lr-val"),lt=document.getElementById("nu4-slider"),Xt=document.getElementById("nu4-val"),ut=document.getElementById("Aeq-slider"),Jt=document.getElementById("Aeq-val"),ct=document.getElementById("tau-slider"),Zt=document.getElementById("tau-val"),dt=document.getElementById("beta-slider"),Qt=document.getElementById("beta-val"),J=document.getElementById("display-select"),me=document.getElementById("gain-slider"),St=document.getElementById("gain-val"),fe=document.getElementById("case-select"),Zr=document.getElementById("case-label"),Qr=document.getElementById("case-sep"),Ye=document.getElementById("canvas"),ea=Ye.width,pe=document.getElementById("view-select"),ta=document.getElementById("view-label"),na=document.getElementById("view-sep"),Et=document.getElementById("smooth-check"),ra=document.getElementById("smooth-label"),aa=document.getElementById("smooth-sep"),Xe=document.getElementById("rotate-check"),ia=document.getElementById("rotate-label"),jt=document.getElementById("omega-slider"),Pn=document.getElementById("omega-val"),ft=document.getElementById("evap-slider"),en=document.getElementById("evap-val"),pt=document.getElementById("qsat-slider"),tn=document.getElementById("qsat-val"),mt=document.getElementById("prec-slider"),nn=document.getElementById("prec-val"),xe=document.getElementById("lambda-slider"),kn=document.getElementById("lambda-val"),Sn=document.getElementById("lambda-label"),sa=document.getElementById("lambda-hint"),Ft=document.getElementById("moisture-check"),Z=document.getElementById("preset-select"),oa=document.getElementById("preset-label"),la=document.getElementById("preset-sep"),rn=document.getElementById("preset-desc"),En=document.getElementById("evap-label"),jn=document.getElementById("prec-label"),ua=document.getElementById("evap-hint"),ca=document.getElementById("prec-hint"),At={evap:En.title,prec:jn.title,lambda:Sn.title},Je=document.getElementById("layer1-btn"),Ze=document.getElementById("layer2-btn"),an=document.getElementById("h2-sep"),sn=document.getElementById("h2-label"),on=document.getElementById("gp-sep"),ln=document.getElementById("gp-label"),Qe=document.getElementById("h1-name"),et=document.getElementById("h1-hint"),Re=document.getElementById("h1-label-el");let Be=!1,gt=parseInt(kt.value),Q=!0,qe=!0;const Fn=[{value:"0",text:"h anomaly (h − h_eq)"},{value:"1",text:"vorticity"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],An=[{value:"0",text:"h₁ anomaly (h₁ − h_eq)"},{value:"1",text:"vorticity layer 1"},{value:"2",text:"raw h₁"},{value:"3",text:"h₂ interface"},{value:"4",text:"barotropic vorticity"},{value:"5",text:"baroclinic vorticity (ζ₁−ζ₂)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}];let Lt=null;function Tt(e){var n;Lt&&(e=e.filter(o=>Lt.isModeAvailable(parseInt(o.value))));const t=J.value;for(;J.options.length;)J.remove(0);for(const{value:o,text:s}of e)J.add(new Option(s,o));e.some(o=>o.value===t)?J.value=t:J.value=((n=e[0])==null?void 0:n.value)??"0"}function Ie(e,t){Ct.textContent=e.toFixed(2),Q?(Wr.textContent=t.toFixed(2),Vr.textContent=Math.sqrt(e+t).toFixed(2)):$r.textContent=Math.sqrt(e).toFixed(2)}function Ge(e,t,n){if(!Q)return;Kr.textContent=e.toFixed(2);const o=t>0&&n>0?Math.sqrt(e*t*n/(t+n)):0;Yr.textContent=o.toFixed(2)}function Ne(e,t,n){const o=Math.sqrt(Q?t+n:t);Xr.textContent=e.toFixed(3),Jr.textContent=e>0?(o/e).toFixed(1):"∞"}function un(e,t){Q=e;const n=a=>{a.style.display="none"},o=a=>{a.style.display=""};if(e)o(an),o(sn),o(on),o(ln),n(Ke),Qe.textContent="H₁",et.textContent="(upper depth)",Re.title="Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).",Tt(An),Ze.classList.add("layer-active"),Je.classList.remove("layer-active");else{n(an),n(sn),n(on),n(ln),o(Ke),Qe.textContent="H",et.textContent="(depth)",Re.title="Mean layer depth. Wave speed c=√H.";const a=parseInt(J.value);Tt(Fn),a>=3&&a<=5&&(J.value="0",t.setDisplayMode(0),ke(t)),Je.classList.add("layer-active"),Ze.classList.remove("layer-active")}t.setLayerMode(e?1:0),t.reset();const s=parseFloat(K.value),i=parseFloat(ge.value);Ie(s,i),Ne(parseFloat(Me.value),s,i),Ge(parseFloat(_e.value),s,i)}const da={"lax-friedrichs":"Lax-Friedrichs (1st order)",rk4:"RK4 (4th order)"},fa="label, #layers-group";let ht=[];function pa(){for(const e of document.querySelectorAll(".controls-row")){let t=!1,n=null,o=!1;for(const s of e.children)if(s.classList.contains("dim")&&s.textContent.trim()==="|"){if(s.style.display==="none")continue;s.classList.remove("geo-hidden"),!t||n?s.classList.add("geo-hidden"):n=s}else getComputedStyle(s).display!=="none"&&(t=o=!0,n=null);n&&n.classList.add("geo-hidden"),e.classList.toggle("geo-hidden",!o)}}function Mt(e){for(const t of ht)t.classList.remove("geo-hidden");ht=[];for(const t of e.hiddenControls){const n=document.getElementById(t),o=(n==null?void 0:n.closest(fa))??n;o&&(o.classList.add("geo-hidden"),ht.push(o))}pa()}const bt={min:K.min,max:K.max,step:K.step,title:Re.title};function Ln(e){var o,s;const t=(o=e.geometry.sliders)==null?void 0:o["H-slider"];t?(K.min=t.min,K.max=t.max,K.step=t.step,K.value=t.value,Ct.textContent=t.fmt(t.value),Qe.textContent=t.name,et.textContent=t.hint,Re.title=t.title,Ke.style.display="none"):(K.min=bt.min,K.max=bt.max,K.step=bt.step,K.value=e.H,Qe.textContent=Q?"H₁":"H",et.textContent=Q?"(upper depth)":"(depth)",Re.title=Q?"Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).":"Mean layer depth. Wave speed c=√H.",Ke.style.display=Q?"none":"",Ie(e.H,e.H2));const n=(s=e.geometry.sliders)==null?void 0:s["omega-slider"];n&&(jt.value=n.value,Pn.textContent=n.fmt(n.value))}function Tn(e){Tt(e.geometry.displayModes??(Q?An:Fn));const t=parseInt(J.value);t!==e.mode&&e.setDisplayMode(t)}function ma(e){const t=e.presets??[];for(;Z.options.length;)Z.remove(0);for(const n of t)Z.add(new Option(n.label,n.id));oa.style.display=la.style.display=t.length?"":"none",Gt(e)}const Pe="custom",ga="Custom settings: a control was changed by hand after the preset. Choose a preset to restore it.";function Gt(e){var s;const t=Z.value===Pe,n=(s=e.presets)==null?void 0:s.find(i=>i.id===Z.value),o=t?ga:(n==null?void 0:n.description)??"";rn.textContent=o,rn.style.display=o?"":"none"}let Bt=!1;const ha=new Set(["preset-select","geometry-select","smooth-check"]);function ba(e){var n;if(!((n=e.presets)!=null&&n.length)||Z.value===Pe)return;const t=new Option("(custom)",Pe);t.disabled=!0,Z.add(t),Z.value=Pe,Gt(e)}function ya(){for(const e of[...Z.options])e.value===Pe&&Z.remove(e.index)}function Ce(e,t){e.dispatchEvent(new Event(t,{bubbles:!0}))}function wa(e,t){var s;const n=e.geometry,o=(s=n.presets)==null?void 0:s.find(i=>i.id===t);if(o){Bt=!0;try{va(e,n,o)}finally{Bt=!1}ya(),Z.value=o.id,Gt(n)}}function va(e,t,n){var s,i;n.restoreDefaults&&((s=t.restoreDefaults)==null||s.call(t)),qn(e,n.moisture??!0),n.layers!==void 0&&n.layers===2!==Q&&(n.layers===2?Ze:Je).click(),n.scheme&&t.schemes[n.scheme]&&(de.value=n.scheme,Ce(de,"change")),n.testCase!==void 0&&t.testCases&&(fe.value=n.testCase,Ce(fe,"change"));const o={...n.values??{}};n.omega!==void 0&&(o["omega-slider"]=n.omega),n.depth!==void 0&&(o["H-slider"]=n.depth),n.sigma!==void 0&&(o["sigma-slider"]=n.sigma);for(const[a,l]of Object.entries(o)){const f=document.getElementById(a);f&&(f.value=l,Ce(f,"input"))}if(n.display!==void 0&&(J.value=String(n.display),Ce(J,"change")),n.gain!==void 0&&(e.setGain(n.gain),ke(e)),n.view!==void 0&&((i=e.views)!=null&&i.some(a=>a.id===n.view))&&(pe.value=n.view,Ce(pe,"change")),n.camera&&e.views){const a=n.camera;e.camera.set({lon:a.lon,lat:a.lat,roll:0,...a.distance!==void 0?{dist:a.distance}:{}}),e.camera.autoRotate=!!n.autoRotate,Xe.checked=e.camera.autoRotate}e.reset()}const _a={min:me.min,max:me.max};function xa(e){const t=e.geometry.gainRange??_a;me.min=t.min,me.max=t.max}function ke(e){me.value=e.gain,St.textContent=e.gain.toFixed(0)}function Bn(e,t){var n;return t.toFixed(((n=e.geometry.latentHeating)==null?void 0:n.digits)??3)}function Pa(e){const t=e.geometry.latentHeating??{max:.1,step:.005,unit:""};xe.min=0,xe.max=t.max,xe.step=t.step,xe.value=e.lambda,kn.textContent=Bn(e,e.lambda),sa.textContent=`(${t.unit})`,Sn.title=`${At.lambda} Units: ${t.unit}; range 0..${t.max}.`}function qn(e,t){Ft.checked=t,e.setMoisture(t),Tn(e),ke(e),Mt(e)}function cn(e){const t=e.geometry;for(;de.options.length;)de.remove(0);for(const s of Object.keys(t.schemes))de.add(new Option(da[s]??s,s));de.value=e.scheme,$e.value=t.id;const n=!!t.testCases;if(Zr.style.display=Qr.style.display=n?"":"none",n){for(;fe.options.length;)fe.remove(0);for(const s of t.testCases)fe.add(new Option(s.label,s.id));fe.value=t.testCase}ma(t);const o=t.moistureUnit??"";ua.textContent=`(evaporation, ${o})`,ca.textContent=`(precipitation, ${o})`,En.title=`${At.evap} Units: ${o}.`,jn.title=`${At.prec} Units: ${o}.`,Pa(e),xa(e),Tn(e),ke(e),Ln(e),Mt(e),Cn(e)}function Cn(e){const t=e.views,n=(o,s)=>{o.style.display=s?"":"none"};if(n(ta,!!t),n(na,!!t),t){for(;pe.options.length;)pe.remove(0);for(const o of t)pe.add(new Option(o.label,o.id));pe.value=e.view}n(ra,!!t),n(aa,!!t),n(ia,e.usesCamera),Et.checked=e.smooth,Xe.checked=e.camera.autoRotate,Ye.height=Math.round(ea/e.aspect),Ye.classList.toggle("camera-view",e.usesCamera)}async function ka(){var y,g;if(!navigator.gpu){Ve.textContent="WebGPU not supported — use Chrome 113+ or Safari 18+";return}const e=await navigator.gpu.requestAdapter();if(!e){Ve.textContent="No GPU adapter found";return}const t=await e.requestDevice(),n=new URLSearchParams(location.search).has("test")?window.parent:null;(y=n==null?void 0:n.__appDevice)==null||y.call(n,t);const s=document.getElementById("canvas").getContext("webgpu"),i=navigator.gpu.getPreferredCanvasFormat();s.configure({device:t,format:i,alphaMode:"opaque"});const a=Or(t,i,void 0,"sphere");Lt=a,n&&(window.__app={sim:a,device:t});for(const r of Object.keys(_t))$e.add(new Option(r,r));const l=e.info??await((g=e.requestAdapterInfo)==null?void 0:g.call(e))??{},f=l.description||l.vendor||"gpu";Yt.textContent=a.sigma.toFixed(2),ot.value=a.sigma,K.value=a.H,ge.value=a.H2,_e.value=a.g_prime,Ie(a.H,a.H2),Ge(a.g_prime,a.H,a.H2),Ne(a.f,a.H,a.H2),lt.value=a.nu4,Xt.textContent=a.nu4.toFixed(3),ut.value=a.A_eq,Jt.textContent=a.A_eq.toFixed(2),ct.value=a.tau,Zt.textContent=a.tau.toFixed(0),dt.value=a.beta,Qt.textContent=a.beta.toFixed(3),me.value=a.gain,St.textContent=a.gain.toFixed(0),J.value=a.mode.toString(),ft.value=a.k_evap,en.textContent=a.k_evap.toFixed(3),pt.value=a.q_sat,tn.textContent=a.q_sat.toFixed(1),mt.value=a.k_prec,nn.textContent=a.k_prec.toFixed(1),cn(a),Kt.addEventListener("click",()=>{Be=!Be,Kt.textContent=Be?"play":"pause"}),kt.addEventListener("input",()=>{gt=parseInt(kt.value),Dr.textContent=gt}),ot.addEventListener("input",()=>{const r=parseFloat(ot.value);Yt.textContent=r.toFixed(2),a.setSigma(r),a.reset()}),K.addEventListener("input",()=>{var A;const r=(A=a.geometry.sliders)==null?void 0:A["H-slider"];if(r){const P=parseFloat(K.value);a.setGeometryParam("H-slider",P),Ct.textContent=r.fmt(P),a.reset();return}const u=parseFloat(K.value),w=parseFloat(ge.value);a.setH(u),Ie(u,w),Ne(parseFloat(Me.value),u,w),Ge(parseFloat(_e.value),u,w)}),jt.addEventListener("input",()=>{const r=parseFloat(jt.value);a.setGeometryParam("omega-slider",r),Pn.textContent=a.geometry.sliders["omega-slider"].fmt(r)}),ge.addEventListener("input",()=>{const r=parseFloat(ge.value),u=parseFloat(K.value);a.setH2(r),Ie(u,r),Ne(parseFloat(Me.value),u,r),Ge(parseFloat(_e.value),u,r)}),_e.addEventListener("input",()=>{const r=parseFloat(_e.value);a.setGPrime(r),Ge(r,parseFloat(K.value),parseFloat(ge.value))}),Me.addEventListener("input",()=>{const r=parseFloat(Me.value);a.setF(r),Ne(r,parseFloat(K.value),parseFloat(ge.value))}),lt.addEventListener("input",()=>{const r=parseFloat(lt.value);a.setNu4(r),Xt.textContent=r.toFixed(3)}),ut.addEventListener("input",()=>{const r=parseFloat(ut.value);a.setAEq(r),Jt.textContent=r.toFixed(2)}),ct.addEventListener("input",()=>{const r=parseFloat(ct.value);a.setTau(r),Zt.textContent=r.toFixed(0)}),dt.addEventListener("input",()=>{const r=parseFloat(dt.value);a.setBeta(r),Qt.textContent=r.toFixed(3)}),me.addEventListener("input",()=>{const r=parseFloat(me.value);a.setGain(r),St.textContent=r.toFixed(0)}),J.addEventListener("change",()=>{a.setDisplayMode(parseInt(J.value)),ke(a)}),Ft.addEventListener("change",()=>qn(a,Ft.checked)),Z.addEventListener("change",()=>{Z.value!==Pe&&wa(a,Z.value)});const c=r=>{var w;if(Bt)return;const u=r.target;!(u!=null&&u.id)||ha.has(u.id)||(r.type==="click"?u.id==="layer1-btn"||u.id==="layer2-btn":(w=u.matches)!=null&&w.call(u,"input, select"))&&ba(a.geometry)};for(const r of["input","change","click"])document.addEventListener(r,c);Ur.addEventListener("click",()=>a.reset()),de.addEventListener("change",()=>{a.setScheme(de.value)}),pe.addEventListener("change",()=>{a.setView(pe.value),Cn(a)}),Et.addEventListener("change",()=>a.setSmooth(Et.checked)),Xe.addEventListener("change",()=>{a.camera.autoRotate=Xe.checked}),zr(Ye,a.camera,{isActive:()=>a.usesCamera,onChange:()=>{qe=!0}}),$e.addEventListener("change",()=>{a.setGeometry($e.value),cn(a)}),fe.addEventListener("change",()=>{a.setTestCase(fe.value),ke(a),Ln(a),Mt(a)}),ft.addEventListener("input",()=>{const r=parseFloat(ft.value);a.setKEvap(r),en.textContent=r.toFixed(3)}),pt.addEventListener("input",()=>{const r=parseFloat(pt.value);a.setQSat(r),tn.textContent=r.toFixed(1)}),mt.addEventListener("input",()=>{const r=parseFloat(mt.value);a.setKPrec(r),nn.textContent=r.toFixed(1)}),xe.addEventListener("input",()=>{const r=parseFloat(xe.value);a.setLambda(r),kn.textContent=Bn(a,r)}),Je.addEventListener("click",()=>{Q&&un(!1,a)}),Ze.addEventListener("click",()=>{Q||un(!0,a)});for(const r of["input","change","click"])document.addEventListener(r,()=>{qe=!0});let d=performance.now();function p(r=performance.now()){const u=Math.min((r-d)/1e3,.1);if(d=r,a.usesCamera&&a.camera.update(u)&&(qe=!0),Be&&qe){const k=t.createCommandEncoder({label:"redraw"});a.redraw(k,s.getCurrentTexture().createView()),t.queue.submit([k.finish()])}if(qe=!1,!Be){const k=t.createCommandEncoder({label:"frame"});a.tick(k,gt),a.render(k,s.getCurrentTexture().createView()),t.queue.submit([k.finish()])}const w=a.geometry,A=w.formatTime?w.formatTime(a.simTime):a.simTime.toFixed(1);let P=w.statusInfo?` | ${w.statusInfo()}`:"";if(a.moisture||(P+=" | moisture off"),a.usesCamera){const k=a.camera;P+=` | view ${k.lon.toFixed(0)}°E ${k.lat.toFixed(0)}°N ×${(1/(k.dist-1)).toFixed(1)}${k.roll?` tilt ${k.roll.toFixed(0)}°`:""}`}Ve.textContent=`${f} | ${a.nx}×${a.ny}${P} | t = ${A}`,requestAnimationFrame(p)}requestAnimationFrame(p)}ka().catch(e=>{console.error(e),Ve.textContent=`Error: ${e.message}`});
