(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const i of document.querySelectorAll('link[rel="modulepreload"]'))s(i);new MutationObserver(i=>{for(const n of i)if(n.type==="childList")for(const l of n.addedNodes)l.tagName==="LINK"&&l.rel==="modulepreload"&&s(l)}).observe(document,{childList:!0,subtree:!0});function r(i){const n={};return i.integrity&&(n.integrity=i.integrity),i.referrerPolicy&&(n.referrerPolicy=i.referrerPolicy),i.crossOrigin==="use-credentials"?n.credentials="include":i.crossOrigin==="anonymous"?n.credentials="omit":n.credentials="same-origin",n}function s(i){if(i.ep)return;i.ep=!0;const n=r(i);fetch(i.href,n)}})();const wn=`// Fullscreen quad renderer. Seven display modes:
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
`,vn=`// Passive moisture tracer, FLAT geometry (doubly periodic torus, dx = 1): semi-Lagrangian advection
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
`,_n=`// Two-layer Lax-Friedrichs SWE with Coriolis, beta-plane, and Newtonian relaxation.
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
`,xn=`// Shared Params uniform struct. Single source of truth for the WGSL side; the JS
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

`,Jt=.4,Pn=20,kt=Pn*4,kn={width:[0,"u32"],height:[1,"u32"],dx:[2,"f32"],dt:[3,"f32"],step:[4,"u32"],f:[5,"f32"],H:[6,"f32"],nu4:[7,"f32"],A_eq:[8,"f32"],tau:[9,"f32"],beta:[10,"f32"],gain:[11,"f32"],mode:[12,"u32"],H2:[13,"f32"],g_prime:[14,"f32"],layerMode:[15,"u32"],q_sat:[16,"f32"],h_ref:[17,"f32"],lambda:[18,"f32"]},ie=e=>xn+e;function Sn(e,t,r,s=Jt){const i=e.createBuffer({label:"params",size:kt,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),n=new ArrayBuffer(kt),l=new Uint32Array(n),c=new Float32Array(n);function g(p){for(const[m,o]of Object.entries(p)){const[b,h]=kn[m];(h==="u32"?l:c)[b]=o}}return g({width:t,height:r,dx:1,dt:s}),{buf:i,set:g,upload(){e.queue.writeBuffer(i,0,n)},destroy(){i.destroy()}}}function Zt(e,t,r,s){const i=[],n=(g,p)=>{const m=e.createBuffer({label:g,size:p,usage:GPUBufferUsage.STORAGE});return i.push(m),m},l=r??n("latent-precip-dummy",t*4),c=s??n("latent-diag-dummy",16);return{entries:[{binding:3,resource:{buffer:l}},{binding:4,resource:{buffer:c}}],destroy(){i.forEach(g=>g.destroy())}}}const St=8;function En(e,{bufs:t,paramsBuf:r,nx:s,ny:i,precip:n,diag:l}){const c=Zt(e,s*i,n,l),g=e.createComputePipeline({label:"lf",layout:"auto",compute:{module:e.createShaderModule({label:"lf-compute",code:ie(_n)}),entryPoint:"cs_main"}}),p=g.getBindGroupLayout(0),m=[e.createBindGroup({label:"lf A→B",layout:p,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:t[1]}},...c.entries]}),e.createBindGroup({label:"lf B→A",layout:p,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:t[0]}},...c.entries]})];let o=0;return{tick(b,h){const a=b.beginComputePass({label:"lf"});a.setPipeline(g);for(let u=0;u<h;u++)a.setBindGroup(0,m[o]),a.dispatchWorkgroups(s/St,i/St),o=1-o;a.end()},get readBuf(){return o},needsPrecipMean:!0,setCur(b){o=b},destroy(){c.destroy()}}}const jn=`// Two-layer SWE right-hand side: centered differences, no spatial averaging.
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
`,Bn=`// RK4 stage blend and accumulate.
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
`,Et=8,Tn=256;function Ln(e,{bufs:t,paramsBuf:r,nx:s,ny:i,precip:n,diag:l}){const c=Zt(e,s*i,n,l),g=s*i*6*4,p=s*i*6,m=Math.ceil(p/Tn),o=e.createBuffer({label:"rk4-k",size:g,usage:GPUBufferUsage.STORAGE}),b=e.createBuffer({label:"rk4-stage",size:g,usage:GPUBufferUsage.STORAGE}),h=e.createBuffer({label:"rk4-acc",size:g,usage:GPUBufferUsage.STORAGE}),a=GPUShaderStage.COMPUTE,u=e.createBindGroupLayout({entries:[{binding:0,visibility:a,buffer:{type:"uniform"}},{binding:1,visibility:a,buffer:{type:"read-only-storage"}},{binding:2,visibility:a,buffer:{type:"storage"}},{binding:3,visibility:a,buffer:{type:"read-only-storage"}},{binding:4,visibility:a,buffer:{type:"read-only-storage"}}]}),y=e.createBindGroupLayout({entries:[{binding:0,visibility:a,buffer:{type:"uniform"}},{binding:1,visibility:a,buffer:{type:"read-only-storage"}},{binding:2,visibility:a,buffer:{type:"read-only-storage"}},{binding:3,visibility:a,buffer:{type:"storage"}},{binding:4,visibility:a,buffer:{type:"storage"}}]}),A=e.createPipelineLayout({bindGroupLayouts:[u]}),j=e.createPipelineLayout({bindGroupLayouts:[y]}),q=e.createShaderModule({label:"rhs",code:ie(jn)}),M=e.createShaderModule({label:"blend",code:ie(Bn)}),L=e.createComputePipeline({label:"rhs",layout:A,compute:{module:q,entryPoint:"cs_main"}}),H=e.createComputePipeline({label:"rk4-s1",layout:j,compute:{module:M,entryPoint:"cs_stage1"}}),V=e.createComputePipeline({label:"rk4-s2",layout:j,compute:{module:M,entryPoint:"cs_stage2"}}),_=e.createComputePipeline({label:"rk4-s3",layout:j,compute:{module:M,entryPoint:"cs_stage3"}}),w=e.createComputePipeline({label:"rk4-fin",layout:j,compute:{module:M,entryPoint:"cs_finalize"}}),U=[e.createBindGroup({label:"rhs-0",layout:u,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:o}},...c.entries]}),e.createBindGroup({label:"rhs-1",layout:u,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:o}},...c.entries]})],R=e.createBindGroup({label:"rhs-stage",layout:u,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:b}},{binding:2,resource:{buffer:o}},...c.entries]}),z=[e.createBindGroup({label:"blend-0",layout:y,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:o}},{binding:3,resource:{buffer:b}},{binding:4,resource:{buffer:h}}]}),e.createBindGroup({label:"blend-1",layout:y,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:o}},{binding:3,resource:{buffer:b}},{binding:4,resource:{buffer:h}}]})],C=[e.createBindGroup({label:"fin-0",layout:y,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:o}},{binding:3,resource:{buffer:t[1]}},{binding:4,resource:{buffer:h}}]}),e.createBindGroup({label:"fin-1",layout:y,entries:[{binding:0,resource:{buffer:r}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:o}},{binding:3,resource:{buffer:t[0]}},{binding:4,resource:{buffer:h}}]})];let F=0;const k=[s/Et,i/Et];function G(I){const S=F;let v=I.beginComputePass({label:"k1"});v.setPipeline(L),v.setBindGroup(0,U[S]),v.dispatchWorkgroups(k[0],k[1]),v.end(),v=I.beginComputePass({label:"s1"}),v.setPipeline(H),v.setBindGroup(0,z[S]),v.dispatchWorkgroups(m),v.end(),v=I.beginComputePass({label:"k2"}),v.setPipeline(L),v.setBindGroup(0,R),v.dispatchWorkgroups(k[0],k[1]),v.end(),v=I.beginComputePass({label:"s2"}),v.setPipeline(V),v.setBindGroup(0,z[S]),v.dispatchWorkgroups(m),v.end(),v=I.beginComputePass({label:"k3"}),v.setPipeline(L),v.setBindGroup(0,R),v.dispatchWorkgroups(k[0],k[1]),v.end(),v=I.beginComputePass({label:"s3"}),v.setPipeline(_),v.setBindGroup(0,z[S]),v.dispatchWorkgroups(m),v.end(),v=I.beginComputePass({label:"k4"}),v.setPipeline(L),v.setBindGroup(0,R),v.dispatchWorkgroups(k[0],k[1]),v.end(),v=I.beginComputePass({label:"rk4-fin"}),v.setPipeline(w),v.setBindGroup(0,C[S]),v.dispatchWorkgroups(m),v.end(),F=1-F}return{tick(I,S){for(let v=0;v<S;v++)G(I)},get readBuf(){return F},needsPrecipMean:!0,setCur(I){F=I},destroy(){o.destroy(),b.destroy(),h.destroy(),c.destroy()}}}function Qt(e,t,r){const s=t.nx*t.ny,i=s*6*4,n=[0,1].map(l=>e.createBuffer({label:`state-${l}`,size:i,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}));return{bufs:n,cellCount:s,fieldBytes:i,uploadIC(l){e.queue.writeBuffer(n[0],0,r(l)),e.queue.writeBuffer(n[1],0,new Float32Array(s*6))},destroy(){n.forEach(l=>l.destroy())}}}const en=1,Fn=.9,An=2*Math.PI,qn=(e,t)=>-Math.cos(An*e/t),Cn=e=>Math.cos(2*e);function Gn(e){return{w:new Float64Array(e).fill(1),T:Float64Array.from({length:e},(t,r)=>qn(r,e))}}function Nn(e){return{w:Float64Array.from(e.w),T:Float64Array.from(e.phi,Cn)}}function tn(e){const t=new Float32Array(2*e.w.length);return e.w.forEach((r,s)=>{t[2*s]=r,t[2*s+1]=e.T[s]}),t}const nn=["evap-slider","qsat-slider","prec-slider","lambda-slider"],rn=[6,7,8],Mn={6:5,7:8,8:5},In=[{id:"default",label:"default",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":.3,"tau-slider":300,"H-slider":.25,"H2-slider":.25,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"sigma-slider":.1,"speed-slider":2,"lambda-slider":0},scheme:"lax-friedrichs",layers:2,display:0,moisture:!0},{id:"basic-swe",label:"basic SWE (1 layer, no moisture)",values:{"f-slider":.02,"beta-slider":0,"Aeq-slider":0,"tau-slider":1500,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:0,moisture:!1},{id:"moisture-demo",label:"moisture demo (jets + eddies)",values:{"f-slider":.03,"beta-slider":.002,"Aeq-slider":.3,"tau-slider":1500,"H-slider":.08,"H2-slider":.08,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.003,"prec-slider":2,"qsat-slider":1,"sigma-slider":.2,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:2,display:6,moisture:!0}],jt=256,xe=256;function Rn(e){const t=new Float32Array(xe*4);for(let n=0;n<xe;n++)t[4*n+0]=1,t[4*n+1]=1,t[4*n+2]=1,t[4*n+3]=0;const r=e.createBuffer({label:"metric",size:t.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(r,0,t);const s={id:"flat",label:"flat (torus)",hiddenControls:["omega-slider"],moistureControls:nn,moistureModes:rn,nx:jt,ny:xe,wrapY:!0,dt:Jt,supportsTracer:!0,tracer:{wgsl:vn,rateScale:1,rowInfo:tn(Gn(xe))},defaultGain:5,defaultGainFor(n){return Mn[n]??5},moistureUnit:"per time unit",latentHeating:{max:.1,step:.005,unit:"h₁ per unit q",digits:3},presets:In,metricBuf:r,schemes:{"lax-friedrichs":En,rk4:Ln},defaultScheme:"lax-friedrichs",renderConfig:{wgsl:wn},createState(){return Qt(e,s,i)},destroy(){r.destroy()}};function i(n){const l=jt,c=xe,g=new Float32Array(l*c*6),p=l/2,m=c/2,o=n*l,b=n*c;for(let h=0;h<c;h++)for(let a=0;a<l;a++){const u=(a-p)/o,y=(h-m)/b;g[h*l+a]=Math.exp(-(u*u+y*y))}return g}return s}const $e=`// Shared display code for the sphere geometry's views (T10): concatenated (after params.wgsl) in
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
`,Bt=`// Equirectangular renderer for the sphere geometry (T7c). Shared code (bindings, colormap, scales,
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
`,zn=`// Ray-cast globe for the sphere geometry (T10): one fullscreen pass, no geometry. Shared code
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
`,On=`// Passive moisture tracer, SPHERE geometry (Gaussian lat-lon grid, SI units): semi-Lagrangian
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
`;function an(e,t){return t*(e+1)-t*(t-1)/2}function _t(e){return(e+1)*(e+2)/2}function qe(e){const t=new Float64Array(e),r=new Float64Array(e);for(let s=0;s<Math.ceil(e/2);s++){let i=Math.cos(Math.PI*(s+.75)/(e+.5)),n=1;for(let p=0;p<100;p++){let m=1,o=i;for(let u=2;u<=e;u++){const y=((2*u-1)*i*o-(u-1)*m)/u;m=o,o=y}const b=e===1?i:o,h=e===1?1:m;n=e*(i*b-h)/(i*i-1);const a=b/n;if(i-=a,Math.abs(a)<1e-16)break}let l=1,c=i;for(let p=2;p<=e;p++){const m=((2*p-1)*i*c-(p-1)*l)/p;l=c,c=m}n=e*(i*(e===1?i:c)-(e===1?1:l))/(i*i-1);const g=2/((1-i*i)*n*n)/2;t[s]=-i,t[e-1-s]=i,r[s]=g,r[e-1-s]=g}return{mu:t,w:r}}function Hn(e,t){const r=t.length,s=_t(e),i=new Float64Array(r*s),n=new Float64Array(r*s),l=new Float64Array(e+2);for(let c=0;c<=e;c++){const g=e-c+1,p=r*an(e,c);for(let m=0;m<r;m++){const o=t[m],b=Math.sqrt(Math.max(0,1-o*o));let h=1;for(let u=1;u<=c;u++)h*=Math.sqrt((2*u+1)/(2*u))*b;l[0]=h,l[1]=Math.sqrt(2*c+3)*o*h;for(let u=c+2;u<=e+1;u++){const y=Math.sqrt((4*u*u-1)/(u*u-c*c)),A=Math.sqrt(((u-1)*(u-1)-c*c)/(4*(u-1)*(u-1)-1));l[u-c]=y*(o*l[u-c-1]-A*l[u-c-2])}const a=u=>u<=c?0:Math.sqrt((u*u-c*c)/(4*u*u-1));for(let u=0;u<g;u++){const y=c+u;i[p+m*g+u]=l[u],n[p+m*g+u]=-y*a(y+1)*l[u+1]+(y+1)*a(y)*(u>0?l[u-1]:0)}}}return{P:i,H:n}}function Un(e,t,{f32:r=!1}={}){const{mu:s,w:i}=qe(t);let{P:n,H:l}=Hn(e,s),c=i;return r&&(n=Float64Array.from(Float32Array.from(n)),l=Float64Array.from(Float32Array.from(l)),c=Float64Array.from(Float32Array.from(i))),{T:e,nlat:t,mu:s,w:c,P:n,H:l,ntri:_t(e)}}const Wn=2*Math.PI;function Vn(e,t){const{mu:r,w:s}=qe(e),i=Float64Array.from(r,Math.asin),n=p=>{if(p<0){const m=-1-p;return[-Math.PI-i[m],m,t/2]}if(p>=e){const m=2*e-1-p;return[Math.PI-i[m],m,t/2]}return[i[p],p,0]},l=new Float32Array(4*(e+4)),c=[];for(let p=-2;p<=e+1;p++){const m=n(p);c.push(m),l.set([m[0],m[1],m[2],0],4*(p+2))}const g=Float64Array.from({length:t},(p,m)=>Wn*m/t);return{nlat:e,nlon:t,mu:r,w:s,phi:i,lam:g,rows:c,rowTable:l,row:p=>c[p+2]}}const Dn=`// Spherical shallow-water kernels (T7b): GPU port of the tendency / RK4 / filter of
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
`,$n=`// Batched real FFT, one workgroup per row. Shared-memory radix-2 Cooley-Tukey (DIT).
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
`;function Kn(e,{n:t,batch:r,wg:s=256}){if(t<64||t>512||t&t-1)throw new Error("createFFT: n must be a power of two in [64, 512]");const i=Math.log2(t),n=t/2+1,l=new Float32Array(t);for(let a=0;a<t/2;a++)l[2*a]=Math.cos(2*Math.PI*a/t),l[2*a+1]=Math.sin(2*Math.PI*a/t);const c=e.createBuffer({size:l.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(c,0,l);const g=e.createShaderModule({code:$n}),p=a=>e.createComputePipeline({layout:"auto",compute:{module:g,entryPoint:a,constants:{N:t,LOGN:i,WG:s}}}),m=p("forward_main"),o=p("inverse_main");function b(a,u,y,A){const j=e.createBindGroup({layout:a.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:y}},{binding:1,resource:{buffer:A}},{binding:2,resource:{buffer:c}}]}),q=u.beginComputePass();q.setPipeline(a),q.setBindGroup(0,j),q.dispatchWorkgroups(r),q.end()}function h(a,u,y,A=r){if(A>r)throw new Error("fft.record: rows > batch");const j=a==="forward"?m:o,q=e.createBindGroup({layout:j.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:y}},{binding:2,resource:{buffer:c}}]});return M=>{M.setPipeline(j),M.setBindGroup(0,q),M.dispatchWorkgroups(A)}}return{n:t,batch:r,specFloats:r*n*2,realFloats:r*t,forward:(a,u,y)=>b(m,a,u,y),inverse:(a,u,y)=>b(o,a,u,y),record:h,destroy(){c.destroy()}}}function Yn({T:e,nlat:t,nlon:r}){if(!Number.isInteger(e)||e<1)throw new Error("SHT: T must be a positive integer");if(r<2||r&r-1)throw new Error(`SHT: nlon=${r} must be a power of two`);if(r<3*e+1)throw new Error(`SHT: nlon=${r} < 3T+1=${3*e+1} (aliasing)`);if(t<(3*e+1)/2)throw new Error(`SHT: nlat=${t} < (3T+1)/2=${(3*e+1)/2} (aliasing)`)}const ot={a:6371220,Omega:7292e-8,g:9.80616},Xn={filter:{K:1/(3*3600),p:4}};function Jn(e,t){const{bufs:r,nx:s,ny:i}=t,n=s,l=i,c=t.T??Math.floor((n-1)/3);if(Yn({T:c,nlat:l,nlon:n}),l%2)throw new Error("spectral-swe: nlat must be even (north/south folding in swe-sphere.wgsl)");const g=t.dt,p=t.a??ot.a,m=t.g??ot.g,o=t.filter===void 0?Xn.filter:t.filter,b=Un(c,l),h=_t(c),a=2*h,u=l*n,y=n/2+1,A=l*y*2,j=Math.ceil(3*a/64)*64,q=Kn(e,{n,batch:5*l,wg:Math.min(256,Math.max(64,n/2))}),M=[],L=(d,x,B)=>{const N=e.createBuffer({label:"sswe-"+d,size:Math.max(16,x*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});return B&&e.queue.writeBuffer(N,0,B),M.push(N),N},H=new Float32Array(2*b.P.length);for(let d=0;d<b.P.length;d++)H[2*d]=b.P[d],H[2*d+1]=b.H[d];const V=new Float32Array(4*(l+h)),_=Float64Array.from(b.mu,d=>Math.sqrt(1-d*d));for(let d=0;d<l;d++){const x=b.w[d],B=_[d];V.set([x/n,x/(p*B*n),n/(p*B),n],4*d)}for(let d=0;d<=c;d++)for(let x=d;x<=c;x++){const B=an(c,d)+x-d,N=-x*(x+1)/(p*p),$=o?Math.exp(-g*o.K*Math.pow(x*(x+1)/(c*(c+1)),o.p)):1;V.set([N,x===0?0:1/N,$,d],4*(l+B))}const w={tab:L("tab",H.length,H),consts:L("consts",V.length,V),state:L("state",3*a),work:L("work",3*j+4*7*a),cas:L("case",2*a+4),phisGrid:L("phisGrid",u),fgrid:L("fgrid",u),specIn:L("specIn",4*A),gridG:L("gridG",4*u),gridP:L("gridP",5*u),specOut:L("specOut",5*A)},U={A:0,B:j,acc:2*j,dbg:3*j},R=e.createBuffer({label:"sswe-prm",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(R,0,new Float32Array([g,m,0,0])),M.push(R);const z=t.precip??L("precip-dummy",u),C=t.precipRateScale??1;let F=0;const k=e.createShaderModule({label:"swe-sphere",code:`const TRUNC: u32 = ${c}u;
const NLAT: u32 = ${l}u;
const NLON: u32 = ${n}u;
const SLOT: u32 = ${j}u;
`+Dn}),G=(d,x)=>e.createComputePipeline({label:d,layout:"auto",compute:{module:k,entryPoint:d,constants:x}}),I=(d,x)=>e.createBindGroup({layout:d.getBindGroupLayout(0),entries:Object.entries(x).map(([B,N])=>({binding:+B,resource:N instanceof GPUBuffer?{buffer:N}:N}))}),S=(d,x,B,N=1)=>{const $=I(d,x);return _e=>{_e.setPipeline(d),_e.setBindGroup(0,$),_e.dispatchWorkgroups(B,N)}},v=[Math.ceil(h/64)],D=Math.ceil(u/256),J=d=>({buffer:w.work,offset:d*4,size:3*a*4}),T=G("inv_leg"),K=G("pointwise"),O=G("ic_pw"),se=G("ic_leg"),oe=G("write_out"),re=d=>S(T,{0:w.tab,1:w.consts,3:d,4:w.specIn},Math.ceil(l/64),c+1),E={invS:re(w.state),invA:re(J(U.A)),invB:re(J(U.B)),fftI:q.record("inverse",w.specIn,w.gridG,4*l),pw:S(K,{5:w.gridG,6:w.fgrid,7:w.gridP},D),fftF:q.record("forward",w.gridP,w.specOut,5*l),out:S(oe,{2:R,5:w.gridG,11:w.cas,17:w.phisGrid,18:r[0]},D),icPw:S(O,{2:R,12:r[0],13:w.gridP,14:w.fgrid},D),icFft:q.record("forward",w.gridP,w.specOut,4*l),icLeg:S(se,{0:w.tab,1:w.consts,8:w.specOut,15:w.state,16:w.cas},...v),srcPw:S(G("src_pw"),{2:R,19:z,13:w.gridP},D),srcFft:q.record("forward",w.gridP,w.specOut,l),srcLeg:S(G("src_leg"),{0:w.tab,1:w.consts,8:w.specOut,16:w.cas},...v)},he=[E.srcPw,E.srcFft,E.srcLeg],be=(d,x=!1)=>[0,1,2,3].map(B=>S(G("fwd_tend",{STAGE:B,KEEP:d?1:0,LATENT:x?1:0}),{0:w.tab,1:w.consts,2:R,8:w.specOut,9:w.state,10:w.work,11:w.cas},Math.ceil(h/16))),le=be(!1),De=[[le,null],[null,null]],ye=(d,x)=>{var B,N;return(B=De[+d])[N=+x]??(B[N]=be(d,x))},we=d=>[E.pw,E.fftF,d[0],E.invB,E.fftI,E.pw,E.fftF,d[1],E.invA,E.fftI,E.pw,E.fftF,d[2],E.invB,E.fftI,E.pw,E.fftF,d[3],E.invS,E.fftI],ve=we(le);let Ce=null;const te=()=>F!==0,Ge=()=>te()?Ce??(Ce=[...he,...we(ye(!1,!0))]):ve;function Z(d,x,B){const N=d.beginComputePass({label:B});for(const $ of x)$(N);N.end()}function f(){const d=e.createCommandEncoder({label:"sswe-init"});Z(d,[E.icPw,E.icFft,E.icLeg],"sswe-analyse-ic"),d.clearBuffer(w.work,U.A*4,3*a*4),d.copyBufferToBuffer(w.cas,0,w.work,(U.A+2*a)*4,a*4),Z(d,[E.invA,E.fftI],"sswe-synth-phis"),d.copyBufferToBuffer(w.gridG,3*u*4,w.phisGrid,0,u*4),Z(d,[E.invS,E.fftI,E.out],"sswe-synth-ic"),e.queue.submit([d.finish()])}f();const P={T:c,nlat:l,nlon:n,a:p,g:m,dt:g,ntri:h,SF:a,NG:u,SLOT:j,offs:U,buffers:w,dispatches:{...E,fwd:le},loadCase({PhiBar:d,phisSpec:x,phisGrid:B,fGrid:N}){const $=new Float32Array(a+4);$.set(x),$[a]=d,e.queue.writeBuffer(w.cas,0,$),e.queue.writeBuffer(w.phisGrid,0,Float32Array.from(B)),e.queue.writeBuffer(w.fgrid,0,Float32Array.from(N))},loadState({zeta:d,delta:x,phi:B}){const N=new Float32Array(3*a);N.set(d,0),N.set(x,a),N.set(B,2*a),e.queue.writeBuffer(w.state,0,N);const $=e.createCommandEncoder();Z($,[E.invS,E.fftI],"sswe-load"),e.queue.submit([$.finish()])},encodeStage0(d,x=!0){const B=ye(x,te());Z(d,[...te()?he:[],E.pw,E.fftF,B[0]],"sswe-stage0")},encodeStep(d,x=!0){Z(d,[...te()?he:[],...we(ye(x,te()))],"sswe-step")},encodeOutput(d){Z(d,[E.out],"sswe-out")}};return{tick(d,x=1){const B=d.beginComputePass({label:"spectral-swe"}),N=Ge();for(let $=0;$<x;$++)for(const _e of N)_e(B);E.out(B),B.end()},get readBuf(){return 0},setLambda(d){F=d,e.queue.writeBuffer(R,8,new Float32Array([m*d*C]))},get lambda(){return F},refreshCoriolis(){const d=e.createCommandEncoder({label:"sswe-refresh-f"});Z(d,[E.icPw],"sswe-refresh-f"),e.queue.submit([d.finish()])},setCur(d){d===0&&f()},destroy(){for(const d of M)d.destroy();q.destroy()},get dispatchesPerStep(){return Ge().length},dispatchesPerTick(d=1){return d*this.dispatchesPerStep+1},T:c,dt:g,debug:P}}const Zn=86400,lt={a:6371220,Omega:7292e-8,g:9.80616},Tt=[{id:"ws2",label:"WS2: steady zonal flow"},{id:"ws2-tilt",label:"WS2: steady flow, tilted 45°"},{id:"ws5",label:"WS5: flow over a mountain"},{id:"bump",label:"height bump, resting sphere"}],ue={H0:5960,amp:300,lon:Math.PI,lat:Math.PI/6,radiusPerSigma:2};function Qn(e,{nlat:t,nlon:r,sigma:s=.1,omegaScale:i=1,bumpDepth:n=ue.H0}){const{a:l,g:c}=lt,g=lt.Omega*i,{mu:p,w:m}=qe(t),o=t*r,b=new Float64Array(o),h=new Float64Array(o),a=new Float64Array(o),u=new Float64Array(o),y=new Float64Array(o),A=e==="ws2"||e==="ws2-tilt",j=e==="ws5",q=e==="bump";if(!A&&!j&&!q)throw new Error(`makeSphereIC: unknown case '${e}'`);const M=e==="ws2-tilt"?Math.PI/4:0,L=j?20:2*Math.PI*l/(12*Zn),H=j?c*5960:29400,V=Math.PI/9,_=3*Math.PI/2,w=Math.PI/6,U=ue.radiusPerSigma*s;for(let C=0;C<t;C++){const F=Math.asin(p[C]);for(let k=0;k<r;k++){const G=C*r+k,I=2*Math.PI*k/r;if(q){const v=Math.sin(F)*Math.sin(ue.lat)+Math.cos(F)*Math.cos(ue.lat)*Math.cos(I-ue.lon),D=Math.acos(Math.max(-1,Math.min(1,v)));b[G]=n+ue.amp*Math.exp(-(D/U)*(D/U)),y[G]=2*g*Math.sin(F);continue}h[G]=L*(Math.cos(M)*Math.cos(F)+Math.sin(M)*Math.cos(I)*Math.sin(F)),a[G]=-L*Math.sin(M)*Math.sin(I);const S=-Math.cos(I)*Math.cos(F)*Math.sin(M)+Math.sin(F)*Math.cos(M);if(b[G]=(H-(l*g*L+L*L/2)*S*S)/c,y[G]=2*g*S,j){const v=Math.min(V,Math.sqrt((I-_)**2+(F-w)**2));u[G]=2e3*(1-v/V)}}}let R=0;for(let C=0;C<t;C++)for(let F=0;F<r;F++)R+=m[C]*b[C*r+F]/r;const z=new Float32Array(6*o);return z.set(b,0),z.set(h,o),z.set(a,2*o),z.set(u,4*o),z.set(y,5*o),{data:z,meanDepth:R,grid:{h:b,u:h,v:a,hs:u,f:y}}}function er(e,{nlat:t,nlon:r,omegaScale:s=1}){const i=lt.Omega*s,{mu:n}=qe(t),l=e==="ws2-tilt"?Math.PI/4:0,c=new Float32Array(t*r);for(let g=0;g<t;g++){const p=Math.asin(n[g]);for(let m=0;m<r;m++){const o=2*Math.PI*m/r,b=e==="bump"?Math.sin(p):-Math.cos(o)*Math.cos(p)*Math.sin(l)+Math.sin(p)*Math.cos(l);c[g*r+m]=2*i*b}}return c}const Lt=42,Q=64,ce=128,Ke=600,tr=86400,nr=3600,Ft={bump:25,ws2:5,"ws2-tilt":5,ws5:5};function rr(e){const{a:t,Omega:r}=ot,{mu:s}=qe(Q),i=Vn(Q,ce),n=new Float32Array(Q*4);for(let a=0;a<Q;a++){const u=Math.sqrt(1-s[a]*s[a]);n.set([t*u*2*Math.PI/ce,t*Math.PI/Q,u,2*r*s[a]],4*a)}const l=e.createBuffer({label:"metric",size:n.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(l,0,n);let c="bump",g=0,p=5960,m=1,o=null;const b={id:"sphere",label:"sphere (spectral)",nx:ce,ny:Q,wrapY:!1,dt:Ke,aspect:2,supportsTracer:!0,tracer:{wgsl:On,rateScale:1/nr,radius:t,table:i.rowTable,rowInfo:tn(Nn(i))},get defaultGain(){return Ft[c]??5},defaultGainFor(a){return a>=6?5:Ft[c]??5},moistureUnit:"per model hour",latentHeating:{max:1500,step:50,unit:"m per unit q",digits:0},presets:[],metricBuf:l,schemes:{"spectral-swe":(a,u)=>Jn(a,{...u,T:Lt,dt:Ke})},defaultScheme:"spectral-swe",renderConfig:{wgsl:$e+Bt},views:[{id:"map",label:"map",aspect:2,smooth:!1,camera:!1,wgsl:$e+Bt},{id:"globe",label:"globe",aspect:1,smooth:!0,camera:!0,wgsl:$e+zn}],defaultView:"globe",moistureControls:nn,moistureModes:rn,get hiddenControls(){const a=["H2-slider","gp-slider","f-slider","beta-slider","Aeq-slider","tau-slider","nu4-slider","layers-group","scheme-select"];return c!=="bump"&&a.push("sigma-slider","H-slider"),a},sliders:{"H-slider":{min:500,max:1e4,step:100,get value(){return p},name:"mean depth",hint:"(m, resets run)",title:"Resting depth of the height-bump case (metres). Changing it resets the run (like σ). WS2/WS5 define their own depths.",fmt:a=>String(Math.round(a)),set(a){p=a}},"omega-slider":{get value(){return m},fmt:a=>a.toFixed(2),set(a){if(m=a,!o)return;const u=er(c,{nlat:Q,nlon:ce,omegaScale:m});e.queue.writeBuffer(o.bufs[0],5*Q*ce*4,u)}}},displayModes:[{value:"0",text:"h anomaly (h − mean depth)"},{value:"1",text:"vorticity ζ"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],testCases:Tt,get testCase(){return c},setTestCase(a){if(!Tt.some(u=>u.id===a))throw new Error(`unknown sphere test case '${a}'`);c=a},paramOverrides(){return{h_ref:g}},formatTime(a){return(a/tr).toFixed(2)+" d"},statusInfo(){return`T${Lt} ${c} Ω×${m.toFixed(2)} dt=${Ke}s`},createState(){return o=Qt(e,b,h)},destroy(){l.destroy()}};function h(a){const u=Qn(c,{nlat:Q,nlon:ce,sigma:a,omegaScale:m,bumpDepth:p});return g=u.meanDepth,u.data}return b}const ut={flat:Rn,sphere:rr},ar=`// Tracer post-advection passes, BOTH geometries (docs/SPEC-T8-tracers.md, T8b). Float64 reference:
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
`,Ne=8;function ir(e,t,r,s,i){const n=GPUShaderStage.COMPUTE,{nx:l,ny:c}=t,g=t.tracer,p=l*c,m=[0,1].map(T=>e.createBuffer({label:`tracer-${T}`,size:p*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})),o=e.createBuffer({label:"tracer-params",size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),b=g.table??new Float32Array(4),h=e.createBuffer({label:"tracer-table",size:Math.max(16,b.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(h,0,b);const a=e.createBuffer({label:"tracer-precip",size:p*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),u=e.createBuffer({label:"tracer-accum",size:p*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),y=e.createBuffer({label:"tracer-diag",size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),A=e.createBuffer({label:"tracer-pmean-part",size:2*64*4,usage:GPUBufferUsage.STORAGE}),j=g.rowInfo,q=e.createBuffer({label:"tracer-rows",size:Math.max(16,j.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(q,0,j);const M=new Float32Array(8);let L=1;function H({k_evap:T,k_prec:K,q_sat:O,fixer:se}){se!==void 0&&(L=se?1:0),M.set([T,K,O,g.rateScale??1,g.radius??0,en,Fn,L]),e.queue.writeBuffer(o,0,M)}H(i);const V=e.createBindGroupLayout({entries:[{binding:0,visibility:n,buffer:{type:"uniform"}},{binding:1,visibility:n,buffer:{type:"read-only-storage"}},{binding:2,visibility:n,buffer:{type:"read-only-storage"}},{binding:3,visibility:n,buffer:{type:"storage"}},{binding:4,visibility:n,buffer:{type:"uniform"}},{binding:5,visibility:n,buffer:{type:"read-only-storage"}}]}),_=e.createBindGroupLayout({entries:[{binding:0,visibility:n,buffer:{type:"uniform"}},{binding:1,visibility:n,buffer:{type:"uniform"}},{binding:2,visibility:n,buffer:{type:"read-only-storage"}},{binding:3,visibility:n,buffer:{type:"storage"}},{binding:4,visibility:n,buffer:{type:"storage"}},{binding:5,visibility:n,buffer:{type:"storage"}},{binding:6,visibility:n,buffer:{type:"read-only-storage"}},{binding:7,visibility:n,buffer:{type:"storage"}},{binding:8,visibility:n,buffer:{type:"storage"}}]}),w=e.createShaderModule({label:"tracer-post",code:ie(ar)}),U=T=>e.createComputePipeline({label:"tracer-"+T,layout:e.createPipelineLayout({bindGroupLayouts:[_]}),compute:{module:w,entryPoint:T}}),R=U("cs_reduce"),z=U("cs_apply"),C=U("cs_pmean_part"),F=U("cs_pmean_final"),k=64,G=T=>{T.setPipeline(C),T.dispatchWorkgroups(k),T.setPipeline(F),T.dispatchWorkgroups(1)},I=e.createComputePipeline({label:"tracer",layout:e.createPipelineLayout({bindGroupLayouts:[V]}),compute:{module:e.createShaderModule({label:"tracer",code:ie(g.wgsl)}),entryPoint:"cs_main"}}),S=[0,1].map(T=>[0,1].map(K=>e.createBindGroup({label:`tracer-tc${T}-sc${K}`,layout:V,entries:[{binding:0,resource:{buffer:s.buf}},{binding:1,resource:{buffer:r.bufs[K]}},{binding:2,resource:{buffer:m[T]}},{binding:3,resource:{buffer:m[1-T]}},{binding:4,resource:{buffer:o}},{binding:5,resource:{buffer:h}}]}))),v=[0,1].map(T=>e.createBindGroup({label:`tracer-post-tc${T}`,layout:_,entries:[{binding:0,resource:{buffer:s.buf}},{binding:1,resource:{buffer:o}},{binding:2,resource:{buffer:m[T]}},{binding:3,resource:{buffer:m[1-T]}},{binding:4,resource:{buffer:a}},{binding:5,resource:{buffer:y}},{binding:6,resource:{buffer:q}},{binding:7,resource:{buffer:u}},{binding:8,resource:{buffer:A}}]}));let D=0,J=!1;return{bufs:m,precip:a,accum:u,diag:y,get cur(){return D},setParams:H,setMeanNeeded(T){if(T&&!J){const K=e.createCommandEncoder({label:"tracer-pmean-refresh"}),O=K.beginComputePass({label:"tracer-pmean"});O.setBindGroup(0,v[D]),G(O),O.end(),e.queue.submit([K.finish()])}J=!!T},get meanNeeded(){return J},tick(T,K){const O=T.beginComputePass({label:"tracer"});O.setPipeline(I),O.setBindGroup(0,S[D][K]),O.dispatchWorkgroups(Math.ceil(l/Ne),Math.ceil(c/Ne)),O.setPipeline(R),O.setBindGroup(0,v[D]),O.dispatchWorkgroups(1),O.setPipeline(z),O.dispatchWorkgroups(Math.ceil(l/Ne),Math.ceil(c/Ne)),J&&G(O),O.end(),D=1-D},reset(){e.queue.writeBuffer(m[0],0,new Float32Array(p)),e.queue.writeBuffer(m[1],0,new Float32Array(p)),e.queue.writeBuffer(a,0,new Float32Array(p)),e.queue.writeBuffer(u,0,new Float32Array(p)),e.queue.writeBuffer(y,0,new Float32Array(4)),D=0},destroy(){m.forEach(T=>T.destroy()),o.destroy(),h.destroy(),a.destroy(),u.destroy(),y.destroy(),q.destroy(),A.destroy()}}}function sr(e,t,r,s,i,n){return r.views?lr(e,t,r,s,i,n):or(e,t,r,s,i,n)}function or(e,t,r,s,i,n){const l=e.createShaderModule({label:"render",code:ie(r.renderConfig.wgsl)}),c=e.createRenderPipeline({label:"render",layout:"auto",vertex:{module:l,entryPoint:"vs"},fragment:{module:l,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}}),g=c.getBindGroupLayout(0),p=[0,1].map(m=>[0,1].map(o=>e.createBindGroup({label:`render-s${m}-t${o}`,layout:g,entries:[{binding:0,resource:{buffer:n.buf}},{binding:1,resource:{buffer:s.bufs[m]}},{binding:2,resource:{buffer:i.bufs[o]}},{binding:3,resource:{buffer:i.precip}},{binding:4,resource:{buffer:i.accum}}]})));return{destroy(){},setView(){},draw(m,o,b){const h=m.beginRenderPass({colorAttachments:[{view:o,clearValue:{r:.03,g:.18,b:.42,a:1},loadOp:"clear",storeOp:"store"}]});h.setPipeline(c),h.setBindGroup(0,p[b][i.cur]),h.draw(6),h.end()}}}function lr(e,t,r,s,i,n){const l=GPUShaderStage.FRAGMENT,c=e.createBindGroupLayout({label:"render-views",entries:[{binding:0,visibility:l,buffer:{type:"uniform"}},{binding:1,visibility:l,buffer:{type:"read-only-storage"}},{binding:2,visibility:l,buffer:{type:"read-only-storage"}},{binding:3,visibility:l,buffer:{type:"read-only-storage"}},{binding:4,visibility:l,buffer:{type:"read-only-storage"}},{binding:5,visibility:l,buffer:{type:"uniform"}},{binding:6,visibility:l,buffer:{type:"read-only-storage"}}]}),g=e.createPipelineLayout({bindGroupLayouts:[c]}),p={};for(const h of r.views){const a=e.createShaderModule({label:`render-${h.id}`,code:ie(h.wgsl)});p[h.id]=e.createRenderPipeline({label:`render-${h.id}`,layout:g,vertex:{module:a,entryPoint:"vs"},fragment:{module:a,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}})}const m=e.createBuffer({label:"render-view",size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),o=[0,1].map(h=>[0,1].map(a=>e.createBindGroup({label:`render-s${h}-t${a}`,layout:c,entries:[{binding:0,resource:{buffer:n.buf}},{binding:1,resource:{buffer:s.bufs[h]}},{binding:2,resource:{buffer:i.bufs[a]}},{binding:3,resource:{buffer:i.precip}},{binding:4,resource:{buffer:i.accum}},{binding:5,resource:{buffer:m}},{binding:6,resource:{buffer:r.metricBuf}}]})));let b=r.defaultView??r.views[0].id;return{destroy(){m.destroy()},setView(h){if(!p[h])throw new Error(`unknown view '${h}'`);b=h},draw(h,a,u,y){e.queue.writeBuffer(m,0,y);const A=h.beginRenderPass({colorAttachments:[{view:a,clearValue:{r:.012,g:.014,b:.024,a:1},loadOp:"clear",storeOp:"store"}]});A.setPipeline(p[b]),A.setBindGroup(0,o[u][i.cur]),A.draw(6),A.end()}}}const ee=Math.PI/180,sn=Math.tan(20*ee),At=1.25,qt=8,ct=3.2,ur=.15,cr=8,Ct={lon:0,lat:20,roll:0,dist:ct},de=(e,t,r)=>Math.min(r,Math.max(t,e)),Pe=e=>((e+180)%360+360)%360-180,Gt=(e,t)=>e[0]*t[0]+e[1]*t[1]+e[2]*t[2];function dr(e,t){const r=e*ee,s=t*ee;return[Math.cos(s)*Math.cos(r),Math.cos(s)*Math.sin(r),Math.sin(s)]}function on(e,t){const r=e*ee,s=t*ee;return{radial:dr(e,t),east:[-Math.sin(r),Math.cos(r),0],north:[-Math.sin(s)*Math.cos(r),-Math.sin(s)*Math.sin(r),Math.cos(s)]}}function dt({lon:e,lat:t,roll:r=0,dist:s}){const{radial:i,east:n,north:l}=on(e,t),c=r*ee,g=Math.cos(c),p=Math.sin(c),m=[0,1,2].map(b=>n[b]*g+l[b]*p),o=[0,1,2].map(b=>l[b]*g-n[b]*p);return{right:m,up:o,fwd:i.map(b=>-b),dist:s}}function fr(e,{aspect:t=1,interp:r=!1,graticule:s}={}){const{right:i,up:n,fwd:l,dist:c}=dt(e),g=new Float32Array(16);return g.set(i,0),g.set(n,4),g[7]=sn,g.set(l,8),g[11]=c,g[12]=r?1:0,g[13]=s??pr(c),g[14]=t,g}function pr(e){const t=de((ct*2-e)/(ct*2-1.6),0,1);return .06+.09*t*t*(3-2*t)}function mr(e={}){const t={...Ct,...e};let r=0,s=0;t.autoRotate=!1,t.dragging=!1;const i={state:t,get lon(){return t.lon},get lat(){return t.lat},get roll(){return t.roll},get dist(){return t.dist},get autoRotate(){return t.autoRotate},set autoRotate(n){t.autoRotate=!!n},reset(){Object.assign(t,Ct),r=s=0},set(n){n.lon!==void 0&&(t.lon=Pe(n.lon)),n.lat!==void 0&&(t.lat=de(n.lat,-90,90)),n.roll!==void 0&&(t.roll=n.roll),n.dist!==void 0&&(t.dist=de(n.dist,At,qt)),r=s=0},basis:()=>dt(t),uniform:n=>fr(t,n),radPerPixel(n){return 2*sn*(t.dist-1)/n},drag(n,l,c){const g=i.radPerPixel(c),{right:p,up:m}=dt(t),{east:o,north:b}=on(t.lon,t.lat),h=[0,1,2].map(y=>-n*g*p[y]+l*g*m[y]),a=Gt(h,o)/Math.max(Math.cos(t.lat*ee),ur)/ee,u=Gt(h,b)/ee;return t.lon=Pe(t.lon+a),t.lat=de(t.lat+u,-90,90),{dlon:a,dlat:u}},noteDrag(n,l,c){if(c<=0)return;const g=Math.min(1,c/.08);r+=(n/c-r)*g,s+=(l/c-s)*g},startDrag(){t.dragging=!0,r=s=0},endDrag(n=0){t.dragging=!1,(n>.12||Math.hypot(r,s)<5)&&(r=s=0)},rollBy(n){t.roll=Pe(t.roll+n)},zoom(n){t.dist=de(1+(t.dist-1)*n,At,qt)},update(n){if(t.dragging)return!1;let l=!1;if(r!==0||s!==0){t.lon=Pe(t.lon+r*n),t.lat=de(t.lat+s*n,-90,90),(t.lat===90||t.lat===-90)&&(s=0);const c=Math.exp(-3*n);r*=c,s*=c,Math.hypot(r,s)<.5&&(r=s=0),l=!0}return t.autoRotate&&(t.lon=Pe(t.lon-cr*n),l=!0),l}};return i}function gr(e,t,r,s="flat"){let i=0,n=0,l=.25,c=.25,g=.02,p=.1,m=.01,o=.3,b=300,h=0,a=5,u=0,y=1,A=.01,j=2,q=1,M=!0,L=0,H=!0;const V=()=>H?L:0;let _,w,U,R,z,C,F,k,G;const I=mr();let S=null,v=!1;function D(f){var P;S=((P=_.views)==null?void 0:P.find(d=>d.id===f))??null,v=(S==null?void 0:S.smooth)??!1,S&&F.setView(S.id)}function J(f){var x,B;const P=_.schemes[f];if(!P)throw new Error(`scheme '${f}' not available for geometry '${_.id}'`);const d=P(e,{bufs:R.bufs,paramsBuf:z.buf,metricBuf:_.metricBuf,nx:w,ny:U,precip:C.precip,diag:C.diag,precipRateScale:((x=_.tracer)==null?void 0:x.rateScale)??1});return(B=d.setLambda)==null||B.call(d,V()),d}function T(){re(),C.setMeanNeeded(V()!==0&&!!k.needsPrecipMean)}function K(f,P){var x;const d=ut[f];if(!d)throw new Error(`unknown geometry '${f}'`);_=d(e),{nx:w,ny:U}=_,R=_.createState(),z=Sn(e,w,U,_.dt),C=ir(e,_,R,z,{k_evap:A,k_prec:j,q_sat:q,fixer:M}),F=sr(e,t,_,R,C,z),D(_.defaultView??((x=_.views)==null?void 0:x[0].id)),R.uploadIC(p),C.reset(),a=O(u),G=P&&_.schemes[P]?P:_.defaultScheme,k=J(G),T()}function O(f){var P;return((P=_.defaultGainFor)==null?void 0:P.call(_,f))??_.defaultGain??a}function se(){var f;k.destroy(),(f=F.destroy)==null||f.call(F),C.destroy(),R.destroy(),z.destroy(),_.destroy()}const oe=()=>C.setParams({k_evap:A,k_prec:j,q_sat:q,fixer:M});K(s,r);function re(){z.set({step:i,f:n,H:l,nu4:m,A_eq:o,tau:b,beta:h,gain:a,mode:u,H2:c,g_prime:g,layerMode:y,lambda:V(),q_sat:q*Math.exp(en)}),_.paramOverrides&&z.set(_.paramOverrides()),z.upload()}function E(f,P=1){if(re(),_.supportsTracer===!1){k.tick(f,P),i+=P;return}if(!H){k.tick(f,P),i+=P;return}for(let d=0;d<P;d++)k.tick(f,1),C.tick(f,k.readBuf);i+=P}function he(f,P){re(),be(f,P)}function be(f,P){F.draw(f,P,k.readBuf,S&&I.uniform({aspect:S.aspect,interp:v}))}function le(){i=0,R.uploadIC(p),k.setCur(0),C.reset()}function De(f){if(!_.setTestCase)throw new Error(`geometry '${_.id}' has no test cases`);_.setTestCase(f),a=O(u),le()}function ye(f,P){var x,B;const d=(x=_.sliders)==null?void 0:x[f];if(!d)throw new Error(`geometry '${_.id}' has no parameter '${f}'`);d.set(P),(B=k.refreshCoriolis)==null||B.call(k)}function we(f){var P;if(!((P=_.views)!=null&&P.some(d=>d.id===f)))throw new Error(`geometry '${_.id}' has no view '${f}'`);D(f)}const ve=f=>{var P;return!!((P=_.moistureModes)!=null&&P.includes(f))},Ce=f=>!H&&ve(f)?0:f;function te(f){u=Ce(f),a=O(u)}function Ge(f){const P=k.readBuf;k.destroy(),k=J(f),G=f,k.setCur(P),T()}function Z(f){if(!ut[f])throw new Error(`unknown geometry '${f}'`);const P=G;return se(),i=0,L=0,K(f,P),G}return{tick:E,render:be,redraw:he,reset:le,setScheme:Ge,setGeometry:Z,setTestCase:De,setGeometryParam:ye,setView:we,get nx(){return w},get ny(){return U},get geometry(){return _},get views(){return _.views??null},get view(){return(S==null?void 0:S.id)??null},get camera(){return I},get usesCamera(){return!!(S!=null&&S.camera)},get aspect(){return(S==null?void 0:S.aspect)??_.aspect??1},get readBuf(){return k.readBuf},get smooth(){return v},setSmooth(f){v=!!f},get scheme(){return G},get testCase(){return _.testCase},setF(f){n=f},setH(f){l=f},setH2(f){c=f},setGPrime(f){g=f},setSigma(f){p=f},setNu4(f){m=f},setAEq(f){o=f},setTau(f){b=f},setBeta(f){h=f},setGain(f){a=f},setMode(f){u=Ce(f)},setDisplayMode:te,setLayerMode(f){y=f},setKEvap(f){A=f,oe()},setMassFixer(f){M=!!f,oe()},setKPrec(f){j=f,oe()},setQSat(f){q=f,oe()},setLambda(f){var P;L=f,(P=k.setLambda)==null||P.call(k,V()),T()},setMoisture(f){var P;f=!!f,f!==H&&(H=f,C.reset(),(P=k.setLambda)==null||P.call(k,V()),T(),!f&&ve(u)&&te(0))},get moisture(){return H},get hiddenControls(){return[..._.hiddenControls??[],...H?[]:_.moistureControls??[]]},isModeAvailable(f){return H||!ve(f)},get step(){return i},get simTime(){return i*_.dt},get f(){return n},get H(){return l},get H2(){return c},get g_prime(){return g},get sigma(){return p},get nu4(){return m},get A_eq(){return o},get tau(){return b},get beta(){return h},get gain(){return a},get mode(){return u},get layerMode(){return y},get k_evap(){return A},get tracer(){return C},get k_prec(){return j},get q_sat(){return q},get lambda(){return L}}}function hr(e,t,{isActive:r,onChange:s}){const i=new Map;let n=0,l=0,c=0,g=0,p={t:-1e9,x:0,y:0};const m=()=>e.getBoundingClientRect(),o=()=>m().height,b=()=>{const[a,u]=[...i.values()];return Math.hypot(a.x-u.x,a.y-u.y)};e.addEventListener("pointerdown",a=>{r()&&(e.setPointerCapture(a.pointerId),i.set(a.pointerId,{x:a.clientX,y:a.clientY}),i.size===1?(t.startDrag(),c=0,g=l=a.timeStamp):i.size===2&&(n=b(),c=1e9),a.preventDefault())}),e.addEventListener("pointermove",a=>{const u=i.get(a.pointerId);if(!u||!r())return;const y=a.clientX-u.x,A=a.clientY-u.y;if(u.x=a.clientX,u.y=a.clientY,i.size===1&&a.shiftKey)c+=Math.abs(y)+Math.abs(A),t.rollBy(y*.4);else if(i.size===1){c+=Math.abs(y)+Math.abs(A);const{dlon:j,dlat:q}=t.drag(y,A,o());t.noteDrag(j,q,(a.timeStamp-l)/1e3),l=a.timeStamp}else if(i.size===2){const j=b();n>0&&j>0&&t.zoom(n/j),n=j}s()});const h=a=>{i.delete(a.pointerId)&&(i.size===0?(t.endDrag((a.timeStamp-l)/1e3),a.type==="pointerup"&&c<8&&a.timeStamp-g<350&&(a.timeStamp-p.t<400&&Math.hypot(a.clientX-p.x,a.clientY-p.y)<30?(t.reset(),p.t=-1e9,s()):p={t:a.timeStamp,x:a.clientX,y:a.clientY})):i.size===1&&(n=0,c=1e9,t.startDrag()))};e.addEventListener("pointerup",h),e.addEventListener("pointercancel",h),e.addEventListener("wheel",a=>{if(!r())return;a.preventDefault();const u=a.deltaMode===1?a.deltaY*16:a.deltaMode===2?a.deltaY*400:a.deltaY;t.zoom(Math.exp(u*.0015)),s()},{passive:!1})}const Me=document.getElementById("status"),Nt=document.getElementById("pause-btn"),br=document.getElementById("reset-btn"),ne=document.getElementById("scheme-select"),Ie=document.getElementById("geometry-select"),ft=document.getElementById("speed-slider"),yr=document.getElementById("speed-val"),Ye=document.getElementById("sigma-slider"),Mt=document.getElementById("sigma-val"),W=document.getElementById("H-slider"),xt=document.getElementById("H-val"),ae=document.getElementById("H2-slider"),wr=document.getElementById("H2-val"),vr=document.getElementById("cbt-val"),_r=document.getElementById("c1-val"),ze=document.getElementById("c1-display"),fe=document.getElementById("gp-slider"),xr=document.getElementById("gp-val"),Pr=document.getElementById("c2-val"),Ee=document.getElementById("f-slider"),kr=document.getElementById("f-val"),Sr=document.getElementById("lr-val"),Xe=document.getElementById("nu4-slider"),It=document.getElementById("nu4-val"),Je=document.getElementById("Aeq-slider"),Rt=document.getElementById("Aeq-val"),Ze=document.getElementById("tau-slider"),zt=document.getElementById("tau-val"),Qe=document.getElementById("beta-slider"),Ot=document.getElementById("beta-val"),Y=document.getElementById("display-select"),Re=document.getElementById("gain-slider"),pt=document.getElementById("gain-val"),pe=document.getElementById("case-select"),Er=document.getElementById("case-label"),jr=document.getElementById("case-sep"),Oe=document.getElementById("canvas"),Br=Oe.width,me=document.getElementById("view-select"),Tr=document.getElementById("view-label"),Lr=document.getElementById("view-sep"),mt=document.getElementById("smooth-check"),Fr=document.getElementById("smooth-label"),Ar=document.getElementById("smooth-sep"),gt=document.getElementById("rotate-check"),qr=document.getElementById("rotate-label"),ht=document.getElementById("omega-slider"),ln=document.getElementById("omega-val"),et=document.getElementById("evap-slider"),Ht=document.getElementById("evap-val"),tt=document.getElementById("qsat-slider"),Ut=document.getElementById("qsat-val"),nt=document.getElementById("prec-slider"),Wt=document.getElementById("prec-val"),ge=document.getElementById("lambda-slider"),un=document.getElementById("lambda-val"),cn=document.getElementById("lambda-label"),Cr=document.getElementById("lambda-hint"),bt=document.getElementById("moisture-check"),Te=document.getElementById("preset-select"),Gr=document.getElementById("preset-label"),Nr=document.getElementById("preset-sep"),dn=document.getElementById("evap-label"),fn=document.getElementById("prec-label"),Mr=document.getElementById("evap-hint"),Ir=document.getElementById("prec-hint"),yt={evap:dn.title,prec:fn.title,lambda:cn.title},He=document.getElementById("layer1-btn"),Ue=document.getElementById("layer2-btn"),Vt=document.getElementById("h2-sep"),Dt=document.getElementById("h2-label"),$t=document.getElementById("gp-sep"),Kt=document.getElementById("gp-label"),We=document.getElementById("h1-name"),Ve=document.getElementById("h1-hint"),Fe=document.getElementById("h1-label-el");let ke=!1,rt=parseInt(ft.value),X=!0,Se=!0;const pn=[{value:"0",text:"h anomaly (h − h_eq)"},{value:"1",text:"vorticity"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],mn=[{value:"0",text:"h₁ anomaly (h₁ − h_eq)"},{value:"1",text:"vorticity layer 1"},{value:"2",text:"raw h₁"},{value:"3",text:"h₂ interface"},{value:"4",text:"barotropic vorticity"},{value:"5",text:"baroclinic vorticity (ζ₁−ζ₂)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}];let wt=null;function vt(e){var r;wt&&(e=e.filter(s=>wt.isModeAvailable(parseInt(s.value))));const t=Y.value;for(;Y.options.length;)Y.remove(0);for(const{value:s,text:i}of e)Y.add(new Option(i,s));e.some(s=>s.value===t)?Y.value=t:Y.value=((r=e[0])==null?void 0:r.value)??"0"}function Le(e,t){xt.textContent=e.toFixed(2),X?(wr.textContent=t.toFixed(2),vr.textContent=Math.sqrt(e+t).toFixed(2)):_r.textContent=Math.sqrt(e).toFixed(2)}function je(e,t,r){if(!X)return;xr.textContent=e.toFixed(2);const s=t>0&&r>0?Math.sqrt(e*t*r/(t+r)):0;Pr.textContent=s.toFixed(2)}function Be(e,t,r){const s=Math.sqrt(X?t+r:t);kr.textContent=e.toFixed(3),Sr.textContent=e>0?(s/e).toFixed(1):"∞"}function Yt(e,t){X=e;const r=l=>{l.style.display="none"},s=l=>{l.style.display=""};if(e)s(Vt),s(Dt),s($t),s(Kt),r(ze),We.textContent="H₁",Ve.textContent="(upper depth)",Fe.title="Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).",vt(mn),Ue.classList.add("layer-active"),He.classList.remove("layer-active");else{r(Vt),r(Dt),r($t),r(Kt),s(ze),We.textContent="H",Ve.textContent="(depth)",Fe.title="Mean layer depth. Wave speed c=√H.";const l=parseInt(Y.value);vt(pn),l>=3&&l<=5&&(Y.value="0",t.setDisplayMode(0),Ae(t)),He.classList.add("layer-active"),Ue.classList.remove("layer-active")}t.setLayerMode(e?1:0),t.reset();const i=parseFloat(W.value),n=parseFloat(ae.value);Le(i,n),Be(parseFloat(Ee.value),i,n),je(parseFloat(fe.value),i,n)}const Rr={"lax-friedrichs":"Lax-Friedrichs (1st order)",rk4:"RK4 (4th order)"},zr="label, #layers-group";let at=[];function Or(){for(const e of document.querySelectorAll(".controls-row")){let t=!1,r=null,s=!1;for(const i of e.children)if(i.classList.contains("dim")&&i.textContent.trim()==="|"){if(i.style.display==="none")continue;i.classList.remove("geo-hidden"),!t||r?i.classList.add("geo-hidden"):r=i}else getComputedStyle(i).display!=="none"&&(t=s=!0,r=null);r&&r.classList.add("geo-hidden"),e.classList.toggle("geo-hidden",!s)}}function Pt(e){for(const t of at)t.classList.remove("geo-hidden");at=[];for(const t of e.hiddenControls){const r=document.getElementById(t),s=(r==null?void 0:r.closest(zr))??r;s&&(s.classList.add("geo-hidden"),at.push(s))}Or()}const it={min:W.min,max:W.max,step:W.step,title:Fe.title};function Hr(e){var s,i;const t=(s=e.geometry.sliders)==null?void 0:s["H-slider"];t?(W.min=t.min,W.max=t.max,W.step=t.step,W.value=t.value,xt.textContent=t.fmt(t.value),We.textContent=t.name,Ve.textContent=t.hint,Fe.title=t.title,ze.style.display="none"):(W.min=it.min,W.max=it.max,W.step=it.step,W.value=e.H,We.textContent=X?"H₁":"H",Ve.textContent=X?"(upper depth)":"(depth)",Fe.title=X?"Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).":"Mean layer depth. Wave speed c=√H.",ze.style.display=X?"none":"",Le(e.H,e.H2));const r=(i=e.geometry.sliders)==null?void 0:i["omega-slider"];r&&(ht.value=r.value,ln.textContent=r.fmt(r.value))}function gn(e){vt(e.geometry.displayModes??(X?mn:pn));const t=parseInt(Y.value);t!==e.mode&&e.setDisplayMode(t)}function Ur(e){const t=e.presets??[];for(;Te.options.length;)Te.remove(0);for(const r of t)Te.add(new Option(r.label,r.id));Gr.style.display=Nr.style.display=t.length?"":"none"}function st(e,t){e.dispatchEvent(new Event(t,{bubbles:!0}))}function Wr(e,t){var s;const r=(s=e.geometry.presets)==null?void 0:s.find(i=>i.id===t);if(r){bn(e,r.moisture??!0),r.layers!==void 0&&r.layers===2!==X&&(r.layers===2?Ue:He).click(),r.scheme&&e.geometry.schemes[r.scheme]&&(ne.value=r.scheme,st(ne,"change"));for(const[i,n]of Object.entries(r.values??{})){const l=document.getElementById(i);l&&(l.value=n,st(l,"input"))}r.display!==void 0&&(Y.value=String(r.display),st(Y,"change")),e.reset()}}function Ae(e){Re.value=e.gain,pt.textContent=e.gain.toFixed(0)}function hn(e,t){var r;return t.toFixed(((r=e.geometry.latentHeating)==null?void 0:r.digits)??3)}function Vr(e){const t=e.geometry.latentHeating??{max:.1,step:.005,unit:""};ge.min=0,ge.max=t.max,ge.step=t.step,ge.value=e.lambda,un.textContent=hn(e,e.lambda),Cr.textContent=`(${t.unit})`,cn.title=`${yt.lambda} Units: ${t.unit}; range 0..${t.max}.`}function bn(e,t){bt.checked=t,e.setMoisture(t),gn(e),Ae(e),Pt(e)}function Xt(e){const t=e.geometry;for(;ne.options.length;)ne.remove(0);for(const i of Object.keys(t.schemes))ne.add(new Option(Rr[i]??i,i));ne.value=e.scheme,Ie.value=t.id;const r=!!t.testCases;if(Er.style.display=jr.style.display=r?"":"none",r){for(;pe.options.length;)pe.remove(0);for(const i of t.testCases)pe.add(new Option(i.label,i.id));pe.value=t.testCase}Ur(t);const s=t.moistureUnit??"";Mr.textContent=`(evaporation, ${s})`,Ir.textContent=`(precipitation, ${s})`,dn.title=`${yt.evap} Units: ${s}.`,fn.title=`${yt.prec} Units: ${s}.`,Vr(e),gn(e),Ae(e),Hr(e),Pt(e),yn(e)}function yn(e){const t=e.views,r=(s,i)=>{s.style.display=i?"":"none"};if(r(Tr,!!t),r(Lr,!!t),t){for(;me.options.length;)me.remove(0);for(const s of t)me.add(new Option(s.label,s.id));me.value=e.view}r(Fr,!!t),r(Ar,!!t),r(qr,e.usesCamera),mt.checked=e.smooth,gt.checked=e.camera.autoRotate,Oe.height=Math.round(Br/e.aspect),Oe.classList.toggle("camera-view",e.usesCamera)}async function Dr(){var m;if(!navigator.gpu){Me.textContent="WebGPU not supported — use Chrome 113+ or Safari 18+";return}const e=await navigator.gpu.requestAdapter();if(!e){Me.textContent="No GPU adapter found";return}const t=await e.requestDevice(),s=document.getElementById("canvas").getContext("webgpu"),i=navigator.gpu.getPreferredCanvasFormat();s.configure({device:t,format:i,alphaMode:"opaque"});const n=gr(t,i,void 0,"sphere");wt=n;for(const o of Object.keys(ut))Ie.add(new Option(o,o));const l=e.info??await((m=e.requestAdapterInfo)==null?void 0:m.call(e))??{},c=l.description||l.vendor||"gpu";Mt.textContent=n.sigma.toFixed(2),Ye.value=n.sigma,W.value=n.H,ae.value=n.H2,fe.value=n.g_prime,Le(n.H,n.H2),je(n.g_prime,n.H,n.H2),Be(n.f,n.H,n.H2),Xe.value=n.nu4,It.textContent=n.nu4.toFixed(3),Je.value=n.A_eq,Rt.textContent=n.A_eq.toFixed(2),Ze.value=n.tau,zt.textContent=n.tau.toFixed(0),Qe.value=n.beta,Ot.textContent=n.beta.toFixed(3),Re.value=n.gain,pt.textContent=n.gain.toFixed(0),Y.value=n.mode.toString(),et.value=n.k_evap,Ht.textContent=n.k_evap.toFixed(3),tt.value=n.q_sat,Ut.textContent=n.q_sat.toFixed(1),nt.value=n.k_prec,Wt.textContent=n.k_prec.toFixed(1),Xt(n),Nt.addEventListener("click",()=>{ke=!ke,Nt.textContent=ke?"play":"pause"}),ft.addEventListener("input",()=>{rt=parseInt(ft.value),yr.textContent=rt}),Ye.addEventListener("input",()=>{const o=parseFloat(Ye.value);Mt.textContent=o.toFixed(2),n.setSigma(o),n.reset()}),W.addEventListener("input",()=>{var a;const o=(a=n.geometry.sliders)==null?void 0:a["H-slider"];if(o){const u=parseFloat(W.value);n.setGeometryParam("H-slider",u),xt.textContent=o.fmt(u),n.reset();return}const b=parseFloat(W.value),h=parseFloat(ae.value);n.setH(b),Le(b,h),Be(parseFloat(Ee.value),b,h),je(parseFloat(fe.value),b,h)}),ht.addEventListener("input",()=>{const o=parseFloat(ht.value);n.setGeometryParam("omega-slider",o),ln.textContent=n.geometry.sliders["omega-slider"].fmt(o)}),ae.addEventListener("input",()=>{const o=parseFloat(ae.value),b=parseFloat(W.value);n.setH2(o),Le(b,o),Be(parseFloat(Ee.value),b,o),je(parseFloat(fe.value),b,o)}),fe.addEventListener("input",()=>{const o=parseFloat(fe.value);n.setGPrime(o),je(o,parseFloat(W.value),parseFloat(ae.value))}),Ee.addEventListener("input",()=>{const o=parseFloat(Ee.value);n.setF(o),Be(o,parseFloat(W.value),parseFloat(ae.value))}),Xe.addEventListener("input",()=>{const o=parseFloat(Xe.value);n.setNu4(o),It.textContent=o.toFixed(3)}),Je.addEventListener("input",()=>{const o=parseFloat(Je.value);n.setAEq(o),Rt.textContent=o.toFixed(2)}),Ze.addEventListener("input",()=>{const o=parseFloat(Ze.value);n.setTau(o),zt.textContent=o.toFixed(0)}),Qe.addEventListener("input",()=>{const o=parseFloat(Qe.value);n.setBeta(o),Ot.textContent=o.toFixed(3)}),Re.addEventListener("input",()=>{const o=parseFloat(Re.value);n.setGain(o),pt.textContent=o.toFixed(0)}),Y.addEventListener("change",()=>{n.setDisplayMode(parseInt(Y.value)),Ae(n)}),bt.addEventListener("change",()=>bn(n,bt.checked)),Te.addEventListener("change",()=>Wr(n,Te.value)),br.addEventListener("click",()=>n.reset()),ne.addEventListener("change",()=>{n.setScheme(ne.value)}),me.addEventListener("change",()=>{n.setView(me.value),yn(n)}),mt.addEventListener("change",()=>n.setSmooth(mt.checked)),gt.addEventListener("change",()=>{n.camera.autoRotate=gt.checked}),hr(Oe,n.camera,{isActive:()=>n.usesCamera,onChange:()=>{Se=!0}}),Ie.addEventListener("change",()=>{n.setGeometry(Ie.value),Xt(n)}),pe.addEventListener("change",()=>{n.setTestCase(pe.value),Ae(n),Pt(n)}),et.addEventListener("input",()=>{const o=parseFloat(et.value);n.setKEvap(o),Ht.textContent=o.toFixed(3)}),tt.addEventListener("input",()=>{const o=parseFloat(tt.value);n.setQSat(o),Ut.textContent=o.toFixed(1)}),nt.addEventListener("input",()=>{const o=parseFloat(nt.value);n.setKPrec(o),Wt.textContent=o.toFixed(1)}),ge.addEventListener("input",()=>{const o=parseFloat(ge.value);n.setLambda(o),un.textContent=hn(n,o)}),He.addEventListener("click",()=>{X&&Yt(!1,n)}),Ue.addEventListener("click",()=>{X||Yt(!0,n)});for(const o of["input","change","click"])document.addEventListener(o,()=>{Se=!0});let g=performance.now();function p(o=performance.now()){const b=Math.min((o-g)/1e3,.1);if(g=o,n.usesCamera&&n.camera.update(b)&&(Se=!0),ke&&Se){const y=t.createCommandEncoder({label:"redraw"});n.redraw(y,s.getCurrentTexture().createView()),t.queue.submit([y.finish()])}if(Se=!1,!ke){const y=t.createCommandEncoder({label:"frame"});n.tick(y,rt),n.render(y,s.getCurrentTexture().createView()),t.queue.submit([y.finish()])}const h=n.geometry,a=h.formatTime?h.formatTime(n.simTime):n.simTime.toFixed(1);let u=h.statusInfo?` | ${h.statusInfo()}`:"";if(n.moisture||(u+=" | moisture off"),n.usesCamera){const y=n.camera;u+=` | view ${y.lon.toFixed(0)}°E ${y.lat.toFixed(0)}°N ×${(1/(y.dist-1)).toFixed(1)}${y.roll?` tilt ${y.roll.toFixed(0)}°`:""}`}Me.textContent=`${c} | ${n.nx}×${n.ny}${u} | t = ${a}`,requestAnimationFrame(p)}requestAnimationFrame(p)}Dr().catch(e=>{console.error(e),Me.textContent=`Error: ${e.message}`});
