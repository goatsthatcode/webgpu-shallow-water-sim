(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const i of document.querySelectorAll('link[rel="modulepreload"]'))a(i);new MutationObserver(i=>{for(const s of i)if(s.type==="childList")for(const o of s.addedNodes)o.tagName==="LINK"&&o.rel==="modulepreload"&&a(o)}).observe(document,{childList:!0,subtree:!0});function n(i){const s={};return i.integrity&&(s.integrity=i.integrity),i.referrerPolicy&&(s.referrerPolicy=i.referrerPolicy),i.crossOrigin==="use-credentials"?s.credentials="include":i.crossOrigin==="anonymous"?s.credentials="omit":s.credentials="same-origin",s}function a(i){if(i.ep)return;i.ep=!0;const s=n(i);fetch(i.href,s)}})();const dn={main:"forcing-check",sub:["fmode-select","season-slider","sunlon-slider","deltah-slider","taurad-slider","taudrag-slider","couple-check","diurnal-check","daylen-slider"],sunLon:"sunlon-slider",couple:"couple-check",diurnal:"diurnal-check",dayLength:"daylen-slider"},da=[dn.main,...dn.sub],fa=`// Fullscreen quad renderer. Seven display modes:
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

// colormap / palette_color (selectable palettes, Params.palette) are appended by src/render.js from src/palettes.js.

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

  return vec4f(palette_color(clamp(val, -1.0, 1.0), params.mode), 1.0);
}
`,pa=`// Passive moisture tracer, FLAT geometry (doubly periodic torus, dx = 1): semi-Lagrangian advection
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
`,ha=`// Two-layer Lax-Friedrichs SWE with Coriolis, beta-plane, and Newtonian relaxation.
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
`,ma=`// Shared Params uniform struct. Single source of truth for the WGSL side; the JS
// side of the layout lives in src/params.js (SLOTS) and must match slot-for-slot.
// Prepended (string-concatenated) to every shader that binds the params buffer.
//
//   [0]  width u32     [1]  height u32   [2]  dx f32      [3]  dt f32
//   [4]  step u32      [5]  f f32        [6]  H f32 (H1)  [7]  nu4 f32
//   [8]  A_eq f32      [9]  tau f32      [10] beta f32    [11] gain f32 (render)
//   [12] mode u32 (render)  [13] H2 f32  [14] g_prime f32 [15] layerMode u32
//   [16] q_sat f32 (render)  [17] h_ref f32 (sphere render)  [18] lambda f32 (latent heating)
//   [19] palette u32 (render; 0 = default, see src/palettes.js)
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
  palette:   u32,  // [19] render colour palette index (src/palettes.js); 0 = the original map
}

`,Tr=.4,ga=20,Wn=ga*4,ba={width:[0,"u32"],height:[1,"u32"],dx:[2,"f32"],dt:[3,"f32"],step:[4,"u32"],f:[5,"f32"],H:[6,"f32"],nu4:[7,"f32"],A_eq:[8,"f32"],tau:[9,"f32"],beta:[10,"f32"],gain:[11,"f32"],mode:[12,"u32"],H2:[13,"f32"],g_prime:[14,"f32"],layerMode:[15,"u32"],q_sat:[16,"f32"],h_ref:[17,"f32"],lambda:[18,"f32"],palette:[19,"u32"]},De=e=>ma+e;function ya(e,t,n,a=Tr){const i=e.createBuffer({label:"params",size:Wn,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),s=new ArrayBuffer(Wn),o=new Uint32Array(s),r=new Float32Array(s);function p(d){for(const[h,g]of Object.entries(d)){const[w,y]=ba[h];(y==="u32"?o:r)[w]=g}}return p({width:t,height:n,dx:1,dt:a}),{buf:i,set:p,upload(){e.queue.writeBuffer(i,0,s)},destroy(){i.destroy()}}}function Fr(e,t,n,a){const i=[],s=(p,d)=>{const h=e.createBuffer({label:p,size:d,usage:GPUBufferUsage.STORAGE});return i.push(h),h},o=n??s("latent-precip-dummy",t*4),r=a??s("latent-diag-dummy",16);return{entries:[{binding:3,resource:{buffer:o}},{binding:4,resource:{buffer:r}}],destroy(){i.forEach(p=>p.destroy())}}}const $n=8;function wa(e,{bufs:t,paramsBuf:n,nx:a,ny:i,precip:s,diag:o}){const r=Fr(e,a*i,s,o),p=e.createComputePipeline({label:"lf",layout:"auto",compute:{module:e.createShaderModule({label:"lf-compute",code:De(ha)}),entryPoint:"cs_main"}}),d=p.getBindGroupLayout(0),h=[e.createBindGroup({label:"lf A→B",layout:d,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:t[1]}},...r.entries]}),e.createBindGroup({label:"lf B→A",layout:d,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:t[0]}},...r.entries]})];let g=0;return{tick(w,y){const l=w.beginComputePass({label:"lf"});l.setPipeline(p);for(let c=0;c<y;c++)l.setBindGroup(0,h[g]),l.dispatchWorkgroups(a/$n,i/$n),g=1-g;l.end()},get readBuf(){return g},needsPrecipMean:!0,setCur(w){g=w},destroy(){r.destroy()}}}const va=`// Two-layer SWE right-hand side: centered differences, no spatial averaging.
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
`,_a=`// RK4 stage blend and accumulate.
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
`,Vn=8,xa=256;function ka(e,{bufs:t,paramsBuf:n,nx:a,ny:i,precip:s,diag:o}){const r=Fr(e,a*i,s,o),p=a*i*6*4,d=a*i*6,h=Math.ceil(d/xa),g=e.createBuffer({label:"rk4-k",size:p,usage:GPUBufferUsage.STORAGE}),w=e.createBuffer({label:"rk4-stage",size:p,usage:GPUBufferUsage.STORAGE}),y=e.createBuffer({label:"rk4-acc",size:p,usage:GPUBufferUsage.STORAGE}),l=GPUShaderStage.COMPUTE,c=e.createBindGroupLayout({entries:[{binding:0,visibility:l,buffer:{type:"uniform"}},{binding:1,visibility:l,buffer:{type:"read-only-storage"}},{binding:2,visibility:l,buffer:{type:"storage"}},{binding:3,visibility:l,buffer:{type:"read-only-storage"}},{binding:4,visibility:l,buffer:{type:"read-only-storage"}}]}),v=e.createBindGroupLayout({entries:[{binding:0,visibility:l,buffer:{type:"uniform"}},{binding:1,visibility:l,buffer:{type:"read-only-storage"}},{binding:2,visibility:l,buffer:{type:"read-only-storage"}},{binding:3,visibility:l,buffer:{type:"storage"}},{binding:4,visibility:l,buffer:{type:"storage"}}]}),M=e.createPipelineLayout({bindGroupLayouts:[c]}),F=e.createPipelineLayout({bindGroupLayouts:[v]}),j=e.createShaderModule({label:"rhs",code:De(va)}),m=e.createShaderModule({label:"blend",code:De(_a)}),k=e.createComputePipeline({label:"rhs",layout:M,compute:{module:j,entryPoint:"cs_main"}}),x=e.createComputePipeline({label:"rk4-s1",layout:F,compute:{module:m,entryPoint:"cs_stage1"}}),S=e.createComputePipeline({label:"rk4-s2",layout:F,compute:{module:m,entryPoint:"cs_stage2"}}),z=e.createComputePipeline({label:"rk4-s3",layout:F,compute:{module:m,entryPoint:"cs_stage3"}}),f=e.createComputePipeline({label:"rk4-fin",layout:F,compute:{module:m,entryPoint:"cs_finalize"}}),B=[e.createBindGroup({label:"rhs-0",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:g}},...r.entries]}),e.createBindGroup({label:"rhs-1",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:g}},...r.entries]})],C=e.createBindGroup({label:"rhs-stage",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:w}},{binding:2,resource:{buffer:g}},...r.entries]}),R=[e.createBindGroup({label:"blend-0",layout:v,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:g}},{binding:3,resource:{buffer:w}},{binding:4,resource:{buffer:y}}]}),e.createBindGroup({label:"blend-1",layout:v,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:g}},{binding:3,resource:{buffer:w}},{binding:4,resource:{buffer:y}}]})],_=[e.createBindGroup({label:"fin-0",layout:v,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:g}},{binding:3,resource:{buffer:t[1]}},{binding:4,resource:{buffer:y}}]}),e.createBindGroup({label:"fin-1",layout:v,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:g}},{binding:3,resource:{buffer:t[0]}},{binding:4,resource:{buffer:y}}]})];let X=0;const A=[a/Vn,i/Vn];function U(L){const N=X;let P=L.beginComputePass({label:"k1"});P.setPipeline(k),P.setBindGroup(0,B[N]),P.dispatchWorkgroups(A[0],A[1]),P.end(),P=L.beginComputePass({label:"s1"}),P.setPipeline(x),P.setBindGroup(0,R[N]),P.dispatchWorkgroups(h),P.end(),P=L.beginComputePass({label:"k2"}),P.setPipeline(k),P.setBindGroup(0,C),P.dispatchWorkgroups(A[0],A[1]),P.end(),P=L.beginComputePass({label:"s2"}),P.setPipeline(S),P.setBindGroup(0,R[N]),P.dispatchWorkgroups(h),P.end(),P=L.beginComputePass({label:"k3"}),P.setPipeline(k),P.setBindGroup(0,C),P.dispatchWorkgroups(A[0],A[1]),P.end(),P=L.beginComputePass({label:"s3"}),P.setPipeline(z),P.setBindGroup(0,R[N]),P.dispatchWorkgroups(h),P.end(),P=L.beginComputePass({label:"k4"}),P.setPipeline(k),P.setBindGroup(0,C),P.dispatchWorkgroups(A[0],A[1]),P.end(),P=L.beginComputePass({label:"rk4-fin"}),P.setPipeline(f),P.setBindGroup(0,_[N]),P.dispatchWorkgroups(h),P.end(),X=1-X}return{tick(L,N){for(let P=0;P<N;P++)U(L)},get readBuf(){return X},needsPrecipMean:!0,setCur(L){X=L},destroy(){g.destroy(),w.destroy(),y.destroy(),r.destroy()}}}function Ar(e,t,n){const a=t.nx*t.ny,i=a*6*4,s=[0,1].map(o=>e.createBuffer({label:`state-${o}`,size:i,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}));return{bufs:s,cellCount:a,fieldBytes:i,uploadIC(o){e.queue.writeBuffer(s[0],0,n(o)),e.queue.writeBuffer(s[1],0,new Float32Array(a*6))},destroy(){s.forEach(o=>o.destroy())}}}const Cr=1,Sa=.9,Pa=.4,Ea=.6,La=1.5,Ta=2*Math.PI,Fa=(e,t)=>-Math.cos(Ta*e/t),Aa=e=>Math.cos(2*e);function Ca(e){return{w:new Float64Array(e).fill(1),T:Float64Array.from({length:e},(t,n)=>Fa(n,e))}}function Ia(e){return{w:Float64Array.from(e.w),T:Float64Array.from(e.phi,Aa)}}function Ir(e){const t=new Float32Array(2*e.w.length);return e.w.forEach((n,a)=>{t[2*a]=n,t[2*a+1]=e.T[a]}),t}const Mr=["evap-slider","qsat-slider","prec-slider","lambda-slider"],Nr=[6,7,8],Ma={6:5,7:8,8:5},Na=[{id:"default",label:"default",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":.3,"tau-slider":300,"H-slider":.25,"H2-slider":.25,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"sigma-slider":.1,"speed-slider":2,"lambda-slider":0},scheme:"lax-friedrichs",layers:2,display:0,moisture:!0,description:"The page's initial state: a thermal-relaxation setup (A_eq 0.3, tau 300) with the moisture tracer, Lax-Friedrichs, two layers and no rotation. Press play to watch the bump radiate gravity waves while the equatorial warm band relaxes back."},{id:"basic-swe",label:"basic SWE (1 layer, no moisture)",values:{"f-slider":.02,"beta-slider":0,"Aeq-slider":0,"tau-slider":1500,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:0,moisture:!1,description:"Plain one-layer shallow water: weak rotation (f 0.02, deformation radius about 25 cells), no moisture, RK4. Gravity-wave rings spread out and a geostrophically adjusted core stays behind; raise f to shrink the core, raise H to speed the rings up."},{id:"moisture-demo",label:"moisture demo (jets + eddies)",values:{"f-slider":.03,"beta-slider":.002,"Aeq-slider":.3,"tau-slider":1500,"H-slider":.08,"H2-slider":.08,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.003,"prec-slider":2,"qsat-slider":1,"sigma-slider":.2,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:2,display:6,moisture:!0,description:"Two layers with moisture: a wide, balanced height bump on a weak beta-plane whose rotating flow winds the equatorial moisture band into filaments and spirals. k_evap sets how fast the band refills, lambda (latent heating) feeds precipitation back on the flow."},{id:"gravity-waves",label:"gravity waves (no rotation)",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"Non-rotating shallow water: the Gaussian bump splits into an outward ring of gravity waves travelling at c = sqrt(H) = 0.5 cells per time unit, which wraps around the periodic domain and interferes with itself. H sets the speed; try Lax-Friedrichs to see the ring smear."},{id:"geostrophic-adjustment",label:"geostrophic adjustment",values:{"f-slider":.05,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":5,"lambda-slider":0},scheme:"rk4",layers:1,display:1,gain:30,moisture:!1,description:"With rotation the bump radiates a gravity-wave ring but leaves a balanced vortex at its centre (vorticity shown), of radius L_R = sqrt(H)/f = 10 cells. A bump wider than L_R keeps most of its height; a narrow one (smaller sigma, or larger f) mostly radiates away."},{id:"equatorial-kelvin",label:"equatorial Kelvin wave (beta-plane)",values:{"f-slider":0,"beta-slider":.004,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.05,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"f = beta*y vanishes on the middle row (the equator), where the bump sits. An eastward Kelvin wave runs along the equator at c = 0.5, trapped within sqrt(c/beta) = 11 cells and wrapping around the periodic x axis in about 1300 steps, while slower waves go west. Larger beta tightens the trapping."},{id:"rossby-waves",label:"Rossby waves (mid-latitude beta-plane)",values:{"f-slider":.15,"beta-slider":.002,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.5,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:0,gain:3,moisture:!1,description:"Mid-latitude beta-plane (f 0.15, L_R = 4.7 cells): the adjusted bump (h anomaly) drifts steadily WEST, about 30 cells by t = 800, because long Rossby waves travel at beta/(k^2 + L_R^-2), with a train of weaker waves trailing it. Larger beta, or larger H or smaller f (bigger L_R), speeds the westward drift."}],Kn=256,it=256;function qa(e){const t=new Float32Array(it*4);for(let s=0;s<it;s++)t[4*s+0]=1,t[4*s+1]=1,t[4*s+2]=1,t[4*s+3]=0;const n=e.createBuffer({label:"metric",size:t.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(n,0,t);const a={id:"flat",label:"flat (torus)",hiddenControls:["omega-slider","resolution-select",...da],moistureControls:Mr,moistureModes:Nr,nx:Kn,ny:it,wrapY:!0,dt:Tr,supportsTracer:!0,tracer:{wgsl:pa,rateScale:1,rowInfo:Ir(Ca(it))},defaultGain:5,defaultGainFor(s){return Ma[s]??5},moistureUnit:"per time unit",latentHeating:{max:.1,step:.005,unit:"h₁ per unit q",digits:3},presets:Na,metricBuf:n,schemes:{"lax-friedrichs":wa,rk4:ka},defaultScheme:"lax-friedrichs",renderConfig:{wgsl:fa},createState(){return Ar(e,a,i)},destroy(){n.destroy()}};function i(s){const o=Kn,r=it,p=new Float32Array(o*r*6),d=o/2,h=r/2,g=s*o,w=s*r;for(let y=0;y<r;y++)for(let l=0;l<o;l++){const c=(l-d)/g,v=(y-h)/w;p[y*o+l]=Math.exp(-(c*c+v*v))}return p}return a}const Kt=`// Shared display code for the sphere geometry's views (T10): concatenated (after params.wgsl) in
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
//   block 0 = h (m, free surface), block 3 = zeta (1/s), block 4 = surface height h_s (m, terrain overlay).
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
//   9 — wind speed |u|:  sqrt(u^2 + v^2) / WIND_SCALE · gain/5     (T13c; WIND_SCALE = 40 m/s: saturates at gain 5)
//  10 — zonal wind u:    u / WIND_SCALE · gain/5                     (signed: westerly crest, easterly trough)
//       (modes 9 and 10 read blocks 1, 2 = u, v of the state buffer; at gain 5 a 28 m/s jet is ~0.7)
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
//   misc.w : terrain overlay: contour spacing in metres of h_s (0 = overlay off, the default)
//   sun.xyz: unit vector of the subsolar point (point-sun forcing, T13b);  sun.w : marker on (1) / off (0, the default)
struct View {
  right: vec4f,
  up:    vec4f,
  fwd:   vec4f,
  misc:  vec4f,
  sun:   vec4f,
}

const PI: f32 = 3.14159265358979;
const H_SCALE: f32    = 700.0;   // m: colour saturation of the h anomaly at gain 5
const ZETA_SCALE: f32 = 3.0e-5;  // 1/s: colour saturation of vorticity at gain 5 (WS2/WS5 |zeta| ~ 1e-5)
const H_RAW: f32      = 6000.0;  // m: raw h of this value maps to colour 1 at gain 5
const WIND_SCALE: f32 = 40.0;    // m/s: wind speed / zonal wind that maps to colour 1 at gain 5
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

// colormap / palette_color (Params.palette) are appended by src/render.js from src/palettes.js, same code as render.wgsl.

// Raw field value of the active mode at grid index k (row-major, j = 0 south).
fn raw_at(k: u32, src: u32) -> f32 {
  let n = params.width * params.height;
  if src == 1u { return field[4u * n + k]; } // surface height h_s (terrain overlay)
  if params.mode == 1u { return field[3u * n + k]; }
  if params.mode == 9u { return length(vec2f(field[n + k], field[2u * n + k])); }
  if params.mode == 10u { return field[n + k]; }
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
  } else if params.mode == 9u || params.mode == 10u {
    return raw / WIND_SCALE * g;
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
  return palette_color(clamp(raw_val(raw), -1.0, 1.0), params.mode);
}

// True latitude (radians) of Gaussian row j, from the metric buffer (cos(phi_j), south rows first).
fn row_lat(j: u32) -> f32 {
  let c = metric[j].z;
  let s = sqrt(max(1.0 - c * c, 0.0));
  return atan2(select(s, -s, j < params.height / 2u), c);
}

// Raw value on row j at fractional column x in [0, nlon) (linear in longitude, wraps).
fn ring_at(j: u32, x: f32, src: u32) -> f32 {
  let nlon = params.width;
  let x0 = floor(x);
  let fx = x - x0;
  let i0 = u32(x0) % nlon;
  let i1 = (i0 + 1u) % nlon;
  return mix(raw_at(j * nlon + i0, src), raw_at(j * nlon + i1, src), fx);
}

fn ring_mean(j: u32, src: u32) -> f32 {
  let nlon = params.width;
  var s = 0.0;
  for (var i = 0u; i < nlon; i++) { s += raw_at(j * nlon + i, src); }
  return s / f32(nlon);
}

// Raw field value at longitude fraction u (u = lon / 2 pi, any real; wraps) and latitude phi (radians).
fn sample_raw(u: f32, phi: f32) -> f32 { return sample_src(u, phi, 0u); }

// Same with the source selected: src 0 = the active display mode's field (nearest or bilinear per
// View.misc.x), src 1 = surface height h_s, always bilinear (smooth contours in the map's nearest mode too).
fn sample_src(u: f32, phi: f32, src: u32) -> f32 {
  let nlon = params.width;
  let nlat = params.height;
  if (src == 0u && view.misc.x < 0.5) {
    let i  = min(u32(clamp(u, 0.0, 1.0) * f32(nlon)), nlon - 1u);
    let jf = clamp(round(((phi + 0.5 * PI) / PI) * f32(nlat) - 0.5), 0.0, f32(nlat - 1u));
    return raw_at(u32(jf) * nlon + i, 0u);
  }
  let x    = fract(u) * f32(nlon);
  let last = nlat - 1u;
  let latS = row_lat(0u);
  let latN = row_lat(last);
  if (phi <= latS) { // south cap: outer row -> its mean at the pole
    let t = clamp((latS - phi) / (latS + 0.5 * PI), 0.0, 1.0);
    return mix(ring_at(0u, x, src), ring_mean(0u, src), t);
  }
  if (phi >= latN) { // north cap
    let t = clamp((phi - latN) / (0.5 * PI - latN), 0.0, 1.0);
    return mix(ring_at(last, x, src), ring_mean(last, src), t);
  }
  var lo = 0u;
  var hi = last;
  while (hi - lo > 1u) {
    let mid = (lo + hi) / 2u;
    if (row_lat(mid) <= phi) { lo = mid; } else { hi = mid; }
  }
  let l0 = row_lat(lo);
  let fy = (phi - l0) / (row_lat(hi) - l0);
  return mix(ring_at(lo, x, src), ring_at(hi, x, src), fy);
}

// Graticule line coverage for a distance d (degrees) to the nearest line, px = degrees per pixel.
// Map: hard 1.2 px wide line (unchanged since T7c).
fn grid_line(d: f32, px: f32) -> bool { return d < 0.6 * px; }
// Globe: antialiased line, ~1.2 px wide, coverage in 0..1.
fn grid_line_aa(d: f32, px: f32) -> f32 { return clamp(0.5 + (0.6 * px - d) / max(px, 1e-6), 0.0, 1.0); }

// ---- Terrain overlay (T17) ---------------------------------------------------------------------
// Drawn over the field colour when View.misc.w > 0 (= contour spacing in m): a translucent warm tint that
// grows with h_s, thin contour lines at every multiple of the spacing (500, 1000, ... m; WS5's cone peaks at
// 2000 m) and a brighter outline of the whole footprint at TERRAIN_EDGE (50 m). Lines are antialiased with
// the screen-space gradient of h_s (fwidth), so they stay ~1.2 px wide at any zoom. Constant strength.
// Where h_s = 0 everywhere (other test cases) nothing is drawn even with the flag on.
const TERRAIN_EDGE: f32 = 50.0;
const TERRAIN_TINT: vec3f = vec3f(0.86, 0.52, 0.20);
const TERRAIN_LINE: vec3f = vec3f(1.00, 0.80, 0.42);
const TERRAIN_RIM:  vec3f = vec3f(1.00, 0.96, 0.88);

// Antialiased line coverage for |h_s - level| = dist metres at gradient fw metres per pixel (1.2 px wide).
fn terrain_line(dist: f32, fw: f32) -> f32 {
  return clamp(0.6 - dist / max(fw, 1e-3) + 0.5, 0.0, 1.0);
}

// col: field colour; hs: sampled h_s (m); fw: fwidth(hs) (taken by the caller in uniform control flow).
fn terrain_overlay(col: vec3f, hs: f32, fw: f32) -> vec3f {
  let step = view.misc.w;
  if (step <= 0.0) { return col; }
  var c = col;
  let tint = smoothstep(0.0, 1.0, clamp(hs / (4.0 * step), 0.0, 1.0)) * 0.30
           * smoothstep(0.0, TERRAIN_EDGE, hs);
  c = mix(c, TERRAIN_TINT, tint);
  let k = round(hs / step);
  let lines = select(0.0, terrain_line(abs(hs - k * step), fw), k >= 1.0);
  c = mix(c, palette_terrain_line(c, TERRAIN_LINE), 0.85 * lines);
  c = mix(c, palette_terrain_rim(c, TERRAIN_RIM), 0.90 * terrain_line(abs(hs - TERRAIN_EDGE), fw));
  return c;
}

// Sun marker (T13b): a small yellow dot with a dark rim at the subsolar point (View.sun), drawn only while sun.w > 0.
// p: unit vector of the surface point; fw: fwidth(chord) taken by the caller in uniform control flow.
const SUN_R: f32 = 0.030;   // dot radius (chord length on the unit sphere, ~1.7 degrees)
const SUN_RIM: f32 = 0.014; // rim width
fn sun_chord(p: vec3f) -> f32 { return length(p - view.sun.xyz); }
fn sun_overlay(col: vec3f, d: f32, fw: f32) -> vec3f {
  if (view.sun.w <= 0.0) { return col; }
  let a = max(fw, 1e-4);
  let dot_cov = clamp((SUN_R - d) / a + 0.5, 0.0, 1.0);
  let rim_cov = clamp((SUN_R + SUN_RIM - d) / a + 0.5, 0.0, 1.0);
  var c = mix(col, vec3f(0.10, 0.07, 0.0), 0.85 * rim_cov);
  c = mix(c, vec3f(1.0, 0.92, 0.15), dot_cov);
  return c;
}
`,Yn=`// Equirectangular renderer for the sphere geometry (T7c). Shared code (bindings, colormap, scales,
// display modes, field sampling, graticule helpers) is in sphere-display.wgsl, concatenated in front of
// this file by src/geometries/sphere.js; read its header for the buffer layouts and display modes.
//
// Map: the canvas is 2:1 (view.aspect), x = longitude 0..360 deg left to right, y = latitude
// with NORTH AT THE TOP (uv.y = 0 is the north pole), so the row index is flipped relative to
// the buffer (row 0 = south). Nearest-cell lookup by default, bilinear when View.misc.x = 1.
// Optional terrain overlay (sphere-display.wgsl) under the graticule.
// A faint graticule (every 30 deg) is drawn for orientation, and the sun marker (View.sun, T13b) on top.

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
  // Sun marker distance (chord to View.sun) and its gradient, in uniform control flow; the overlay is a no-op while sun.w = 0.
  let lam = in.uv.x * 2.0 * PI;
  let sun_d = sun_chord(vec3f(cos(phi) * cos(lam), cos(phi) * sin(lam), sin(phi)));
  let sun_fw = fwidth(sun_d);
  var col = display_color(sample_raw(in.uv.x, phi));
  // Terrain overlay (View.misc.w > 0, uniform flag so the derivative stays in uniform control flow).
  if (view.misc.w > 0.0) {
    let hs = sample_src(in.uv.x, phi, 1u);
    col = terrain_overlay(col, hs, fwidth(hs));
  }
  if (on_grid) { col = mix(col, palette_grid_ink(col), 0.12); }
  col = sun_overlay(col, sun_d, sun_fw);
  return vec4f(col, 1.0);
}
`,ja=`// Ray-cast globe for the sphere geometry (T10): one fullscreen pass, no geometry. Shared code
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
//  - terrain overlay (View.misc.w > 0, see sphere-display.wgsl), drawn under the limb darkening and graticule,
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

  // Terrain overlay gradient (before the early return below: derivatives need uniform control flow).
  var hs = 0.0;
  var hs_fw = 0.0;
  if (view.misc.w > 0.0) {
    hs = sample_src(fract(lon_deg / 360.0), radians(lat_deg), 1u);
    hs_fw = fwidth(hs);
  }

  // Sun marker distance (uniform control flow); no-op while View.sun.w = 0.
  let sun_d = sun_chord(p);
  let sun_fw = fwidth(sun_d);

  // Outside: space plus the atmosphere glow (continuous with the inside rim term at b = 1).
  let glow = exp(-(max(b, 1.0) - 1.0) * 28.0);
  let outside = SPACE + ATMO * 0.50 * glow;
  if (cov <= 0.0) { return vec4f(outside, 1.0); }

  let nv = clamp(dot(p, -dir), 0.0, 1.0);
  var col = display_color(sample_raw(fract(atan2(p.y, p.x) / (2.0 * PI)), asin(clamp(p.z, -1.0, 1.0))));

  if (view.misc.w > 0.0) {
    col = terrain_overlay(col, hs, hs_fw);
  }

  let facing = smoothstep(0.04, 0.30, nv);
  let lon_ok = 1.0 - smoothstep(3.0, 8.0, px_lon);
  let g = max(grid_line_aa(dlon, px_lon) * lon_ok, grid_line_aa(dlat, px_lat));
  col = mix(col, palette_grid_ink(col), view.misc.y * g * facing);
  col = sun_overlay(col, sun_d, sun_fw);

  col = col * mix(0.30, 1.0, pow(nv, 0.4)) + ATMO * 0.50 * pow(1.0 - nv, 3.0);
  return vec4f(mix(outside, col, cov), 1.0);
}
`,Ba=`// Passive moisture tracer, SPHERE geometry (Gaussian lat-lon grid, SI units): semi-Lagrangian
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
`;function Se(e,t){return t*(e+1)-t*(t-1)/2}function Dn(e){return(e+1)*(e+2)/2}function gt(e){const t=new Float64Array(e),n=new Float64Array(e);for(let a=0;a<Math.ceil(e/2);a++){let i=Math.cos(Math.PI*(a+.75)/(e+.5)),s=1;for(let d=0;d<100;d++){let h=1,g=i;for(let c=2;c<=e;c++){const v=((2*c-1)*i*g-(c-1)*h)/c;h=g,g=v}const w=e===1?i:g,y=e===1?1:h;s=e*(i*w-y)/(i*i-1);const l=w/s;if(i-=l,Math.abs(l)<1e-16)break}let o=1,r=i;for(let d=2;d<=e;d++){const h=((2*d-1)*i*r-(d-1)*o)/d;o=r,r=h}s=e*(i*(e===1?i:r)-(e===1?1:o))/(i*i-1);const p=2/((1-i*i)*s*s)/2;t[a]=-i,t[e-1-a]=i,n[a]=p,n[e-1-a]=p}return{mu:t,w:n}}function Ra(e,t){const n=t.length,a=Dn(e),i=new Float64Array(n*a),s=new Float64Array(n*a),o=new Float64Array(e+2);for(let r=0;r<=e;r++){const p=e-r+1,d=n*Se(e,r);for(let h=0;h<n;h++){const g=t[h],w=Math.sqrt(Math.max(0,1-g*g));let y=1;for(let c=1;c<=r;c++)y*=Math.sqrt((2*c+1)/(2*c))*w;o[0]=y,o[1]=Math.sqrt(2*r+3)*g*y;for(let c=r+2;c<=e+1;c++){const v=Math.sqrt((4*c*c-1)/(c*c-r*r)),M=Math.sqrt(((c-1)*(c-1)-r*r)/(4*(c-1)*(c-1)-1));o[c-r]=v*(g*o[c-r-1]-M*o[c-r-2])}const l=c=>c<=r?0:Math.sqrt((c*c-r*r)/(4*c*c-1));for(let c=0;c<p;c++){const v=r+c;i[d+h*p+c]=o[c],s[d+h*p+c]=-v*l(v+1)*o[c+1]+(v+1)*l(v)*(c>0?o[c-1]:0)}}}return{P:i,H:s}}function qr(e,t,{f32:n=!1}={}){const{mu:a,w:i}=gt(t);let{P:s,H:o}=Ra(e,a),r=i;return n&&(s=Float64Array.from(Float32Array.from(s)),o=Float64Array.from(Float32Array.from(o)),r=Float64Array.from(Float32Array.from(i))),{T:e,nlat:t,mu:a,w:r,P:s,H:o,ntri:Dn(e)}}function Ga(e,t,n=new Float64Array(2*e.ntri)){const{T:a,nlat:i,w:s,P:o}=e;for(let r=0;r<=a;r++){const p=a-r+1,d=i*Se(a,r),h=Se(a,r);for(let g=0;g<p;g++){let w=0,y=0;for(let l=0;l<i;l++){const c=s[l]*o[d+l*p+g],v=2*(r*i+l);w+=c*t[v],y+=c*t[v+1]}n[2*(h+g)]=w,n[2*(h+g)+1]=y}}return n}function st(e,t,n=new Float64Array(2*(e.T+1)*e.nlat),a="P"){const{T:i,nlat:s}=e,o=e[a];for(let r=0;r<=i;r++){const p=i-r+1,d=s*Se(i,r),h=Se(i,r);for(let g=0;g<s;g++){let w=0,y=0;for(let l=0;l<p;l++){const c=o[d+g*p+l];w+=c*t[2*(h+l)],y+=c*t[2*(h+l)+1]}n[2*(r*s+g)]=w,n[2*(r*s+g)+1]=y}}return n}const Da=2*Math.PI;function Oa(e,t){if(t%2)throw new Error("sphereGrid: nlon must be even (pole continuation shifts by nlon/2)");const{mu:n,w:a}=gt(e),i=Float64Array.from(n,Math.asin),s=d=>{if(d<0){const h=-1-d;return[-Math.PI-i[h],h,t/2]}if(d>=e){const h=2*e-1-d;return[Math.PI-i[h],h,t/2]}return[i[d],d,0]},o=new Float32Array(4*(e+4)),r=[];for(let d=-2;d<=e+1;d++){const h=s(d);r.push(h),o.set([h[0],h[1],h[2],0],4*(d+2))}const p=Float64Array.from({length:t},(d,h)=>Da*h/t);return{nlat:e,nlon:t,mu:n,w:a,phi:i,lam:p,rows:r,rowTable:o,row:d=>r[d+2]}}const Ha=`// Spherical shallow-water kernels (T7b): GPU port of the tendency / RK4 / filter of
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
`,za=`// Radiative relaxation + linear drag for the spectral sphere scheme (T13a; docs/SPEC-T13-forcing.md,
// float64 reference: swe-sphere-cpu.js applyForcing). Separate shader module, compiled by spectral-swe.js
// only when forcing is first enabled, so the unforced pipelines are untouched (bit-exact when off).
// spectral-swe.js prepends:  const TRUNC: u32;
//
// Operator split, recorded once per RK4 step after the last stage (which already applied the
// hyperdiffusion filter to s_n in place) and before the synthesis of s_{n+1}, exact exponentials:
//   Phi'        <- Phi' - (Phi' - Phi_eq') * kr,   kr = 1 - exp(-dt/tau_rad)
//   zeta, delta <- (zeta, delta) - kd * (zeta, delta),   kd = 1 - exp(-dt/tau_drag)
// (k = 1 - e^{-dt/tau} is computed with expm1 in float64 on the CPU: storing k rather than e^{-dt/tau} in
// f32 keeps the decay RATE accurate to f32 precision even for tau >> dt; k = 0 leaves the field exactly.)
// Phi_eq'_00 = 0 (and Phi'_00 = 0), so the (0,0) coefficient stays exactly 0 (mass conserved).
//
// Buffers: state [zeta | delta | phi'] (3*SF f32, triangular interleaved layout of swe-sphere.wgsl),
//          forcing [Phi_eq' spectral (SF) | kr, kd, 0, 0].
// dispatch ceil(NTRI/64), one thread per triangular coefficient.

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> fc_state : array<f32>;
@group(0) @binding(1) var<storage, read> fc_forc : array<f32>;

@compute @workgroup_size(64)
fn apply_forcing(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  let kr = fc_forc[SF];
  let kd = fc_forc[SF + 1u];
  let z = vec2<f32>(fc_state[i], fc_state[i + 1u]);
  let d = vec2<f32>(fc_state[SF + i], fc_state[SF + i + 1u]);
  let p = vec2<f32>(fc_state[2u * SF + i], fc_state[2u * SF + i + 1u]);
  let eq = vec2<f32>(fc_forc[i], fc_forc[i + 1u]);
  let zo = z - kd * z;
  let dout = d - kd * d;
  let po = p - kr * (p - eq);
  fc_state[i] = zo.x;                 fc_state[i + 1u] = zo.y;
  fc_state[SF + i] = dout.x;          fc_state[SF + i + 1u] = dout.y;
  fc_state[2u * SF + i] = po.x;       fc_state[2u * SF + i + 1u] = po.y;
}
`,Ua=`// Instantaneous height perturbation of the spectral sphere scheme (T20 click-to-perturb; docs/SPEC-T20-perturb.md).
// Separate shader module, compiled by spectral-swe.js on the first addPhiSpec() call, so runs that never click
// are untouched (no pipeline, no buffer, no change to any step list).
// spectral-swe.js prepends:  const TRUNC: u32;
//
//   Phi'  <-  Phi' + dPhi'        (spectral, triangular interleaved layout of swe-sphere.wgsl; dPhi' = g dh')
// The (0,0) coefficient is skipped (it is 0 in the uploaded spectrum already): Phi'_00, i.e. the mass, stays exactly 0.
// zeta and delta are not touched: the perturbation is pure height, geostrophically unbalanced.
//
// Buffers: state [zeta | delta | phi'] (3*SF f32), pert [dPhi' spectral (SF)].  dispatch ceil(NTRI/64).

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> pt_state : array<f32>;
@group(0) @binding(1) var<storage, read> pt_pert : array<f32>;

@compute @workgroup_size(64)
fn add_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x == 0u || gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  pt_state[2u * SF + i] = pt_state[2u * SF + i] + pt_pert[i];
  pt_state[2u * SF + i + 1u] = pt_state[2u * SF + i + 1u] + pt_pert[i + 1u];
}
`,Wa=`// Radiative relaxation + drag with a MOVING point sun (T13b; docs/SPEC-T13-forcing.md). Same split step as
// swe-forcing.wgsl (exact exponentials, k = 1 - e^{-dt/tau}), but the equilibrium spectrum is rotated to the sun's
// current longitude first:   Phi_eq'(l, m) = c_l^m e^{-i m lonS},  c = the lonS = 0 spectrum (forcing buffer).
// (cos(m lonS), sin(m lonS)) for m = 0..T come from a per-step table computed in float64 on the CPU from the
// ABSOLUTE model time (forcing.js sunLon / rotationTable), so the phase has no accumulated drift and no f32 argument
// reduction error. The table slot of the step is selected with a DYNAMIC OFFSET on binding 2 (spectral-swe.js keeps a
// ring of slots, one per recorded step, so every step of a multi-step tick sees its own sun position).
// A separate module + pipeline from swe-forcing.wgsl: the static forcing kernel and everything else are untouched.
// spectral-swe.js prepends:  const TRUNC: u32;  const NLAT: u32;
//
// Buffers: state [zeta | delta | phi'] (3*SF f32), forc [c spectral (SF) | kr, kd, 0, 0],
//          rot (dynamic offset) [cos(m lonS), sin(m lonS)] x (T+1), consts = swe-sphere.wgsl constants buffer
//          (4 f32 per latitude, then per coefficient (lap, 1/lap, filter, m)) only for m.

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> fc_state : array<f32>;
@group(0) @binding(1) var<storage, read> fc_forc : array<f32>;
@group(0) @binding(2) var<storage, read> fc_rot : array<f32>;
@group(0) @binding(3) var<storage, read> fc_consts : array<f32>;

@compute @workgroup_size(64)
fn apply_forcing_diurnal(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  let m = u32(fc_consts[4u * (NLAT + gid.x) + 3u]);
  let cs = vec2<f32>(fc_rot[2u * m], fc_rot[2u * m + 1u]);
  let kr = fc_forc[SF];
  let kd = fc_forc[SF + 1u];
  let z = vec2<f32>(fc_state[i], fc_state[i + 1u]);
  let d = vec2<f32>(fc_state[SF + i], fc_state[SF + i + 1u]);
  let p = vec2<f32>(fc_state[2u * SF + i], fc_state[2u * SF + i + 1u]);
  let c0 = vec2<f32>(fc_forc[i], fc_forc[i + 1u]);
  let eq = vec2<f32>(c0.x * cs.x + c0.y * cs.y, c0.y * cs.x - c0.x * cs.y);
  let zo = z - kd * z;
  let dout = d - kd * d;
  let po = p - kr * (p - eq);
  fc_state[i] = zo.x;                 fc_state[i + 1u] = zo.y;
  fc_state[SF + i] = dout.x;          fc_state[SF + i + 1u] = dout.y;
  fc_state[2u * SF + i] = po.x;       fc_state[2u * SF + i + 1u] = po.y;
}
`;function jr(e,t,n=!1){const a=e.length;if(a&a-1)throw new Error("fft: n must be a power of two");const i=Float64Array.from(e),s=Float64Array.from(t);for(let r=1,p=0;r<a;r++){let d=a>>1;for(;p&d;d>>=1)p^=d;p^=d,r<p&&([i[r],i[p]]=[i[p],i[r]],[s[r],s[p]]=[s[p],s[r]])}const o=n?1:-1;for(let r=2;r<=a;r<<=1){const p=r>>1;for(let d=0;d<a;d+=r)for(let h=0;h<p;h++){const g=o*2*Math.PI*h/r,w=Math.cos(g),y=Math.sin(g),l=d+h,c=l+p,v=i[c]*w-s[c]*y,M=i[c]*y+s[c]*w;i[c]=i[l]-v,s[c]=s[l]-M,i[l]+=v,s[l]+=M}}if(n)for(let r=0;r<a;r++)i[r]/=a,s[r]/=a;return{re:i,im:s}}function $a(e){const t=e.length,n=t/2+1,{re:a,im:i}=jr(e,new Float64Array(t)),s=new Float64Array(2*n);for(let o=0;o<n;o++)s[2*o]=a[o],s[2*o+1]=i[o];return s}function Va(e,t){const n=new Float64Array(t),a=new Float64Array(t);for(let i=0;i<=t/2;i++)n[i]=e[2*i],a[i]=i===0||i===t/2?0:e[2*i+1],i>0&&i<t/2&&(n[t-i]=n[i],a[t-i]=-a[i]);return jr(n,a,!0).re}function Br({T:e,nlat:t,nlon:n}){if(!Number.isInteger(e)||e<1)throw new Error("SHT: T must be a positive integer");if(n<2||n&n-1)throw new Error(`SHT: nlon=${n} must be a power of two`);if(n<3*e+1)throw new Error(`SHT: nlon=${n} < 3T+1=${3*e+1} (aliasing)`);if(t<(3*e+1)/2)throw new Error(`SHT: nlat=${t} < (3T+1)/2=${(3*e+1)/2} (aliasing)`)}function On({T:e,nlat:t,nlon:n,a=1,f32Tables:i=!1}){Br({T:e,nlat:t,nlon:n});const s=qr(e,t,{f32:i}),o=s.ntri,r=(e+1)*t,p=n/2+1,d=s.mu,h=Float64Array.from(d,f=>Math.sqrt(1-f*f)),g=Float64Array.from(d,Math.asin),w=Float64Array.from({length:n},(f,B)=>2*Math.PI*B/n),y=new Float64Array(o),l=new Float64Array(o);for(let f=0;f<=e;f++)for(let B=f;B<=e;B++){const C=Se(e,f)+B-f;y[C]=-B*(B+1)/(a*a),l[C]=B===0?0:1/y[C]}function c(f){const B=new Float64Array(2*r);for(let C=0;C<t;C++){const R=$a(f.subarray(C*n,(C+1)*n));for(let _=0;_<=e;_++)B[2*(_*t+C)]=R[2*_]/n,B[2*(_*t+C)+1]=R[2*_+1]/n}return B}function v(f,B=new Float64Array(t*n)){const C=new Float64Array(2*p);for(let R=0;R<t;R++){C.fill(0);for(let _=0;_<=e;_++)C[2*_]=f[2*(_*t+R)]*n,C[2*_+1]=f[2*(_*t+R)+1]*n;B.set(Va(C,n),R*n)}return B}const M=f=>Ga(s,c(f)),F=f=>v(st(s,f));function j(f,B){const C=st(s,B),R=st(s,f),_=st(s,f,void 0,"H"),X=st(s,B,void 0,"H"),A=new Float64Array(2*r),U=new Float64Array(2*r);for(let L=0;L<=e;L++)for(let N=0;N<t;N++){const P=2*(L*t+N),T=1/(a*h[N]);A[P]=T*(-L*C[P+1]-_[P]),A[P+1]=T*(L*C[P]-_[P+1]),U[P]=T*(-L*R[P+1]+X[P]),U[P+1]=T*(L*R[P]+X[P+1])}return{u:v(A),v:v(U)}}const m=(f,B)=>{const C=new Float64Array(f.length);for(let R=0;R<o;R++)C[2*R]=f[2*R]*B[R],C[2*R+1]=f[2*R+1]*B[R];return C},k=f=>m(f,y),x=f=>m(f,l),S=(f,B)=>({zeta:k(f),delta:k(B)});function z(f,B){const C=new Float64Array(f.length),R=new Float64Array(B.length);for(let L=0;L<t;L++)for(let N=0;N<n;N++)C[L*n+N]=f[L*n+N]*h[L],R[L*n+N]=B[L*n+N]*h[L];const _=c(C),X=c(R),A=(L,N)=>{const P=new Float64Array(2*o);for(let T=0;T<=e;T++){const Q=e-T+1,ne=t*Se(e,T),$=Se(e,T);for(let K=0;K<Q;K++){let se=0,ce=0;for(let q=0;q<t;q++){const Z=s.w[q]/(1-d[q]*d[q])/a,V=s.P[ne+q*Q+K],Y=s.H[ne+q*Q+K],de=2*(T*t+q);se+=Z*(-T*L[de+1]*V-N[de]*Y),ce+=Z*(T*L[de]*V-N[de+1]*Y)}P[2*($+K)]=se,P[2*($+K)+1]=ce}}return P},U=_.map(L=>-L);return{div:A(_,X),curl:A(X,U)}}return{T:e,nlat:t,nlon:n,a,ntri:o,specFloats:2*o,gridSize:t*n,legendre:s,mu:d,phi:g,cosphi:h,lon:w,lapEig:y,invLapEig:l,analysis:M,synthesis:F,synthesisUV:j,laplacian:k,invLaplacian:x,vortDiv:S,analysisDivCurl:z}}const ee={mode:"zonal-mean",subsolarLon:Math.PI,DeltaH:3e3,tauRad:10*86400,tauDrag:20*86400};function Ka(e,t){const n=-Math.tan(e)*Math.tan(t),a=n>=1?0:n<=-1?Math.PI:Math.acos(n);return(a*Math.sin(e)*Math.sin(t)+Math.cos(e)*Math.cos(t)*Math.sin(a))/Math.PI}function Ya(e,t,n,a){return Math.max(0,Math.sin(e)*Math.sin(n)+Math.cos(e)*Math.cos(n)*Math.cos(t-a))}const Xa={"zonal-mean":1/Math.PI,"point-sun":1};function Qa(e,{mode:t=ee.mode,declination:n=0,subsolarLon:a=ee.subsolarLon}={}){const{nlat:i,nlon:s,phi:o,lon:r}=e,p=new Float64Array(i*s);if(t==="zonal-mean")for(let d=0;d<i;d++)p.fill(Ka(o[d],n),d*s,(d+1)*s);else if(t==="point-sun")for(let d=0;d<i;d++)for(let h=0;h<s;h++)p[d*s+h]=Ya(o[d],r[h],n,a);else throw new Error(`forcing: unknown insolation mode '${t}'`);return p}function Ja(e,{mode:t=ee.mode,declination:n=0,subsolarLon:a=ee.subsolarLon,DeltaH:i=ee.DeltaH,g:s=9.80616}={}){const o=Qa(e,{mode:t,declination:n,subsolarLon:a}),r=s*i/Xa[t];for(let d=0;d<o.length;d++)o[d]*=r;const p=e.analysis(o);p[0]=0,p[1]=0;for(let d=0;d<=e.T;d++)p[2*d+1]=0;return p}const Xn=new Map;function Za({T:e,nlat:t,nlon:n,a=6371220,...i}){const s=`${e}/${t}/${n}/${a}`;let o=Xn.get(s);return o||Xn.set(s,o=On({T:e,nlat:t,nlon:n,a})),Ja(o,i)}const xt=2*Math.PI;function Rr(e,{lon0:t=0,dayLength:n=86400}={}){const a=e/n;let i=t-xt*(a-Math.floor(a));return i-=xt*Math.floor(i/xt),i>=xt?0:i}function ei(e,t,n=new Float64Array(2*(e+1))){for(let a=0;a<=e;a++)n[2*a]=Math.cos(a*t),n[2*a+1]=Math.sin(a*t);return n}const ti=`// Batched real FFT, one workgroup per row. Shared-memory radix-2 Cooley-Tukey (DIT).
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
`;function ni(e,{n:t,batch:n,wg:a=256}){if(t<64||t>512||t&t-1)throw new Error("createFFT: n must be a power of two in [64, 512]");const i=Math.log2(t),s=t/2+1,o=new Float32Array(t);for(let l=0;l<t/2;l++)o[2*l]=Math.cos(2*Math.PI*l/t),o[2*l+1]=Math.sin(2*Math.PI*l/t);const r=e.createBuffer({size:o.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(r,0,o);const p=e.createShaderModule({code:ti}),d=l=>e.createComputePipeline({layout:"auto",compute:{module:p,entryPoint:l,constants:{N:t,LOGN:i,WG:a}}}),h=d("forward_main"),g=d("inverse_main");function w(l,c,v,M){const F=e.createBindGroup({layout:l.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:v}},{binding:1,resource:{buffer:M}},{binding:2,resource:{buffer:r}}]}),j=c.beginComputePass();j.setPipeline(l),j.setBindGroup(0,F),j.dispatchWorkgroups(n),j.end()}function y(l,c,v,M=n){if(M>n)throw new Error("fft.record: rows > batch");const F=l==="forward"?h:g,j=e.createBindGroup({layout:F.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:v}},{binding:2,resource:{buffer:r}}]});return m=>{m.setPipeline(F),m.setBindGroup(0,j),m.dispatchWorkgroups(M)}}return{n:t,batch:n,specFloats:n*s*2,realFloats:n*t,forward:(l,c,v)=>w(h,l,c,v),inverse:(l,c,v)=>w(g,l,c,v),record:y,destroy(){r.destroy()}}}const fn={a:6371220,Omega:7292e-8,g:9.80616},Qn={dt:600,filter:{K:1/(3*3600),p:4}};function ri(e,t){const{bufs:n,nx:a,ny:i}=t,s=a,o=i,r=t.T??Math.floor((s-1)/3);if(Br({T:r,nlat:o,nlon:s}),o%2)throw new Error("spectral-swe: nlat must be even (north/south folding in swe-sphere.wgsl)");const p=t.dt??Qn.dt,d=t.a??fn.a,h=t.g??fn.g,g=t.filter===void 0?Qn.filter:t.filter,w=qr(r,o),y=Dn(r),l=2*y,c=o*s,v=s/2+1,M=o*v*2,F=Math.ceil(3*l/64)*64,j=ni(e,{n:s,batch:5*o,wg:Math.min(256,Math.max(64,s/2))}),m=[],k=(b,I,H)=>{const G=e.createBuffer({label:"sswe-"+b,size:Math.max(16,I*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});return H&&e.queue.writeBuffer(G,0,H),m.push(G),G},x=new Float32Array(2*w.P.length);for(let b=0;b<w.P.length;b++)x[2*b]=w.P[b],x[2*b+1]=w.H[b];const S=new Float32Array(4*(o+y)),z=Float64Array.from(w.mu,b=>Math.sqrt(1-b*b));for(let b=0;b<o;b++){const I=w.w[b],H=z[b];S.set([I/s,I/(d*H*s),s/(d*H),s],4*b)}for(let b=0;b<=r;b++)for(let I=b;I<=r;I++){const H=Se(r,b)+I-b,G=-I*(I+1)/(d*d),W=g?Math.exp(-p*g.K*Math.pow(I*(I+1)/(r*(r+1)),g.p)):1;S.set([G,I===0?0:1/G,W,b],4*(o+H))}const f={tab:k("tab",x.length,x),consts:k("consts",S.length,S),state:k("state",3*l),work:k("work",3*F+4*7*l),cas:k("case",2*l+4),phisGrid:k("phisGrid",c),fgrid:k("fgrid",c),specIn:k("specIn",4*M),gridG:k("gridG",4*c),gridP:k("gridP",5*c),specOut:k("specOut",5*M)},B={A:0,B:F,acc:2*F,dbg:3*F},C=e.createBuffer({label:"sswe-prm",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(C,0,new Float32Array([p,h,0,0])),m.push(C);const R=t.precip??k("precip-dummy",c),_=t.precipRateScale??1;let X=0;const A={enabled:!1,tauRad:1/0,tauDrag:1/0,diurnal:{enabled:!1,dayLength:86400,lon0:0}};let U={kRad:0,kDrag:0},L=null,N=null,P=null,T=null;const Q=4096,ne=Math.ceil(2*(r+1)/64)*64;let $=null,K=null,se=0,ce=0,q=0;const Z=new Float32Array(2*(r+1)),V=e.createShaderModule({label:"swe-sphere",code:`const TRUNC: u32 = ${r}u;
const NLAT: u32 = ${o}u;
const NLON: u32 = ${s}u;
const SLOT: u32 = ${F}u;
`+Ha}),Y=(b,I)=>e.createComputePipeline({label:b,layout:"auto",compute:{module:V,entryPoint:b,constants:I}}),de=(b,I)=>e.createBindGroup({layout:b.getBindGroupLayout(0),entries:Object.entries(I).map(([H,G])=>({binding:+H,resource:G instanceof GPUBuffer?{buffer:G}:G}))}),ie=(b,I,H,G=1)=>{const W=de(b,I);return ve=>{ve.setPipeline(b),ve.setBindGroup(0,W),ve.dispatchWorkgroups(H,G)}},he=[Math.ceil(y/64)],Pe=Math.ceil(c/256),Oe=b=>({buffer:f.work,offset:b*4,size:3*l*4}),tt=Y("inv_leg"),yt=Y("pointwise"),He=Y("ic_pw"),nt=Y("ic_leg"),zt=Y("write_out"),rt=b=>ie(tt,{0:f.tab,1:f.consts,3:b,4:f.specIn},Math.ceil(o/64),r+1),O={invS:rt(f.state),invA:rt(Oe(B.A)),invB:rt(Oe(B.B)),fftI:j.record("inverse",f.specIn,f.gridG,4*o),pw:ie(yt,{5:f.gridG,6:f.fgrid,7:f.gridP},Pe),fftF:j.record("forward",f.gridP,f.specOut,5*o),out:ie(zt,{2:C,5:f.gridG,11:f.cas,17:f.phisGrid,18:n[0]},Pe),icPw:ie(He,{2:C,12:n[0],13:f.gridP,14:f.fgrid},Pe),icFft:j.record("forward",f.gridP,f.specOut,4*o),icLeg:ie(nt,{0:f.tab,1:f.consts,8:f.specOut,15:f.state,16:f.cas},...he),srcPw:ie(Y("src_pw"),{2:C,19:R,13:f.gridP},Pe),srcFft:j.record("forward",f.gridP,f.specOut,o),srcLeg:ie(Y("src_leg"),{0:f.tab,1:f.consts,8:f.specOut,16:f.cas},...he)},Ee=[O.srcPw,O.srcFft,O.srcLeg],ze=(b,I=!1)=>[0,1,2,3].map(H=>ie(Y("fwd_tend",{STAGE:H,KEEP:b?1:0,LATENT:I?1:0}),{0:f.tab,1:f.consts,2:C,8:f.specOut,9:f.state,10:f.work,11:f.cas},Math.ceil(y/16))),at=ze(!1),Ut=[[at,null],[null,null]],Me=(b,I)=>{var H,G;return(H=Ut[+b])[G=+I]??(H[G]=ze(b,I))},Ne=b=>[O.pw,O.fftF,b[0],O.invB,O.fftI,O.pw,O.fftF,b[1],O.invA,O.fftI,O.pw,O.fftF,b[2],O.invB,O.fftI,O.pw,O.fftF,b[3],O.invS,O.fftI],qe=Ne(at);let wt=null;const ye=()=>X!==0,Ue=()=>A.enabled&&(U.kRad!==0||U.kDrag!==0),Le=()=>Ue()&&A.diurnal.enabled,Te=(b,I=N)=>[...b.slice(0,18),I,...b.slice(18)],Fe=[null,null],me=[null,null],vt=()=>{var I,H;if(!Ue())return ye()?wt??(wt=[...Ee,...Ne(Me(!1,!0))]):qe;const b=ye();return A.diurnal.enabled?(E(),me[I=+b]??(me[I]=b?[...Ee,...Te(Ne(Me(!1,!0)),K)]:Te(qe,K))):Fe[H=+b]??(Fe[H]=b?[...Ee,...Te(Ne(Me(!1,!0)))]:Te(qe))},Wt=b=>{const I=Ne(Me(b,ye()));return Le()&&E(),[...ye()?Ee:[],...Ue()?Te(I,Le()?K:N):I]};function u(){if(L)return;L=k("forcing",l+4);const b=e.createShaderModule({label:"swe-forcing",code:`const TRUNC: u32 = ${r}u;
`+za}),I=e.createComputePipeline({label:"apply_forcing",layout:"auto",compute:{module:b,entryPoint:"apply_forcing"}});N=ie(I,{0:f.state,1:L},...he)}function E(){if(u(),K)return;$=k("forcing-rot",Q*ne);const b=GPUShaderStage.COMPUTE,I=e.createBindGroupLayout({label:"diurnal-bgl",entries:[{binding:0,visibility:b,buffer:{type:"storage"}},{binding:1,visibility:b,buffer:{type:"read-only-storage"}},{binding:2,visibility:b,buffer:{type:"read-only-storage",hasDynamicOffset:!0,minBindingSize:8*(r+1)}},{binding:3,visibility:b,buffer:{type:"read-only-storage"}}]}),H=e.createShaderModule({label:"swe-forcing-diurnal",code:`const TRUNC: u32 = ${r}u;
const NLAT: u32 = ${o}u;
`+Wa}),G=e.createComputePipeline({label:"apply_forcing_diurnal",layout:e.createPipelineLayout({bindGroupLayouts:[I]}),compute:{module:H,entryPoint:"apply_forcing_diurnal"}}),W=e.createBindGroup({layout:I,entries:[{binding:0,resource:{buffer:f.state}},{binding:1,resource:{buffer:L}},{binding:2,resource:{buffer:$,offset:0,size:8*(r+1)}},{binding:3,resource:{buffer:f.consts}}]});K=ve=>{ve.setPipeline(G),ve.setBindGroup(0,W,[se]),ve.dispatchWorkgroups(...he)}}function D(b){const I=(b+.5)*p,H=ei(r,Rr(I,{lon0:A.diurnal.lon0,dayLength:A.diurnal.dayLength}));for(let W=0;W<H.length;W++)Z[W]=H[W];se=ce++%Q*ne*4,e.queue.writeBuffer($,se,Z)}const J=b=>b>0&&Number.isFinite(b)?-Math.expm1(-p/b):0;function oe(b={}){if(b.enabled!==void 0&&(A.enabled=!!b.enabled),b.tauRad!==void 0&&(A.tauRad=b.tauRad??1/0),b.tauDrag!==void 0&&(A.tauDrag=b.tauDrag??1/0),b.diurnal){const G=b.diurnal,W=A.diurnal;if(G.enabled!==void 0&&(W.enabled=!!G.enabled),G.dayLength!==void 0&&(W.dayLength=G.dayLength),G.lon0!==void 0&&(W.lon0=G.lon0),!(W.dayLength>0))throw new Error("setForcing: diurnal.dayLength must be > 0 (s)")}if((A.enabled||b.phiEqSpec!=null)&&u(),b.phiEqSpec!=null){let G=b.phiEqSpec;if(typeof G=="function"&&(G=G({T:r,nlat:o,nlon:s,a:d,g:h})),G.length!==l)throw new Error(`setForcing: phiEqSpec length ${G.length} != ${l}`);const W=Float32Array.from(G);W[0]=0,W[1]=0,e.queue.writeBuffer(L,0,W)}const H={kRad:J(A.tauRad),kDrag:J(A.tauDrag)};L&&e.queue.writeBuffer(L,l*4,new Float32Array([H.kRad,H.kDrag,0,0])),U=H}function te(b,I,H){const G=b.beginComputePass({label:H});for(const W of I)W(G);G.end()}function we(){const b=e.createCommandEncoder({label:"sswe-init"});te(b,[O.icPw,O.icFft,O.icLeg],"sswe-analyse-ic"),b.clearBuffer(f.work,B.A*4,3*l*4),b.copyBufferToBuffer(f.cas,0,f.work,(B.A+2*l)*4,l*4),te(b,[O.invA,O.fftI],"sswe-synth-phis"),b.copyBufferToBuffer(f.gridG,3*c*4,f.phisGrid,0,c*4),te(b,[O.invS,O.fftI,O.out],"sswe-synth-ic"),e.queue.submit([b.finish()])}we();const _t={T:r,nlat:o,nlon:s,a:d,g:h,dt:p,ntri:y,SF:l,NG:c,SLOT:F,offs:B,buffers:f,dispatches:{...O,fwd:at},loadCase({PhiBar:b,phisSpec:I,phisGrid:H,fGrid:G}){const W=new Float32Array(l+4);W.set(I),W[l]=b,e.queue.writeBuffer(f.cas,0,W),e.queue.writeBuffer(f.phisGrid,0,Float32Array.from(H)),e.queue.writeBuffer(f.fgrid,0,Float32Array.from(G))},loadState({zeta:b,delta:I,phi:H}){const G=new Float32Array(3*l);G.set(b,0),G.set(I,l),G.set(H,2*l),e.queue.writeBuffer(f.state,0,G);const W=e.createCommandEncoder();te(W,[O.invS,O.fftI],"sswe-load"),e.queue.submit([W.finish()])},encodeStage0(b,I=!0){const H=Me(I,ye());te(b,[...ye()?Ee:[],O.pw,O.fftF,H[0]],"sswe-stage0")},encodeStep(b,I=!0){Le()&&(E(),D(q++)),te(b,Wt(I),"sswe-step")},encodeOutput(b){te(b,[O.out],"sswe-out")},encodeForcing(b){u(),te(b,[N],"sswe-forcing")},get forcingBuffer(){return L}};return{tick(b,I=1,H){const G=vt(),W=G.includes(K)&&K!=null;if(W&&I>Q)throw new Error(`spectral-swe: at most ${Q} substeps per tick with the diurnal cycle`);const ve=H??q,$t=b.beginComputePass({label:"spectral-swe"});for(let Vt=0;Vt<I;Vt++){W&&D(ve+Vt);for(const ca of G)ca($t)}q+=I,O.out($t),$t.end()},get readBuf(){return 0},addPhiSpec(b){if(b.length!==l)throw new Error(`addPhiSpec: spectrum length ${b.length} != ${l}`);if(!T){P=k("perturb",l);const G=e.createShaderModule({label:"swe-perturb",code:`const TRUNC: u32 = ${r}u;
`+Ua}),W=e.createComputePipeline({label:"add_phi",layout:"auto",compute:{module:G,entryPoint:"add_phi"}});T=ie(W,{0:f.state,1:P},...he)}const I=Float32Array.from(b);I[0]=0,I[1]=0,e.queue.writeBuffer(P,0,I);const H=e.createCommandEncoder({label:"sswe-perturb"});te(H,[T,O.invS,O.fftI,O.out],"sswe-perturb"),e.queue.submit([H.finish()])},setLambda(b){X=b,e.queue.writeBuffer(C,8,new Float32Array([h*b*_]))},get lambda(){return X},setForcing:oe,get forcingEnabled(){return Ue()},get forcing(){return{...A,diurnal:{...A.diurnal},...U}},get diurnalEnabled(){return Le()},refreshCoriolis(){const b=e.createCommandEncoder({label:"sswe-refresh-f"});te(b,[O.icPw],"sswe-refresh-f"),e.queue.submit([b.finish()])},setCur(b){b===0&&(we(),q=0)},destroy(){for(const b of m)b.destroy();j.destroy()},get dispatchesPerStep(){return vt().length},dispatchesPerTick(b=1){return b*this.dispatchesPerStep+1},T:r,dt:p,debug:_t}}function Jn(e,{zeta:t,u:n,v:a,f:i,meanDepth:s,hs:o=null,g:r=9.80616}){const p=e.gridSize,d=e.specFloats;if(!t){if(!n||!a)throw new Error("balancedHeight: need zeta (spectral) or grid u, v");t=e.analysisDivCurl(n,a).curl}const h=e.invLaplacian(t),g=e.synthesisUV(h,new Float64Array(d)),w=e.synthesis(t),y=new Float64Array(p),l=new Float64Array(p),c=new Float64Array(p);for(let S=0;S<p;S++){const z=w[S]+i[S];y[S]=z*g.u[S],l[S]=z*g.v[S],c[S]=.5*(g.u[S]*g.u[S]+g.v[S]*g.v[S])}const v=e.invLaplacian(e.analysisDivCurl(y,l).curl),M=e.analysis(c),F=o?e.analysis(Float64Array.from(o,S=>r*S)):new Float64Array(d),j=new Float64Array(d);for(let S=0;S<d;S++)j[S]=v[S]-M[S]-F[S];j[0]=0,j[1]=0;const m=e.synthesis(j),k=o?e.synthesis(F):null,x=new Float64Array(p);for(let S=0;S<p;S++)x[S]=s+(m[S]+(k?k[S]:0))/r;return{h:x,u:g.u,v:g.v,zeta:t,psi:h}}const ai=86400,be={a:6371220,Omega:7292e-8,g:9.80616},Pt=[{id:"ws2",label:"WS2: steady zonal flow"},{id:"ws2-tilt",label:"WS2: steady flow, tilted 45°"},{id:"ws5",label:"WS5: flow over a mountain",terrain:{step:500,max:2e3}},{id:"bump",label:"height bump, resting sphere"},{id:"rh4",label:"Rossby-Haurwitz wave R=4"},{id:"kelvin",label:"equatorial bump (Kelvin wave)"},{id:"galewsky",label:"Galewsky jet (barotropic instability)"},{id:"galewsky-sym",label:"Galewsky jets, both hemispheres"},{id:"rest",label:"rest (uniform depth; for radiative forcing)"},{id:"manual",label:"manual (click to perturb)"}],Re={H0:5960,amp:300,lon:Math.PI,lat:Math.PI/6,radiusPerSigma:2},pn={bump:Re.H0,kelvin:500,rest:5e3,manual:5e3},ii=Re.radiusPerSigma,si={R:4,K:7848e-9,H0:8e3},kt={ampFrac:.1,lon:Math.PI,lat:0};function oi(e,{a:t,g:n,Omega:a}=be){return Math.sqrt(Math.sqrt(n*e)/(2*a/t))}const Et={umax:80,phi0:Math.PI/7,phi1:Math.PI/2-Math.PI/7,H0:1e4,hhat:120,phi2:Math.PI/4,alpha:1/3,beta:1/15,lonc:Math.PI};function li(e,t=!1){const{umax:n,phi0:a,phi1:i}=Et,s=t?Math.abs(e):e;if(s<=a||s>=i)return 0;const o=Math.exp(-4/((i-a)*(i-a)));return n/o*Math.exp(1/((s-a)*(s-i)))}const Yt=new Map;function ui(e,t,n){const a=`${e},${t},${n}`;return Yt.has(a)||Yt.set(a,On({T:e,nlat:t,nlon:n,a:be.a})),Yt.get(a)}const ci=new Set(["rh4","galewsky","galewsky-sym"]);function di(e,{nlat:t,nlon:n,T:a=Math.floor((n-1)/3),sigma:i=.1,omegaScale:s=1,depth:o,bumpDepth:r,hhat:p,ampFrac:d}){const{a:h,g}=be,w=be.Omega*s,{mu:y,w:l}=gt(t),c=t*n,v=new Float64Array(c),M=new Float64Array(c),F=new Float64Array(c),j=new Float64Array(c),m=new Float64Array(c);if(!Pt.some(A=>A.id===e))throw new Error(`makeSphereIC: unknown case '${e}'`);const k=o??r??pn[e];if(ci.has(e))return St(fi(e,{T:a,nlat:t,nlon:n,omegaScale:s,mu:y,hhat:p}),l,t,n);if(e==="kelvin"){const A=oi(k)/h,U=(d??kt.ampFrac)*k;for(let L=0;L<t;L++){const N=Math.asin(y[L]);for(let P=0;P<n;P++){const T=L*n+P,Q=2*Math.PI*P/n,ne=Math.sin(N)*Math.sin(kt.lat)+Math.cos(N)*Math.cos(kt.lat)*Math.cos(Q-kt.lon),$=Math.acos(Math.max(-1,Math.min(1,ne)));v[T]=k+U*Math.exp(-($/A)*($/A)),m[T]=2*w*Math.sin(N)}}return St({h:v,u:M,v:F,hs:j,f:m},l,t,n)}if(e==="rest"||e==="manual"){for(let A=0;A<t;A++)v.fill(k,A*n,(A+1)*n),m.fill(2*w*y[A],A*n,(A+1)*n);return St({h:v,u:M,v:F,hs:j,f:m},l,t,n)}const x=e==="ws5",S=e==="bump",z=e==="ws2-tilt"?Math.PI/4:0,f=x?20:2*Math.PI*h/(12*ai),B=x?g*5960:29400,C=Math.PI/9,R=3*Math.PI/2,_=Math.PI/6,X=Re.radiusPerSigma*i;for(let A=0;A<t;A++){const U=Math.asin(y[A]);for(let L=0;L<n;L++){const N=A*n+L,P=2*Math.PI*L/n;if(S){const Q=Math.sin(U)*Math.sin(Re.lat)+Math.cos(U)*Math.cos(Re.lat)*Math.cos(P-Re.lon),ne=Math.acos(Math.max(-1,Math.min(1,Q)));v[N]=k+Re.amp*Math.exp(-(ne/X)*(ne/X)),m[N]=2*w*Math.sin(U);continue}M[N]=f*(Math.cos(z)*Math.cos(U)+Math.sin(z)*Math.cos(P)*Math.sin(U)),F[N]=-f*Math.sin(z)*Math.sin(P);const T=-Math.cos(P)*Math.cos(U)*Math.sin(z)+Math.sin(U)*Math.cos(z);if(v[N]=(B-(h*w*f+f*f/2)*T*T)/g,m[N]=2*w*T,x){const Q=Math.min(C,Math.sqrt((P-R)**2+(U-_)**2));j[N]=2e3*(1-Q/C)}}}return St({h:v,u:M,v:F,hs:j,f:m},l,t,n)}function St(e,t,n,a){const{h:i,u:s,v:o,hs:r,f:p}=e,d=n*a;let h=0;for(let w=0;w<n;w++)for(let y=0;y<a;y++)h+=t[w]*i[w*a+y]/a;const g=new Float32Array(6*d);return g.set(i,0),g.set(s,d),g.set(o,2*d),g.set(r,4*d),g.set(p,5*d),{data:g,meanDepth:h,grid:e}}function fi(e,{T:t,nlat:n,nlon:a,omegaScale:i,mu:s,hhat:o=Et.hhat}){const{a:r,g:p}=be,d=be.Omega*i,h=ui(t,n,a),g=n*a,w=new Float64Array(g);for(let l=0;l<n;l++)w.fill(2*d*s[l],l*a,(l+1)*a);let y;if(e==="rh4"){const{R:l,K:c,H0:v}=si,M=new Float64Array(g);for(let F=0;F<n;F++){const j=Math.sqrt(1-s[F]*s[F]);for(let m=0;m<a;m++)M[F*a+m]=r*r*c*Math.pow(j,l)*s[F]*Math.cos(l*2*Math.PI*m/a)}y=Jn(h,{zeta:h.laplacian(h.analysis(M)),f:w,meanDepth:v,g:p})}else{const l=e==="galewsky-sym",c=new Float64Array(g);for(let m=0;m<n;m++)c.fill(li(Math.asin(s[m]),l),m*a,(m+1)*a);y=Jn(h,{u:c,v:new Float64Array(g),f:w,meanDepth:Et.H0,g:p});const{phi2:v,alpha:M,beta:F,lonc:j}=Et;for(let m=0;m<n;m++){const k=Math.asin(s[m]);for(let x=0;x<a;x++){let S=2*Math.PI*x/a-j;S-=2*Math.PI*Math.round(S/(2*Math.PI));const z=Math.exp(-((S/M)**2));let f=Math.exp(-(((v-k)/F)**2));l&&(f+=Math.exp(-(((-v-k)/F)**2))),y.h[m*a+x]+=o*Math.cos(k)*z*f}}}return{h:y.h,u:y.u,v:y.v,hs:new Float64Array(g),f:w}}function pi(e,{nlat:t,nlon:n,omegaScale:a=1}){const i=be.Omega*a,{mu:s}=gt(t),o=e==="ws2-tilt"?Math.PI/4:0,r=new Float32Array(t*n);for(let p=0;p<t;p++){const d=Math.asin(s[p]);for(let h=0;h<n;h++){const g=2*Math.PI*h/n,w=e==="bump"?Math.sin(d):-Math.cos(g)*Math.cos(d)*Math.sin(o)+Math.sin(d)*Math.cos(o);r[p*n+h]=2*i*w}}return r}const Zn=[{id:"T42",T:42,nlat:64,nlon:128,dt:600,label:"T42 (64×128)"},{id:"T63",T:63,nlat:96,nlon:256,dt:400,label:"T63 (96×256)"},{id:"T85",T:85,nlat:128,nlon:256,dt:300,label:"T85 (128×256)"}],hi="T42",mi=600;function gi({T:e,nlat:t,nlon:n}){const a=(e+1)*(e+2)/2,i=2*a,s=t*n,o=t*(n/2+1)*2,r=Math.ceil(3*i/64)*64,p={"legendre table (P, H)":2*a*t,consts:4*(t+a),work:3*r+4*7*i,"state x2 (6 NG)":2*6*s,"gridG (4 NG)":4*s,"gridP (5 NG)":5*s,"specIn (4 FSPEC)":4*o,"specOut (5 FSPEC)":5*o,"phisGrid, fgrid":2*s,"spectral state + case":5*i,"tracer x2, precip, accum":4*s},d={"legendre table (P, H)":2*a*t,"state (6 NG)":6*s,"specOut (5 FSPEC)":5*o,"gridP (5 NG)":5*s,work:3*r+4*7*i};let h=0,g="";for(const[y,l]of Object.entries(d))4*l>h&&(h=4*l,g=y);const w=4*Object.values(p).reduce((y,l)=>y+l,0);return{largestBuffer:h,largestName:g,totalBytes:w,maxWorkgroups:Math.max(5*t,e+1,Math.ceil(s/256)),workgroupSize:Math.min(256,Math.max(64,n/2))}}function er(e,t){if(!t)return{ok:!0};const n=gi(e),a=Math.min(t.maxStorageBufferBindingSize??1/0,t.maxBufferSize??1/0);return n.largestBuffer>a?{ok:!1,reason:`needs a ${(n.largestBuffer/2**20).toFixed(1)} MiB buffer (limit ${(a/2**20).toFixed(0)} MiB)`}:n.maxWorkgroups>(t.maxComputeWorkgroupsPerDimension??1/0)?{ok:!1,reason:`needs ${n.maxWorkgroups} workgroups per dimension`}:n.workgroupSize>(t.maxComputeInvocationsPerWorkgroup??1/0)||n.workgroupSize>(t.maxComputeWorkgroupSizeX??1/0)?{ok:!1,reason:`needs workgroup size ${n.workgroupSize}`}:{ok:!0}}const xe=86400,bi=3600,yi={bump:25,manual:25,ws2:5,"ws2-tilt":5,ws5:5,rh4:{0:5,1:2,default:5},kelvin:{0:150,1:40,default:150},galewsky:{0:5,1:2,default:5},"galewsky-sym":{0:5,1:2,default:5},rest:{0:5,1:8,default:5}},tr=(e,t)=>{const n=yi[e]??5;return typeof n=="number"?n:n[t]??n.default},re="speed-slider",wi=[{id:"default",label:"default",description:"Page start state: height bump at 30N on a resting rotating sphere, moisture on.",restoreDefaults:!0,testCase:"bump",omega:1,depth:5960,sigma:.1,values:{[re]:2,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:0,moisture:!0,view:"globe",camera:{lon:0,lat:20,distance:3.2}},{id:"rossby-wave",label:"Rossby wave (Rossby-Haurwitz R=4)",description:"Four highs and four lows drift WEST at ~22 deg/day (theory 24 for a rigid lid; the free surface slows it ~7%): a full lap in ~16 days. The pattern itself is a steady wave, not advected by the wind.",testCase:"rh4",omega:1,values:{[re]:4},display:0,moisture:!1,view:"globe",camera:{lon:180,lat:50,distance:3.2}},{id:"kelvin-wave",label:"Kelvin wave (equator, 500 m)",description:"Map view of the equator. A 50 m equatorial bump splits: a ~20 m Kelvin crest runs EAST along the equator at about sqrt(gH) = 70 m/s (+6%; one lap in ~6.3 days, it wraps the map edge), slower Rossby waves (two off-equator lobes) drift west at ~1/3 of that. Switch the view to globe to see it face-on.",testCase:"kelvin",omega:1,depth:500,values:{[re]:2},display:0,gain:150,moisture:!1,view:"map",camera:{lon:180,lat:0,distance:3.2}},{id:"adjustment-small",label:"adjustment: small bump (radiates away)",description:'Bump much smaller than the deformation radius (r0 640 km vs L_R 3300 km): it collapses into gravity waves and almost nothing (~1%) stays. Compare with "adjustment: large bump".',testCase:"bump",omega:1,depth:5960,sigma:.05,values:{[re]:1},display:0,gain:25,moisture:!1,view:"globe",camera:{lon:180,lat:30,distance:3.2}},{id:"adjustment-large",label:"adjustment: large bump (stays, geostrophic)",description:"Bump much larger than the deformation radius (r0 2550 km vs L_R 960 km at 500 m depth): a weak ring of gravity waves leaves, ~55% of the bump stays as a balanced anticyclone that slowly drifts west. Set Omega to 0 to see it all radiate away.",testCase:"bump",omega:1,depth:500,sigma:.2,values:{[re]:2},display:0,gain:15,moisture:!1,view:"globe",camera:{lon:160,lat:30,distance:3.2}},{id:"jet-instability",label:"jet instability (Galewsky)",description:"An 80 m/s jet at 45N with a small bump on it: the wave grows and rolls up into a chain of vortices by day 4-6 (vorticity). T42 resolves the roll-up only coarsely.",testCase:"galewsky",omega:1,values:{[re]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:55,distance:3}},{id:"jets-both",label:"jet instability, both hemispheres",description:"The Galewsky jet mirrored into the south: two jets roll up as mirror images (vorticity has opposite sign in the south).",testCase:"galewsky-sym",omega:1,values:{[re]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:0,distance:3.2}},{id:"mountain",label:"flow over a mountain (WS5)",terrain:!0,description:"A 20 m/s westerly hits a 2 km mountain at 30N, 90W (vorticity): an anticyclone (dark) sits over the mountain and a Rossby wave train spreads downstream (east) and around the globe.",testCase:"ws5",omega:1,values:{[re]:4},display:1,moisture:!1,view:"globe",camera:{lon:-90,lat:35,distance:3.2}},{id:"equinox-jets",label:"equinox jets (radiative forcing)",description:"Start from rest on a spinning planet and switch the sun on (equinox, day-averaged). The equator heats, the poles cool; rotation turns that temperature difference into a westerly jet in each hemisphere (map view, wind speed: two bright bands near 60 degrees N and S, mirror images; switch to globe to look at one). Jets reach ~15 m/s after 10 model days, ~25 m/s after 30 and settle near 28 m/s by day 60-90 (about a minute of run time at this speed). They are smooth and stable: no eddies in this single layer.",testCase:"rest",omega:1,depth:5e3,values:{[re]:4},display:9,gain:7,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:0,subsolarLon:180,DeltaH:ee.DeltaH,tauRad:ee.tauRad/xe,tauDrag:ee.tauDrag/xe,couple:!1},view:"map",camera:{lon:180,lat:45,distance:3.2}},{id:"solstice-winter-jet",label:"solstice: one strong winter jet",description:"Same forcing with the sun over 23.5 N (northern summer solstice). The summer pole is the warmest place and the winter hemisphere has the big temperature drop, so it gets ONE strong westerly jet (about 45-50 m/s near 40 S after 30-60 model days; map, wind speed); the summer hemisphere stays nearly calm (weak easterlies). Compare with the two equal jets at equinox.",testCase:"rest",omega:1,depth:5e3,values:{[re]:4},display:9,gain:5,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:23.5,subsolarLon:180,DeltaH:ee.DeltaH,tauRad:ee.tauRad/xe,tauDrag:ee.tauDrag/xe,couple:!1},view:"map",camera:{lon:180,lat:-40,distance:3.2}},{id:"tidally-locked",label:"tidally locked planet (point sun)",description:"A fixed sun over 180 E on the equator of a shallower (1000 m), quickly relaxing layer (tau_rad 1 day, drag 5 days): a permanent hot day side (h anomaly: bright = warm = deep, about +110 m on the equator against 0 on the night side) and a cold night side and poles. The flow settles within ~10 model days into a steady day-night circulation with up to ~40 m/s winds (switch the display to wind speed). Drag the globe to see the night side. With the default 10-day relaxation on a 5000 m layer the day-night contrast almost vanishes (gravity waves flatten it): try it with the sliders.",testCase:"rest",omega:1,depth:1e3,values:{[re]:4},display:0,gain:12,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1},view:"globe",camera:{lon:180,lat:10,distance:3.2}},{id:"diurnal-cycle",label:"diurnal cycle (moving sun, 24 h day)",description:"A point sun circles a shallow (1000 m), quickly relaxing planet once per 24 h day, moving WEST like the real sun (map, height anomaly: bright = warm = deep; the yellow dot is the subsolar point). The warm patch travels with it: a narrow tongue under the sun and a broader double lobe trailing to the east behind it, swinging by only about +-45 m on the equator (~190 m peak to peak over the globe). That is set by the relaxation time: within a day the layer manages only 1/sqrt(1 + (2 pi tau_rad/day)^2) = 16% of the equilibrium contrast at tau_rad 1 day (with the default 10-day tau_rad it would be ~8 m, invisible: shorten tau_rad to see more). At speed 1 a model day takes ~2.4 s at 60 fps (0.4 model days per second), so the patch laps the map every 2.4 s: pause or stay at speed 1 to follow it. Compare with slow-day.",testCase:"rest",omega:1,depth:1e3,values:{[re]:1},display:0,gain:40,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1,diurnal:!0,dayLength:24},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"slow-day",label:"slow day (10-day diurnal cycle)",description:"The same planet with a 10-day solar day (the sun laps the planet westward in 10 model days), so the layer has time to respond: a pair of warm lobes, one either side of the equator, sits right under the sun and travels with it, swinging by about +-140 m (3x the 24 h preset), while the wind (try wind speed) streams along the equator in a long band trailing to the east behind the sun. At speed 4 one lap takes ~6 s (1.7 model days per second). Compare with the 24 h diurnal-cycle preset.",testCase:"rest",omega:1,depth:1e3,values:{[re]:4},display:0,gain:12,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1,diurnal:!0,dayLength:240},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"sun-moisture",label:"sun-driven moisture (coupled)",description:"Equinox forcing with moisture whose saturation follows the forced temperature (coupling on): air over the warm equatorial belt holds more water, so evaporation and rain concentrate there while the cooler high latitudes stay dry. Tracer q fills in over ~10 model days and follows the warm belt as the height field spins up (~30 days); try the season slider to shift the belt.",testCase:"rest",omega:1,depth:5e3,values:{[re]:4},display:6,moisture:!0,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:0,subsolarLon:180,DeltaH:ee.DeltaH,tauRad:ee.tauRad/xe,tauDrag:ee.tauDrag/xe,couple:!0},view:"globe",camera:{lon:180,lat:20,distance:3.2}},{id:"mountain-rain",label:"rain around a mountain (WS5)",terrain:!0,description:"Moisture in the WS5 mountain flow (precipitation rate). NOT classic orographic uplift (the model has no vertical motion): the flow is pushed around the mountain, and air that turns poleward cools and rains. Result from day ~3: the mountain itself is DRY (about 0.3x the rain of the same latitude elsewhere) and a heavy rain patch sits just DOWNSTREAM (east) of it, about 2x the rain upwind; the Rossby wave train then adds weaker wet and dry patches around the globe.",testCase:"ws5",omega:1,values:{[re]:4,"evap-slider":.05,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:7,gain:2,moisture:!0,view:"globe",camera:{lon:-60,lat:35,distance:3}},{id:"sun-chasing-rain",label:"rain follows the sun (10-day day, coupled)",description:"The 10-day-day planet with moisture coupled to the temperature (precipitation rate, map). Two rain patches, one either side of the equator, follow the westward-moving sun but TRAIL it: the rain sits about 75 deg (~2 days) EAST of the subsolar point (yellow dot), and the day side gets about twice the rain of the night side. Needs ~10 days to settle. With the coupling switched off the pattern is much weaker (about half as concentrated) and sits on the other side of the sun.",testCase:"rest",omega:1,depth:1e3,values:{[re]:4,"evap-slider":.05,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:7,gain:1,moisture:!0,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!0,diurnal:!0,dayLength:240},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"rain-belt-solstice",label:"seasonal rain belt (solstice, coupled)",description:"Solstice forcing (sun over 23.5 N) with moisture whose saturation follows the forced temperature (precipitation rate, map; needs ~30 days to settle). Rain is a broad, smooth gradient that grows toward the warm summer side: the northern half gets about 2/3 of the global rain (the southern half 1/3) and the rain-weighted latitude sits ~11 deg north (0 at equinox). The wettest place is the SUMMER POLE, not a narrow tropical band: the model has no convergence, so this shows where the air can hold the most water, not an ITCZ. Move the season slider to see the pattern follow the sun.",testCase:"rest",omega:1,depth:5e3,values:{[re]:4,"evap-slider":.05,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:7,gain:3,moisture:!0,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:23.5,subsolarLon:180,DeltaH:ee.DeltaH,tauRad:ee.tauRad/xe,tauDrag:ee.tauDrag/xe,couple:!0},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"jet-rain",label:"rain along the jet roll-up (Galewsky)",description:"The Galewsky jet with moisture (precipitation rate). Day 1 is dry while the air fills up, then rain is a smooth zonal pattern, wetter toward the tropics. As the jet wave grows and rolls up (days 3-6) the rain breaks into wet and dry patches that follow the meanders: heavy where air flows poleward (cooling), dry where it flows equatorward (correlation with the north-south wind 0.8-0.97). Eddy rain grows ~50x from day 2 to day 6, tracking the roll-up. The latent-heating slider barely matters here (under 5% change in eddy vorticity at its maximum over 6 days).",testCase:"galewsky",omega:1,values:{[re]:4,"evap-slider":.05,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:7,gain:3,moisture:!0,view:"globe",camera:{lon:90,lat:55,distance:3}},{id:"click-to-perturb",label:"click to perturb (sandbox)",description:"A resting rotating sphere: click (or tap) the globe or map to drop a height bump there, shift-click (long-press on touch) for a dip. Watch gravity waves ring outward, bend with the rotation, and refocus on the opposite side after about a day. Width follows the sigma slider, size the perturb amplitude slider.",testCase:"manual",omega:1,values:{[re]:2,"lambda-slider":0},display:0,moisture:!1,view:"globe",camera:{lon:0,lat:20,distance:3.2}}];function vi(e,{resolution:t=hi,carry:n}={}){const a=Zn.find(x=>x.id===t);if(!a)throw new Error(`unknown sphere resolution '${t}'`);const i=er(a,e.limits);if(!i.ok)throw new Error(`sphere resolution ${a.id} does not fit this device: ${i.reason}`);const{T:s,nlat:o,nlon:r,dt:p}=a,{a:d,Omega:h}=fn,{mu:g}=gt(o),w=Oa(o,r),y=new Float32Array(o*4);for(let x=0;x<o;x++){const S=Math.sqrt(1-g[x]*g[x]);y.set([d*S*2*Math.PI/r,d*Math.PI/o,S,2*h*g[x]],4*x)}const l=e.createBuffer({label:"metric",size:y.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(l,0,y);let c=(n==null?void 0:n.testCase)??"bump",v=0;const M={...pn,...(n==null?void 0:n.depths)??{}};let F=(n==null?void 0:n.omegaScale)??1,j=null;const m={id:"sphere",label:"sphere (spectral)",nx:r,ny:o,wrapY:!1,dt:p,resolution:a.id,resolutions:Zn.map(x=>{const S=er(x,e.limits);return{...x,available:S.ok,reason:S.reason}}),speedScale:mi/p,carryState(){return{testCase:c,depths:{...M},omegaScale:F}},aspect:2,supportsTracer:!0,tracer:{coupling:!0,wgsl:Ba,rateScale:1/bi,radius:d,table:w.rowTable,rowInfo:Ir(Ia(w))},get defaultGain(){return tr(c,0)},defaultGainFor(x){return x>=6?5:tr(c,x)},gainRange:{min:1,max:200},moistureUnit:"per model hour",latentHeating:{max:1500,step:50,unit:"m per unit q",digits:0},presets:wi,metricBuf:l,schemes:{"spectral-swe":(x,S)=>ri(x,{...S,T:s,dt:p})},defaultScheme:"spectral-swe",renderConfig:{wgsl:Kt+Yn},views:[{id:"map",label:"map",aspect:2,smooth:!1,camera:!1,wgsl:Kt+Yn},{id:"globe",label:"globe",aspect:1,smooth:!0,camera:!0,wgsl:Kt+ja}],defaultView:"globe",moistureControls:Mr,moistureModes:Nr,forcingControls:dn,get meanDepth(){return v},get hiddenControls(){const x=["H2-slider","gp-slider","f-slider","beta-slider","Aeq-slider","tau-slider","nu4-slider","layers-group","scheme-select"];return c!=="bump"&&x.push("sigma-slider"),c in M||x.push("H-slider"),x},sliders:{"H-slider":{min:500,max:1e4,step:20,get value(){return M[c]??M.bump},name:"mean depth",hint:"(m, resets run)",title:"Resting depth of the height-bump and equatorial-bump (Kelvin) cases, in metres, remembered per case. Changing it resets the run (like σ). The other cases define their own depths.",fmt:x=>String(Math.round(x)),set(x){c in M&&(M[c]=x)}},"omega-slider":{get value(){return F},fmt:x=>x.toFixed(2),set(x){if(F=x,!j)return;const S=pi(c,{nlat:o,nlon:r,omegaScale:F});e.queue.writeBuffer(j.bufs[0],5*o*r*4,S)}}},displayModes:[{value:"0",text:"h anomaly (h − mean depth)"},{value:"1",text:"vorticity ζ"},{value:"2",text:"raw h"},{value:"9",text:"wind speed |u| (40 m/s at gain 5)"},{value:"10",text:"zonal wind u (± 40 m/s at gain 5)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],testCases:Pt,get terrainInfo(){var x;return((x=Pt.find(S=>S.id===c))==null?void 0:x.terrain)??null},get testCase(){return c},setTestCase(x){if(!Pt.some(S=>S.id===x))throw new Error(`unknown sphere test case '${x}'`);c=x},restoreDefaults(){Object.assign(M,pn)},paramOverrides(){return{h_ref:v}},formatTime(x){return(x/xe).toFixed(2)+" d"},statusInfo(){return`T${s} ${c} Ω×${F.toFixed(2)} dt=${p}s`},createState(){return j=Ar(e,m,k)},destroy(){l.destroy()}};function k(x){const S=di(c,{nlat:o,nlon:r,T:s,sigma:x,omegaScale:F,depth:M[c]});return v=S.meanDepth,S.data}return m}const hn={flat:qa,sphere:vi},_i=`// Tracer post-advection passes, BOTH geometries (docs/SPEC-T8-tracers.md, T8b). Float64 reference:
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
  couple:     f32,  // T13c (cs_apply_coupled only): 1 = q_sat uses the height-field temperature proxy
  couple_inv: f32,  // 1 / (K_COUPLE DeltaH) in 1/m (src/tracer-physics.js coupledTproxy)
  couple_lim: f32,  // clamp of the proxy to [-lim, lim]
  couple_off: f32,  // T_OFFSET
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
// T13c, used ONLY by cs_apply_coupled (the layout of that pipeline omits binding 8, so it has 7 storage
// buffers; the default pipelines are unchanged): the SWE state buffer, block 0 = h (m).
@group(0) @binding(9) var<storage, read>       swe_h:   array<f32>;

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

// T13c: same as cs_apply with q_sat from the evolving temperature proxy of the height field,
// Tproxy = clamp(T_OFFSET + (h - h_ref) / (K_COUPLE DeltaH), -lim, lim) (h_ref = Params.h_ref = area-mean h; sphere only,
// src/tracer-physics.js coupledTproxy), instead of the static per-row cos(2 phi). Lazily compiled / dispatched
// by src/tracer-state.js only while coupling is on; cs_apply itself is untouched (bit-identical default path).
@compute @workgroup_size(8, 8)
fn cs_apply_coupled(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let j = gid.y;
  let nx = params.width;
  if (i >= nx || j >= params.height) { return; }
  let k = j * nx + i;

  let qa  = q_post[k] * diag[2];
  let Tp  = clamp((swe_h[k] - params.h_ref) * tparams.couple_inv + tparams.couple_off, -tparams.couple_lim, tparams.couple_lim);
  let qs  = tparams.q_sat * exp(tparams.gamma * Tp);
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
`,We=8;function xi(e,t,n,a,i){const s=GPUShaderStage.COMPUTE,{nx:o,ny:r}=t,p=t.tracer,d=o*r,h=[0,1].map(q=>e.createBuffer({label:`tracer-${q}`,size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})),g=e.createBuffer({label:"tracer-params",size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),w=p.table??new Float32Array(4),y=e.createBuffer({label:"tracer-table",size:Math.max(16,w.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(y,0,w);const l=e.createBuffer({label:"tracer-precip",size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),c=e.createBuffer({label:"tracer-accum",size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),v=e.createBuffer({label:"tracer-diag",size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),M=e.createBuffer({label:"tracer-pmean-part",size:2*64*4,usage:GPUBufferUsage.STORAGE}),F=p.rowInfo,j=e.createBuffer({label:"tracer-rows",size:Math.max(16,F.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(j,0,F);const m=new Float32Array(12);let k=1,x=0,S=0;function z({k_evap:q,k_prec:Z,q_sat:V,fixer:Y}){Y!==void 0&&(k=Y?1:0),m.set([q,Z,V,p.rateScale??1,p.radius??0,Cr,Sa,k,x,S,La,Ea]),e.queue.writeBuffer(g,0,m)}z(i);const f=e.createBindGroupLayout({entries:[{binding:0,visibility:s,buffer:{type:"uniform"}},{binding:1,visibility:s,buffer:{type:"read-only-storage"}},{binding:2,visibility:s,buffer:{type:"read-only-storage"}},{binding:3,visibility:s,buffer:{type:"storage"}},{binding:4,visibility:s,buffer:{type:"uniform"}},{binding:5,visibility:s,buffer:{type:"read-only-storage"}}]}),B=e.createBindGroupLayout({entries:[{binding:0,visibility:s,buffer:{type:"uniform"}},{binding:1,visibility:s,buffer:{type:"uniform"}},{binding:2,visibility:s,buffer:{type:"read-only-storage"}},{binding:3,visibility:s,buffer:{type:"storage"}},{binding:4,visibility:s,buffer:{type:"storage"}},{binding:5,visibility:s,buffer:{type:"storage"}},{binding:6,visibility:s,buffer:{type:"read-only-storage"}},{binding:7,visibility:s,buffer:{type:"storage"}},{binding:8,visibility:s,buffer:{type:"storage"}}]}),C=e.createShaderModule({label:"tracer-post",code:De(_i)}),R=q=>e.createComputePipeline({label:"tracer-"+q,layout:e.createPipelineLayout({bindGroupLayouts:[B]}),compute:{module:C,entryPoint:q}}),_=R("cs_reduce"),X=R("cs_apply"),A=R("cs_pmean_part"),U=R("cs_pmean_final"),L=64,N=q=>{q.setPipeline(A),q.dispatchWorkgroups(L),q.setPipeline(U),q.dispatchWorkgroups(1)},P=e.createComputePipeline({label:"tracer",layout:e.createPipelineLayout({bindGroupLayouts:[f]}),compute:{module:e.createShaderModule({label:"tracer",code:De(p.wgsl)}),entryPoint:"cs_main"}}),T=[0,1].map(q=>[0,1].map(Z=>e.createBindGroup({label:`tracer-tc${q}-sc${Z}`,layout:f,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:n.bufs[Z]}},{binding:2,resource:{buffer:h[q]}},{binding:3,resource:{buffer:h[1-q]}},{binding:4,resource:{buffer:g}},{binding:5,resource:{buffer:y}}]}))),Q=[0,1].map(q=>e.createBindGroup({label:`tracer-post-tc${q}`,layout:B,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:g}},{binding:2,resource:{buffer:h[q]}},{binding:3,resource:{buffer:h[1-q]}},{binding:4,resource:{buffer:l}},{binding:5,resource:{buffer:v}},{binding:6,resource:{buffer:j}},{binding:7,resource:{buffer:c}},{binding:8,resource:{buffer:M}}]}));let ne=null;function $(){if(ne)return ne;const q=e.createBindGroupLayout({entries:[0,1,2,3,4,5,6,7,9].map(Y=>({binding:Y,visibility:s,buffer:{type:Y===0||Y===1?"uniform":[2,6,9].includes(Y)?"read-only-storage":"storage"}}))}),Z=e.createComputePipeline({label:"tracer-cs_apply_coupled",layout:e.createPipelineLayout({bindGroupLayouts:[q]}),compute:{module:C,entryPoint:"cs_apply_coupled"}}),V=[0,1].map(Y=>[0,1].map(de=>e.createBindGroup({label:`tracer-post-coupled-tc${Y}-sc${de}`,layout:q,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:g}},{binding:2,resource:{buffer:h[Y]}},{binding:3,resource:{buffer:h[1-Y]}},{binding:4,resource:{buffer:l}},{binding:5,resource:{buffer:v}},{binding:6,resource:{buffer:j}},{binding:7,resource:{buffer:c}},{binding:9,resource:{buffer:n.bufs[de]}}]})));return ne={pipeline:Z,bgs:V}}let K=0,se=!1,ce=i;return{bufs:h,precip:l,accum:c,diag:v,get cur(){return K},setParams(q){ce={...ce,...q},z(ce)},setCoupling({on:q,DeltaH:Z=3e3}){q=!!q&&!!p.coupling,x=q?1:0,S=q?1/(Pa*Math.max(Z,1)):0,q&&$(),z(ce)},get coupled(){return x===1},setMeanNeeded(q){if(q&&!se){const Z=e.createCommandEncoder({label:"tracer-pmean-refresh"}),V=Z.beginComputePass({label:"tracer-pmean"});V.setBindGroup(0,Q[K]),N(V),V.end(),e.queue.submit([Z.finish()])}se=!!q},get meanNeeded(){return se},tick(q,Z){const V=q.beginComputePass({label:"tracer"});V.setPipeline(P),V.setBindGroup(0,T[K][Z]),V.dispatchWorkgroups(Math.ceil(o/We),Math.ceil(r/We)),V.setPipeline(_),V.setBindGroup(0,Q[K]),V.dispatchWorkgroups(1),x?(V.setPipeline(ne.pipeline),V.setBindGroup(0,ne.bgs[K][Z]),V.dispatchWorkgroups(Math.ceil(o/We),Math.ceil(r/We)),V.setBindGroup(0,Q[K])):(V.setPipeline(X),V.dispatchWorkgroups(Math.ceil(o/We),Math.ceil(r/We))),se&&N(V),V.end(),K=1-K},reset(){e.queue.writeBuffer(h[0],0,new Float32Array(d)),e.queue.writeBuffer(h[1],0,new Float32Array(d)),e.queue.writeBuffer(l,0,new Float32Array(d)),e.queue.writeBuffer(c,0,new Float32Array(d)),e.queue.writeBuffer(v,0,new Float32Array(4)),K=0},destroy(){h.forEach(q=>q.destroy()),g.destroy(),y.destroy(),l.destroy(),c.destroy(),v.destroy(),j.destroy(),M.destroy()}}}const Lt=17,ki=e=>[1,3,5].map(t=>parseInt(e.slice(t,t+2),16)/255),Si=e=>e<=.04045?e/12.92:((e+.055)/1.055)**2.4,Pi=e=>e<=.0031308?e*12.92:1.055*Math.max(e,0)**(1/2.4)-.055;function Ei([e,t,n]){const[a,i,s]=[e,t,n].map(Si),o=Math.cbrt(.4122214708*a+.5363325363*i+.0514459929*s),r=Math.cbrt(.2119034982*a+.6806995451*i+.1073969566*s),p=Math.cbrt(.0883024619*a+.2817188376*i+.6299787005*s);return[.2104542553*o+.793617785*r-.0040720468*p,1.9779984951*o-2.428592205*r+.4505937099*p,.0259040371*o+.7827717662*r-.808675766*p]}function Li([e,t,n]){const a=(e+.3963377774*t+.2158037573*n)**3,i=(e-.1055613458*t-.0638541728*n)**3,s=(e-.0894841775*t-1.291485548*n)**3;return[4.0767416621*a-3.3077115913*i+.2309699292*s,-1.2684380046*a+2.6097574011*i-.3413193965*s,-.0041960863*a-.7034186147*i+1.707614701*s].map(r=>Math.min(1,Math.max(0,Pi(r))))}function nr(e,t=Lt){const n=e.map(a=>Ei(typeof a=="string"?ki(a):a));return Array.from({length:t},(a,i)=>{const s=i/(t-1)*(n.length-1),o=Math.min(Math.floor(s),n.length-2),r=s-o;return Li(n[o].map((p,d)=>p+(n[o+1][d]-p)*r)).map(p=>Math.round(p*1e4)/1e4)})}const rr=["#440154","#472d7b","#3b528b","#2c728e","#21908c","#27ad81","#5dc863","#aadc32","#fde725"],ar=["#000004","#1b0c41","#4a0c6b","#781c6d","#a52c60","#cf4446","#ed6925","#fb9b06","#f7d13d","#fcffa4"],Ti=["#00204d","#00336f","#39486b","#575c6d","#707173","#8a8779","#a69d75","#c4b56c","#e4cf5b","#ffea46"],ir=["#08306b","#08519c","#2171b5","#4292c6","#6baed6","#9ecae1","#c6dbef","#deebf7","#f7fbff"],Fi=["#053061","#2166ac","#4393c3","#92c5de","#d1e5f0","#f7f7f7","#fee0b6","#fdb863","#e08214","#b35806","#7f3b08"],sr=["#0a0a0a","#f6f6f6"],bt=[{id:"default",label:"default (blue)",legacy:!0,description:"The original blue map: indigo for negative, ocean blue at zero, pale seafoam for positive; one map for every mode."},{id:"cvd",label:"colour-blind safe (blue-orange)",div:Fi,seq:Ti,description:"Signed fields: dark blue - white - dark orange (ColorBrewer RdBu / PuOr halves). Non-negative fields (moisture, rain, wind speed): cividis (dark blue to yellow). Both stay distinguishable under protan, deutan and tritan vision."},{id:"viridis",label:"viridis (sequential)",div:rr,seq:rr,description:"Perceptually uniform purple - teal - yellow. On signed fields zero is the teal mid colour."},{id:"rain",label:"rain (blues)",div:ir,seq:ir,description:"Navy to pale blue (ColorBrewer Blues reversed), made for precipitation. On signed fields zero is the mid blue."},{id:"inferno",label:"inferno (sequential)",div:ar,seq:ar,description:"Perceptually uniform black - purple - orange - pale yellow. On signed fields zero is the red-purple mid colour."},{id:"grey",label:"greyscale (print)",div:sr,seq:sr,description:"Uniform lightness ramp, black to white; survives black-and-white printing. On signed fields zero is mid grey."}],Hn=bt.map(e=>e.id),Ai=e=>{const t=typeof e=="number"?e:Hn.indexOf(e);if(!(t>=0&&t<bt.length))throw new Error(`unknown palette '${e}'`);return t},mn={};for(const e of bt)e.legacy||(mn[e.id]={div:nr(e.div),seq:nr(e.seq)});const Ci=.19,Ii=[1,1,1],Mi=[.04,.04,.06],Ni=[1,.8,.42],qi=[.22,.1,0],ji=[1,.96,.88],Bi=[.05,.03,0],je=e=>`vec3f(${e.map(t=>(Math.round(t*1e4)/1e4).toString()).map(t=>t.includes(".")||t.includes("e")?t:t+".0").join(", ")})`,Xt=bt.filter(e=>!e.legacy),Gr=`fn colormap(t: f32) -> vec3f {
  let trough = vec3f(0.08, 0.02, 0.35);
  let base   = vec3f(0.03, 0.18, 0.42);
  let crest  = vec3f(0.72, 0.96, 0.98);
  if (t < 0.0) { return mix(base, trough, clamp(-t, 0.0, 1.0)); }
  return mix(base, crest, clamp(t, 0.0, 1.0));
}`,Ri=`
// ---- palettes (generated by src/palettes.js; do not edit) ----
${Gr}

const PAL_N: u32 = ${Lt}u;
// Table k = 2 (palette - 1) + seq (0 = div, 1 = seq); LUT_N stops each.
var<private> PAL_LUT: array<vec3f, ${Xt.length*2*Lt}> = array<vec3f, ${Xt.length*2*Lt}>(
${Xt.flatMap(e=>[mn[e.id].div,mn[e.id].seq].map(t=>t.map(je).join(", "))).map(e=>"  "+e).join(`,
`)}
);
const INK_SWITCH: f32 = ${Ci};
const INK_LIGHT: vec3f = ${je(Ii)};
const INK_DARK: vec3f = ${je(Mi)};
const TERRAIN_LINE_LIGHT: vec3f = ${je(Ni)};
const TERRAIN_LINE_DARK: vec3f = ${je(qi)};
const TERRAIN_RIM_LIGHT: vec3f = ${je(ji)};
const TERRAIN_RIM_DARK: vec3f = ${je(Bi)};

fn pal_lut(k: u32, s: f32) -> vec3f {
  let x = clamp(s, 0.0, 1.0) * f32(PAL_N - 1u);
  let i = min(u32(x), PAL_N - 2u);
  let o = k * PAL_N + i;
  return mix(PAL_LUT[o], PAL_LUT[o + 1u], x - f32(i));
}

// Sequential (non-negative) display modes: 6 moisture q, 7 precipitation rate, 8 accumulated precipitation, 9 wind speed.
fn mode_is_sequential(mode: u32) -> bool { return mode >= 6u && mode <= 9u; }

// t: the legacy colour-map argument, clamped to [-1, 1]. Palette 0 is the original map for every mode.
fn palette_color(t: f32, mode: u32) -> vec3f {
  if (params.palette == 0u) { return colormap(t); }
  let seq = mode_is_sequential(mode);
  let s = select(0.5 * t + 0.5, select(t, 0.5 * t + 0.5, mode == 6u), seq);
  return pal_lut(2u * (params.palette - 1u) + select(0u, 1u, seq), s);
}

fn pal_is_light(c: vec3f) -> bool { return dot(pow(c, vec3f(2.2)), vec3f(0.2126, 0.7152, 0.0722)) > INK_SWITCH; }
// Overlay inks. Palette 0 keeps the original colours (white grid, amber terrain lines), the others pick light or dark ink
// against the field colour underneath.
fn palette_grid_ink(c: vec3f) -> vec3f {
  if (params.palette == 0u) { return vec3f(1.0); }
  return select(INK_LIGHT, INK_DARK, pal_is_light(c));
}
fn palette_terrain_line(c: vec3f, default_ink: vec3f) -> vec3f {
  if (params.palette == 0u) { return default_ink; }
  return select(TERRAIN_LINE_LIGHT, TERRAIN_LINE_DARK, pal_is_light(c));
}
fn palette_terrain_rim(c: vec3f, default_ink: vec3f) -> vec3f {
  if (params.palette == 0u) { return default_ink; }
  return select(TERRAIN_RIM_LIGHT, TERRAIN_RIM_DARK, pal_is_light(c));
}
`,Gi=`
// ---- palettes: default stub (generated by src/palettes.js; do not edit) ----
${Gr}
fn palette_color(t: f32, mode: u32) -> vec3f { return colormap(t); }
fn palette_grid_ink(c: vec3f) -> vec3f { return vec3f(1.0); }
fn palette_terrain_line(c: vec3f, default_ink: vec3f) -> vec3f { return default_ink; }
fn palette_terrain_rim(c: vec3f, default_ink: vec3f) -> vec3f { return default_ink; }
`,Dr=(e,t)=>e+(t?Ri:Gi);function Di(e,t,n,a,i,s){return n.views?Hi(e,t,n,a,i,s):Oi(e,t,n,a,i,s)}function Oi(e,t,n,a,i,s){function o(p){const d=e.createShaderModule({label:p?"render-palettes":"render",code:Dr(De(n.renderConfig.wgsl),p)}),h=e.createRenderPipeline({label:p?"render-palettes":"render",layout:"auto",vertex:{module:d,entryPoint:"vs"},fragment:{module:d,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}}),g=h.getBindGroupLayout(0),w=[0,1].map(y=>[0,1].map(l=>e.createBindGroup({label:`render-s${y}-t${l}`,layout:g,entries:[{binding:0,resource:{buffer:s.buf}},{binding:1,resource:{buffer:a.bufs[y]}},{binding:2,resource:{buffer:i.bufs[l]}},{binding:3,resource:{buffer:i.precip}},{binding:4,resource:{buffer:i.accum}}]})));return{pipeline:h,bgs:w}}const r=[o(!1),null];return{destroy(){},setView(){},draw(p,d,h,g,w=0){const y=w===0?r[0]:r[1]??(r[1]=o(!0)),l=p.beginRenderPass({colorAttachments:[{view:d,clearValue:{r:.03,g:.18,b:.42,a:1},loadOp:"clear",storeOp:"store"}]});l.setPipeline(y.pipeline),l.setBindGroup(0,y.bgs[h][i.cur]),l.draw(6),l.end()}}}function Hi(e,t,n,a,i,s){const o=GPUShaderStage.FRAGMENT,r=e.createBindGroupLayout({label:"render-views",entries:[{binding:0,visibility:o,buffer:{type:"uniform"}},{binding:1,visibility:o,buffer:{type:"read-only-storage"}},{binding:2,visibility:o,buffer:{type:"read-only-storage"}},{binding:3,visibility:o,buffer:{type:"read-only-storage"}},{binding:4,visibility:o,buffer:{type:"read-only-storage"}},{binding:5,visibility:o,buffer:{type:"uniform"}},{binding:6,visibility:o,buffer:{type:"read-only-storage"}}]}),p=e.createPipelineLayout({bindGroupLayouts:[r]}),d=(c,v)=>{const M=e.createShaderModule({label:`render-${c.id}${v?"-palettes":""}`,code:Dr(De(c.wgsl),v)});return e.createRenderPipeline({label:`render-${c.id}${v?"-palettes":""}`,layout:p,vertex:{module:M,entryPoint:"vs"},fragment:{module:M,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}})},h={};for(const c of n.views)h[c.id]=[d(c,!1),null];const g=e.createBuffer({label:"render-view",size:80,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),w=[0,1].map(c=>[0,1].map(v=>e.createBindGroup({label:`render-s${c}-t${v}`,layout:r,entries:[{binding:0,resource:{buffer:s.buf}},{binding:1,resource:{buffer:a.bufs[c]}},{binding:2,resource:{buffer:i.bufs[v]}},{binding:3,resource:{buffer:i.precip}},{binding:4,resource:{buffer:i.accum}},{binding:5,resource:{buffer:g}},{binding:6,resource:{buffer:n.metricBuf}}]}))),y=new Float32Array(20);let l=n.defaultView??n.views[0].id;return{destroy(){g.destroy()},setView(c){if(!h[c])throw new Error(`unknown view '${c}'`);l=c},draw(c,v,M,F,j=0){y.fill(0),y.set(F),e.queue.writeBuffer(g,0,y);const m=c.beginRenderPass({colorAttachments:[{view:v,clearValue:{r:.012,g:.014,b:.024,a:1},loadOp:"clear",storeOp:"store"}]}),k=h[l];m.setPipeline(j===0?k[0]:k[1]??(k[1]=d(n.views.find(x=>x.id===l),!0))),m.setBindGroup(0,w[M][i.cur]),m.draw(6),m.end()}}}const fe=Math.PI/180,At=Math.tan(20*fe),or=1.25,lr=8,gn=3.2,zi=.15,Ui=8,ur={lon:0,lat:20,roll:0,dist:gn},Ge=(e,t,n)=>Math.min(n,Math.max(t,e)),ot=e=>((e+180)%360+360)%360-180,Ct=(e,t)=>e[0]*t[0]+e[1]*t[1]+e[2]*t[2],Wi=e=>{const t=Math.hypot(...e);return[e[0]/t,e[1]/t,e[2]/t]};function Or(e,t){const n=e*fe,a=t*fe;return[Math.cos(a)*Math.cos(n),Math.cos(a)*Math.sin(n),Math.sin(a)]}function $i(e){return{lon:Math.atan2(e[1],e[0])/fe,lat:Math.asin(Ge(e[2],-1,1))/fe}}function Hr(e,t){const n=e*fe,a=t*fe;return{radial:Or(e,t),east:[-Math.sin(n),Math.cos(n),0],north:[-Math.sin(a)*Math.cos(n),-Math.sin(a)*Math.sin(n),Math.cos(a)]}}function It({lon:e,lat:t,roll:n=0,dist:a}){const{radial:i,east:s,north:o}=Hr(e,t),r=n*fe,p=Math.cos(r),d=Math.sin(r),h=[0,1,2].map(w=>s[w]*p+o[w]*d),g=[0,1,2].map(w=>o[w]*p-s[w]*d);return{right:h,up:g,fwd:i.map(w=>-w),dist:a}}function Vi(e,t,n,a){const{right:i,up:s,fwd:o,dist:r}=It(e),p=Wi([0,1,2].map(d=>o[d]+t*At*a*i[d]+n*At*s[d]));return{origin:o.map(d=>-d*r),dir:p}}function Ki({origin:e,dir:t}){const n=Ct(e,t),a=n*n-(Ct(e,e)-1);if(a<0)return null;const i=-n-Math.sqrt(a);if(i<0)return null;const s=[0,1,2].map(o=>e[o]+i*t[o]);return{point:s,t:i,...$i(s)}}function Yi(e,{aspect:t=1,interp:n=!1,graticule:a,terrain:i=0,sun:s=null}={}){const{right:o,up:r,fwd:p,dist:d}=It(e),h=new Float32Array(s?20:16);return h.set(o,0),h.set(r,4),h[7]=At,h.set(p,8),h[11]=d,h[12]=n?1:0,h[13]=a??Xi(d),h[14]=t,h[15]=i,s&&(h.set(Or(s.lon,s.lat),16),h[19]=1),h}function Xi(e){const t=Ge((gn*2-e)/(gn*2-1.6),0,1);return .06+.09*t*t*(3-2*t)}function Qi(e={}){const t={...ur,...e};let n=0,a=0;t.autoRotate=!1,t.dragging=!1;const i={state:t,get lon(){return t.lon},get lat(){return t.lat},get roll(){return t.roll},get dist(){return t.dist},get autoRotate(){return t.autoRotate},set autoRotate(s){t.autoRotate=!!s},reset(){Object.assign(t,ur),n=a=0},set(s){s.lon!==void 0&&(t.lon=ot(s.lon)),s.lat!==void 0&&(t.lat=Ge(s.lat,-90,90)),s.roll!==void 0&&(t.roll=s.roll),s.dist!==void 0&&(t.dist=Ge(s.dist,or,lr)),n=a=0},basis:()=>It(t),uniform:s=>Yi(t,s),radPerPixel(s){return 2*At*(t.dist-1)/s},drag(s,o,r){const p=i.radPerPixel(r),{right:d,up:h}=It(t),{east:g,north:w}=Hr(t.lon,t.lat),y=[0,1,2].map(v=>-s*p*d[v]+o*p*h[v]),l=Ct(y,g)/Math.max(Math.cos(t.lat*fe),zi)/fe,c=Ct(y,w)/fe;return t.lon=ot(t.lon+l),t.lat=Ge(t.lat+c,-90,90),{dlon:l,dlat:c}},noteDrag(s,o,r){if(r<=0)return;const p=Math.min(1,r/.08);n+=(s/r-n)*p,a+=(o/r-a)*p},startDrag(){t.dragging=!0,n=a=0},endDrag(s=0){t.dragging=!1,(s>.12||Math.hypot(n,a)<5)&&(n=a=0)},rollBy(s){t.roll=ot(t.roll+s)},zoom(s){t.dist=Ge(1+(t.dist-1)*s,or,lr)},update(s){if(t.dragging)return!1;let o=!1;if(n!==0||a!==0){t.lon=ot(t.lon+n*s),t.lat=Ge(t.lat+a*s,-90,90),(t.lat===90||t.lat===-90)&&(a=0);const r=Math.exp(-3*s);n*=r,a*=r,Math.hypot(n,a)<.5&&(n=a=0),o=!0}return t.autoRotate&&(t.lon=ot(t.lon-Ui*s),o=!0),o}};return i}const Ji=.05,Zi=e=>ii*e;function es(e,t,n,a){const i=Math.sin(t)*Math.sin(a)+Math.cos(t)*Math.cos(a)*Math.cos(e-n);return Math.acos(Math.max(-1,Math.min(1,i)))}function ts({nlat:e,nlon:t,mu:n,lon:a,lat:i,sigma:s,amp:o}){const r=Zi(s),p=a*fe,d=i*fe,h=new Float64Array(e*t);for(let g=0;g<e;g++){const w=Math.asin(n[g]);for(let y=0;y<t;y++){const l=es(2*Math.PI*y/t,w,p,d);h[g*t+y]=o*Math.exp(-(l/r)*(l/r))}}return h}const Qt=new Map;function ns(e,t,n,a=be.a){const i=`${e}/${t}/${n}/${a}`;return Qt.has(i)||Qt.set(i,On({T:e,nlat:t,nlon:n,a})),Qt.get(i)}function rs({T:e,nlat:t,nlon:n,lon:a,lat:i,sigma:s,amp:o,g:r=be.g,a:p=be.a}){const d=ns(e,t,n,p),h=ts({nlat:t,nlon:n,mu:d.mu,lon:a,lat:i,sigma:s,amp:o}),g=d.analysis(h),w=g[0],y=new Float64Array(g.length);for(let l=2;l<g.length;l++)y[l]=r*g[l];return{spec:y,mean:w}}const zr=e=>(e%360+360)%360;function as(e,t){return e>=0&&e<=1&&t>=0&&t<=1?{lon:zr(e*360),lat:90-t*180}:null}function is(e,t,n,a=1,{limbCos:i=Ji}={}){if(!(t>=0&&t<=1&&n>=0&&n<=1))return null;const s=Vi(e,2*t-1,1-2*n,a),o=Ki(s);return!o||-(o.point[0]*s.dir[0]+o.point[1]*s.dir[1]+o.point[2]*s.dir[2])<i?null:{lon:zr(o.lon),lat:o.lat}}const Jt=86400,ss=.6;function os(e,t,n,a="flat"){let i=0,s=0,o=.25,r=.25,p=.02,d=.1,h=.01,g=.3,w=300,y=0,l=5,c=0,v=0,M=1,F=.01,j=2,m=1,k=!0,x=0,S=!0;const z=()=>S?x:0,f={enabled:!1,couple:!1,mode:ee.mode,declination:0,subsolarLon:ee.subsolarLon*180/Math.PI,DeltaH:ee.DeltaH,tauRad:ee.tauRad/Jt,tauDrag:ee.tauDrag/Jt,diurnal:!1,dayLength:24};let B=f.subsolarLon;const C=()=>f.enabled&&f.diurnal&&f.mode==="point-sun";let R=null,_,X,A,U,L,N,P,T,Q;const ne=Qi();let $=null,K=!1,se=!1;function ce(u){var E;$=((E=_.views)==null?void 0:E.find(D=>D.id===u))??null,K=($==null?void 0:$.smooth)??!1,$&&P.setView($.id)}function q(u){var J,oe;const E=_.schemes[u];if(!E)throw new Error(`scheme '${u}' not available for geometry '${_.id}'`);const D=E(e,{bufs:U.bufs,paramsBuf:L.buf,metricBuf:_.metricBuf,nx:X,ny:A,precip:N.precip,diag:N.diag,precipRateScale:((J=_.tracer)==null?void 0:J.rateScale)??1});return(oe=D.setLambda)==null||oe.call(D,z()),Y(D,!0),D}const Z=()=>_.meanDepth>0?Math.round(ss*_.meanDepth*1e3)/1e3:1/0;function V(){const u=Z();return f.DeltaH>u?(f.DeltaH=u,!0):!1}function Y(u=T,E=!1){if(!u.setForcing)return;const D=te=>te===1/0?1/0:te*Jt;if(!f.enabled){u.setForcing({enabled:!1});return}const J={enabled:!0,tauRad:D(f.tauRad),tauDrag:D(f.tauDrag)},oe=C();if(J.diurnal={enabled:oe,dayLength:f.dayLength*3600,lon0:B*Math.PI/180},E){const te=f;J.phiEqSpec=we=>Za({...we,mode:te.mode,declination:te.declination*Math.PI/180,subsolarLon:oe?0:te.subsolarLon*Math.PI/180,DeltaH:te.DeltaH})}u.setForcing(J)}const de=()=>{var u;return f.enabled&&f.couple&&S&&!!((u=_.tracer)!=null&&u.coupling)};function ie(){N.setCoupling({on:de(),DeltaH:f.DeltaH})}function he(){nt(),N.setMeanNeeded(z()!==0&&!!T.needsPrecipMean)}const Pe={};function Oe(u,E,D){var oe;const J=hn[u];if(!J)throw new Error(`unknown geometry '${u}'`);_=J(e,{...Pe[u]??{},...D?{carry:D}:{}}),{nx:X,ny:A}=_,U=_.createState(),L=ya(e,X,A,_.dt),N=xi(e,_,U,L,{k_evap:F,k_prec:j,q_sat:m,fixer:k}),P=Di(e,t,_,U,N,L),ce(_.defaultView??((oe=_.views)==null?void 0:oe[0].id)),U.uploadIC(d),N.reset(),B=f.subsolarLon,l=tt(c),Q=E&&_.schemes[E]?E:_.defaultScheme,V(),T=q(Q),he(),ie()}function tt(u){var E;return((E=_.defaultGainFor)==null?void 0:E.call(_,u))??_.defaultGain??l}function yt(){var u;T.destroy(),(u=P.destroy)==null||u.call(P),N.destroy(),U.destroy(),L.destroy(),_.destroy()}const He=()=>N.setParams({k_evap:F,k_prec:j,q_sat:m,fixer:k});Oe(a,n);function nt(){L.set({step:i,f:s,H:o,nu4:h,A_eq:g,tau:w,beta:y,gain:l,mode:c,H2:r,g_prime:p,layerMode:M,palette:v,lambda:z(),q_sat:m*Math.exp(Cr)}),_.paramOverrides&&L.set(_.paramOverrides()),L.upload()}function zt(u,E=1){if(nt(),_.supportsTracer===!1){T.tick(u,E,i),i+=E;return}if(!S){T.tick(u,E,i),i+=E;return}for(let D=0;D<E;D++)T.tick(u,1,i+D),N.tick(u,T.readBuf);i+=E}function rt(u,E){nt(),O(u,E)}function O(u,E){var D;P.draw(u,E,T.readBuf,$&&ne.uniform({aspect:$.aspect,interp:K,terrain:se?((D=_.terrainInfo)==null?void 0:D.step)??0:0,sun:f.enabled&&f.mode==="point-sun"?{lon:Le(),lat:f.declination}:null}),v)}function Ee(){i=0,B=f.subsolarLon,U.uploadIC(d),V()?(Y(T,!0),ie(),R==null||R()):C()&&Y(T,!1),T.setCur(0),N.reset()}let ze=!1;function at({lon:u,lat:E,amp:D}){if(!T.addPhiSpec||!Number.isFinite(u+E+D))return!1;const{spec:J}=rs({T:T.T,nlat:A,nlon:X,lon:u,lat:E,sigma:d,amp:D});return T.addPhiSpec(J),!0}function Ut(u){if(!_.setTestCase)throw new Error(`geometry '${_.id}' has no test cases`);_.setTestCase(u),l=tt(c),Ee()}function Me(u,E){var J,oe;const D=(J=_.sliders)==null?void 0:J[u];if(!D)throw new Error(`geometry '${_.id}' has no parameter '${u}'`);D.set(E),(oe=T.refreshCoriolis)==null||oe.call(T)}function Ne(u){var E;if(!((E=_.views)!=null&&E.some(D=>D.id===u)))throw new Error(`geometry '${_.id}' has no view '${u}'`);ce(u)}const qe=u=>{var E;return!!((E=_.moistureModes)!=null&&E.includes(u))},wt=u=>!S&&qe(u)?0:u;function ye(u){c=wt(u),l=tt(c)}function Ue(u){const E=T.readBuf;T.destroy(),T=q(u),Q=u,T.setCur(E),he()}const Le=()=>C()?Rr(i*_.dt,{lon0:B*Math.PI/180,dayLength:f.dayLength*3600})*180/Math.PI:f.subsolarLon;function Te(u,E,D){const J=E/(D*3600);return((u+360*(J-Math.floor(J)))%360+360)%360}const Fe=()=>{B=Te(f.subsolarLon,i*_.dt,f.dayLength)};function me(u,E,D){f[u]=E,u==="subsolarLon"&&(Fe(),C()&&(D=!1)),u==="mode"&&Fe(),u==="DeltaH"&&V(),Y(T,D),u==="DeltaH"&&de()&&ie(),u==="DeltaH"&&f[u]!==E&&(R==null||R())}function vt(u){if(!hn[u])throw new Error(`unknown geometry '${u}'`);const E=Q;return yt(),i=0,x=0,Oe(u,E),Q}function Wt(u){var _t;const E=_.resolutions;if(!E)throw new Error(`geometry '${_.id}' has no resolutions`);const D=E.find(b=>b.id===u);if(!D)throw new Error(`unknown resolution '${u}' for geometry '${_.id}'`);if(D.available===!1)throw new Error(`resolution ${u} is not available on this device: ${D.reason}`);if(u===_.resolution)return;const J=_.id,oe=Q,te=(_t=_.carryState)==null?void 0:_t.call(_),we={gain:l,view:$==null?void 0:$.id,smooth:K};yt(),i=0,Pe[J]={...Pe[J]??{},resolution:u},Oe(J,oe,te),l=we.gain,we.view&&(ce(we.view),K=we.smooth)}return{tick:zt,render:O,redraw:rt,reset:Ee,perturb:at,setScheme:Ue,setGeometry:vt,setResolution:Wt,setTestCase:Ut,setGeometryParam:Me,setView:Ne,get resolution(){return _.resolution??null},get resolutions(){return _.resolutions??null},get nx(){return X},get ny(){return A},get geometry(){return _},get views(){return _.views??null},get view(){return($==null?void 0:$.id)??null},get camera(){return ne},get usesCamera(){return!!($!=null&&$.camera)},get aspect(){return($==null?void 0:$.aspect)??_.aspect??1},get readBuf(){return T.readBuf},get smooth(){return K},setSmooth(u){K=!!u},get terrain(){return se},setTerrain(u){se=!!u},get terrainInfo(){return _.terrainInfo??null},get scheme(){return Q},get testCase(){return _.testCase},setF(u){s=u},setH(u){o=u},setH2(u){r=u},setGPrime(u){p=u},setSigma(u){d=u},setNu4(u){h=u},setAEq(u){g=u},setTau(u){w=u},setBeta(u){y=u},setGain(u){l=u},setMode(u){c=wt(u)},setPalette(u){v=Ai(u)},setDisplayMode:ye,setLayerMode(u){M=u},setKEvap(u){F=u,He()},setMassFixer(u){k=!!u,He()},setKPrec(u){j=u,He()},setQSat(u){m=u,He()},setLambda(u){var E;x=u,(E=T.setLambda)==null||E.call(T,z()),he()},setMoisture(u){var E;u=!!u,u!==S&&(S=u,N.reset(),(E=T.setLambda)==null||E.call(T,z()),he(),ie(),!u&&qe(c)&&ye(0))},get moisture(){return S},get perturbSupported(){return!!T.addPhiSpec},get clickPerturb(){return ze&&!!T.addPhiSpec},setClickPerturb(u){ze=!!u},get hiddenControls(){let u=[..._.hiddenControls??[],...S?[]:_.moistureControls??[]];T.addPhiSpec?ze?u=u.filter(D=>D!=="sigma-slider"):u.push("perturb-slider"):u.push("perturb-check","perturb-slider");const E=_.forcingControls;return E&&(f.enabled?(f.mode!=="point-sun"&&u.push(E.sunLon,E.diurnal),C()||u.push(E.dayLength),S||u.push(E.couple)):u.push(...E.sub)),u},get forcing(){return{...f}},get forcingEnabled(){return f.enabled},get forcingSupported(){return!!T.setForcing},get maxDeltaH(){return Z()},set onForcingChange(u){R=u},setForcingEnabled(u){u=!!u,u!==f.enabled&&(f.enabled=u,Fe(),V(),Y(T,!0),ie())},setForcingMode(u){if(u!=="zonal-mean"&&u!=="point-sun")throw new Error(`unknown forcing mode '${u}'`);me("mode",u,!0)},setDeclination(u){me("declination",u,!0)},setSubsolarLon(u){me("subsolarLon",u,!0)},setDeltaH(u){me("DeltaH",Math.max(0,u),!0)},setTauRad(u){me("tauRad",u,!1)},setTauDrag(u){me("tauDrag",u,!1)},setDiurnal(u){u=!!u,u!==f.diurnal&&(f.diurnal=u,Fe(),Y(T,!0))},setDayLength(u){if(!(u>0))throw new Error("day length must be > 0 hours");C()&&(B=Te(Le(),i*_.dt,u)),f.dayLength=u,Y(T,!1)},get subsolarLonNow(){return Le()},get diurnalActive(){return C()},setCoupleMoisture(u){f.couple=!!u,ie()},get coupleMoisture(){return f.couple},get couplingActive(){return de()},isModeAvailable(u){return S||!qe(u)},get step(){return i},get simTime(){return i*_.dt},get f(){return s},get H(){return o},get H2(){return r},get g_prime(){return p},get sigma(){return d},get nu4(){return h},get A_eq(){return g},get tau(){return w},get beta(){return y},get gain(){return l},get mode(){return c},get palette(){return Hn[v]},get layerMode(){return M},get k_evap(){return F},get tracer(){return N},get k_prec(){return j},get q_sat(){return m},get lambda(){return x}}}function ls(e,t,{isActive:n,onChange:a}){const i=new Map;let s=0,o=0,r=0,p=0,d={t:-1e9,x:0,y:0};const h=()=>e.getBoundingClientRect(),g=()=>h().height,w=()=>{const[l,c]=[...i.values()];return Math.hypot(l.x-c.x,l.y-c.y)};e.addEventListener("pointerdown",l=>{if(n()){try{e.setPointerCapture(l.pointerId)}catch{}i.set(l.pointerId,{x:l.clientX,y:l.clientY}),i.size===1?(t.startDrag(),r=0,p=o=l.timeStamp):i.size===2&&(s=w(),r=1e9),l.preventDefault()}}),e.addEventListener("pointermove",l=>{const c=i.get(l.pointerId);if(!c||!n())return;const v=l.clientX-c.x,M=l.clientY-c.y;if(c.x=l.clientX,c.y=l.clientY,i.size===1&&l.shiftKey)r+=Math.abs(v)+Math.abs(M),t.rollBy(v*.4);else if(i.size===1){r+=Math.abs(v)+Math.abs(M);const{dlon:F,dlat:j}=t.drag(v,M,g());t.noteDrag(F,j,(l.timeStamp-o)/1e3),o=l.timeStamp}else if(i.size===2){const F=w();s>0&&F>0&&t.zoom(s/F),s=F}a()});const y=l=>{i.delete(l.pointerId)&&(i.size===0?(t.endDrag((l.timeStamp-o)/1e3),l.type==="pointerup"&&r<8&&l.timeStamp-p<350&&(l.timeStamp-d.t<400&&Math.hypot(l.clientX-d.x,l.clientY-d.y)<30?(t.reset(),d.t=-1e9,a()):d={t:l.timeStamp,x:l.clientX,y:l.clientY})):i.size===1&&(s=0,r=1e9,t.startDrag()))};e.addEventListener("pointerup",y),e.addEventListener("pointercancel",y),e.addEventListener("wheel",l=>{if(!n())return;l.preventDefault();const c=l.deltaMode===1?l.deltaY*16:l.deltaMode===2?l.deltaY*400:l.deltaY;t.zoom(Math.exp(c*.0015)),a()},{passive:!1})}const cr=5,us=300,cs=450,ds=400,fs=30;function ps(e,{isEnabled:t,isCameraView:n=()=>!1,onClick:a}){let i=null,s={t:-1e9,x:0,y:0};e.addEventListener("pointerdown",o=>{if(!t()){i=null;return}if(i&&i.id!==o.pointerId){i.cancel=!0;return}if(!o.isPrimary||o.pointerType==="mouse"&&o.button!==0){i&&(i.cancel=!0);return}i={id:o.pointerId,x:o.clientX,y:o.clientY,t:o.timeStamp,cancel:!1}}),e.addEventListener("pointermove",o=>{i&&o.pointerId===i.id&&Math.hypot(o.clientX-i.x,o.clientY-i.y)>=cr&&(i.cancel=!0)}),e.addEventListener("pointercancel",o=>{i&&o.pointerId===i.id&&(i=null)}),e.addEventListener("pointerup",o=>{if(!i||o.pointerId!==i.id)return;const r=i;if(i=null,r.cancel||!t()||Math.hypot(o.clientX-r.x,o.clientY-r.y)>=cr)return;const p=o.timeStamp-r.t,d=o.pointerType==="touch";let h;if(p<us)h=o.shiftKey||o.altKey;else if(d&&p>=cs&&p<3e3)h=!0;else return;if(n()&&o.timeStamp-s.t<ds&&Math.hypot(o.clientX-s.x,o.clientY-s.y)<fs){s={t:-1e9,x:0,y:0};return}const g=e.clientWidth,w=e.clientHeight,y=e.getBoundingClientRect(),l=(o.clientX-y.left-e.clientLeft)/g,c=(o.clientY-y.top-e.clientTop)/w;a({u:l,v:c,negative:h})&&(s={t:o.timeStamp,x:o.clientX,y:o.clientY})})}const Tt=document.getElementById("status"),dr=document.getElementById("pause-btn"),hs=document.getElementById("reset-btn"),Ae=document.getElementById("scheme-select"),Ft=document.getElementById("geometry-select"),bn=document.getElementById("speed-slider"),ms=document.getElementById("speed-val"),gs=document.getElementById("speed-unit"),Ye=document.getElementById("resolution-select"),Zt=document.getElementById("sigma-slider"),fr=document.getElementById("sigma-val"),ae=document.getElementById("H-slider"),zn=document.getElementById("H-val"),Be=document.getElementById("H2-slider"),bs=document.getElementById("H2-val"),ys=document.getElementById("cbt-val"),ws=document.getElementById("c1-val"),Mt=document.getElementById("c1-display"),Ke=document.getElementById("gp-slider"),vs=document.getElementById("gp-val"),_s=document.getElementById("c2-val"),ct=document.getElementById("f-slider"),xs=document.getElementById("f-val"),ks=document.getElementById("lr-val"),en=document.getElementById("nu4-slider"),pr=document.getElementById("nu4-val"),tn=document.getElementById("Aeq-slider"),hr=document.getElementById("Aeq-val"),nn=document.getElementById("tau-slider"),mr=document.getElementById("tau-val"),rn=document.getElementById("beta-slider"),gr=document.getElementById("beta-val"),le=document.getElementById("display-select"),Ie=document.getElementById("gain-slider"),yn=document.getElementById("gain-val"),Xe=document.getElementById("palette-select"),ke=document.getElementById("case-select"),Ss=document.getElementById("ic-group"),wn=document.getElementById("perturb-check"),an=document.getElementById("perturb-slider"),Ps=document.getElementById("perturb-val"),Ze=document.getElementById("canvas"),Es=Ze.width,Ce=document.getElementById("view-select"),Ls=document.getElementById("view-label"),Ts=document.getElementById("view-sep"),vn=document.getElementById("smooth-check"),Fs=document.getElementById("smooth-label"),As=document.getElementById("smooth-sep"),_n=document.getElementById("terrain-check"),Cs=document.getElementById("terrain-label"),br=document.getElementById("terrain-note"),Nt=document.getElementById("rotate-check"),Is=document.getElementById("rotate-label"),xn=document.getElementById("omega-slider"),Ur=document.getElementById("omega-val"),sn=document.getElementById("evap-slider"),yr=document.getElementById("evap-val"),on=document.getElementById("qsat-slider"),wr=document.getElementById("qsat-val"),ln=document.getElementById("prec-slider"),vr=document.getElementById("prec-val"),Qe=document.getElementById("lambda-slider"),Wr=document.getElementById("lambda-val"),$r=document.getElementById("lambda-label"),Ms=document.getElementById("lambda-hint"),kn=document.getElementById("moisture-check"),Sn=document.getElementById("forcing-check"),Pn=document.getElementById("fmode-select"),En=document.getElementById("season-slider"),Vr=document.getElementById("season-val"),Ln=document.getElementById("sunlon-slider"),Kr=document.getElementById("sunlon-val"),qt=document.getElementById("deltah-slider"),Yr=document.getElementById("deltah-val"),Tn=document.getElementById("taurad-slider"),Xr=document.getElementById("taurad-val"),Fn=document.getElementById("taudrag-slider"),Qr=document.getElementById("taudrag-val"),An=document.getElementById("couple-check"),Cn=document.getElementById("diurnal-check"),In=document.getElementById("daylen-slider"),Jr=document.getElementById("daylen-val"),Zr=document.getElementById("sunnow-val"),ue=document.getElementById("preset-select"),Ns=document.getElementById("preset-label"),qs=document.getElementById("preset-sep"),_r=document.getElementById("preset-desc"),ea=document.getElementById("evap-label"),ta=document.getElementById("prec-label"),js=document.getElementById("evap-hint"),Bs=document.getElementById("prec-hint"),Mn={evap:ea.title,prec:ta.title,lambda:$r.title},jt=document.getElementById("layer1-btn"),Bt=document.getElementById("layer2-btn"),xr=document.getElementById("h2-sep"),kr=document.getElementById("h2-label"),Sr=document.getElementById("gp-sep"),Pr=document.getElementById("gp-label"),Rt=document.getElementById("h1-name"),Gt=document.getElementById("h1-hint"),mt=document.getElementById("h1-label-el");let lt=!1,dt=parseInt(bn.value),pe=!0,$e=!0,ut=0,_e=NaN;const na=[{value:"0",text:"h anomaly (h − h_eq)"},{value:"1",text:"vorticity"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],ra=[{value:"0",text:"h₁ anomaly (h₁ − h_eq)"},{value:"1",text:"vorticity layer 1"},{value:"2",text:"raw h₁"},{value:"3",text:"h₂ interface"},{value:"4",text:"barotropic vorticity"},{value:"5",text:"baroclinic vorticity (ζ₁−ζ₂)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}];let Nn=null;function qn(e){var n;Nn&&(e=e.filter(a=>Nn.isModeAvailable(parseInt(a.value))));const t=le.value;for(;le.options.length;)le.remove(0);for(const{value:a,text:i}of e)le.add(new Option(i,a));e.some(a=>a.value===t)?le.value=t:le.value=((n=e[0])==null?void 0:n.value)??"0"}function ht(e,t){zn.textContent=e.toFixed(2),pe?(bs.textContent=t.toFixed(2),ys.textContent=Math.sqrt(e+t).toFixed(2)):ws.textContent=Math.sqrt(e).toFixed(2)}function ft(e,t,n){if(!pe)return;vs.textContent=e.toFixed(2);const a=t>0&&n>0?Math.sqrt(e*t*n/(t+n)):0;_s.textContent=a.toFixed(2)}function pt(e,t,n){const a=Math.sqrt(pe?t+n:t);xs.textContent=e.toFixed(3),ks.textContent=e>0?(a/e).toFixed(1):"∞"}function Er(e,t){pe=e;const n=o=>{o.style.display="none"},a=o=>{o.style.display=""};if(e)a(xr),a(kr),a(Sr),a(Pr),n(Mt),Rt.textContent="H₁",Gt.textContent="(upper depth)",mt.title="Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).",qn(ra),Bt.classList.add("layer-active"),jt.classList.remove("layer-active");else{n(xr),n(kr),n(Sr),n(Pr),a(Mt),Rt.textContent="H",Gt.textContent="(depth)",mt.title="Mean layer depth. Wave speed c=√H.";const o=parseInt(le.value);qn(na),o>=3&&o<=5&&(le.value="0",t.setDisplayMode(0),et(t)),jt.classList.add("layer-active"),Bt.classList.remove("layer-active")}t.setLayerMode(e?1:0),t.reset();const i=parseFloat(ae.value),s=parseFloat(Be.value);ht(i,s),pt(parseFloat(ct.value),i,s),ft(parseFloat(Ke.value),i,s)}const Rs={"lax-friedrichs":"Lax-Friedrichs (1st order)",rk4:"RK4 (4th order)"},Gs="label, #layers-group";let un=[];function Ds(){for(const e of document.querySelectorAll(".controls-row")){let t=!1,n=null,a=!1;for(const i of e.children)if(i.classList.contains("dim")&&i.textContent.trim()==="|"){if(i.style.display==="none")continue;i.classList.remove("geo-hidden"),!t||n?i.classList.add("geo-hidden"):n=i}else getComputedStyle(i).display!=="none"&&(t=a=!0,n=null);n&&n.classList.add("geo-hidden"),e.classList.toggle("geo-hidden",!a)}}function Ht(e){for(const t of un)t.classList.remove("geo-hidden");un=[];for(const t of e.hiddenControls){const n=document.getElementById(t),a=(n==null?void 0:n.closest(Gs))??n;a&&(a.classList.add("geo-hidden"),un.push(a))}Ds()}const cn={min:ae.min,max:ae.max,step:ae.step,title:mt.title};function jn(e){var a,i;const t=(a=e.geometry.sliders)==null?void 0:a["H-slider"];t?(ae.min=t.min,ae.max=t.max,ae.step=t.step,ae.value=t.value,zn.textContent=t.fmt(t.value),Rt.textContent=t.name,Gt.textContent=t.hint,mt.title=t.title,Mt.style.display="none"):(ae.min=cn.min,ae.max=cn.max,ae.step=cn.step,ae.value=e.H,Rt.textContent=pe?"H₁":"H",Gt.textContent=pe?"(upper depth)":"(depth)",mt.title=pe?"Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).":"Mean layer depth. Wave speed c=√H.",Mt.style.display=pe?"none":"",ht(e.H,e.H2));const n=(i=e.geometry.sliders)==null?void 0:i["omega-slider"];n&&(xn.value=n.value,Ur.textContent=n.fmt(n.value))}function aa(e){qn(e.geometry.displayModes??(pe?ra:na));const t=parseInt(le.value);t!==e.mode&&e.setDisplayMode(t)}function Os(e){const t=e.presets??[];for(;ue.options.length;)ue.remove(0);for(const n of t)ue.add(new Option(n.label,n.id));Ns.style.display=qs.style.display=t.length?"":"none",Un(e)}const Je="custom",Hs="Custom settings: a control was changed by hand after the scenario. Choose a scenario to restore it.";function Un(e){var i;const t=ue.value===Je,n=(i=e.presets)==null?void 0:i.find(s=>s.id===ue.value),a=t?Hs:(n==null?void 0:n.description)??"";_r.textContent=a,_r.style.display=a?"":"none"}let Bn=!1;const zs=new Set(["palette-select","perturb-check","perturb-slider","preset-select","geometry-select","resolution-select","smooth-check"]);function Us(e){var n;if(!((n=e.presets)!=null&&n.length)||ue.value===Je)return;const t=new Option("(custom)",Je);t.disabled=!0,ue.add(t),ue.value=Je,Un(e)}function Ws(){for(const e of[...ue.options])e.value===Je&&ue.remove(e.index)}function Ve(e,t){e.dispatchEvent(new Event(t,{bubbles:!0}))}function $s(e,t){var i;const n=e.geometry,a=(i=n.presets)==null?void 0:i.find(s=>s.id===t);if(a){Bn=!0;try{Vs(e,n,a)}finally{Bn=!1}Ws(),ue.value=a.id,Un(n)}}function Vs(e,t,n){var i,s;n.restoreDefaults&&((i=t.restoreDefaults)==null||i.call(t)),sa(e,n.moisture??!0),n.layers!==void 0&&n.layers===2!==pe&&(n.layers===2?Bt:jt).click(),n.scheme&&t.schemes[n.scheme]&&(Ae.value=n.scheme,Ve(Ae,"change")),n.testCase!==void 0&&t.testCases&&(ke.value=n.testCase,Ve(ke,"change"));const a={...n.values??{}};n.omega!==void 0&&(a["omega-slider"]=n.omega),n.depth!==void 0&&(a["H-slider"]=n.depth),n.sigma!==void 0&&(a["sigma-slider"]=n.sigma);for(const[o,r]of Object.entries(a)){const p=document.getElementById(o);p&&(p.value=r,Ve(p,"input"))}if(Qs(e,n.forcing??{enabled:!1}),n.display!==void 0&&(le.value=String(n.display),Ve(le,"change")),n.gain!==void 0&&(e.setGain(n.gain),et(e)),n.palette!==void 0&&Hn.includes(n.palette)&&(Xe.value=n.palette,Ve(Xe,"change")),n.terrain!==void 0&&Ot(e,n.terrain),n.view!==void 0&&((s=e.views)!=null&&s.some(o=>o.id===n.view))&&(Ce.value=n.view,Ve(Ce,"change")),n.camera&&e.views){const o=n.camera;e.camera.set({lon:o.lon,lat:o.lat,roll:0,...o.distance!==void 0?{dist:o.distance}:{}}),e.camera.autoRotate=!!n.autoRotate,Nt.checked=e.camera.autoRotate}e.reset()}const Ks={min:Ie.min,max:Ie.max};function Ys(e){const t=e.geometry.gainRange??Ks;Ie.min=t.min,Ie.max=t.max}function et(e){Ie.value=e.gain,yn.textContent=e.gain.toFixed(0)}function ia(e,t){var n;return t.toFixed(((n=e.geometry.latentHeating)==null?void 0:n.digits)??3)}function Xs(e){const t=e.geometry.latentHeating??{max:.1,step:.005,unit:""};Qe.min=0,Qe.max=t.max,Qe.step=t.step,Qe.value=e.lambda,Wr.textContent=ia(e,e.lambda),Ms.textContent=`(${t.unit})`,$r.title=`${Mn.lambda} Units: ${t.unit}; range 0..${t.max}.`}function sa(e,t){kn.checked=t,e.setMoisture(t),aa(e),et(e),ge(e)}const oa=100,Dt=e=>Number.isInteger(e)?String(e):e.toFixed(2).replace(/0$/,"");function ge(e){const t=e.forcing;Sn.checked=t.enabled,Pn.value=t.mode,En.value=t.declination,Vr.textContent=t.declination.toFixed(1),Ln.value=t.subsolarLon,Kr.textContent=String(Math.round(t.subsolarLon));const n=Number.isFinite(e.maxDeltaH)?Math.max(50,Math.floor(e.maxDeltaH/50)*50):3e3;qt.max=n,qt.value=t.DeltaH,Yr.textContent=String(Math.round(t.DeltaH)),Tn.value=t.tauRad,Xr.textContent=Dt(t.tauRad),Fn.value=Number.isFinite(t.tauDrag)?t.tauDrag:oa,Qr.textContent=Number.isFinite(t.tauDrag)?Dt(t.tauDrag):"off",An.checked=e.coupleMoisture,Cn.checked=t.diurnal,In.value=t.dayLength,Jr.textContent=String(Math.round(t.dayLength)),Zr.textContent=String(Math.round(e.subsolarLonNow)),Ht(e)}function Qs(e,t){t.mode!==void 0&&e.setForcingMode(t.mode),t.declination!==void 0&&e.setDeclination(t.declination),t.subsolarLon!==void 0&&e.setSubsolarLon(t.subsolarLon),t.DeltaH!==void 0&&e.setDeltaH(t.DeltaH),t.tauRad!==void 0&&e.setTauRad(t.tauRad),t.tauDrag!==void 0&&e.setTauDrag(t.tauDrag),t.dayLength!==void 0&&e.setDayLength(t.dayLength),t.diurnal!==void 0?e.setDiurnal(t.diurnal):(t.enabled!==void 0||t.mode!==void 0)&&e.setDiurnal(!1),t.couple!==void 0&&e.setCoupleMoisture(t.couple),t.enabled!==void 0&&e.setForcingEnabled(t.enabled),ge(e)}function la(e){const t=e.resolutions;for(;Ye.options.length;)Ye.remove(0);if(t){for(const n of t){const a=new Option(n.available===!1?`${n.label} (unavailable)`:n.label,n.id);a.disabled=n.available===!1,n.reason&&(a.title=n.reason),Ye.add(a)}Ye.value=e.resolution}ua(e)}function ua(e){const t=e.geometry.speedScale??1;gs.textContent=t===1?"steps/frame":`× ${Math.round(e.geometry.dt*t)} s/frame (${+(dt*t).toFixed(2)} steps of ${e.geometry.dt} s)`}function Lr(e){const t=e.geometry;for(la(e);Ae.options.length;)Ae.remove(0);for(const i of Object.keys(t.schemes))Ae.add(new Option(Rs[i]??i,i));Ae.value=e.scheme,Ft.value=t.id;const n=!!t.testCases;if(Ss.style.display=n?"":"none",n){for(;ke.options.length;)ke.remove(0);for(const i of t.testCases)ke.add(new Option(i.label,i.id));ke.value=t.testCase}Os(t);const a=t.moistureUnit??"";js.textContent=`(evaporation, ${a})`,Bs.textContent=`(precipitation, ${a})`,ea.title=`${Mn.evap} Units: ${a}.`,ta.title=`${Mn.prec} Units: ${a}.`,Xs(e),Ys(e),aa(e),et(e),jn(e),Ht(e),Gn(e),Rn(e,t.testCase==="manual"),ge(e)}function Ot(e,t){const n=e.terrainInfo;t!==void 0&&e.setTerrain(t&&!!n),n||e.setTerrain(!1),Cs.style.display=n&&e.views?"":"none",_n.checked=e.terrain,br.textContent=n?`terrain: contours every ${n.step} m, max ${n.max} m`:"",br.style.display=n&&e.views&&e.terrain?"":"none"}function Rn(e,t){t!==void 0&&e.setClickPerturb(t),wn.checked=e.clickPerturb,Ze.classList.toggle("perturb-on",e.clickPerturb),Ht(e)}function Gn(e){const t=e.views,n=(a,i)=>{a.style.display=i?"":"none"};if(n(Ls,!!t),n(Ts,!!t),t){for(;Ce.options.length;)Ce.remove(0);for(const a of t)Ce.add(new Option(a.label,a.id));Ce.value=e.view}n(Fs,!!t),n(As,!!t),n(Is,e.usesCamera),vn.checked=e.smooth,Ot(e),Nt.checked=e.camera.autoRotate,Ze.height=Math.round(Es/e.aspect),Ze.classList.toggle("camera-view",e.usesCamera)}async function Js(){var F,j;if(!navigator.gpu){Tt.textContent="WebGPU not supported — use Chrome 113+ or Safari 18+";return}const e=await navigator.gpu.requestAdapter();if(!e){Tt.textContent="No GPU adapter found";return}const t=e.features.has("timestamp-query"),n=await e.requestDevice(t?{requiredFeatures:["timestamp-query"]}:void 0),a=new URLSearchParams(location.search).has("test")?window.parent:null;(F=a==null?void 0:a.__appDevice)==null||F.call(a,n);const s=document.getElementById("canvas").getContext("webgpu"),o=navigator.gpu.getPreferredCanvasFormat();s.configure({device:n,format:o,alphaMode:"opaque"});const r=os(n,o,void 0,"sphere");Nn=r,r.onForcingChange=()=>ge(r),a&&(window.__app={sim:r,device:n});for(const m of Object.keys(hn))Ft.add(new Option(m,m));const p=e.info??await((j=e.requestAdapterInfo)==null?void 0:j.call(e))??{},d=p.description||p.vendor||"gpu";fr.textContent=r.sigma.toFixed(2),Zt.value=r.sigma,ae.value=r.H,Be.value=r.H2,Ke.value=r.g_prime,ht(r.H,r.H2),ft(r.g_prime,r.H,r.H2),pt(r.f,r.H,r.H2),en.value=r.nu4,pr.textContent=r.nu4.toFixed(3),tn.value=r.A_eq,hr.textContent=r.A_eq.toFixed(2),nn.value=r.tau,mr.textContent=r.tau.toFixed(0),rn.value=r.beta,gr.textContent=r.beta.toFixed(3),Ie.value=r.gain,yn.textContent=r.gain.toFixed(0),le.value=r.mode.toString();for(const m of bt){const k=new Option(m.label,m.id);k.title=m.description,Xe.add(k)}Xe.value=r.palette,sn.value=r.k_evap,yr.textContent=r.k_evap.toFixed(3),on.value=r.q_sat,wr.textContent=r.q_sat.toFixed(1),ln.value=r.k_prec,vr.textContent=r.k_prec.toFixed(1),Lr(r),dr.addEventListener("click",()=>{lt=!lt,dr.textContent=lt?"play":"pause"}),bn.addEventListener("input",()=>{dt=parseInt(bn.value),ms.textContent=dt,ua(r)}),Zt.addEventListener("input",()=>{const m=parseFloat(Zt.value);fr.textContent=m.toFixed(2),r.setSigma(m),r.reset()}),ae.addEventListener("input",()=>{var S;const m=(S=r.geometry.sliders)==null?void 0:S["H-slider"];if(m){const z=parseFloat(ae.value);r.setGeometryParam("H-slider",z),zn.textContent=m.fmt(z),r.reset(),ge(r);return}const k=parseFloat(ae.value),x=parseFloat(Be.value);r.setH(k),ht(k,x),pt(parseFloat(ct.value),k,x),ft(parseFloat(Ke.value),k,x)}),xn.addEventListener("input",()=>{const m=parseFloat(xn.value);r.setGeometryParam("omega-slider",m),Ur.textContent=r.geometry.sliders["omega-slider"].fmt(m)}),Be.addEventListener("input",()=>{const m=parseFloat(Be.value),k=parseFloat(ae.value);r.setH2(m),ht(k,m),pt(parseFloat(ct.value),k,m),ft(parseFloat(Ke.value),k,m)}),Ke.addEventListener("input",()=>{const m=parseFloat(Ke.value);r.setGPrime(m),ft(m,parseFloat(ae.value),parseFloat(Be.value))}),ct.addEventListener("input",()=>{const m=parseFloat(ct.value);r.setF(m),pt(m,parseFloat(ae.value),parseFloat(Be.value))}),en.addEventListener("input",()=>{const m=parseFloat(en.value);r.setNu4(m),pr.textContent=m.toFixed(3)}),tn.addEventListener("input",()=>{const m=parseFloat(tn.value);r.setAEq(m),hr.textContent=m.toFixed(2)}),nn.addEventListener("input",()=>{const m=parseFloat(nn.value);r.setTau(m),mr.textContent=m.toFixed(0)}),rn.addEventListener("input",()=>{const m=parseFloat(rn.value);r.setBeta(m),gr.textContent=m.toFixed(3)}),Ie.addEventListener("input",()=>{const m=parseFloat(Ie.value);r.setGain(m),yn.textContent=m.toFixed(0)}),Xe.addEventListener("change",()=>{r.setPalette(Xe.value)}),le.addEventListener("change",()=>{r.setDisplayMode(parseInt(le.value)),et(r)}),kn.addEventListener("change",()=>sa(r,kn.checked)),Sn.addEventListener("change",()=>{r.setForcingEnabled(Sn.checked),ge(r)}),Pn.addEventListener("change",()=>{r.setForcingMode(Pn.value),ge(r)}),En.addEventListener("input",()=>{const m=parseFloat(En.value);r.setDeclination(m),Vr.textContent=m.toFixed(1)}),Ln.addEventListener("input",()=>{const m=parseFloat(Ln.value);r.setSubsolarLon(m),Kr.textContent=String(Math.round(m))}),qt.addEventListener("input",()=>{r.setDeltaH(parseFloat(qt.value)),Yr.textContent=String(Math.round(r.forcing.DeltaH))}),Tn.addEventListener("input",()=>{const m=parseFloat(Tn.value);r.setTauRad(m),Xr.textContent=Dt(m)}),Fn.addEventListener("input",()=>{const m=parseFloat(Fn.value),k=m>=oa;r.setTauDrag(k?1/0:m),Qr.textContent=k?"off":Dt(m)}),An.addEventListener("change",()=>r.setCoupleMoisture(An.checked)),Cn.addEventListener("change",()=>{r.setDiurnal(Cn.checked),ge(r)}),In.addEventListener("input",()=>{const m=parseFloat(In.value);r.setDayLength(m),Jr.textContent=String(Math.round(m))}),ue.addEventListener("change",()=>{ue.value!==Je&&$s(r,ue.value)});const h=m=>{var x;if(Bn)return;const k=m.target;!(k!=null&&k.id)||zs.has(k.id)||(m.type==="click"?k.id==="layer1-btn"||k.id==="layer2-btn":(x=k.matches)!=null&&x.call(k,"input, select"))&&Us(r.geometry)};for(const m of["input","change","click"])document.addEventListener(m,h);hs.addEventListener("click",()=>r.reset()),Ae.addEventListener("change",()=>{r.setScheme(Ae.value)}),Ce.addEventListener("change",()=>{r.setView(Ce.value),Gn(r)}),vn.addEventListener("change",()=>r.setSmooth(vn.checked)),_n.addEventListener("change",()=>Ot(r,_n.checked)),Nt.addEventListener("change",()=>{r.camera.autoRotate=Nt.checked}),ls(Ze,r.camera,{isActive:()=>r.usesCamera,onChange:()=>{$e=!0}}),wn.addEventListener("change",()=>Rn(r,wn.checked)),an.addEventListener("input",()=>{Ps.textContent=an.value}),ps(Ze,{isEnabled:()=>r.clickPerturb,isCameraView:()=>r.usesCamera,onClick:({u:m,v:k,negative:x})=>{const S=r.usesCamera?is(r.camera.state,m,k,r.aspect):as(m,k);if(!S)return!1;const z=r.perturb({lon:S.lon,lat:S.lat,amp:(x?-1:1)*parseFloat(an.value)});return z&&($e=!0),z}}),Ft.addEventListener("change",()=>{r.setGeometry(Ft.value),ut=0,_e=NaN,Lr(r)}),Ye.addEventListener("change",()=>{r.setResolution(Ye.value),ut=0,_e=NaN,la(r),jn(r),Gn(r),ge(r)}),ke.addEventListener("change",()=>{r.setTestCase(ke.value),et(r),jn(r),Ht(r),Ot(r,!0),Rn(r,ke.value==="manual"),ge(r)}),sn.addEventListener("input",()=>{const m=parseFloat(sn.value);r.setKEvap(m),yr.textContent=m.toFixed(3)}),on.addEventListener("input",()=>{const m=parseFloat(on.value);r.setQSat(m),wr.textContent=m.toFixed(1)}),ln.addEventListener("input",()=>{const m=parseFloat(ln.value);r.setKPrec(m),vr.textContent=m.toFixed(1)}),Qe.addEventListener("input",()=>{const m=parseFloat(Qe.value);r.setLambda(m),Wr.textContent=ia(r,m)}),jt.addEventListener("click",()=>{pe&&Er(!1,r)}),Bt.addEventListener("click",()=>{pe||Er(!0,r)});for(const m of["input","change","click"])document.addEventListener(m,()=>{$e=!0});const g=15;let w=0,y=!1;const l=t?{set:n.createQuerySet({type:"timestamp",count:2}),resolve:n.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}),read:n.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})}:null,c=(m,k)=>m.beginComputePass({label:"timestamp",timestampWrites:{querySet:l.set,...k===0?{beginningOfPassWriteIndex:0}:{endOfPassWriteIndex:1}}}).end();let v=performance.now();function M(m=performance.now()){const k=Math.min((m-v)/1e3,.1);if(v=m,r.usesCamera&&r.camera.update(k)&&($e=!0),lt&&$e){const f=n.createCommandEncoder({label:"redraw"});r.redraw(f,s.getCurrentTexture().createView()),n.queue.submit([f.finish()])}if($e=!1,!lt){const f=n.createCommandEncoder({label:"frame"}),B=r.geometry.speedScale??1;let C=dt;B!==1&&(ut+=dt*B,C=Math.floor(ut+1e-9),ut-=C);const R=C>0&&!y&&++w%g===0;R&&l&&c(f,0),C>0&&r.tick(f,C),R&&l&&(c(f,1),f.resolveQuerySet(l.set,0,2,l.resolve,0),f.copyBufferToBuffer(l.resolve,0,l.read,0,16)),r.render(f,s.getCurrentTexture().createView());const _=performance.now();if(n.queue.submit([f.finish()]),R){y=!0;const X=A=>{A>0&&(_e=Number.isFinite(_e)?.7*_e+.3*A:A),y=!1};l?l.read.mapAsync(GPUMapMode.READ).then(()=>{const[A,U]=new BigUint64Array(l.read.getMappedRange());l.read.unmap(),X(Number(U-A)/1e6/C)},()=>{y=!1}):n.queue.onSubmittedWorkDone().then(()=>X((performance.now()-_)/C))}}const x=r.geometry,S=x.formatTime?x.formatTime(r.simTime):r.simTime.toFixed(1);let z=x.statusInfo?` | ${x.statusInfo()}`:"";if(r.moisture||(z+=" | moisture off"),Number.isFinite(_e)&&(z+=` | ${l?"":"≤"}${_e<1?_e.toFixed(2):_e.toFixed(1)} ms/step`),r.usesCamera){const f=r.camera;z+=` | view ${f.lon.toFixed(0)}°E ${f.lat.toFixed(0)}°N ×${(1/(f.dist-1)).toFixed(1)}${f.roll?` tilt ${f.roll.toFixed(0)}°`:""}`}r.diurnalActive&&(Zr.textContent=String(Math.round(r.subsolarLonNow)%360)),Tt.textContent=`${d} | ${r.nx}×${r.ny}${z} | t = ${S}`,requestAnimationFrame(M)}requestAnimationFrame(M)}Js().catch(e=>{console.error(e),Tt.textContent=`Error: ${e.message}`});
