(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const s of document.querySelectorAll('link[rel="modulepreload"]'))a(s);new MutationObserver(s=>{for(const i of s)if(i.type==="childList")for(const l of i.addedNodes)l.tagName==="LINK"&&l.rel==="modulepreload"&&a(l)}).observe(document,{childList:!0,subtree:!0});function n(s){const i={};return s.integrity&&(i.integrity=s.integrity),s.referrerPolicy&&(i.referrerPolicy=s.referrerPolicy),s.crossOrigin==="use-credentials"?i.credentials="include":s.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function a(s){if(s.ep)return;s.ep=!0;const i=n(s);fetch(s.href,i)}})();const Qt={main:"forcing-check",sub:["fmode-select","season-slider","sunlon-slider","deltah-slider","taurad-slider","taudrag-slider","couple-check","diurnal-check","daylen-slider"],sunLon:"sunlon-slider",couple:"couple-check",diurnal:"diurnal-check",dayLength:"daylen-slider"},Hr=[Qt.main,...Qt.sub],Ur=`// Fullscreen quad renderer. Seven display modes:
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
`,Wr=`// Passive moisture tracer, FLAT geometry (doubly periodic torus, dx = 1): semi-Lagrangian advection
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
`,Vr=`// Two-layer Lax-Friedrichs SWE with Coriolis, beta-plane, and Newtonian relaxation.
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
`,$r=`// Shared Params uniform struct. Single source of truth for the WGSL side; the JS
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

`,or=.4,Kr=20,Tn=Kr*4,Yr={width:[0,"u32"],height:[1,"u32"],dx:[2,"f32"],dt:[3,"f32"],step:[4,"u32"],f:[5,"f32"],H:[6,"f32"],nu4:[7,"f32"],A_eq:[8,"f32"],tau:[9,"f32"],beta:[10,"f32"],gain:[11,"f32"],mode:[12,"u32"],H2:[13,"f32"],g_prime:[14,"f32"],layerMode:[15,"u32"],q_sat:[16,"f32"],h_ref:[17,"f32"],lambda:[18,"f32"]},Be=e=>$r+e;function Xr(e,t,n,a=or){const s=e.createBuffer({label:"params",size:Tn,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),i=new ArrayBuffer(Tn),l=new Uint32Array(i),r=new Float32Array(i);function h(d){for(const[f,y]of Object.entries(d)){const[_,v]=Yr[f];(v==="u32"?l:r)[_]=y}}return h({width:t,height:n,dx:1,dt:a}),{buf:s,set:h,upload(){e.queue.writeBuffer(s,0,i)},destroy(){s.destroy()}}}function lr(e,t,n,a){const s=[],i=(h,d)=>{const f=e.createBuffer({label:h,size:d,usage:GPUBufferUsage.STORAGE});return s.push(f),f},l=n??i("latent-precip-dummy",t*4),r=a??i("latent-diag-dummy",16);return{entries:[{binding:3,resource:{buffer:l}},{binding:4,resource:{buffer:r}}],destroy(){s.forEach(h=>h.destroy())}}}const An=8;function Qr(e,{bufs:t,paramsBuf:n,nx:a,ny:s,precip:i,diag:l}){const r=lr(e,a*s,i,l),h=e.createComputePipeline({label:"lf",layout:"auto",compute:{module:e.createShaderModule({label:"lf-compute",code:Be(Vr)}),entryPoint:"cs_main"}}),d=h.getBindGroupLayout(0),f=[e.createBindGroup({label:"lf A→B",layout:d,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:t[1]}},...r.entries]}),e.createBindGroup({label:"lf B→A",layout:d,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:t[0]}},...r.entries]})];let y=0;return{tick(_,v){const o=_.beginComputePass({label:"lf"});o.setPipeline(h);for(let c=0;c<v;c++)o.setBindGroup(0,f[y]),o.dispatchWorkgroups(a/An,s/An),y=1-y;o.end()},get readBuf(){return y},needsPrecipMean:!0,setCur(_){y=_},destroy(){r.destroy()}}}const Jr=`// Two-layer SWE right-hand side: centered differences, no spatial averaging.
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
`,Zr=`// RK4 stage blend and accumulate.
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
`,Cn=8,ea=256;function ta(e,{bufs:t,paramsBuf:n,nx:a,ny:s,precip:i,diag:l}){const r=lr(e,a*s,i,l),h=a*s*6*4,d=a*s*6,f=Math.ceil(d/ea),y=e.createBuffer({label:"rk4-k",size:h,usage:GPUBufferUsage.STORAGE}),_=e.createBuffer({label:"rk4-stage",size:h,usage:GPUBufferUsage.STORAGE}),v=e.createBuffer({label:"rk4-acc",size:h,usage:GPUBufferUsage.STORAGE}),o=GPUShaderStage.COMPUTE,c=e.createBindGroupLayout({entries:[{binding:0,visibility:o,buffer:{type:"uniform"}},{binding:1,visibility:o,buffer:{type:"read-only-storage"}},{binding:2,visibility:o,buffer:{type:"storage"}},{binding:3,visibility:o,buffer:{type:"read-only-storage"}},{binding:4,visibility:o,buffer:{type:"read-only-storage"}}]}),k=e.createBindGroupLayout({entries:[{binding:0,visibility:o,buffer:{type:"uniform"}},{binding:1,visibility:o,buffer:{type:"read-only-storage"}},{binding:2,visibility:o,buffer:{type:"read-only-storage"}},{binding:3,visibility:o,buffer:{type:"storage"}},{binding:4,visibility:o,buffer:{type:"storage"}}]}),j=e.createPipelineLayout({bindGroupLayouts:[c]}),F=e.createPipelineLayout({bindGroupLayouts:[k]}),M=e.createShaderModule({label:"rhs",code:Be(Jr)}),p=e.createShaderModule({label:"blend",code:Be(Zr)}),P=e.createComputePipeline({label:"rhs",layout:j,compute:{module:M,entryPoint:"cs_main"}}),x=e.createComputePipeline({label:"rk4-s1",layout:F,compute:{module:p,entryPoint:"cs_stage1"}}),S=e.createComputePipeline({label:"rk4-s2",layout:F,compute:{module:p,entryPoint:"cs_stage2"}}),L=e.createComputePipeline({label:"rk4-s3",layout:F,compute:{module:p,entryPoint:"cs_stage3"}}),m=e.createComputePipeline({label:"rk4-fin",layout:F,compute:{module:p,entryPoint:"cs_finalize"}}),N=[e.createBindGroup({label:"rhs-0",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:y}},...r.entries]}),e.createBindGroup({label:"rhs-1",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:y}},...r.entries]})],C=e.createBindGroup({label:"rhs-stage",layout:c,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:_}},{binding:2,resource:{buffer:y}},...r.entries]}),w=[e.createBindGroup({label:"blend-0",layout:k,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:y}},{binding:3,resource:{buffer:_}},{binding:4,resource:{buffer:v}}]}),e.createBindGroup({label:"blend-1",layout:k,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:y}},{binding:3,resource:{buffer:_}},{binding:4,resource:{buffer:v}}]})],W=[e.createBindGroup({label:"fin-0",layout:k,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[0]}},{binding:2,resource:{buffer:y}},{binding:3,resource:{buffer:t[1]}},{binding:4,resource:{buffer:v}}]}),e.createBindGroup({label:"fin-1",layout:k,entries:[{binding:0,resource:{buffer:n}},{binding:1,resource:{buffer:t[1]}},{binding:2,resource:{buffer:y}},{binding:3,resource:{buffer:t[0]}},{binding:4,resource:{buffer:v}}]})];let Y=0;const T=[a/Cn,s/Cn];function H(E){const I=Y;let b=E.beginComputePass({label:"k1"});b.setPipeline(P),b.setBindGroup(0,N[I]),b.dispatchWorkgroups(T[0],T[1]),b.end(),b=E.beginComputePass({label:"s1"}),b.setPipeline(x),b.setBindGroup(0,w[I]),b.dispatchWorkgroups(f),b.end(),b=E.beginComputePass({label:"k2"}),b.setPipeline(P),b.setBindGroup(0,C),b.dispatchWorkgroups(T[0],T[1]),b.end(),b=E.beginComputePass({label:"s2"}),b.setPipeline(S),b.setBindGroup(0,w[I]),b.dispatchWorkgroups(f),b.end(),b=E.beginComputePass({label:"k3"}),b.setPipeline(P),b.setBindGroup(0,C),b.dispatchWorkgroups(T[0],T[1]),b.end(),b=E.beginComputePass({label:"s3"}),b.setPipeline(L),b.setBindGroup(0,w[I]),b.dispatchWorkgroups(f),b.end(),b=E.beginComputePass({label:"k4"}),b.setPipeline(P),b.setBindGroup(0,C),b.dispatchWorkgroups(T[0],T[1]),b.end(),b=E.beginComputePass({label:"rk4-fin"}),b.setPipeline(m),b.setBindGroup(0,W[I]),b.dispatchWorkgroups(f),b.end(),Y=1-Y}return{tick(E,I){for(let b=0;b<I;b++)H(E)},get readBuf(){return Y},needsPrecipMean:!0,setCur(E){Y=E},destroy(){y.destroy(),_.destroy(),v.destroy(),r.destroy()}}}function ur(e,t,n){const a=t.nx*t.ny,s=a*6*4,i=[0,1].map(l=>e.createBuffer({label:`state-${l}`,size:s,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}));return{bufs:i,cellCount:a,fieldBytes:s,uploadIC(l){e.queue.writeBuffer(i[0],0,n(l)),e.queue.writeBuffer(i[1],0,new Float32Array(a*6))},destroy(){i.forEach(l=>l.destroy())}}}const cr=1,na=.9,ra=.4,aa=.6,ia=1.5,sa=2*Math.PI,oa=(e,t)=>-Math.cos(sa*e/t),la=e=>Math.cos(2*e);function ua(e){return{w:new Float64Array(e).fill(1),T:Float64Array.from({length:e},(t,n)=>oa(n,e))}}function ca(e){return{w:Float64Array.from(e.w),T:Float64Array.from(e.phi,la)}}function dr(e){const t=new Float32Array(2*e.w.length);return e.w.forEach((n,a)=>{t[2*a]=n,t[2*a+1]=e.T[a]}),t}const fr=["evap-slider","qsat-slider","prec-slider","lambda-slider"],pr=[6,7,8],da={6:5,7:8,8:5},fa=[{id:"default",label:"default",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":.3,"tau-slider":300,"H-slider":.25,"H2-slider":.25,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"sigma-slider":.1,"speed-slider":2,"lambda-slider":0},scheme:"lax-friedrichs",layers:2,display:0,moisture:!0,description:"The page's initial state: a thermal-relaxation setup (A_eq 0.3, tau 300) with the moisture tracer, Lax-Friedrichs, two layers and no rotation. Press play to watch the bump radiate gravity waves while the equatorial warm band relaxes back."},{id:"basic-swe",label:"basic SWE (1 layer, no moisture)",values:{"f-slider":.02,"beta-slider":0,"Aeq-slider":0,"tau-slider":1500,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:0,moisture:!1,description:"Plain one-layer shallow water: weak rotation (f 0.02, deformation radius about 25 cells), no moisture, RK4. Gravity-wave rings spread out and a geostrophically adjusted core stays behind; raise f to shrink the core, raise H to speed the rings up."},{id:"moisture-demo",label:"moisture demo (jets + eddies)",values:{"f-slider":.03,"beta-slider":.002,"Aeq-slider":.3,"tau-slider":1500,"H-slider":.08,"H2-slider":.08,"gp-slider":.02,"nu4-slider":.01,"evap-slider":.003,"prec-slider":2,"qsat-slider":1,"sigma-slider":.2,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:2,display:6,moisture:!0,description:"Two layers with moisture: a wide, balanced height bump on a weak beta-plane whose rotating flow winds the equatorial moisture band into filaments and spirals. k_evap sets how fast the band refills, lambda (latent heating) feeds precipitation back on the flow."},{id:"gravity-waves",label:"gravity waves (no rotation)",values:{"f-slider":0,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":4,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"Non-rotating shallow water: the Gaussian bump splits into an outward ring of gravity waves travelling at c = sqrt(H) = 0.5 cells per time unit, which wraps around the periodic domain and interferes with itself. H sets the speed; try Lax-Friedrichs to see the ring smear."},{id:"geostrophic-adjustment",label:"geostrophic adjustment",values:{"f-slider":.05,"beta-slider":0,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":5,"lambda-slider":0},scheme:"rk4",layers:1,display:1,gain:30,moisture:!1,description:"With rotation the bump radiates a gravity-wave ring but leaves a balanced vortex at its centre (vorticity shown), of radius L_R = sqrt(H)/f = 10 cells. A bump wider than L_R keeps most of its height; a narrow one (smaller sigma, or larger f) mostly radiates away."},{id:"equatorial-kelvin",label:"equatorial Kelvin wave (beta-plane)",values:{"f-slider":0,"beta-slider":.004,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.25,"nu4-slider":.01,"sigma-slider":.05,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:2,gain:3,moisture:!1,description:"f = beta*y vanishes on the middle row (the equator), where the bump sits. An eastward Kelvin wave runs along the equator at c = 0.5, trapped within sqrt(c/beta) = 11 cells and wrapping around the periodic x axis in about 1300 steps, while slower waves go west. Larger beta tightens the trapping."},{id:"rossby-waves",label:"Rossby waves (mid-latitude beta-plane)",values:{"f-slider":.15,"beta-slider":.002,"Aeq-slider":0,"tau-slider":2e3,"H-slider":.5,"nu4-slider":.01,"sigma-slider":.1,"speed-slider":10,"lambda-slider":0},scheme:"rk4",layers:1,display:0,gain:3,moisture:!1,description:"Mid-latitude beta-plane (f 0.15, L_R = 4.7 cells): the adjusted bump (h anomaly) drifts steadily WEST, about 30 cells by t = 800, because long Rossby waves travel at beta/(k^2 + L_R^-2), with a train of weaker waves trailing it. Larger beta, or larger H or smaller f (bigger L_R), speeds the westward drift."}],jn=256,et=256;function pa(e){const t=new Float32Array(et*4);for(let i=0;i<et;i++)t[4*i+0]=1,t[4*i+1]=1,t[4*i+2]=1,t[4*i+3]=0;const n=e.createBuffer({label:"metric",size:t.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(n,0,t);const a={id:"flat",label:"flat (torus)",hiddenControls:["omega-slider","resolution-select",...Hr],moistureControls:fr,moistureModes:pr,nx:jn,ny:et,wrapY:!0,dt:or,supportsTracer:!0,tracer:{wgsl:Wr,rateScale:1,rowInfo:dr(ua(et))},defaultGain:5,defaultGainFor(i){return da[i]??5},moistureUnit:"per time unit",latentHeating:{max:.1,step:.005,unit:"h₁ per unit q",digits:3},presets:fa,metricBuf:n,schemes:{"lax-friedrichs":Qr,rk4:ta},defaultScheme:"lax-friedrichs",renderConfig:{wgsl:Ur},createState(){return ur(e,a,s)},destroy(){n.destroy()}};function s(i){const l=jn,r=et,h=new Float32Array(l*r*6),d=l/2,f=r/2,y=i*l,_=i*r;for(let v=0;v<r;v++)for(let o=0;o<l;o++){const c=(o-d)/y,k=(v-f)/_;h[v*l+o]=Math.exp(-(c*c+k*k))}return h}return a}const Gt=`// Shared display code for the sphere geometry's views (T10): concatenated (after params.wgsl) in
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

// Same palette as render.wgsl.
fn colormap(t: f32) -> vec3f {
  let trough = vec3f(0.08, 0.02, 0.35);
  let base   = vec3f(0.03, 0.18, 0.42);
  let crest  = vec3f(0.72, 0.96, 0.98);
  if (t < 0.0) { return mix(base, trough, clamp(-t, 0.0, 1.0)); }
  return mix(base, crest, clamp(t, 0.0, 1.0));
}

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
  return colormap(clamp(raw_val(raw), -1.0, 1.0));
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
  c = mix(c, TERRAIN_LINE, 0.85 * lines);
  c = mix(c, TERRAIN_RIM, 0.90 * terrain_line(abs(hs - TERRAIN_EDGE), fw));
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
`,Bn=`// Equirectangular renderer for the sphere geometry (T7c). Shared code (bindings, colormap, scales,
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
  if (on_grid) { col = mix(col, vec3f(1.0), 0.12); }
  col = sun_overlay(col, sun_d, sun_fw);
  return vec4f(col, 1.0);
}
`,ha=`// Ray-cast globe for the sphere geometry (T10): one fullscreen pass, no geometry. Shared code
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
  col = mix(col, vec3f(1.0), view.misc.y * g * facing);
  col = sun_overlay(col, sun_d, sun_fw);

  col = col * mix(0.30, 1.0, pow(nv, 0.4)) + ATMO * 0.50 * pow(1.0 - nv, 3.0);
  return vec4f(mix(outside, col, cov), 1.0);
}
`,ma=`// Passive moisture tracer, SPHERE geometry (Gaussian lat-lon grid, SI units): semi-Lagrangian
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
`;function ve(e,t){return t*(e+1)-t*(t-1)/2}function Pn(e){return(e+1)*(e+2)/2}function pt(e){const t=new Float64Array(e),n=new Float64Array(e);for(let a=0;a<Math.ceil(e/2);a++){let s=Math.cos(Math.PI*(a+.75)/(e+.5)),i=1;for(let d=0;d<100;d++){let f=1,y=s;for(let c=2;c<=e;c++){const k=((2*c-1)*s*y-(c-1)*f)/c;f=y,y=k}const _=e===1?s:y,v=e===1?1:f;i=e*(s*_-v)/(s*s-1);const o=_/i;if(s-=o,Math.abs(o)<1e-16)break}let l=1,r=s;for(let d=2;d<=e;d++){const f=((2*d-1)*s*r-(d-1)*l)/d;l=r,r=f}i=e*(s*(e===1?s:r)-(e===1?1:l))/(s*s-1);const h=2/((1-s*s)*i*i)/2;t[a]=-s,t[e-1-a]=s,n[a]=h,n[e-1-a]=h}return{mu:t,w:n}}function ga(e,t){const n=t.length,a=Pn(e),s=new Float64Array(n*a),i=new Float64Array(n*a),l=new Float64Array(e+2);for(let r=0;r<=e;r++){const h=e-r+1,d=n*ve(e,r);for(let f=0;f<n;f++){const y=t[f],_=Math.sqrt(Math.max(0,1-y*y));let v=1;for(let c=1;c<=r;c++)v*=Math.sqrt((2*c+1)/(2*c))*_;l[0]=v,l[1]=Math.sqrt(2*r+3)*y*v;for(let c=r+2;c<=e+1;c++){const k=Math.sqrt((4*c*c-1)/(c*c-r*r)),j=Math.sqrt(((c-1)*(c-1)-r*r)/(4*(c-1)*(c-1)-1));l[c-r]=k*(y*l[c-r-1]-j*l[c-r-2])}const o=c=>c<=r?0:Math.sqrt((c*c-r*r)/(4*c*c-1));for(let c=0;c<h;c++){const k=r+c;s[d+f*h+c]=l[c],i[d+f*h+c]=-k*o(k+1)*l[c+1]+(k+1)*o(k)*(c>0?l[c-1]:0)}}}return{P:s,H:i}}function hr(e,t,{f32:n=!1}={}){const{mu:a,w:s}=pt(t);let{P:i,H:l}=ga(e,a),r=s;return n&&(i=Float64Array.from(Float32Array.from(i)),l=Float64Array.from(Float32Array.from(l)),r=Float64Array.from(Float32Array.from(s))),{T:e,nlat:t,mu:a,w:r,P:i,H:l,ntri:Pn(e)}}function ya(e,t,n=new Float64Array(2*e.ntri)){const{T:a,nlat:s,w:i,P:l}=e;for(let r=0;r<=a;r++){const h=a-r+1,d=s*ve(a,r),f=ve(a,r);for(let y=0;y<h;y++){let _=0,v=0;for(let o=0;o<s;o++){const c=i[o]*l[d+o*h+y],k=2*(r*s+o);_+=c*t[k],v+=c*t[k+1]}n[2*(f+y)]=_,n[2*(f+y)+1]=v}}return n}function tt(e,t,n=new Float64Array(2*(e.T+1)*e.nlat),a="P"){const{T:s,nlat:i}=e,l=e[a];for(let r=0;r<=s;r++){const h=s-r+1,d=i*ve(s,r),f=ve(s,r);for(let y=0;y<i;y++){let _=0,v=0;for(let o=0;o<h;o++){const c=l[d+y*h+o];_+=c*t[2*(f+o)],v+=c*t[2*(f+o)+1]}n[2*(r*i+y)]=_,n[2*(r*i+y)+1]=v}}return n}const ba=2*Math.PI;function wa(e,t){if(t%2)throw new Error("sphereGrid: nlon must be even (pole continuation shifts by nlon/2)");const{mu:n,w:a}=pt(e),s=Float64Array.from(n,Math.asin),i=d=>{if(d<0){const f=-1-d;return[-Math.PI-s[f],f,t/2]}if(d>=e){const f=2*e-1-d;return[Math.PI-s[f],f,t/2]}return[s[d],d,0]},l=new Float32Array(4*(e+4)),r=[];for(let d=-2;d<=e+1;d++){const f=i(d);r.push(f),l.set([f[0],f[1],f[2],0],4*(d+2))}const h=Float64Array.from({length:t},(d,f)=>ba*f/t);return{nlat:e,nlon:t,mu:n,w:a,phi:s,lam:h,rows:r,rowTable:l,row:d=>r[d+2]}}const va=`// Spherical shallow-water kernels (T7b): GPU port of the tendency / RK4 / filter of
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
`,_a=`// Radiative relaxation + linear drag for the spectral sphere scheme (T13a; docs/SPEC-T13-forcing.md,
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
`,xa=`// Radiative relaxation + drag with a MOVING point sun (T13b; docs/SPEC-T13-forcing.md). Same split step as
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
`;function mr(e,t,n=!1){const a=e.length;if(a&a-1)throw new Error("fft: n must be a power of two");const s=Float64Array.from(e),i=Float64Array.from(t);for(let r=1,h=0;r<a;r++){let d=a>>1;for(;h&d;d>>=1)h^=d;h^=d,r<h&&([s[r],s[h]]=[s[h],s[r]],[i[r],i[h]]=[i[h],i[r]])}const l=n?1:-1;for(let r=2;r<=a;r<<=1){const h=r>>1;for(let d=0;d<a;d+=r)for(let f=0;f<h;f++){const y=l*2*Math.PI*f/r,_=Math.cos(y),v=Math.sin(y),o=d+f,c=o+h,k=s[c]*_-i[c]*v,j=s[c]*v+i[c]*_;s[c]=s[o]-k,i[c]=i[o]-j,s[o]+=k,i[o]+=j}}if(n)for(let r=0;r<a;r++)s[r]/=a,i[r]/=a;return{re:s,im:i}}function ka(e){const t=e.length,n=t/2+1,{re:a,im:s}=mr(e,new Float64Array(t)),i=new Float64Array(2*n);for(let l=0;l<n;l++)i[2*l]=a[l],i[2*l+1]=s[l];return i}function Sa(e,t){const n=new Float64Array(t),a=new Float64Array(t);for(let s=0;s<=t/2;s++)n[s]=e[2*s],a[s]=s===0||s===t/2?0:e[2*s+1],s>0&&s<t/2&&(n[t-s]=n[s],a[t-s]=-a[s]);return mr(n,a,!0).re}function gr({T:e,nlat:t,nlon:n}){if(!Number.isInteger(e)||e<1)throw new Error("SHT: T must be a positive integer");if(n<2||n&n-1)throw new Error(`SHT: nlon=${n} must be a power of two`);if(n<3*e+1)throw new Error(`SHT: nlon=${n} < 3T+1=${3*e+1} (aliasing)`);if(t<(3*e+1)/2)throw new Error(`SHT: nlat=${t} < (3T+1)/2=${(3*e+1)/2} (aliasing)`)}function yr({T:e,nlat:t,nlon:n,a=1,f32Tables:s=!1}){gr({T:e,nlat:t,nlon:n});const i=hr(e,t,{f32:s}),l=i.ntri,r=(e+1)*t,h=n/2+1,d=i.mu,f=Float64Array.from(d,m=>Math.sqrt(1-m*m)),y=Float64Array.from(d,Math.asin),_=Float64Array.from({length:n},(m,N)=>2*Math.PI*N/n),v=new Float64Array(l),o=new Float64Array(l);for(let m=0;m<=e;m++)for(let N=m;N<=e;N++){const C=ve(e,m)+N-m;v[C]=-N*(N+1)/(a*a),o[C]=N===0?0:1/v[C]}function c(m){const N=new Float64Array(2*r);for(let C=0;C<t;C++){const w=ka(m.subarray(C*n,(C+1)*n));for(let W=0;W<=e;W++)N[2*(W*t+C)]=w[2*W]/n,N[2*(W*t+C)+1]=w[2*W+1]/n}return N}function k(m,N=new Float64Array(t*n)){const C=new Float64Array(2*h);for(let w=0;w<t;w++){C.fill(0);for(let W=0;W<=e;W++)C[2*W]=m[2*(W*t+w)]*n,C[2*W+1]=m[2*(W*t+w)+1]*n;N.set(Sa(C,n),w*n)}return N}const j=m=>ya(i,c(m)),F=m=>k(tt(i,m));function M(m,N){const C=tt(i,N),w=tt(i,m),W=tt(i,m,void 0,"H"),Y=tt(i,N,void 0,"H"),T=new Float64Array(2*r),H=new Float64Array(2*r);for(let E=0;E<=e;E++)for(let I=0;I<t;I++){const b=2*(E*t+I),V=1/(a*f[I]);T[b]=V*(-E*C[b+1]-W[b]),T[b+1]=V*(E*C[b]-W[b+1]),H[b]=V*(-E*w[b+1]+Y[b]),H[b+1]=V*(E*w[b]+Y[b+1])}return{u:k(T),v:k(H)}}const p=(m,N)=>{const C=new Float64Array(m.length);for(let w=0;w<l;w++)C[2*w]=m[2*w]*N[w],C[2*w+1]=m[2*w+1]*N[w];return C},P=m=>p(m,v),x=m=>p(m,o),S=(m,N)=>({zeta:P(m),delta:P(N)});function L(m,N){const C=new Float64Array(m.length),w=new Float64Array(N.length);for(let E=0;E<t;E++)for(let I=0;I<n;I++)C[E*n+I]=m[E*n+I]*f[E],w[E*n+I]=N[E*n+I]*f[E];const W=c(C),Y=c(w),T=(E,I)=>{const b=new Float64Array(2*l);for(let V=0;V<=e;V++){const Z=e-V+1,R=t*ve(e,V),re=ve(e,V);for(let Q=0;Q<Z;Q++){let ae=0,ce=0;for(let q=0;q<t;q++){const $=i.w[q]/(1-d[q]*d[q])/a,U=i.P[R+q*Z+Q],X=i.H[R+q*Z+Q],ee=2*(V*t+q);ae+=$*(-V*E[ee+1]*U-I[ee]*X),ce+=$*(V*E[ee]*U-I[ee+1]*X)}b[2*(re+Q)]=ae,b[2*(re+Q)+1]=ce}}return b},H=W.map(E=>-E);return{div:T(W,Y),curl:T(Y,H)}}return{T:e,nlat:t,nlon:n,a,ntri:l,specFloats:2*l,gridSize:t*n,legendre:i,mu:d,phi:y,cosphi:f,lon:_,lapEig:v,invLapEig:o,analysis:j,synthesis:F,synthesisUV:M,laplacian:P,invLaplacian:x,vortDiv:S,analysisDivCurl:L}}const te={mode:"zonal-mean",subsolarLon:Math.PI,DeltaH:3e3,tauRad:10*86400,tauDrag:20*86400};function Pa(e,t){const n=-Math.tan(e)*Math.tan(t),a=n>=1?0:n<=-1?Math.PI:Math.acos(n);return(a*Math.sin(e)*Math.sin(t)+Math.cos(e)*Math.cos(t)*Math.sin(a))/Math.PI}function Ea(e,t,n,a){return Math.max(0,Math.sin(e)*Math.sin(n)+Math.cos(e)*Math.cos(n)*Math.cos(t-a))}const Fa={"zonal-mean":1/Math.PI,"point-sun":1};function La(e,{mode:t=te.mode,declination:n=0,subsolarLon:a=te.subsolarLon}={}){const{nlat:s,nlon:i,phi:l,lon:r}=e,h=new Float64Array(s*i);if(t==="zonal-mean")for(let d=0;d<s;d++)h.fill(Pa(l[d],n),d*i,(d+1)*i);else if(t==="point-sun")for(let d=0;d<s;d++)for(let f=0;f<i;f++)h[d*i+f]=Ea(l[d],r[f],n,a);else throw new Error(`forcing: unknown insolation mode '${t}'`);return h}function Ta(e,{mode:t=te.mode,declination:n=0,subsolarLon:a=te.subsolarLon,DeltaH:s=te.DeltaH,g:i=9.80616}={}){const l=La(e,{mode:t,declination:n,subsolarLon:a}),r=i*s/Fa[t];for(let d=0;d<l.length;d++)l[d]*=r;const h=e.analysis(l);h[0]=0,h[1]=0;for(let d=0;d<=e.T;d++)h[2*d+1]=0;return h}const qn=new Map;function Aa({T:e,nlat:t,nlon:n,a=6371220,...s}){const i=`${e}/${t}/${n}/${a}`;let l=qn.get(i);return l||qn.set(i,l=yr({T:e,nlat:t,nlon:n,a})),Ta(l,s)}const yt=2*Math.PI;function br(e,{lon0:t=0,dayLength:n=86400}={}){const a=e/n;let s=t-yt*(a-Math.floor(a));return s-=yt*Math.floor(s/yt),s>=yt?0:s}function Ca(e,t,n=new Float64Array(2*(e+1))){for(let a=0;a<=e;a++)n[2*a]=Math.cos(a*t),n[2*a+1]=Math.sin(a*t);return n}const ja=`// Batched real FFT, one workgroup per row. Shared-memory radix-2 Cooley-Tukey (DIT).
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
`;function Ba(e,{n:t,batch:n,wg:a=256}){if(t<64||t>512||t&t-1)throw new Error("createFFT: n must be a power of two in [64, 512]");const s=Math.log2(t),i=t/2+1,l=new Float32Array(t);for(let o=0;o<t/2;o++)l[2*o]=Math.cos(2*Math.PI*o/t),l[2*o+1]=Math.sin(2*Math.PI*o/t);const r=e.createBuffer({size:l.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(r,0,l);const h=e.createShaderModule({code:ja}),d=o=>e.createComputePipeline({layout:"auto",compute:{module:h,entryPoint:o,constants:{N:t,LOGN:s,WG:a}}}),f=d("forward_main"),y=d("inverse_main");function _(o,c,k,j){const F=e.createBindGroup({layout:o.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:k}},{binding:1,resource:{buffer:j}},{binding:2,resource:{buffer:r}}]}),M=c.beginComputePass();M.setPipeline(o),M.setBindGroup(0,F),M.dispatchWorkgroups(n),M.end()}function v(o,c,k,j=n){if(j>n)throw new Error("fft.record: rows > batch");const F=o==="forward"?f:y,M=e.createBindGroup({layout:F.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:k}},{binding:2,resource:{buffer:r}}]});return p=>{p.setPipeline(F),p.setBindGroup(0,M),p.dispatchWorkgroups(j)}}return{n:t,batch:n,specFloats:n*i*2,realFloats:n*t,forward:(o,c,k)=>_(f,o,c,k),inverse:(o,c,k)=>_(y,o,c,k),record:v,destroy(){r.destroy()}}}const Jt={a:6371220,Omega:7292e-8,g:9.80616},Mn={dt:600,filter:{K:1/(3*3600),p:4}};function qa(e,t){const{bufs:n,nx:a,ny:s}=t,i=a,l=s,r=t.T??Math.floor((i-1)/3);if(gr({T:r,nlat:l,nlon:i}),l%2)throw new Error("spectral-swe: nlat must be even (north/south folding in swe-sphere.wgsl)");const h=t.dt??Mn.dt,d=t.a??Jt.a,f=t.g??Jt.g,y=t.filter===void 0?Mn.filter:t.filter,_=hr(r,l),v=Pn(r),o=2*v,c=l*i,k=i/2+1,j=l*k*2,F=Math.ceil(3*o/64)*64,M=Ba(e,{n:i,batch:5*l,wg:Math.min(256,Math.max(64,i/2))}),p=[],P=(g,B,z)=>{const G=e.createBuffer({label:"sswe-"+g,size:Math.max(16,B*4),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});return z&&e.queue.writeBuffer(G,0,z),p.push(G),G},x=new Float32Array(2*_.P.length);for(let g=0;g<_.P.length;g++)x[2*g]=_.P[g],x[2*g+1]=_.H[g];const S=new Float32Array(4*(l+v)),L=Float64Array.from(_.mu,g=>Math.sqrt(1-g*g));for(let g=0;g<l;g++){const B=_.w[g],z=L[g];S.set([B/i,B/(d*z*i),i/(d*z),i],4*g)}for(let g=0;g<=r;g++)for(let B=g;B<=r;B++){const z=ve(r,g)+B-g,G=-B*(B+1)/(d*d),K=y?Math.exp(-h*y.K*Math.pow(B*(B+1)/(r*(r+1)),y.p)):1;S.set([G,B===0?0:1/G,K,g],4*(l+z))}const m={tab:P("tab",x.length,x),consts:P("consts",S.length,S),state:P("state",3*o),work:P("work",3*F+4*7*o),cas:P("case",2*o+4),phisGrid:P("phisGrid",c),fgrid:P("fgrid",c),specIn:P("specIn",4*j),gridG:P("gridG",4*c),gridP:P("gridP",5*c),specOut:P("specOut",5*j)},N={A:0,B:F,acc:2*F,dbg:3*F},C=e.createBuffer({label:"sswe-prm",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(C,0,new Float32Array([h,f,0,0])),p.push(C);const w=t.precip??P("precip-dummy",c),W=t.precipRateScale??1;let Y=0;const T={enabled:!1,tauRad:1/0,tauDrag:1/0,diurnal:{enabled:!1,dayLength:86400,lon0:0}};let H={kRad:0,kDrag:0},E=null,I=null;const b=4096,V=Math.ceil(2*(r+1)/64)*64;let Z=null,R=null,re=0,Q=0,ae=0;const ce=new Float32Array(2*(r+1)),q=e.createShaderModule({label:"swe-sphere",code:`const TRUNC: u32 = ${r}u;
const NLAT: u32 = ${l}u;
const NLON: u32 = ${i}u;
const SLOT: u32 = ${F}u;
`+va}),$=(g,B)=>e.createComputePipeline({label:g,layout:"auto",compute:{module:q,entryPoint:g,constants:B}}),U=(g,B)=>e.createBindGroup({layout:g.getBindGroupLayout(0),entries:Object.entries(B).map(([z,G])=>({binding:+z,resource:G instanceof GPUBuffer?{buffer:G}:G}))}),X=(g,B,z,G=1)=>{const K=U(g,B);return be=>{be.setPipeline(g),be.setBindGroup(0,K),be.dispatchWorkgroups(z,G)}},ee=[Math.ceil(v/64)],ge=Math.ceil(c/256),Me=g=>({buffer:m.work,offset:g*4,size:3*o*4}),Ve=$("inv_leg"),$e=$("pointwise"),ht=$("ic_pw"),Ne=$("ic_leg"),Ke=$("write_out"),Ye=g=>X(Ve,{0:m.tab,1:m.consts,3:g,4:m.specIn},Math.ceil(l/64),r+1),D={invS:Ye(m.state),invA:Ye(Me(N.A)),invB:Ye(Me(N.B)),fftI:M.record("inverse",m.specIn,m.gridG,4*l),pw:X($e,{5:m.gridG,6:m.fgrid,7:m.gridP},ge),fftF:M.record("forward",m.gridP,m.specOut,5*l),out:X(Ke,{2:C,5:m.gridG,11:m.cas,17:m.phisGrid,18:n[0]},ge),icPw:X(ht,{2:C,12:n[0],13:m.gridP,14:m.fgrid},ge),icFft:M.record("forward",m.gridP,m.specOut,4*l),icLeg:X(Ne,{0:m.tab,1:m.consts,8:m.specOut,15:m.state,16:m.cas},...ee),srcPw:X($("src_pw"),{2:C,19:w,13:m.gridP},ge),srcFft:M.record("forward",m.gridP,m.specOut,l),srcLeg:X($("src_leg"),{0:m.tab,1:m.consts,8:m.specOut,16:m.cas},...ee)},xe=[D.srcPw,D.srcFft,D.srcLeg],Xe=(g,B=!1)=>[0,1,2,3].map(z=>X($("fwd_tend",{STAGE:z,KEEP:g?1:0,LATENT:B?1:0}),{0:m.tab,1:m.consts,2:C,8:m.specOut,9:m.state,10:m.work,11:m.cas},Math.ceil(v/16))),Qe=Xe(!1),qt=[[Qe,null],[null,null]],Te=(g,B)=>{var z,G;return(z=qt[+g])[G=+B]??(z[G]=Xe(g,B))},ye=g=>[D.pw,D.fftF,g[0],D.invB,D.fftI,D.pw,D.fftF,g[1],D.invA,D.fftI,D.pw,D.fftF,g[2],D.invB,D.fftI,D.pw,D.fftF,g[3],D.invS,D.fftI],Ie=ye(Qe);let mt=null;const ke=()=>Y!==0,Se=()=>T.enabled&&(H.kRad!==0||H.kDrag!==0),Ae=()=>Se()&&T.diurnal.enabled,pe=(g,B=I)=>[...g.slice(0,18),B,...g.slice(18)],he=[null,null],Je=[null,null],gt=()=>{var B,z;if(!Se())return ke()?mt??(mt=[...xe,...ye(Te(!1,!0))]):Ie;const g=ke();return T.diurnal.enabled?(O(),Je[B=+g]??(Je[B]=g?[...xe,...pe(ye(Te(!1,!0)),R)]:pe(Ie,R))):he[z=+g]??(he[z]=g?[...xe,...pe(ye(Te(!1,!0)))]:pe(Ie))},u=g=>{const B=ye(Te(g,ke()));return Ae()&&O(),[...ke()?xe:[],...Se()?pe(B,Ae()?R:I):B]};function A(){if(E)return;E=P("forcing",o+4);const g=e.createShaderModule({label:"swe-forcing",code:`const TRUNC: u32 = ${r}u;
`+_a}),B=e.createComputePipeline({label:"apply_forcing",layout:"auto",compute:{module:g,entryPoint:"apply_forcing"}});I=X(B,{0:m.state,1:E},...ee)}function O(){if(A(),R)return;Z=P("forcing-rot",b*V);const g=GPUShaderStage.COMPUTE,B=e.createBindGroupLayout({label:"diurnal-bgl",entries:[{binding:0,visibility:g,buffer:{type:"storage"}},{binding:1,visibility:g,buffer:{type:"read-only-storage"}},{binding:2,visibility:g,buffer:{type:"read-only-storage",hasDynamicOffset:!0,minBindingSize:8*(r+1)}},{binding:3,visibility:g,buffer:{type:"read-only-storage"}}]}),z=e.createShaderModule({label:"swe-forcing-diurnal",code:`const TRUNC: u32 = ${r}u;
const NLAT: u32 = ${l}u;
`+xa}),G=e.createComputePipeline({label:"apply_forcing_diurnal",layout:e.createPipelineLayout({bindGroupLayouts:[B]}),compute:{module:z,entryPoint:"apply_forcing_diurnal"}}),K=e.createBindGroup({layout:B,entries:[{binding:0,resource:{buffer:m.state}},{binding:1,resource:{buffer:E}},{binding:2,resource:{buffer:Z,offset:0,size:8*(r+1)}},{binding:3,resource:{buffer:m.consts}}]});R=be=>{be.setPipeline(G),be.setBindGroup(0,K,[re]),be.dispatchWorkgroups(...ee)}}function J(g){const B=(g+.5)*h,z=Ca(r,br(B,{lon0:T.diurnal.lon0,dayLength:T.diurnal.dayLength}));for(let K=0;K<z.length;K++)ce[K]=z[K];re=Q++%b*V*4,e.queue.writeBuffer(Z,re,ce)}const ie=g=>g>0&&Number.isFinite(g)?-Math.expm1(-h/g):0;function fe(g={}){if(g.enabled!==void 0&&(T.enabled=!!g.enabled),g.tauRad!==void 0&&(T.tauRad=g.tauRad??1/0),g.tauDrag!==void 0&&(T.tauDrag=g.tauDrag??1/0),g.diurnal){const G=g.diurnal,K=T.diurnal;if(G.enabled!==void 0&&(K.enabled=!!G.enabled),G.dayLength!==void 0&&(K.dayLength=G.dayLength),G.lon0!==void 0&&(K.lon0=G.lon0),!(K.dayLength>0))throw new Error("setForcing: diurnal.dayLength must be > 0 (s)")}if((T.enabled||g.phiEqSpec!=null)&&A(),g.phiEqSpec!=null){let G=g.phiEqSpec;if(typeof G=="function"&&(G=G({T:r,nlat:l,nlon:i,a:d,g:f})),G.length!==o)throw new Error(`setForcing: phiEqSpec length ${G.length} != ${o}`);const K=Float32Array.from(G);K[0]=0,K[1]=0,e.queue.writeBuffer(E,0,K)}const z={kRad:ie(T.tauRad),kDrag:ie(T.tauDrag)};E&&e.queue.writeBuffer(E,o*4,new Float32Array([z.kRad,z.kDrag,0,0])),H=z}function se(g,B,z){const G=g.beginComputePass({label:z});for(const K of B)K(G);G.end()}function Ze(){const g=e.createCommandEncoder({label:"sswe-init"});se(g,[D.icPw,D.icFft,D.icLeg],"sswe-analyse-ic"),g.clearBuffer(m.work,N.A*4,3*o*4),g.copyBufferToBuffer(m.cas,0,m.work,(N.A+2*o)*4,o*4),se(g,[D.invA,D.fftI],"sswe-synth-phis"),g.copyBufferToBuffer(m.gridG,3*c*4,m.phisGrid,0,c*4),se(g,[D.invS,D.fftI,D.out],"sswe-synth-ic"),e.queue.submit([g.finish()])}Ze();const Mt={T:r,nlat:l,nlon:i,a:d,g:f,dt:h,ntri:v,SF:o,NG:c,SLOT:F,offs:N,buffers:m,dispatches:{...D,fwd:Qe},loadCase({PhiBar:g,phisSpec:B,phisGrid:z,fGrid:G}){const K=new Float32Array(o+4);K.set(B),K[o]=g,e.queue.writeBuffer(m.cas,0,K),e.queue.writeBuffer(m.phisGrid,0,Float32Array.from(z)),e.queue.writeBuffer(m.fgrid,0,Float32Array.from(G))},loadState({zeta:g,delta:B,phi:z}){const G=new Float32Array(3*o);G.set(g,0),G.set(B,o),G.set(z,2*o),e.queue.writeBuffer(m.state,0,G);const K=e.createCommandEncoder();se(K,[D.invS,D.fftI],"sswe-load"),e.queue.submit([K.finish()])},encodeStage0(g,B=!0){const z=Te(B,ke());se(g,[...ke()?xe:[],D.pw,D.fftF,z[0]],"sswe-stage0")},encodeStep(g,B=!0){Ae()&&(O(),J(ae++)),se(g,u(B),"sswe-step")},encodeOutput(g){se(g,[D.out],"sswe-out")},encodeForcing(g){A(),se(g,[I],"sswe-forcing")},get forcingBuffer(){return E}};return{tick(g,B=1,z){const G=gt(),K=G.includes(R)&&R!=null;if(K&&B>b)throw new Error(`spectral-swe: at most ${b} substeps per tick with the diurnal cycle`);const be=z??ae,Nt=g.beginComputePass({label:"spectral-swe"});for(let It=0;It<B;It++){K&&J(be+It);for(const Dr of G)Dr(Nt)}ae+=B,D.out(Nt),Nt.end()},get readBuf(){return 0},setLambda(g){Y=g,e.queue.writeBuffer(C,8,new Float32Array([f*g*W]))},get lambda(){return Y},setForcing:fe,get forcingEnabled(){return Se()},get forcing(){return{...T,diurnal:{...T.diurnal},...H}},get diurnalEnabled(){return Ae()},refreshCoriolis(){const g=e.createCommandEncoder({label:"sswe-refresh-f"});se(g,[D.icPw],"sswe-refresh-f"),e.queue.submit([g.finish()])},setCur(g){g===0&&(Ze(),ae=0)},destroy(){for(const g of p)g.destroy();M.destroy()},get dispatchesPerStep(){return gt().length},dispatchesPerTick(g=1){return g*this.dispatchesPerStep+1},T:r,dt:h,debug:Mt}}function Nn(e,{zeta:t,u:n,v:a,f:s,meanDepth:i,hs:l=null,g:r=9.80616}){const h=e.gridSize,d=e.specFloats;if(!t){if(!n||!a)throw new Error("balancedHeight: need zeta (spectral) or grid u, v");t=e.analysisDivCurl(n,a).curl}const f=e.invLaplacian(t),y=e.synthesisUV(f,new Float64Array(d)),_=e.synthesis(t),v=new Float64Array(h),o=new Float64Array(h),c=new Float64Array(h);for(let S=0;S<h;S++){const L=_[S]+s[S];v[S]=L*y.u[S],o[S]=L*y.v[S],c[S]=.5*(y.u[S]*y.u[S]+y.v[S]*y.v[S])}const k=e.invLaplacian(e.analysisDivCurl(v,o).curl),j=e.analysis(c),F=l?e.analysis(Float64Array.from(l,S=>r*S)):new Float64Array(d),M=new Float64Array(d);for(let S=0;S<d;S++)M[S]=k[S]-j[S]-F[S];M[0]=0,M[1]=0;const p=e.synthesis(M),P=l?e.synthesis(F):null,x=new Float64Array(h);for(let S=0;S<h;S++)x[S]=i+(p[S]+(P?P[S]:0))/r;return{h:x,u:y.u,v:y.v,zeta:t,psi:f}}const Ma=86400,qe={a:6371220,Omega:7292e-8,g:9.80616},vt=[{id:"ws2",label:"WS2: steady zonal flow"},{id:"ws2-tilt",label:"WS2: steady flow, tilted 45°"},{id:"ws5",label:"WS5: flow over a mountain",terrain:{step:500,max:2e3}},{id:"bump",label:"height bump, resting sphere"},{id:"rh4",label:"Rossby-Haurwitz wave R=4"},{id:"kelvin",label:"equatorial bump (Kelvin wave)"},{id:"galewsky",label:"Galewsky jet (barotropic instability)"},{id:"galewsky-sym",label:"Galewsky jets, both hemispheres"},{id:"rest",label:"rest (uniform depth; for radiative forcing)"}],Re={H0:5960,amp:300,lon:Math.PI,lat:Math.PI/6,radiusPerSigma:2},Zt={bump:Re.H0,kelvin:500,rest:5e3},Na={R:4,K:7848e-9,H0:8e3},bt={ampFrac:.1,lon:Math.PI,lat:0};function Ia(e,{a:t,g:n,Omega:a}=qe){return Math.sqrt(Math.sqrt(n*e)/(2*a/t))}const _t={umax:80,phi0:Math.PI/7,phi1:Math.PI/2-Math.PI/7,H0:1e4,hhat:120,phi2:Math.PI/4,alpha:1/3,beta:1/15,lonc:Math.PI};function Ga(e,t=!1){const{umax:n,phi0:a,phi1:s}=_t,i=t?Math.abs(e):e;if(i<=a||i>=s)return 0;const l=Math.exp(-4/((s-a)*(s-a)));return n/l*Math.exp(1/((i-a)*(i-s)))}const Rt=new Map;function Ra(e,t,n){const a=`${e},${t},${n}`;return Rt.has(a)||Rt.set(a,yr({T:e,nlat:t,nlon:n,a:qe.a})),Rt.get(a)}const Oa=new Set(["rh4","galewsky","galewsky-sym"]);function za(e,{nlat:t,nlon:n,T:a=Math.floor((n-1)/3),sigma:s=.1,omegaScale:i=1,depth:l,bumpDepth:r,hhat:h,ampFrac:d}){const{a:f,g:y}=qe,_=qe.Omega*i,{mu:v,w:o}=pt(t),c=t*n,k=new Float64Array(c),j=new Float64Array(c),F=new Float64Array(c),M=new Float64Array(c),p=new Float64Array(c);if(!vt.some(T=>T.id===e))throw new Error(`makeSphereIC: unknown case '${e}'`);const P=l??r??Zt[e];if(Oa.has(e))return wt(Da(e,{T:a,nlat:t,nlon:n,omegaScale:i,mu:v,hhat:h}),o,t,n);if(e==="kelvin"){const T=Ia(P)/f,H=(d??bt.ampFrac)*P;for(let E=0;E<t;E++){const I=Math.asin(v[E]);for(let b=0;b<n;b++){const V=E*n+b,Z=2*Math.PI*b/n,R=Math.sin(I)*Math.sin(bt.lat)+Math.cos(I)*Math.cos(bt.lat)*Math.cos(Z-bt.lon),re=Math.acos(Math.max(-1,Math.min(1,R)));k[V]=P+H*Math.exp(-(re/T)*(re/T)),p[V]=2*_*Math.sin(I)}}return wt({h:k,u:j,v:F,hs:M,f:p},o,t,n)}if(e==="rest"){for(let T=0;T<t;T++)k.fill(P,T*n,(T+1)*n),p.fill(2*_*v[T],T*n,(T+1)*n);return wt({h:k,u:j,v:F,hs:M,f:p},o,t,n)}const x=e==="ws5",S=e==="bump",L=e==="ws2-tilt"?Math.PI/4:0,m=x?20:2*Math.PI*f/(12*Ma),N=x?y*5960:29400,C=Math.PI/9,w=3*Math.PI/2,W=Math.PI/6,Y=Re.radiusPerSigma*s;for(let T=0;T<t;T++){const H=Math.asin(v[T]);for(let E=0;E<n;E++){const I=T*n+E,b=2*Math.PI*E/n;if(S){const Z=Math.sin(H)*Math.sin(Re.lat)+Math.cos(H)*Math.cos(Re.lat)*Math.cos(b-Re.lon),R=Math.acos(Math.max(-1,Math.min(1,Z)));k[I]=P+Re.amp*Math.exp(-(R/Y)*(R/Y)),p[I]=2*_*Math.sin(H);continue}j[I]=m*(Math.cos(L)*Math.cos(H)+Math.sin(L)*Math.cos(b)*Math.sin(H)),F[I]=-m*Math.sin(L)*Math.sin(b);const V=-Math.cos(b)*Math.cos(H)*Math.sin(L)+Math.sin(H)*Math.cos(L);if(k[I]=(N-(f*_*m+m*m/2)*V*V)/y,p[I]=2*_*V,x){const Z=Math.min(C,Math.sqrt((b-w)**2+(H-W)**2));M[I]=2e3*(1-Z/C)}}}return wt({h:k,u:j,v:F,hs:M,f:p},o,t,n)}function wt(e,t,n,a){const{h:s,u:i,v:l,hs:r,f:h}=e,d=n*a;let f=0;for(let _=0;_<n;_++)for(let v=0;v<a;v++)f+=t[_]*s[_*a+v]/a;const y=new Float32Array(6*d);return y.set(s,0),y.set(i,d),y.set(l,2*d),y.set(r,4*d),y.set(h,5*d),{data:y,meanDepth:f,grid:e}}function Da(e,{T:t,nlat:n,nlon:a,omegaScale:s,mu:i,hhat:l=_t.hhat}){const{a:r,g:h}=qe,d=qe.Omega*s,f=Ra(t,n,a),y=n*a,_=new Float64Array(y);for(let o=0;o<n;o++)_.fill(2*d*i[o],o*a,(o+1)*a);let v;if(e==="rh4"){const{R:o,K:c,H0:k}=Na,j=new Float64Array(y);for(let F=0;F<n;F++){const M=Math.sqrt(1-i[F]*i[F]);for(let p=0;p<a;p++)j[F*a+p]=r*r*c*Math.pow(M,o)*i[F]*Math.cos(o*2*Math.PI*p/a)}v=Nn(f,{zeta:f.laplacian(f.analysis(j)),f:_,meanDepth:k,g:h})}else{const o=e==="galewsky-sym",c=new Float64Array(y);for(let p=0;p<n;p++)c.fill(Ga(Math.asin(i[p]),o),p*a,(p+1)*a);v=Nn(f,{u:c,v:new Float64Array(y),f:_,meanDepth:_t.H0,g:h});const{phi2:k,alpha:j,beta:F,lonc:M}=_t;for(let p=0;p<n;p++){const P=Math.asin(i[p]);for(let x=0;x<a;x++){let S=2*Math.PI*x/a-M;S-=2*Math.PI*Math.round(S/(2*Math.PI));const L=Math.exp(-((S/j)**2));let m=Math.exp(-(((k-P)/F)**2));o&&(m+=Math.exp(-(((-k-P)/F)**2))),v.h[p*a+x]+=l*Math.cos(P)*L*m}}}return{h:v.h,u:v.u,v:v.v,hs:new Float64Array(y),f:_}}function Ha(e,{nlat:t,nlon:n,omegaScale:a=1}){const s=qe.Omega*a,{mu:i}=pt(t),l=e==="ws2-tilt"?Math.PI/4:0,r=new Float32Array(t*n);for(let h=0;h<t;h++){const d=Math.asin(i[h]);for(let f=0;f<n;f++){const y=2*Math.PI*f/n,_=e==="bump"?Math.sin(d):-Math.cos(y)*Math.cos(d)*Math.sin(l)+Math.sin(d)*Math.cos(l);r[h*n+f]=2*s*_}}return r}const In=[{id:"T42",T:42,nlat:64,nlon:128,dt:600,label:"T42 (64×128)"},{id:"T63",T:63,nlat:96,nlon:256,dt:400,label:"T63 (96×256)"},{id:"T85",T:85,nlat:128,nlon:256,dt:300,label:"T85 (128×256)"}],Ua="T42",Wa=600;function Va({T:e,nlat:t,nlon:n}){const a=(e+1)*(e+2)/2,s=2*a,i=t*n,l=t*(n/2+1)*2,r=Math.ceil(3*s/64)*64,h={"legendre table (P, H)":2*a*t,consts:4*(t+a),work:3*r+4*7*s,"state x2 (6 NG)":2*6*i,"gridG (4 NG)":4*i,"gridP (5 NG)":5*i,"specIn (4 FSPEC)":4*l,"specOut (5 FSPEC)":5*l,"phisGrid, fgrid":2*i,"spectral state + case":5*s,"tracer x2, precip, accum":4*i},d={"legendre table (P, H)":2*a*t,"state (6 NG)":6*i,"specOut (5 FSPEC)":5*l,"gridP (5 NG)":5*i,work:3*r+4*7*s};let f=0,y="";for(const[v,o]of Object.entries(d))4*o>f&&(f=4*o,y=v);const _=4*Object.values(h).reduce((v,o)=>v+o,0);return{largestBuffer:f,largestName:y,totalBytes:_,maxWorkgroups:Math.max(5*t,e+1,Math.ceil(i/256)),workgroupSize:Math.min(256,Math.max(64,n/2))}}function Gn(e,t){if(!t)return{ok:!0};const n=Va(e),a=Math.min(t.maxStorageBufferBindingSize??1/0,t.maxBufferSize??1/0);return n.largestBuffer>a?{ok:!1,reason:`needs a ${(n.largestBuffer/2**20).toFixed(1)} MiB buffer (limit ${(a/2**20).toFixed(0)} MiB)`}:n.maxWorkgroups>(t.maxComputeWorkgroupsPerDimension??1/0)?{ok:!1,reason:`needs ${n.maxWorkgroups} workgroups per dimension`}:n.workgroupSize>(t.maxComputeInvocationsPerWorkgroup??1/0)||n.workgroupSize>(t.maxComputeWorkgroupSizeX??1/0)?{ok:!1,reason:`needs workgroup size ${n.workgroupSize}`}:{ok:!0}}const Ce=86400,$a=3600,Ka={bump:25,ws2:5,"ws2-tilt":5,ws5:5,rh4:{0:5,1:2,default:5},kelvin:{0:150,1:40,default:150},galewsky:{0:5,1:2,default:5},"galewsky-sym":{0:5,1:2,default:5},rest:{0:5,1:8,default:5}},Rn=(e,t)=>{const n=Ka[e]??5;return typeof n=="number"?n:n[t]??n.default},oe="speed-slider",Ya=[{id:"default",label:"default",description:"Page start state: height bump at 30N on a resting rotating sphere, moisture on.",restoreDefaults:!0,testCase:"bump",omega:1,depth:5960,sigma:.1,values:{[oe]:2,"evap-slider":.01,"prec-slider":2,"qsat-slider":1,"lambda-slider":0},display:0,moisture:!0,view:"globe",camera:{lon:0,lat:20,distance:3.2}},{id:"rossby-wave",label:"Rossby wave (Rossby-Haurwitz R=4)",description:"Four highs and four lows drift WEST at ~22 deg/day (theory 24 for a rigid lid; the free surface slows it ~7%): a full lap in ~16 days. The pattern itself is a steady wave, not advected by the wind.",testCase:"rh4",omega:1,values:{[oe]:4},display:0,moisture:!1,view:"globe",camera:{lon:180,lat:50,distance:3.2}},{id:"kelvin-wave",label:"Kelvin wave (equator, 500 m)",description:"Map view of the equator. A 50 m equatorial bump splits: a ~20 m Kelvin crest runs EAST along the equator at about sqrt(gH) = 70 m/s (+6%; one lap in ~6.3 days, it wraps the map edge), slower Rossby waves (two off-equator lobes) drift west at ~1/3 of that. Switch the view to globe to see it face-on.",testCase:"kelvin",omega:1,depth:500,values:{[oe]:2},display:0,gain:150,moisture:!1,view:"map",camera:{lon:180,lat:0,distance:3.2}},{id:"adjustment-small",label:"adjustment: small bump (radiates away)",description:'Bump much smaller than the deformation radius (r0 640 km vs L_R 3300 km): it collapses into gravity waves and almost nothing (~1%) stays. Compare with "adjustment: large bump".',testCase:"bump",omega:1,depth:5960,sigma:.05,values:{[oe]:1},display:0,gain:25,moisture:!1,view:"globe",camera:{lon:180,lat:30,distance:3.2}},{id:"adjustment-large",label:"adjustment: large bump (stays, geostrophic)",description:"Bump much larger than the deformation radius (r0 2550 km vs L_R 960 km at 500 m depth): a weak ring of gravity waves leaves, ~55% of the bump stays as a balanced anticyclone that slowly drifts west. Set Omega to 0 to see it all radiate away.",testCase:"bump",omega:1,depth:500,sigma:.2,values:{[oe]:2},display:0,gain:15,moisture:!1,view:"globe",camera:{lon:160,lat:30,distance:3.2}},{id:"jet-instability",label:"jet instability (Galewsky)",description:"An 80 m/s jet at 45N with a small bump on it: the wave grows and rolls up into a chain of vortices by day 4-6 (vorticity). T42 resolves the roll-up only coarsely.",testCase:"galewsky",omega:1,values:{[oe]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:55,distance:3}},{id:"jets-both",label:"jet instability, both hemispheres",description:"The Galewsky jet mirrored into the south: two jets roll up as mirror images (vorticity has opposite sign in the south).",testCase:"galewsky-sym",omega:1,values:{[oe]:4},display:1,moisture:!1,view:"globe",camera:{lon:90,lat:0,distance:3.2}},{id:"mountain",label:"flow over a mountain (WS5)",terrain:!0,description:"A 20 m/s westerly hits a 2 km mountain at 30N, 90W (vorticity): an anticyclone (dark) sits over the mountain and a Rossby wave train spreads downstream (east) and around the globe.",testCase:"ws5",omega:1,values:{[oe]:4},display:1,moisture:!1,view:"globe",camera:{lon:-90,lat:35,distance:3.2}},{id:"equinox-jets",label:"equinox jets (radiative forcing)",description:"Start from rest on a spinning planet and switch the sun on (equinox, day-averaged). The equator heats, the poles cool; rotation turns that temperature difference into a westerly jet in each hemisphere (map view, wind speed: two bright bands near 60 degrees N and S, mirror images; switch to globe to look at one). Jets reach ~15 m/s after 10 model days, ~25 m/s after 30 and settle near 28 m/s by day 60-90 (about a minute of run time at this speed). They are smooth and stable: no eddies in this single layer.",testCase:"rest",omega:1,depth:5e3,values:{[oe]:4},display:9,gain:7,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:0,subsolarLon:180,DeltaH:te.DeltaH,tauRad:te.tauRad/Ce,tauDrag:te.tauDrag/Ce,couple:!1},view:"map",camera:{lon:180,lat:45,distance:3.2}},{id:"solstice-winter-jet",label:"solstice: one strong winter jet",description:"Same forcing with the sun over 23.5 N (northern summer solstice). The summer pole is the warmest place and the winter hemisphere has the big temperature drop, so it gets ONE strong westerly jet (about 45-50 m/s near 40 S after 30-60 model days; map, wind speed); the summer hemisphere stays nearly calm (weak easterlies). Compare with the two equal jets at equinox.",testCase:"rest",omega:1,depth:5e3,values:{[oe]:4},display:9,gain:5,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:23.5,subsolarLon:180,DeltaH:te.DeltaH,tauRad:te.tauRad/Ce,tauDrag:te.tauDrag/Ce,couple:!1},view:"map",camera:{lon:180,lat:-40,distance:3.2}},{id:"tidally-locked",label:"tidally locked planet (point sun)",description:"A fixed sun over 180 E on the equator of a shallower (1000 m), quickly relaxing layer (tau_rad 1 day, drag 5 days): a permanent hot day side (h anomaly: bright = warm = deep, about +110 m on the equator against 0 on the night side) and a cold night side and poles. The flow settles within ~10 model days into a steady day-night circulation with up to ~40 m/s winds (switch the display to wind speed). Drag the globe to see the night side. With the default 10-day relaxation on a 5000 m layer the day-night contrast almost vanishes (gravity waves flatten it): try it with the sliders.",testCase:"rest",omega:1,depth:1e3,values:{[oe]:4},display:0,gain:12,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1},view:"globe",camera:{lon:180,lat:10,distance:3.2}},{id:"diurnal-cycle",label:"diurnal cycle (moving sun, 24 h day)",description:"A point sun circles a shallow (1000 m), quickly relaxing planet once per 24 h day, moving WEST like the real sun (map, height anomaly: bright = warm = deep; the yellow dot is the subsolar point). The warm patch travels with it: a narrow tongue under the sun and a broader double lobe trailing to the east behind it, swinging by only about +-45 m on the equator (~190 m peak to peak over the globe). That is set by the relaxation time: within a day the layer manages only 1/sqrt(1 + (2 pi tau_rad/day)^2) = 16% of the equilibrium contrast at tau_rad 1 day (with the default 10-day tau_rad it would be ~8 m, invisible: shorten tau_rad to see more). At speed 1 a model day takes ~2.4 s at 60 fps (0.4 model days per second), so the patch laps the map every 2.4 s: pause or stay at speed 1 to follow it. Compare with slow-day.",testCase:"rest",omega:1,depth:1e3,values:{[oe]:1},display:0,gain:40,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1,diurnal:!0,dayLength:24},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"slow-day",label:"slow day (10-day diurnal cycle)",description:"The same planet with a 10-day solar day (the sun laps the planet westward in 10 model days), so the layer has time to respond: a pair of warm lobes, one either side of the equator, sits right under the sun and travels with it, swinging by about +-140 m (3x the 24 h preset), while the wind (try wind speed) streams along the equator in a long band trailing to the east behind the sun. At speed 4 one lap takes ~6 s (1.7 model days per second). Compare with the 24 h diurnal-cycle preset.",testCase:"rest",omega:1,depth:1e3,values:{[oe]:4},display:0,gain:12,moisture:!1,terrain:!1,forcing:{enabled:!0,mode:"point-sun",declination:0,subsolarLon:180,DeltaH:600,tauRad:1,tauDrag:5,couple:!1,diurnal:!0,dayLength:240},view:"map",camera:{lon:180,lat:10,distance:3.2}},{id:"sun-moisture",label:"sun-driven moisture (coupled)",description:"Equinox forcing with moisture whose saturation follows the forced temperature (coupling on): air over the warm equatorial belt holds more water, so evaporation and rain concentrate there while the cooler high latitudes stay dry. Tracer q fills in over ~10 model days and follows the warm belt as the height field spins up (~30 days); try the season slider to shift the belt.",testCase:"rest",omega:1,depth:5e3,values:{[oe]:4},display:6,moisture:!0,terrain:!1,forcing:{enabled:!0,mode:"zonal-mean",declination:0,subsolarLon:180,DeltaH:te.DeltaH,tauRad:te.tauRad/Ce,tauDrag:te.tauDrag/Ce,couple:!0},view:"globe",camera:{lon:180,lat:20,distance:3.2}}];function Xa(e,{resolution:t=Ua,carry:n}={}){const a=In.find(x=>x.id===t);if(!a)throw new Error(`unknown sphere resolution '${t}'`);const s=Gn(a,e.limits);if(!s.ok)throw new Error(`sphere resolution ${a.id} does not fit this device: ${s.reason}`);const{T:i,nlat:l,nlon:r,dt:h}=a,{a:d,Omega:f}=Jt,{mu:y}=pt(l),_=wa(l,r),v=new Float32Array(l*4);for(let x=0;x<l;x++){const S=Math.sqrt(1-y[x]*y[x]);v.set([d*S*2*Math.PI/r,d*Math.PI/l,S,2*f*y[x]],4*x)}const o=e.createBuffer({label:"metric",size:v.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(o,0,v);let c=(n==null?void 0:n.testCase)??"bump",k=0;const j={...Zt,...(n==null?void 0:n.depths)??{}};let F=(n==null?void 0:n.omegaScale)??1,M=null;const p={id:"sphere",label:"sphere (spectral)",nx:r,ny:l,wrapY:!1,dt:h,resolution:a.id,resolutions:In.map(x=>{const S=Gn(x,e.limits);return{...x,available:S.ok,reason:S.reason}}),speedScale:Wa/h,carryState(){return{testCase:c,depths:{...j},omegaScale:F}},aspect:2,supportsTracer:!0,tracer:{coupling:!0,wgsl:ma,rateScale:1/$a,radius:d,table:_.rowTable,rowInfo:dr(ca(_))},get defaultGain(){return Rn(c,0)},defaultGainFor(x){return x>=6?5:Rn(c,x)},gainRange:{min:1,max:200},moistureUnit:"per model hour",latentHeating:{max:1500,step:50,unit:"m per unit q",digits:0},presets:Ya,metricBuf:o,schemes:{"spectral-swe":(x,S)=>qa(x,{...S,T:i,dt:h})},defaultScheme:"spectral-swe",renderConfig:{wgsl:Gt+Bn},views:[{id:"map",label:"map",aspect:2,smooth:!1,camera:!1,wgsl:Gt+Bn},{id:"globe",label:"globe",aspect:1,smooth:!0,camera:!0,wgsl:Gt+ha}],defaultView:"globe",moistureControls:fr,moistureModes:pr,forcingControls:Qt,get meanDepth(){return k},get hiddenControls(){const x=["H2-slider","gp-slider","f-slider","beta-slider","Aeq-slider","tau-slider","nu4-slider","layers-group","scheme-select"];return c!=="bump"&&x.push("sigma-slider"),c in j||x.push("H-slider"),x},sliders:{"H-slider":{min:500,max:1e4,step:20,get value(){return j[c]??j.bump},name:"mean depth",hint:"(m, resets run)",title:"Resting depth of the height-bump and equatorial-bump (Kelvin) cases, in metres, remembered per case. Changing it resets the run (like σ). The other cases define their own depths.",fmt:x=>String(Math.round(x)),set(x){c in j&&(j[c]=x)}},"omega-slider":{get value(){return F},fmt:x=>x.toFixed(2),set(x){if(F=x,!M)return;const S=Ha(c,{nlat:l,nlon:r,omegaScale:F});e.queue.writeBuffer(M.bufs[0],5*l*r*4,S)}}},displayModes:[{value:"0",text:"h anomaly (h − mean depth)"},{value:"1",text:"vorticity ζ"},{value:"2",text:"raw h"},{value:"9",text:"wind speed |u| (40 m/s at gain 5)"},{value:"10",text:"zonal wind u (± 40 m/s at gain 5)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],testCases:vt,get terrainInfo(){var x;return((x=vt.find(S=>S.id===c))==null?void 0:x.terrain)??null},get testCase(){return c},setTestCase(x){if(!vt.some(S=>S.id===x))throw new Error(`unknown sphere test case '${x}'`);c=x},restoreDefaults(){Object.assign(j,Zt)},paramOverrides(){return{h_ref:k}},formatTime(x){return(x/Ce).toFixed(2)+" d"},statusInfo(){return`T${i} ${c} Ω×${F.toFixed(2)} dt=${h}s`},createState(){return M=ur(e,p,P)},destroy(){o.destroy()}};function P(x){const S=za(c,{nlat:l,nlon:r,T:i,sigma:x,omegaScale:F,depth:j[c]});return k=S.meanDepth,S.data}return p}const en={flat:pa,sphere:Xa},Qa=`// Tracer post-advection passes, BOTH geometries (docs/SPEC-T8-tracers.md, T8b). Float64 reference:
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
`,Ge=8;function Ja(e,t,n,a,s){const i=GPUShaderStage.COMPUTE,{nx:l,ny:r}=t,h=t.tracer,d=l*r,f=[0,1].map(q=>e.createBuffer({label:`tracer-${q}`,size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})),y=e.createBuffer({label:"tracer-params",size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),_=h.table??new Float32Array(4),v=e.createBuffer({label:"tracer-table",size:Math.max(16,_.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(v,0,_);const o=e.createBuffer({label:"tracer-precip",size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),c=e.createBuffer({label:"tracer-accum",size:d*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),k=e.createBuffer({label:"tracer-diag",size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),j=e.createBuffer({label:"tracer-pmean-part",size:2*64*4,usage:GPUBufferUsage.STORAGE}),F=h.rowInfo,M=e.createBuffer({label:"tracer-rows",size:Math.max(16,F.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});e.queue.writeBuffer(M,0,F);const p=new Float32Array(12);let P=1,x=0,S=0;function L({k_evap:q,k_prec:$,q_sat:U,fixer:X}){X!==void 0&&(P=X?1:0),p.set([q,$,U,h.rateScale??1,h.radius??0,cr,na,P,x,S,ia,aa]),e.queue.writeBuffer(y,0,p)}L(s);const m=e.createBindGroupLayout({entries:[{binding:0,visibility:i,buffer:{type:"uniform"}},{binding:1,visibility:i,buffer:{type:"read-only-storage"}},{binding:2,visibility:i,buffer:{type:"read-only-storage"}},{binding:3,visibility:i,buffer:{type:"storage"}},{binding:4,visibility:i,buffer:{type:"uniform"}},{binding:5,visibility:i,buffer:{type:"read-only-storage"}}]}),N=e.createBindGroupLayout({entries:[{binding:0,visibility:i,buffer:{type:"uniform"}},{binding:1,visibility:i,buffer:{type:"uniform"}},{binding:2,visibility:i,buffer:{type:"read-only-storage"}},{binding:3,visibility:i,buffer:{type:"storage"}},{binding:4,visibility:i,buffer:{type:"storage"}},{binding:5,visibility:i,buffer:{type:"storage"}},{binding:6,visibility:i,buffer:{type:"read-only-storage"}},{binding:7,visibility:i,buffer:{type:"storage"}},{binding:8,visibility:i,buffer:{type:"storage"}}]}),C=e.createShaderModule({label:"tracer-post",code:Be(Qa)}),w=q=>e.createComputePipeline({label:"tracer-"+q,layout:e.createPipelineLayout({bindGroupLayouts:[N]}),compute:{module:C,entryPoint:q}}),W=w("cs_reduce"),Y=w("cs_apply"),T=w("cs_pmean_part"),H=w("cs_pmean_final"),E=64,I=q=>{q.setPipeline(T),q.dispatchWorkgroups(E),q.setPipeline(H),q.dispatchWorkgroups(1)},b=e.createComputePipeline({label:"tracer",layout:e.createPipelineLayout({bindGroupLayouts:[m]}),compute:{module:e.createShaderModule({label:"tracer",code:Be(h.wgsl)}),entryPoint:"cs_main"}}),V=[0,1].map(q=>[0,1].map($=>e.createBindGroup({label:`tracer-tc${q}-sc${$}`,layout:m,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:n.bufs[$]}},{binding:2,resource:{buffer:f[q]}},{binding:3,resource:{buffer:f[1-q]}},{binding:4,resource:{buffer:y}},{binding:5,resource:{buffer:v}}]}))),Z=[0,1].map(q=>e.createBindGroup({label:`tracer-post-tc${q}`,layout:N,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:y}},{binding:2,resource:{buffer:f[q]}},{binding:3,resource:{buffer:f[1-q]}},{binding:4,resource:{buffer:o}},{binding:5,resource:{buffer:k}},{binding:6,resource:{buffer:M}},{binding:7,resource:{buffer:c}},{binding:8,resource:{buffer:j}}]}));let R=null;function re(){if(R)return R;const q=e.createBindGroupLayout({entries:[0,1,2,3,4,5,6,7,9].map(X=>({binding:X,visibility:i,buffer:{type:X===0||X===1?"uniform":[2,6,9].includes(X)?"read-only-storage":"storage"}}))}),$=e.createComputePipeline({label:"tracer-cs_apply_coupled",layout:e.createPipelineLayout({bindGroupLayouts:[q]}),compute:{module:C,entryPoint:"cs_apply_coupled"}}),U=[0,1].map(X=>[0,1].map(ee=>e.createBindGroup({label:`tracer-post-coupled-tc${X}-sc${ee}`,layout:q,entries:[{binding:0,resource:{buffer:a.buf}},{binding:1,resource:{buffer:y}},{binding:2,resource:{buffer:f[X]}},{binding:3,resource:{buffer:f[1-X]}},{binding:4,resource:{buffer:o}},{binding:5,resource:{buffer:k}},{binding:6,resource:{buffer:M}},{binding:7,resource:{buffer:c}},{binding:9,resource:{buffer:n.bufs[ee]}}]})));return R={pipeline:$,bgs:U}}let Q=0,ae=!1,ce=s;return{bufs:f,precip:o,accum:c,diag:k,get cur(){return Q},setParams(q){ce={...ce,...q},L(ce)},setCoupling({on:q,DeltaH:$=3e3}){q=!!q&&!!h.coupling,x=q?1:0,S=q?1/(ra*Math.max($,1)):0,q&&re(),L(ce)},get coupled(){return x===1},setMeanNeeded(q){if(q&&!ae){const $=e.createCommandEncoder({label:"tracer-pmean-refresh"}),U=$.beginComputePass({label:"tracer-pmean"});U.setBindGroup(0,Z[Q]),I(U),U.end(),e.queue.submit([$.finish()])}ae=!!q},get meanNeeded(){return ae},tick(q,$){const U=q.beginComputePass({label:"tracer"});U.setPipeline(b),U.setBindGroup(0,V[Q][$]),U.dispatchWorkgroups(Math.ceil(l/Ge),Math.ceil(r/Ge)),U.setPipeline(W),U.setBindGroup(0,Z[Q]),U.dispatchWorkgroups(1),x?(U.setPipeline(R.pipeline),U.setBindGroup(0,R.bgs[Q][$]),U.dispatchWorkgroups(Math.ceil(l/Ge),Math.ceil(r/Ge)),U.setBindGroup(0,Z[Q])):(U.setPipeline(Y),U.dispatchWorkgroups(Math.ceil(l/Ge),Math.ceil(r/Ge))),ae&&I(U),U.end(),Q=1-Q},reset(){e.queue.writeBuffer(f[0],0,new Float32Array(d)),e.queue.writeBuffer(f[1],0,new Float32Array(d)),e.queue.writeBuffer(o,0,new Float32Array(d)),e.queue.writeBuffer(c,0,new Float32Array(d)),e.queue.writeBuffer(k,0,new Float32Array(4)),Q=0},destroy(){f.forEach(q=>q.destroy()),y.destroy(),v.destroy(),o.destroy(),c.destroy(),k.destroy(),M.destroy(),j.destroy()}}}function Za(e,t,n,a,s,i){return n.views?ti(e,t,n,a,s,i):ei(e,t,n,a,s,i)}function ei(e,t,n,a,s,i){const l=e.createShaderModule({label:"render",code:Be(n.renderConfig.wgsl)}),r=e.createRenderPipeline({label:"render",layout:"auto",vertex:{module:l,entryPoint:"vs"},fragment:{module:l,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}}),h=r.getBindGroupLayout(0),d=[0,1].map(f=>[0,1].map(y=>e.createBindGroup({label:`render-s${f}-t${y}`,layout:h,entries:[{binding:0,resource:{buffer:i.buf}},{binding:1,resource:{buffer:a.bufs[f]}},{binding:2,resource:{buffer:s.bufs[y]}},{binding:3,resource:{buffer:s.precip}},{binding:4,resource:{buffer:s.accum}}]})));return{destroy(){},setView(){},draw(f,y,_){const v=f.beginRenderPass({colorAttachments:[{view:y,clearValue:{r:.03,g:.18,b:.42,a:1},loadOp:"clear",storeOp:"store"}]});v.setPipeline(r),v.setBindGroup(0,d[_][s.cur]),v.draw(6),v.end()}}}function ti(e,t,n,a,s,i){const l=GPUShaderStage.FRAGMENT,r=e.createBindGroupLayout({label:"render-views",entries:[{binding:0,visibility:l,buffer:{type:"uniform"}},{binding:1,visibility:l,buffer:{type:"read-only-storage"}},{binding:2,visibility:l,buffer:{type:"read-only-storage"}},{binding:3,visibility:l,buffer:{type:"read-only-storage"}},{binding:4,visibility:l,buffer:{type:"read-only-storage"}},{binding:5,visibility:l,buffer:{type:"uniform"}},{binding:6,visibility:l,buffer:{type:"read-only-storage"}}]}),h=e.createPipelineLayout({bindGroupLayouts:[r]}),d={};for(const o of n.views){const c=e.createShaderModule({label:`render-${o.id}`,code:Be(o.wgsl)});d[o.id]=e.createRenderPipeline({label:`render-${o.id}`,layout:h,vertex:{module:c,entryPoint:"vs"},fragment:{module:c,entryPoint:"fs",targets:[{format:t}]},primitive:{topology:"triangle-list"}})}const f=e.createBuffer({label:"render-view",size:80,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),y=[0,1].map(o=>[0,1].map(c=>e.createBindGroup({label:`render-s${o}-t${c}`,layout:r,entries:[{binding:0,resource:{buffer:i.buf}},{binding:1,resource:{buffer:a.bufs[o]}},{binding:2,resource:{buffer:s.bufs[c]}},{binding:3,resource:{buffer:s.precip}},{binding:4,resource:{buffer:s.accum}},{binding:5,resource:{buffer:f}},{binding:6,resource:{buffer:n.metricBuf}}]}))),_=new Float32Array(20);let v=n.defaultView??n.views[0].id;return{destroy(){f.destroy()},setView(o){if(!d[o])throw new Error(`unknown view '${o}'`);v=o},draw(o,c,k,j){_.fill(0),_.set(j),e.queue.writeBuffer(f,0,_);const F=o.beginRenderPass({colorAttachments:[{view:c,clearValue:{r:.012,g:.014,b:.024,a:1},loadOp:"clear",storeOp:"store"}]});F.setPipeline(d[v]),F.setBindGroup(0,y[k][s.cur]),F.draw(6),F.end()}}}const _e=Math.PI/180,wr=Math.tan(20*_e),On=1.25,zn=8,tn=3.2,ni=.15,ri=8,Dn={lon:0,lat:20,roll:0,dist:tn},Oe=(e,t,n)=>Math.min(n,Math.max(t,e)),nt=e=>((e+180)%360+360)%360-180,Hn=(e,t)=>e[0]*t[0]+e[1]*t[1]+e[2]*t[2];function vr(e,t){const n=e*_e,a=t*_e;return[Math.cos(a)*Math.cos(n),Math.cos(a)*Math.sin(n),Math.sin(a)]}function _r(e,t){const n=e*_e,a=t*_e;return{radial:vr(e,t),east:[-Math.sin(n),Math.cos(n),0],north:[-Math.sin(a)*Math.cos(n),-Math.sin(a)*Math.sin(n),Math.cos(a)]}}function nn({lon:e,lat:t,roll:n=0,dist:a}){const{radial:s,east:i,north:l}=_r(e,t),r=n*_e,h=Math.cos(r),d=Math.sin(r),f=[0,1,2].map(_=>i[_]*h+l[_]*d),y=[0,1,2].map(_=>l[_]*h-i[_]*d);return{right:f,up:y,fwd:s.map(_=>-_),dist:a}}function ai(e,{aspect:t=1,interp:n=!1,graticule:a,terrain:s=0,sun:i=null}={}){const{right:l,up:r,fwd:h,dist:d}=nn(e),f=new Float32Array(i?20:16);return f.set(l,0),f.set(r,4),f[7]=wr,f.set(h,8),f[11]=d,f[12]=n?1:0,f[13]=a??ii(d),f[14]=t,f[15]=s,i&&(f.set(vr(i.lon,i.lat),16),f[19]=1),f}function ii(e){const t=Oe((tn*2-e)/(tn*2-1.6),0,1);return .06+.09*t*t*(3-2*t)}function si(e={}){const t={...Dn,...e};let n=0,a=0;t.autoRotate=!1,t.dragging=!1;const s={state:t,get lon(){return t.lon},get lat(){return t.lat},get roll(){return t.roll},get dist(){return t.dist},get autoRotate(){return t.autoRotate},set autoRotate(i){t.autoRotate=!!i},reset(){Object.assign(t,Dn),n=a=0},set(i){i.lon!==void 0&&(t.lon=nt(i.lon)),i.lat!==void 0&&(t.lat=Oe(i.lat,-90,90)),i.roll!==void 0&&(t.roll=i.roll),i.dist!==void 0&&(t.dist=Oe(i.dist,On,zn)),n=a=0},basis:()=>nn(t),uniform:i=>ai(t,i),radPerPixel(i){return 2*wr*(t.dist-1)/i},drag(i,l,r){const h=s.radPerPixel(r),{right:d,up:f}=nn(t),{east:y,north:_}=_r(t.lon,t.lat),v=[0,1,2].map(k=>-i*h*d[k]+l*h*f[k]),o=Hn(v,y)/Math.max(Math.cos(t.lat*_e),ni)/_e,c=Hn(v,_)/_e;return t.lon=nt(t.lon+o),t.lat=Oe(t.lat+c,-90,90),{dlon:o,dlat:c}},noteDrag(i,l,r){if(r<=0)return;const h=Math.min(1,r/.08);n+=(i/r-n)*h,a+=(l/r-a)*h},startDrag(){t.dragging=!0,n=a=0},endDrag(i=0){t.dragging=!1,(i>.12||Math.hypot(n,a)<5)&&(n=a=0)},rollBy(i){t.roll=nt(t.roll+i)},zoom(i){t.dist=Oe(1+(t.dist-1)*i,On,zn)},update(i){if(t.dragging)return!1;let l=!1;if(n!==0||a!==0){t.lon=nt(t.lon+n*i),t.lat=Oe(t.lat+a*i,-90,90),(t.lat===90||t.lat===-90)&&(a=0);const r=Math.exp(-3*i);n*=r,a*=r,Math.hypot(n,a)<.5&&(n=a=0),l=!0}return t.autoRotate&&(t.lon=nt(t.lon-ri*i),l=!0),l}};return s}const Ot=86400,oi=.6;function li(e,t,n,a="flat"){let s=0,i=0,l=.25,r=.25,h=.02,d=.1,f=.01,y=.3,_=300,v=0,o=5,c=0,k=1,j=.01,F=2,M=1,p=!0,P=0,x=!0;const S=()=>x?P:0,L={enabled:!1,couple:!1,mode:te.mode,declination:0,subsolarLon:te.subsolarLon*180/Math.PI,DeltaH:te.DeltaH,tauRad:te.tauRad/Ot,tauDrag:te.tauDrag/Ot,diurnal:!1,dayLength:24};let m=L.subsolarLon;const N=()=>L.enabled&&L.diurnal&&L.mode==="point-sun";let C=null,w,W,Y,T,H,E,I,b,V;const Z=si();let R=null,re=!1,Q=!1;function ae(u){var A;R=((A=w.views)==null?void 0:A.find(O=>O.id===u))??null,re=(R==null?void 0:R.smooth)??!1,R&&I.setView(R.id)}function ce(u){var J,ie;const A=w.schemes[u];if(!A)throw new Error(`scheme '${u}' not available for geometry '${w.id}'`);const O=A(e,{bufs:T.bufs,paramsBuf:H.buf,metricBuf:w.metricBuf,nx:W,ny:Y,precip:E.precip,diag:E.diag,precipRateScale:((J=w.tracer)==null?void 0:J.rateScale)??1});return(ie=O.setLambda)==null||ie.call(O,S()),U(O,!0),O}const q=()=>w.meanDepth>0?Math.round(oi*w.meanDepth*1e3)/1e3:1/0;function $(){const u=q();return L.DeltaH>u?(L.DeltaH=u,!0):!1}function U(u=b,A=!1){if(!u.setForcing)return;const O=fe=>fe===1/0?1/0:fe*Ot;if(!L.enabled){u.setForcing({enabled:!1});return}const J={enabled:!0,tauRad:O(L.tauRad),tauDrag:O(L.tauDrag)},ie=N();if(J.diurnal={enabled:ie,dayLength:L.dayLength*3600,lon0:m*Math.PI/180},A){const fe=L;J.phiEqSpec=se=>Aa({...se,mode:fe.mode,declination:fe.declination*Math.PI/180,subsolarLon:ie?0:fe.subsolarLon*Math.PI/180,DeltaH:fe.DeltaH})}u.setForcing(J)}const X=()=>{var u;return L.enabled&&L.couple&&x&&!!((u=w.tracer)!=null&&u.coupling)};function ee(){E.setCoupling({on:X(),DeltaH:L.DeltaH})}function ge(){Ke(),E.setMeanNeeded(S()!==0&&!!b.needsPrecipMean)}const Me={};function Ve(u,A,O){var ie;const J=en[u];if(!J)throw new Error(`unknown geometry '${u}'`);w=J(e,{...Me[u]??{},...O?{carry:O}:{}}),{nx:W,ny:Y}=w,T=w.createState(),H=Xr(e,W,Y,w.dt),E=Ja(e,w,T,H,{k_evap:j,k_prec:F,q_sat:M,fixer:p}),I=Za(e,t,w,T,E,H),ae(w.defaultView??((ie=w.views)==null?void 0:ie[0].id)),T.uploadIC(d),E.reset(),m=L.subsolarLon,o=$e(c),V=A&&w.schemes[A]?A:w.defaultScheme,$(),b=ce(V),ge(),ee()}function $e(u){var A;return((A=w.defaultGainFor)==null?void 0:A.call(w,u))??w.defaultGain??o}function ht(){var u;b.destroy(),(u=I.destroy)==null||u.call(I),E.destroy(),T.destroy(),H.destroy(),w.destroy()}const Ne=()=>E.setParams({k_evap:j,k_prec:F,q_sat:M,fixer:p});Ve(a,n);function Ke(){H.set({step:s,f:i,H:l,nu4:f,A_eq:y,tau:_,beta:v,gain:o,mode:c,H2:r,g_prime:h,layerMode:k,lambda:S(),q_sat:M*Math.exp(cr)}),w.paramOverrides&&H.set(w.paramOverrides()),H.upload()}function Ye(u,A=1){if(Ke(),w.supportsTracer===!1){b.tick(u,A,s),s+=A;return}if(!x){b.tick(u,A,s),s+=A;return}for(let O=0;O<A;O++)b.tick(u,1,s+O),E.tick(u,b.readBuf);s+=A}function D(u,A){Ke(),xe(u,A)}function xe(u,A){var O;I.draw(u,A,b.readBuf,R&&Z.uniform({aspect:R.aspect,interp:re,terrain:Q?((O=w.terrainInfo)==null?void 0:O.step)??0:0,sun:L.enabled&&L.mode==="point-sun"?{lon:Se(),lat:L.declination}:null}))}function Xe(){s=0,m=L.subsolarLon,T.uploadIC(d),$()?(U(b,!0),ee(),C==null||C()):N()&&U(b,!1),b.setCur(0),E.reset()}function Qe(u){if(!w.setTestCase)throw new Error(`geometry '${w.id}' has no test cases`);w.setTestCase(u),o=$e(c),Xe()}function qt(u,A){var J,ie;const O=(J=w.sliders)==null?void 0:J[u];if(!O)throw new Error(`geometry '${w.id}' has no parameter '${u}'`);O.set(A),(ie=b.refreshCoriolis)==null||ie.call(b)}function Te(u){var A;if(!((A=w.views)!=null&&A.some(O=>O.id===u)))throw new Error(`geometry '${w.id}' has no view '${u}'`);ae(u)}const ye=u=>{var A;return!!((A=w.moistureModes)!=null&&A.includes(u))},Ie=u=>!x&&ye(u)?0:u;function mt(u){c=Ie(u),o=$e(c)}function ke(u){const A=b.readBuf;b.destroy(),b=ce(u),V=u,b.setCur(A),ge()}const Se=()=>N()?br(s*w.dt,{lon0:m*Math.PI/180,dayLength:L.dayLength*3600})*180/Math.PI:L.subsolarLon;function Ae(u,A,O){const J=A/(O*3600);return((u+360*(J-Math.floor(J)))%360+360)%360}const pe=()=>{m=Ae(L.subsolarLon,s*w.dt,L.dayLength)};function he(u,A,O){L[u]=A,u==="subsolarLon"&&(pe(),N()&&(O=!1)),u==="mode"&&pe(),u==="DeltaH"&&$(),U(b,O),u==="DeltaH"&&X()&&ee(),u==="DeltaH"&&L[u]!==A&&(C==null||C())}function Je(u){if(!en[u])throw new Error(`unknown geometry '${u}'`);const A=V;return ht(),s=0,P=0,Ve(u,A),V}function gt(u){var Ze;const A=w.resolutions;if(!A)throw new Error(`geometry '${w.id}' has no resolutions`);const O=A.find(Mt=>Mt.id===u);if(!O)throw new Error(`unknown resolution '${u}' for geometry '${w.id}'`);if(O.available===!1)throw new Error(`resolution ${u} is not available on this device: ${O.reason}`);if(u===w.resolution)return;const J=w.id,ie=V,fe=(Ze=w.carryState)==null?void 0:Ze.call(w),se={gain:o,view:R==null?void 0:R.id,smooth:re};ht(),s=0,Me[J]={...Me[J]??{},resolution:u},Ve(J,ie,fe),o=se.gain,se.view&&(ae(se.view),re=se.smooth)}return{tick:Ye,render:xe,redraw:D,reset:Xe,setScheme:ke,setGeometry:Je,setResolution:gt,setTestCase:Qe,setGeometryParam:qt,setView:Te,get resolution(){return w.resolution??null},get resolutions(){return w.resolutions??null},get nx(){return W},get ny(){return Y},get geometry(){return w},get views(){return w.views??null},get view(){return(R==null?void 0:R.id)??null},get camera(){return Z},get usesCamera(){return!!(R!=null&&R.camera)},get aspect(){return(R==null?void 0:R.aspect)??w.aspect??1},get readBuf(){return b.readBuf},get smooth(){return re},setSmooth(u){re=!!u},get terrain(){return Q},setTerrain(u){Q=!!u},get terrainInfo(){return w.terrainInfo??null},get scheme(){return V},get testCase(){return w.testCase},setF(u){i=u},setH(u){l=u},setH2(u){r=u},setGPrime(u){h=u},setSigma(u){d=u},setNu4(u){f=u},setAEq(u){y=u},setTau(u){_=u},setBeta(u){v=u},setGain(u){o=u},setMode(u){c=Ie(u)},setDisplayMode:mt,setLayerMode(u){k=u},setKEvap(u){j=u,Ne()},setMassFixer(u){p=!!u,Ne()},setKPrec(u){F=u,Ne()},setQSat(u){M=u,Ne()},setLambda(u){var A;P=u,(A=b.setLambda)==null||A.call(b,S()),ge()},setMoisture(u){var A;u=!!u,u!==x&&(x=u,E.reset(),(A=b.setLambda)==null||A.call(b,S()),ge(),ee(),!u&&ye(c)&&mt(0))},get moisture(){return x},get hiddenControls(){const u=[...w.hiddenControls??[],...x?[]:w.moistureControls??[]],A=w.forcingControls;return A&&(L.enabled?(L.mode!=="point-sun"&&u.push(A.sunLon,A.diurnal),N()||u.push(A.dayLength),x||u.push(A.couple)):u.push(...A.sub)),u},get forcing(){return{...L}},get forcingEnabled(){return L.enabled},get forcingSupported(){return!!b.setForcing},get maxDeltaH(){return q()},set onForcingChange(u){C=u},setForcingEnabled(u){u=!!u,u!==L.enabled&&(L.enabled=u,pe(),$(),U(b,!0),ee())},setForcingMode(u){if(u!=="zonal-mean"&&u!=="point-sun")throw new Error(`unknown forcing mode '${u}'`);he("mode",u,!0)},setDeclination(u){he("declination",u,!0)},setSubsolarLon(u){he("subsolarLon",u,!0)},setDeltaH(u){he("DeltaH",Math.max(0,u),!0)},setTauRad(u){he("tauRad",u,!1)},setTauDrag(u){he("tauDrag",u,!1)},setDiurnal(u){u=!!u,u!==L.diurnal&&(L.diurnal=u,pe(),U(b,!0))},setDayLength(u){if(!(u>0))throw new Error("day length must be > 0 hours");N()&&(m=Ae(Se(),s*w.dt,u)),L.dayLength=u,U(b,!1)},get subsolarLonNow(){return Se()},get diurnalActive(){return N()},setCoupleMoisture(u){L.couple=!!u,ee()},get coupleMoisture(){return L.couple},get couplingActive(){return X()},isModeAvailable(u){return x||!ye(u)},get step(){return s},get simTime(){return s*w.dt},get f(){return i},get H(){return l},get H2(){return r},get g_prime(){return h},get sigma(){return d},get nu4(){return f},get A_eq(){return y},get tau(){return _},get beta(){return v},get gain(){return o},get mode(){return c},get layerMode(){return k},get k_evap(){return j},get tracer(){return E},get k_prec(){return F},get q_sat(){return M},get lambda(){return P}}}function ui(e,t,{isActive:n,onChange:a}){const s=new Map;let i=0,l=0,r=0,h=0,d={t:-1e9,x:0,y:0};const f=()=>e.getBoundingClientRect(),y=()=>f().height,_=()=>{const[o,c]=[...s.values()];return Math.hypot(o.x-c.x,o.y-c.y)};e.addEventListener("pointerdown",o=>{n()&&(e.setPointerCapture(o.pointerId),s.set(o.pointerId,{x:o.clientX,y:o.clientY}),s.size===1?(t.startDrag(),r=0,h=l=o.timeStamp):s.size===2&&(i=_(),r=1e9),o.preventDefault())}),e.addEventListener("pointermove",o=>{const c=s.get(o.pointerId);if(!c||!n())return;const k=o.clientX-c.x,j=o.clientY-c.y;if(c.x=o.clientX,c.y=o.clientY,s.size===1&&o.shiftKey)r+=Math.abs(k)+Math.abs(j),t.rollBy(k*.4);else if(s.size===1){r+=Math.abs(k)+Math.abs(j);const{dlon:F,dlat:M}=t.drag(k,j,y());t.noteDrag(F,M,(o.timeStamp-l)/1e3),l=o.timeStamp}else if(s.size===2){const F=_();i>0&&F>0&&t.zoom(i/F),i=F}a()});const v=o=>{s.delete(o.pointerId)&&(s.size===0?(t.endDrag((o.timeStamp-l)/1e3),o.type==="pointerup"&&r<8&&o.timeStamp-h<350&&(o.timeStamp-d.t<400&&Math.hypot(o.clientX-d.x,o.clientY-d.y)<30?(t.reset(),d.t=-1e9,a()):d={t:o.timeStamp,x:o.clientX,y:o.clientY})):s.size===1&&(i=0,r=1e9,t.startDrag()))};e.addEventListener("pointerup",v),e.addEventListener("pointercancel",v),e.addEventListener("wheel",o=>{if(!n())return;o.preventDefault();const c=o.deltaMode===1?o.deltaY*16:o.deltaMode===2?o.deltaY*400:o.deltaY;t.zoom(Math.exp(c*.0015)),a()},{passive:!1})}const xt=document.getElementById("status"),Un=document.getElementById("pause-btn"),ci=document.getElementById("reset-btn"),Pe=document.getElementById("scheme-select"),kt=document.getElementById("geometry-select"),rn=document.getElementById("speed-slider"),di=document.getElementById("speed-val"),fi=document.getElementById("speed-unit"),De=document.getElementById("resolution-select"),zt=document.getElementById("sigma-slider"),Wn=document.getElementById("sigma-val"),ne=document.getElementById("H-slider"),En=document.getElementById("H-val"),je=document.getElementById("H2-slider"),pi=document.getElementById("H2-val"),hi=document.getElementById("cbt-val"),mi=document.getElementById("c1-val"),St=document.getElementById("c1-display"),ze=document.getElementById("gp-slider"),gi=document.getElementById("gp-val"),yi=document.getElementById("c2-val"),ot=document.getElementById("f-slider"),bi=document.getElementById("f-val"),wi=document.getElementById("lr-val"),Dt=document.getElementById("nu4-slider"),Vn=document.getElementById("nu4-val"),Ht=document.getElementById("Aeq-slider"),$n=document.getElementById("Aeq-val"),Ut=document.getElementById("tau-slider"),Kn=document.getElementById("tau-val"),Wt=document.getElementById("beta-slider"),Yn=document.getElementById("beta-val"),le=document.getElementById("display-select"),Le=document.getElementById("gain-slider"),an=document.getElementById("gain-val"),Ee=document.getElementById("case-select"),vi=document.getElementById("case-label"),_i=document.getElementById("case-sep"),Pt=document.getElementById("canvas"),xi=Pt.width,Fe=document.getElementById("view-select"),ki=document.getElementById("view-label"),Si=document.getElementById("view-sep"),sn=document.getElementById("smooth-check"),Pi=document.getElementById("smooth-label"),Ei=document.getElementById("smooth-sep"),on=document.getElementById("terrain-check"),Fi=document.getElementById("terrain-label"),Xn=document.getElementById("terrain-note"),Et=document.getElementById("rotate-check"),Li=document.getElementById("rotate-label"),ln=document.getElementById("omega-slider"),xr=document.getElementById("omega-val"),Vt=document.getElementById("evap-slider"),Qn=document.getElementById("evap-val"),$t=document.getElementById("qsat-slider"),Jn=document.getElementById("qsat-val"),Kt=document.getElementById("prec-slider"),Zn=document.getElementById("prec-val"),He=document.getElementById("lambda-slider"),kr=document.getElementById("lambda-val"),Sr=document.getElementById("lambda-label"),Ti=document.getElementById("lambda-hint"),un=document.getElementById("moisture-check"),cn=document.getElementById("forcing-check"),dn=document.getElementById("fmode-select"),fn=document.getElementById("season-slider"),Pr=document.getElementById("season-val"),pn=document.getElementById("sunlon-slider"),Er=document.getElementById("sunlon-val"),Ft=document.getElementById("deltah-slider"),Fr=document.getElementById("deltah-val"),hn=document.getElementById("taurad-slider"),Lr=document.getElementById("taurad-val"),mn=document.getElementById("taudrag-slider"),Tr=document.getElementById("taudrag-val"),gn=document.getElementById("couple-check"),yn=document.getElementById("diurnal-check"),bn=document.getElementById("daylen-slider"),Ar=document.getElementById("daylen-val"),Cr=document.getElementById("sunnow-val"),ue=document.getElementById("preset-select"),Ai=document.getElementById("preset-label"),Ci=document.getElementById("preset-sep"),er=document.getElementById("preset-desc"),jr=document.getElementById("evap-label"),Br=document.getElementById("prec-label"),ji=document.getElementById("evap-hint"),Bi=document.getElementById("prec-hint"),wn={evap:jr.title,prec:Br.title,lambda:Sr.title},Lt=document.getElementById("layer1-btn"),Tt=document.getElementById("layer2-btn"),tr=document.getElementById("h2-sep"),nr=document.getElementById("h2-label"),rr=document.getElementById("gp-sep"),ar=document.getElementById("gp-label"),At=document.getElementById("h1-name"),Ct=document.getElementById("h1-hint"),ft=document.getElementById("h1-label-el");let rt=!1,lt=parseInt(rn.value),de=!0,at=!0,it=0,we=NaN;const qr=[{value:"0",text:"h anomaly (h − h_eq)"},{value:"1",text:"vorticity"},{value:"2",text:"raw h"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}],Mr=[{value:"0",text:"h₁ anomaly (h₁ − h_eq)"},{value:"1",text:"vorticity layer 1"},{value:"2",text:"raw h₁"},{value:"3",text:"h₂ interface"},{value:"4",text:"barotropic vorticity"},{value:"5",text:"baroclinic vorticity (ζ₁−ζ₂)"},{value:"6",text:"tracer q (moisture)"},{value:"7",text:"precipitation rate"},{value:"8",text:"accumulated precipitation"}];let vn=null;function _n(e){var n;vn&&(e=e.filter(a=>vn.isModeAvailable(parseInt(a.value))));const t=le.value;for(;le.options.length;)le.remove(0);for(const{value:a,text:s}of e)le.add(new Option(s,a));e.some(a=>a.value===t)?le.value=t:le.value=((n=e[0])==null?void 0:n.value)??"0"}function dt(e,t){En.textContent=e.toFixed(2),de?(pi.textContent=t.toFixed(2),hi.textContent=Math.sqrt(e+t).toFixed(2)):mi.textContent=Math.sqrt(e).toFixed(2)}function ut(e,t,n){if(!de)return;gi.textContent=e.toFixed(2);const a=t>0&&n>0?Math.sqrt(e*t*n/(t+n)):0;yi.textContent=a.toFixed(2)}function ct(e,t,n){const a=Math.sqrt(de?t+n:t);bi.textContent=e.toFixed(3),wi.textContent=e>0?(a/e).toFixed(1):"∞"}function ir(e,t){de=e;const n=l=>{l.style.display="none"},a=l=>{l.style.display=""};if(e)a(tr),a(nr),a(rr),a(ar),n(St),At.textContent="H₁",Ct.textContent="(upper depth)",ft.title="Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).",_n(Mr),Tt.classList.add("layer-active"),Lt.classList.remove("layer-active");else{n(tr),n(nr),n(rr),n(ar),a(St),At.textContent="H",Ct.textContent="(depth)",ft.title="Mean layer depth. Wave speed c=√H.";const l=parseInt(le.value);_n(qr),l>=3&&l<=5&&(le.value="0",t.setDisplayMode(0),We(t)),Lt.classList.add("layer-active"),Tt.classList.remove("layer-active")}t.setLayerMode(e?1:0),t.reset();const s=parseFloat(ne.value),i=parseFloat(je.value);dt(s,i),ct(parseFloat(ot.value),s,i),ut(parseFloat(ze.value),s,i)}const qi={"lax-friedrichs":"Lax-Friedrichs (1st order)",rk4:"RK4 (4th order)"},Mi="label, #layers-group";let Yt=[];function Ni(){for(const e of document.querySelectorAll(".controls-row")){let t=!1,n=null,a=!1;for(const s of e.children)if(s.classList.contains("dim")&&s.textContent.trim()==="|"){if(s.style.display==="none")continue;s.classList.remove("geo-hidden"),!t||n?s.classList.add("geo-hidden"):n=s}else getComputedStyle(s).display!=="none"&&(t=a=!0,n=null);n&&n.classList.add("geo-hidden"),e.classList.toggle("geo-hidden",!a)}}function Fn(e){for(const t of Yt)t.classList.remove("geo-hidden");Yt=[];for(const t of e.hiddenControls){const n=document.getElementById(t),a=(n==null?void 0:n.closest(Mi))??n;a&&(a.classList.add("geo-hidden"),Yt.push(a))}Ni()}const Xt={min:ne.min,max:ne.max,step:ne.step,title:ft.title};function xn(e){var a,s;const t=(a=e.geometry.sliders)==null?void 0:a["H-slider"];t?(ne.min=t.min,ne.max=t.max,ne.step=t.step,ne.value=t.value,En.textContent=t.fmt(t.value),At.textContent=t.name,Ct.textContent=t.hint,ft.title=t.title,St.style.display="none"):(ne.min=Xt.min,ne.max=Xt.max,ne.step=Xt.step,ne.value=e.H,At.textContent=de?"H₁":"H",Ct.textContent=de?"(upper depth)":"(depth)",ft.title=de?"Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).":"Mean layer depth. Wave speed c=√H.",St.style.display=de?"none":"",dt(e.H,e.H2));const n=(s=e.geometry.sliders)==null?void 0:s["omega-slider"];n&&(ln.value=n.value,xr.textContent=n.fmt(n.value))}function Nr(e){_n(e.geometry.displayModes??(de?Mr:qr));const t=parseInt(le.value);t!==e.mode&&e.setDisplayMode(t)}function Ii(e){const t=e.presets??[];for(;ue.options.length;)ue.remove(0);for(const n of t)ue.add(new Option(n.label,n.id));Ai.style.display=Ci.style.display=t.length?"":"none",Ln(e)}const Ue="custom",Gi="Custom settings: a control was changed by hand after the preset. Choose a preset to restore it.";function Ln(e){var s;const t=ue.value===Ue,n=(s=e.presets)==null?void 0:s.find(i=>i.id===ue.value),a=t?Gi:(n==null?void 0:n.description)??"";er.textContent=a,er.style.display=a?"":"none"}let kn=!1;const Ri=new Set(["preset-select","geometry-select","resolution-select","smooth-check"]);function Oi(e){var n;if(!((n=e.presets)!=null&&n.length)||ue.value===Ue)return;const t=new Option("(custom)",Ue);t.disabled=!0,ue.add(t),ue.value=Ue,Ln(e)}function zi(){for(const e of[...ue.options])e.value===Ue&&ue.remove(e.index)}function st(e,t){e.dispatchEvent(new Event(t,{bubbles:!0}))}function Di(e,t){var s;const n=e.geometry,a=(s=n.presets)==null?void 0:s.find(i=>i.id===t);if(a){kn=!0;try{Hi(e,n,a)}finally{kn=!1}zi(),ue.value=a.id,Ln(n)}}function Hi(e,t,n){var s,i;n.restoreDefaults&&((s=t.restoreDefaults)==null||s.call(t)),Gr(e,n.moisture??!0),n.layers!==void 0&&n.layers===2!==de&&(n.layers===2?Tt:Lt).click(),n.scheme&&t.schemes[n.scheme]&&(Pe.value=n.scheme,st(Pe,"change")),n.testCase!==void 0&&t.testCases&&(Ee.value=n.testCase,st(Ee,"change"));const a={...n.values??{}};n.omega!==void 0&&(a["omega-slider"]=n.omega),n.depth!==void 0&&(a["H-slider"]=n.depth),n.sigma!==void 0&&(a["sigma-slider"]=n.sigma);for(const[l,r]of Object.entries(a)){const h=document.getElementById(l);h&&(h.value=r,st(h,"input"))}if($i(e,n.forcing??{enabled:!1}),n.display!==void 0&&(le.value=String(n.display),st(le,"change")),n.gain!==void 0&&(e.setGain(n.gain),We(e)),n.terrain!==void 0&&Bt(e,n.terrain),n.view!==void 0&&((i=e.views)!=null&&i.some(l=>l.id===n.view))&&(Fe.value=n.view,st(Fe,"change")),n.camera&&e.views){const l=n.camera;e.camera.set({lon:l.lon,lat:l.lat,roll:0,...l.distance!==void 0?{dist:l.distance}:{}}),e.camera.autoRotate=!!n.autoRotate,Et.checked=e.camera.autoRotate}e.reset()}const Ui={min:Le.min,max:Le.max};function Wi(e){const t=e.geometry.gainRange??Ui;Le.min=t.min,Le.max=t.max}function We(e){Le.value=e.gain,an.textContent=e.gain.toFixed(0)}function Ir(e,t){var n;return t.toFixed(((n=e.geometry.latentHeating)==null?void 0:n.digits)??3)}function Vi(e){const t=e.geometry.latentHeating??{max:.1,step:.005,unit:""};He.min=0,He.max=t.max,He.step=t.step,He.value=e.lambda,kr.textContent=Ir(e,e.lambda),Ti.textContent=`(${t.unit})`,Sr.title=`${wn.lambda} Units: ${t.unit}; range 0..${t.max}.`}function Gr(e,t){un.checked=t,e.setMoisture(t),Nr(e),We(e),me(e)}const Rr=100,jt=e=>Number.isInteger(e)?String(e):e.toFixed(2).replace(/0$/,"");function me(e){const t=e.forcing;cn.checked=t.enabled,dn.value=t.mode,fn.value=t.declination,Pr.textContent=t.declination.toFixed(1),pn.value=t.subsolarLon,Er.textContent=String(Math.round(t.subsolarLon));const n=Number.isFinite(e.maxDeltaH)?Math.max(50,Math.floor(e.maxDeltaH/50)*50):3e3;Ft.max=n,Ft.value=t.DeltaH,Fr.textContent=String(Math.round(t.DeltaH)),hn.value=t.tauRad,Lr.textContent=jt(t.tauRad),mn.value=Number.isFinite(t.tauDrag)?t.tauDrag:Rr,Tr.textContent=Number.isFinite(t.tauDrag)?jt(t.tauDrag):"off",gn.checked=e.coupleMoisture,yn.checked=t.diurnal,bn.value=t.dayLength,Ar.textContent=String(Math.round(t.dayLength)),Cr.textContent=String(Math.round(e.subsolarLonNow)),Fn(e)}function $i(e,t){t.mode!==void 0&&e.setForcingMode(t.mode),t.declination!==void 0&&e.setDeclination(t.declination),t.subsolarLon!==void 0&&e.setSubsolarLon(t.subsolarLon),t.DeltaH!==void 0&&e.setDeltaH(t.DeltaH),t.tauRad!==void 0&&e.setTauRad(t.tauRad),t.tauDrag!==void 0&&e.setTauDrag(t.tauDrag),t.dayLength!==void 0&&e.setDayLength(t.dayLength),t.diurnal!==void 0?e.setDiurnal(t.diurnal):(t.enabled!==void 0||t.mode!==void 0)&&e.setDiurnal(!1),t.couple!==void 0&&e.setCoupleMoisture(t.couple),t.enabled!==void 0&&e.setForcingEnabled(t.enabled),me(e)}function Or(e){const t=e.resolutions;for(;De.options.length;)De.remove(0);if(t){for(const n of t){const a=new Option(n.available===!1?`${n.label} (unavailable)`:n.label,n.id);a.disabled=n.available===!1,n.reason&&(a.title=n.reason),De.add(a)}De.value=e.resolution}zr(e)}function zr(e){const t=e.geometry.speedScale??1;fi.textContent=t===1?"steps/frame":`× ${Math.round(e.geometry.dt*t)} s/frame (${+(lt*t).toFixed(2)} steps of ${e.geometry.dt} s)`}function sr(e){const t=e.geometry;for(Or(e);Pe.options.length;)Pe.remove(0);for(const s of Object.keys(t.schemes))Pe.add(new Option(qi[s]??s,s));Pe.value=e.scheme,kt.value=t.id;const n=!!t.testCases;if(vi.style.display=_i.style.display=n?"":"none",n){for(;Ee.options.length;)Ee.remove(0);for(const s of t.testCases)Ee.add(new Option(s.label,s.id));Ee.value=t.testCase}Ii(t);const a=t.moistureUnit??"";ji.textContent=`(evaporation, ${a})`,Bi.textContent=`(precipitation, ${a})`,jr.title=`${wn.evap} Units: ${a}.`,Br.title=`${wn.prec} Units: ${a}.`,Vi(e),Wi(e),Nr(e),We(e),xn(e),Fn(e),Sn(e),me(e)}function Bt(e,t){const n=e.terrainInfo;t!==void 0&&e.setTerrain(t&&!!n),n||e.setTerrain(!1),Fi.style.display=n&&e.views?"":"none",on.checked=e.terrain,Xn.textContent=n?`terrain: contours every ${n.step} m, max ${n.max} m`:"",Xn.style.display=n&&e.views&&e.terrain?"":"none"}function Sn(e){const t=e.views,n=(a,s)=>{a.style.display=s?"":"none"};if(n(ki,!!t),n(Si,!!t),t){for(;Fe.options.length;)Fe.remove(0);for(const a of t)Fe.add(new Option(a.label,a.id));Fe.value=e.view}n(Pi,!!t),n(Ei,!!t),n(Li,e.usesCamera),sn.checked=e.smooth,Bt(e),Et.checked=e.camera.autoRotate,Pt.height=Math.round(xi/e.aspect),Pt.classList.toggle("camera-view",e.usesCamera)}async function Ki(){var F,M;if(!navigator.gpu){xt.textContent="WebGPU not supported — use Chrome 113+ or Safari 18+";return}const e=await navigator.gpu.requestAdapter();if(!e){xt.textContent="No GPU adapter found";return}const t=e.features.has("timestamp-query"),n=await e.requestDevice(t?{requiredFeatures:["timestamp-query"]}:void 0),a=new URLSearchParams(location.search).has("test")?window.parent:null;(F=a==null?void 0:a.__appDevice)==null||F.call(a,n);const i=document.getElementById("canvas").getContext("webgpu"),l=navigator.gpu.getPreferredCanvasFormat();i.configure({device:n,format:l,alphaMode:"opaque"});const r=li(n,l,void 0,"sphere");vn=r,r.onForcingChange=()=>me(r),a&&(window.__app={sim:r,device:n});for(const p of Object.keys(en))kt.add(new Option(p,p));const h=e.info??await((M=e.requestAdapterInfo)==null?void 0:M.call(e))??{},d=h.description||h.vendor||"gpu";Wn.textContent=r.sigma.toFixed(2),zt.value=r.sigma,ne.value=r.H,je.value=r.H2,ze.value=r.g_prime,dt(r.H,r.H2),ut(r.g_prime,r.H,r.H2),ct(r.f,r.H,r.H2),Dt.value=r.nu4,Vn.textContent=r.nu4.toFixed(3),Ht.value=r.A_eq,$n.textContent=r.A_eq.toFixed(2),Ut.value=r.tau,Kn.textContent=r.tau.toFixed(0),Wt.value=r.beta,Yn.textContent=r.beta.toFixed(3),Le.value=r.gain,an.textContent=r.gain.toFixed(0),le.value=r.mode.toString(),Vt.value=r.k_evap,Qn.textContent=r.k_evap.toFixed(3),$t.value=r.q_sat,Jn.textContent=r.q_sat.toFixed(1),Kt.value=r.k_prec,Zn.textContent=r.k_prec.toFixed(1),sr(r),Un.addEventListener("click",()=>{rt=!rt,Un.textContent=rt?"play":"pause"}),rn.addEventListener("input",()=>{lt=parseInt(rn.value),di.textContent=lt,zr(r)}),zt.addEventListener("input",()=>{const p=parseFloat(zt.value);Wn.textContent=p.toFixed(2),r.setSigma(p),r.reset()}),ne.addEventListener("input",()=>{var S;const p=(S=r.geometry.sliders)==null?void 0:S["H-slider"];if(p){const L=parseFloat(ne.value);r.setGeometryParam("H-slider",L),En.textContent=p.fmt(L),r.reset(),me(r);return}const P=parseFloat(ne.value),x=parseFloat(je.value);r.setH(P),dt(P,x),ct(parseFloat(ot.value),P,x),ut(parseFloat(ze.value),P,x)}),ln.addEventListener("input",()=>{const p=parseFloat(ln.value);r.setGeometryParam("omega-slider",p),xr.textContent=r.geometry.sliders["omega-slider"].fmt(p)}),je.addEventListener("input",()=>{const p=parseFloat(je.value),P=parseFloat(ne.value);r.setH2(p),dt(P,p),ct(parseFloat(ot.value),P,p),ut(parseFloat(ze.value),P,p)}),ze.addEventListener("input",()=>{const p=parseFloat(ze.value);r.setGPrime(p),ut(p,parseFloat(ne.value),parseFloat(je.value))}),ot.addEventListener("input",()=>{const p=parseFloat(ot.value);r.setF(p),ct(p,parseFloat(ne.value),parseFloat(je.value))}),Dt.addEventListener("input",()=>{const p=parseFloat(Dt.value);r.setNu4(p),Vn.textContent=p.toFixed(3)}),Ht.addEventListener("input",()=>{const p=parseFloat(Ht.value);r.setAEq(p),$n.textContent=p.toFixed(2)}),Ut.addEventListener("input",()=>{const p=parseFloat(Ut.value);r.setTau(p),Kn.textContent=p.toFixed(0)}),Wt.addEventListener("input",()=>{const p=parseFloat(Wt.value);r.setBeta(p),Yn.textContent=p.toFixed(3)}),Le.addEventListener("input",()=>{const p=parseFloat(Le.value);r.setGain(p),an.textContent=p.toFixed(0)}),le.addEventListener("change",()=>{r.setDisplayMode(parseInt(le.value)),We(r)}),un.addEventListener("change",()=>Gr(r,un.checked)),cn.addEventListener("change",()=>{r.setForcingEnabled(cn.checked),me(r)}),dn.addEventListener("change",()=>{r.setForcingMode(dn.value),me(r)}),fn.addEventListener("input",()=>{const p=parseFloat(fn.value);r.setDeclination(p),Pr.textContent=p.toFixed(1)}),pn.addEventListener("input",()=>{const p=parseFloat(pn.value);r.setSubsolarLon(p),Er.textContent=String(Math.round(p))}),Ft.addEventListener("input",()=>{r.setDeltaH(parseFloat(Ft.value)),Fr.textContent=String(Math.round(r.forcing.DeltaH))}),hn.addEventListener("input",()=>{const p=parseFloat(hn.value);r.setTauRad(p),Lr.textContent=jt(p)}),mn.addEventListener("input",()=>{const p=parseFloat(mn.value),P=p>=Rr;r.setTauDrag(P?1/0:p),Tr.textContent=P?"off":jt(p)}),gn.addEventListener("change",()=>r.setCoupleMoisture(gn.checked)),yn.addEventListener("change",()=>{r.setDiurnal(yn.checked),me(r)}),bn.addEventListener("input",()=>{const p=parseFloat(bn.value);r.setDayLength(p),Ar.textContent=String(Math.round(p))}),ue.addEventListener("change",()=>{ue.value!==Ue&&Di(r,ue.value)});const f=p=>{var x;if(kn)return;const P=p.target;!(P!=null&&P.id)||Ri.has(P.id)||(p.type==="click"?P.id==="layer1-btn"||P.id==="layer2-btn":(x=P.matches)!=null&&x.call(P,"input, select"))&&Oi(r.geometry)};for(const p of["input","change","click"])document.addEventListener(p,f);ci.addEventListener("click",()=>r.reset()),Pe.addEventListener("change",()=>{r.setScheme(Pe.value)}),Fe.addEventListener("change",()=>{r.setView(Fe.value),Sn(r)}),sn.addEventListener("change",()=>r.setSmooth(sn.checked)),on.addEventListener("change",()=>Bt(r,on.checked)),Et.addEventListener("change",()=>{r.camera.autoRotate=Et.checked}),ui(Pt,r.camera,{isActive:()=>r.usesCamera,onChange:()=>{at=!0}}),kt.addEventListener("change",()=>{r.setGeometry(kt.value),it=0,we=NaN,sr(r)}),De.addEventListener("change",()=>{r.setResolution(De.value),it=0,we=NaN,Or(r),xn(r),Sn(r),me(r)}),Ee.addEventListener("change",()=>{r.setTestCase(Ee.value),We(r),xn(r),Fn(r),Bt(r,!0),me(r)}),Vt.addEventListener("input",()=>{const p=parseFloat(Vt.value);r.setKEvap(p),Qn.textContent=p.toFixed(3)}),$t.addEventListener("input",()=>{const p=parseFloat($t.value);r.setQSat(p),Jn.textContent=p.toFixed(1)}),Kt.addEventListener("input",()=>{const p=parseFloat(Kt.value);r.setKPrec(p),Zn.textContent=p.toFixed(1)}),He.addEventListener("input",()=>{const p=parseFloat(He.value);r.setLambda(p),kr.textContent=Ir(r,p)}),Lt.addEventListener("click",()=>{de&&ir(!1,r)}),Tt.addEventListener("click",()=>{de||ir(!0,r)});for(const p of["input","change","click"])document.addEventListener(p,()=>{at=!0});const y=15;let _=0,v=!1;const o=t?{set:n.createQuerySet({type:"timestamp",count:2}),resolve:n.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}),read:n.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})}:null,c=(p,P)=>p.beginComputePass({label:"timestamp",timestampWrites:{querySet:o.set,...P===0?{beginningOfPassWriteIndex:0}:{endOfPassWriteIndex:1}}}).end();let k=performance.now();function j(p=performance.now()){const P=Math.min((p-k)/1e3,.1);if(k=p,r.usesCamera&&r.camera.update(P)&&(at=!0),rt&&at){const m=n.createCommandEncoder({label:"redraw"});r.redraw(m,i.getCurrentTexture().createView()),n.queue.submit([m.finish()])}if(at=!1,!rt){const m=n.createCommandEncoder({label:"frame"}),N=r.geometry.speedScale??1;let C=lt;N!==1&&(it+=lt*N,C=Math.floor(it+1e-9),it-=C);const w=C>0&&!v&&++_%y===0;w&&o&&c(m,0),C>0&&r.tick(m,C),w&&o&&(c(m,1),m.resolveQuerySet(o.set,0,2,o.resolve,0),m.copyBufferToBuffer(o.resolve,0,o.read,0,16)),r.render(m,i.getCurrentTexture().createView());const W=performance.now();if(n.queue.submit([m.finish()]),w){v=!0;const Y=T=>{T>0&&(we=Number.isFinite(we)?.7*we+.3*T:T),v=!1};o?o.read.mapAsync(GPUMapMode.READ).then(()=>{const[T,H]=new BigUint64Array(o.read.getMappedRange());o.read.unmap(),Y(Number(H-T)/1e6/C)},()=>{v=!1}):n.queue.onSubmittedWorkDone().then(()=>Y((performance.now()-W)/C))}}const x=r.geometry,S=x.formatTime?x.formatTime(r.simTime):r.simTime.toFixed(1);let L=x.statusInfo?` | ${x.statusInfo()}`:"";if(r.moisture||(L+=" | moisture off"),Number.isFinite(we)&&(L+=` | ${o?"":"≤"}${we<1?we.toFixed(2):we.toFixed(1)} ms/step`),r.usesCamera){const m=r.camera;L+=` | view ${m.lon.toFixed(0)}°E ${m.lat.toFixed(0)}°N ×${(1/(m.dist-1)).toFixed(1)}${m.roll?` tilt ${m.roll.toFixed(0)}°`:""}`}r.diurnalActive&&(Cr.textContent=String(Math.round(r.subsolarLonNow)%360)),xt.textContent=`${d} | ${r.nx}×${r.ny}${L} | t = ${S}`,requestAnimationFrame(j)}requestAnimationFrame(j)}Ki().catch(e=>{console.error(e),xt.textContent=`Error: ${e.message}`});
