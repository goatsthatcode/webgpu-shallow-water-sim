// Fullscreen quad renderer. Seven display modes:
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
