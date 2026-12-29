// Equirectangular renderer for the sphere geometry (T7c). Bindings match render.wgsl so
// src/render.js is shared: 0 = Params, 1 = state buffer (6 blocks), 2 = tracer q (nlat*nlon, same
// row-major layout, written by src/shaders/tracer-sphere.wgsl).
//
// State layout read here (written by src/schemes/spectral-swe.js after every tick), blocks of
// width*height f32 (width = nlon, height = nlat), row-major [j*nlon + i], j = 0 SOUTHERNMOST:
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
// Map: the canvas is 2:1 (geometry.aspect), x = longitude 0..360 deg left to right, y = latitude
// with NORTH AT THE TOP (uv.y = 0 is the north pole), so the row index is flipped relative to
// the buffer (row 0 = south).
//
// Latitude lookup APPROXIMATION: the grid rows are Gaussian latitudes, not equally spaced. We
// treat them as uniform in phi and pick  j = clamp(round(((phi + pi/2)/pi)·nlat − 0.5), 0, nlat−1).
// Gaussian nodes deviate from uniform spacing by at most a fraction of a row (largest near the
// poles), so a pixel can show a neighbouring row's value near a row boundary; this is purely a
// display error, the data are untouched. No interpolation (nearest cell).
//
// A faint graticule (every 30 deg) is drawn for orientation.

@group(0) @binding(0) var<uniform>        params: Params;
@group(0) @binding(1) var<storage, read>  field:  array<f32>;
@group(0) @binding(2) var<storage, read>  tracer: array<f32>;
@group(0) @binding(3) var<storage, read>  precip: array<f32>;
@group(0) @binding(4) var<storage, read>  accum:  array<f32>;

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

@fragment
fn fs(in: VertOut) -> @location(0) vec4f {
  let nlon = params.width;
  let nlat = params.height;
  let n    = nlon * nlat;

  // Graticule distances (derivatives taken in uniform control flow, before any branching).
  let lon_deg = in.uv.x * 360.0;
  let lat_deg = 90.0 - in.uv.y * 180.0;
  let px_lon  = fwidth(lon_deg);
  let px_lat  = fwidth(lat_deg);
  let dlon    = abs(lon_deg - 30.0 * round(lon_deg / 30.0));
  let dlat    = abs(lat_deg - 30.0 * round(lat_deg / 30.0));
  let on_grid = dlon < 0.6 * px_lon || dlat < 0.6 * px_lat;

  let i   = min(u32(clamp(in.uv.x, 0.0, 1.0) * f32(nlon)), nlon - 1u);
  let phi = (0.5 - in.uv.y) * PI;
  let jf  = clamp(round(((phi + 0.5 * PI) / PI) * f32(nlat) - 0.5), 0.0, f32(nlat - 1u));
  let j   = u32(jf);
  let k   = j * nlon + i;

  let g = params.gain / GAIN_REF;
  var val: f32;
  if params.mode == 1u {
    val = field[3u * n + k] / ZETA_SCALE * g;
  } else if params.mode == 2u {
    val = field[k] / H_RAW * g;
  } else if params.mode == 6u {
    val = 2.0 * tracer[k] / max(params.q_sat, 0.001) * g - 1.0;
  } else if params.mode == 7u {
    val = max(precip[k], 0.0) / (P_REF * max(params.q_sat, 0.001)) * g;
  } else if params.mode == 8u {
    val = accum[k] / (ACC_REF * max(params.q_sat, 0.001)) * g;
  } else {
    val = (field[k] - params.h_ref) / H_SCALE * g;
  }

  var col = colormap(clamp(val, -1.0, 1.0));
  if (on_grid) { col = mix(col, vec3f(1.0), 0.12); }
  return vec4f(col, 1.0);
}
