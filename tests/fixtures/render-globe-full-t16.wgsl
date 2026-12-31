// Shared display code for the sphere geometry's views (T10): concatenated (after params.wgsl) in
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
// Ray-cast globe for the sphere geometry (T10): one fullscreen pass, no geometry. Shared code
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
