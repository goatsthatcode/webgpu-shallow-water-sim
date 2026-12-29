// Passive moisture tracer, FLAT geometry (doubly periodic torus, dx = 1): semi-Lagrangian advection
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

// Bilinear interpolation of block `off` at (x, y) in grid units, periodic.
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
