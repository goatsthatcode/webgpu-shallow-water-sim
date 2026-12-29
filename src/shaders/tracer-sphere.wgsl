// Passive moisture tracer, SPHERE geometry (Gaussian lat-lon grid, SI units): semi-Lagrangian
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
