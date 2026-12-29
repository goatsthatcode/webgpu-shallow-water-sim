// Tracer post-advection passes, BOTH geometries (docs/SPEC-T8-tracers.md, T8b). Float64 reference:
// finishStep() / moistureSources() in src/tracer-physics.js. The advection kernels (tracer.wgsl,
// tracer-sphere.wgsl) write the advected field q* into q_post; then
//   cs_reduce (one workgroup)  area-weighted totals of the pre-advection field (q_pre) and of q*:
//                              diag = [pre, post, scale, 0], scale = pre / post if the mass fixer is on
//                              (tparams.fixer != 0 and post > 0), else 1. Weights: rowinfo[j].x (flat 1,
//                              sphere Gaussian weight), so the sphere total is the area integral.
//   cs_apply (per cell)        q = scale * q*   (multiplicative: keeps q >= 0, no new extrema other than
//                              the scaling itself), then evaporation toward q_sat and precipitation above
//                              RH_crit * q_sat in the limited form of src/tracer-physics.js. Writes the
//                              precipitation rate (q per slider time unit: dP / (dt rate_scale)) to `precip`.
// `accum` (T8c) adds dP every tick: accumulated precipitation in q units, for the display only.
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
    diag[3] = 0.0;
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
