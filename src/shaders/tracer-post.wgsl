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
//   cs_pmean_part + cs_pmean_final (after cs_apply, T8d; dispatched only while a scheme reads it, i.e. flat
//                              with lambda != 0, see tracer-state.js setMeanNeeded)  area-weighted global mean of the new precipitation
//                              rate into diag[3]: sum(w P) / sum(w) over all cells (flat: plain mean). Read
//                              by the flat SWE schemes (LF compute.wgsl, RK4 rhs.wgsl) for the latent-heating
//                              source lambda (P - mean P) on the NEXT step (P lagged one tracer step). The
//                              sphere scheme does not use it (it drops the l = 0 coefficient instead).
// diag = [pre, post, scale, mean P]; cs_reduce leaves diag[3] alone (it holds the previous tick's mean P
// until cs_pmean_final of a later tick rewrites it).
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
