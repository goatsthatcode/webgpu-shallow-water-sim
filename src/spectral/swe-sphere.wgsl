// Spherical shallow-water kernels (T7b): GPU port of the tendency / RK4 / filter of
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
