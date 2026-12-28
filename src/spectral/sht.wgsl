// SHT glue kernels (see sht-cpu.js header for conventions). sht.js prepends:
//   const TRUNC: u32; const NLAT: u32; const NLON: u32;
// All bindings are distinct so each entry point can use 'auto' layouts.
// NBINS = NLON/2+1 FFT bins per row.

const NBINS: u32 = NLON / 2u + 1u;

// pack_fwd: FFT spectrum [row j][bin k] (interleaved) -> Fourier-latitude [m][j], m<=T, scaled 1/NLON.
// dispatch ceil(NLAT*(TRUNC+1)/64)
@group(0) @binding(0) var<storage, read> pf_src : array<f32>;
@group(0) @binding(1) var<storage, read_write> pf_dst : array<f32>;
@compute @workgroup_size(64)
fn pack_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= NLAT * (TRUNC + 1u)) { return; }
  let m = t / NLAT;
  let j = t % NLAT;
  let s = 2u * (j * NBINS + m);
  let inv = 1.0 / f32(NLON);
  pf_dst[2u * t] = pf_src[s] * inv;
  pf_dst[2u * t + 1u] = pf_src[s + 1u] * inv;
}

// pack_fwd_scaled: as pack_fwd, additionally scaled by a per-row factor ps_scale[j]
// (analysisDivCurl uses cos(phi_j)/a: FFT is linear per row, so FFT(u cos)/a = cos/a * FFT(u)).
@group(0) @binding(14) var<storage, read> ps_scale : array<f32>;
@compute @workgroup_size(64)
fn pack_fwd_scaled(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= NLAT * (TRUNC + 1u)) { return; }
  let m = t / NLAT;
  let j = t % NLAT;
  let s = 2u * (j * NBINS + m);
  let sc = ps_scale[j] / f32(NLON);
  pf_dst[2u * t] = pf_src[s] * sc;
  pf_dst[2u * t + 1u] = pf_src[s + 1u] * sc;
}

// unpack_inv: Fourier-latitude [m][j] -> FFT spectrum [row j][bin k], scaled by NLON, zero for k > T.
// dispatch ceil(NLAT*NBINS/64)
@group(0) @binding(2) var<storage, read> ui_src : array<f32>;
@group(0) @binding(3) var<storage, read_write> ui_dst : array<f32>;
@compute @workgroup_size(64)
fn unpack_inv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= NLAT * NBINS) { return; }
  let j = t / NBINS;
  let k = t % NBINS;
  var re = 0.0;
  var im = 0.0;
  if (k <= TRUNC) {
    let s = 2u * (k * NLAT + j);
    re = ui_src[s] * f32(NLON);
    im = ui_src[s + 1u] * f32(NLON);
  }
  ui_dst[2u * t] = re;
  ui_dst[2u * t + 1u] = im;
}

// uv_combine: Fourier-latitude arrays chiP, psiP, psiH, chiH -> u, v (also Fourier-latitude), with
//   u = s_j (i m chiP - psiH),  v = s_j (i m psiP + chiH),  s_j = 1/(a cos(phi_j))  (invcos buffer)
// dispatch ceil(NLAT*(TRUNC+1)/64)
@group(0) @binding(4) var<storage, read> uv_chiP : array<f32>;
@group(0) @binding(5) var<storage, read> uv_psiP : array<f32>;
@group(0) @binding(6) var<storage, read> uv_psiH : array<f32>;
@group(0) @binding(7) var<storage, read> uv_chiH : array<f32>;
@group(0) @binding(8) var<storage, read_write> uv_U : array<f32>;
@group(0) @binding(9) var<storage, read_write> uv_V : array<f32>;
@group(0) @binding(10) var<storage, read> uv_invcos : array<f32>;
@compute @workgroup_size(64)
fn uv_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t >= NLAT * (TRUNC + 1u)) { return; }
  let m = f32(t / NLAT);
  let s = uv_invcos[t % NLAT];
  let o = 2u * t;
  uv_U[o] = s * (-m * uv_chiP[o + 1u] - uv_psiH[o]);
  uv_U[o + 1u] = s * (m * uv_chiP[o] - uv_psiH[o + 1u]);
  uv_V[o] = s * (-m * uv_psiP[o + 1u] + uv_chiH[o]);
  uv_V[o + 1u] = s * (m * uv_psiP[o] + uv_chiH[o + 1u]);
}

// Spectral scaling by a real per-coefficient table (Laplacian / inverse Laplacian).
// dispatch ceil(ntri/64)
@group(0) @binding(11) var<storage, read> sc_tab : array<f32>;
@group(0) @binding(12) var<storage, read> sc_src : array<f32>;
@group(0) @binding(13) var<storage, read_write> sc_dst : array<f32>;
@group(0) @binding(15) var<storage, read_write> sc_io : array<f32>;
@compute @workgroup_size(64)
fn scale(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&sc_tab)) { return; }
  sc_dst[2u * i] = sc_src[2u * i] * sc_tab[i];
  sc_dst[2u * i + 1u] = sc_src[2u * i + 1u] * sc_tab[i];
}
@compute @workgroup_size(64)
fn scale_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&sc_tab)) { return; }
  sc_io[2u * i] = sc_io[2u * i] * sc_tab[i];
  sc_io[2u * i + 1u] = sc_io[2u * i + 1u] * sc_tab[i];
}
