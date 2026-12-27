// Legendre transform kernels (see legendre-cpu.js header for conventions and
// layouts). legendre.js prepends:  const TRUNC: u32; const NLAT: u32;
//
// Bindings (group 0):
//   0: table  (array<f32>)  Pbar (or H) table, block for m at NLAT*specOffset(m),
//                           element (j,k) at j*(TRUNC-m+1)+k
//   1: wts    (array<f32>)  Gauss weights (sum 1), length NLAT
//   2: src    (array<f32>)  input  (interleaved re,im)
//   3: dst    (array<f32>)  output (interleaved re,im)
//
// inverse: dispatch (ceil(NLAT/64), TRUNC+1): thread (j,m) -> dst[m*NLAT+j]
// forward: dispatch (ceil((TRUNC+1)/64), TRUNC+1): thread (k,m) -> dst[off(m)+k]

@group(0) @binding(0) var<storage, read> table : array<f32>;
@group(0) @binding(1) var<storage, read> wts   : array<f32>;
@group(0) @binding(2) var<storage, read> src   : array<f32>;
@group(0) @binding(3) var<storage, read_write> dst : array<f32>;

fn spec_offset(m: u32) -> u32 {
  // m(T+1) - m(m-1)/2 ; m*(m-1) is even so the division is exact (m=0 wraps to 0)
  return m * (TRUNC + 1u) - (m * (m - 1u)) / 2u;
}

@compute @workgroup_size(64)
fn inverse(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  let m = gid.y;
  if (j >= NLAT || m > TRUNC) { return; }
  let nl = TRUNC - m + 1u;
  let off = spec_offset(m);
  let base = NLAT * off + j * nl;
  var re = 0.0;
  var im = 0.0;
  for (var k = 0u; k < nl; k++) {
    let p = table[base + k];
    re += p * src[2u * (off + k)];
    im += p * src[2u * (off + k) + 1u];
  }
  let o = 2u * (m * NLAT + j);
  dst[o] = re;
  dst[o + 1u] = im;
}

@compute @workgroup_size(64)
fn forward(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  let m = gid.y;
  if (m > TRUNC) { return; }
  let nl = TRUNC - m + 1u;
  if (k >= nl) { return; }
  let off = spec_offset(m);
  let base = NLAT * off + k;
  var re = 0.0;
  var im = 0.0;
  for (var j = 0u; j < NLAT; j++) {
    let p = wts[j] * table[base + j * nl];
    let i = 2u * (m * NLAT + j);
    re += p * src[i];
    im += p * src[i + 1u];
  }
  dst[2u * (off + k)] = re;
  dst[2u * (off + k) + 1u] = im;
}
