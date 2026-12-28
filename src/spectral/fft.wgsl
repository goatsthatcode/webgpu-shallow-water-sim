// Batched real FFT, one workgroup per row. Shared-memory radix-2 Cooley-Tukey (DIT).
// Pipeline-overridable constants: N (row length, pow2, 64..512), LOGN.
// Bindings: 0 = input (read), 1 = output (read_write), 2 = twiddles (read).
//   twiddle[j] = (cos(2*pi*j/N), sin(2*pi*j/N)) for j in 0..N/2-1  (sign applied in shader)
// Layouts: see fft.js header.

override N: u32 = 256u;
override LOGN: u32 = 8u;
override WG: u32 = 256u; // threads per row (createFFT option wg; same arithmetic for any WG)
const MAXN: u32 = 512u;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> tw: array<vec2<f32>>;

var<workgroup> xr: array<f32, MAXN>;
var<workgroup> xi: array<f32, MAXN>;

// In-place FFT on shared arrays; input must already be in bit-reversed order.
// sgn = -1 forward, +1 inverse (unnormalized).
fn butterflies(tid: u32, sgn: f32) {
  workgroupBarrier();
  for (var s: u32 = 1u; s <= LOGN; s++) {
    let len = 1u << s;
    let half = len >> 1u;
    let stride = N / len;
    for (var b: u32 = tid; b < N / 2u; b += WG) {
      let j = b & (half - 1u);
      let i0 = ((b / half) * len) + j;
      let i1 = i0 + half;
      let t = tw[j * stride];
      let wr = t.x;
      let wi = sgn * t.y;
      let tr = xr[i1] * wr - xi[i1] * wi;
      let ti = xr[i1] * wi + xi[i1] * wr;
      let ar = xr[i0];
      let ai = xi[i0];
      xr[i1] = ar - tr; xi[i1] = ai - ti;
      xr[i0] = ar + tr; xi[i0] = ai + ti;
    }
    workgroupBarrier();
  }
}

fn brev(i: u32) -> u32 {
  return reverseBits(i) >> (32u - LOGN);
}

// forward: src = real [batch*N], dst = interleaved complex [batch*(N/2+1)*2]
@compute @workgroup_size(WG)
fn forward_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let row = wid.x;
  for (var i: u32 = tid; i < N; i += WG) {
    xr[brev(i)] = src[row * N + i];
    xi[brev(i)] = 0.0;
  }
  butterflies(tid, -1.0);
  let M = N / 2u + 1u;
  for (var k: u32 = tid; k < M; k += WG) {
    dst[(row * M + k) * 2u] = xr[k];
    dst[(row * M + k) * 2u + 1u] = xi[k];
  }
}

// inverse: src = interleaved complex [batch*(N/2+1)*2], dst = real [batch*N], scaled by 1/N
@compute @workgroup_size(WG)
fn inverse_main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let row = wid.x;
  let M = N / 2u + 1u;
  // Rebuild full Hermitian spectrum: X[N-k] = conj(X[k]); Im of bins 0, N/2 ignored.
  for (var k: u32 = tid; k < M; k += WG) {
    let re = src[(row * M + k) * 2u];
    var im = src[(row * M + k) * 2u + 1u];
    if (k == 0u || k == N / 2u) { im = 0.0; }
    xr[brev(k)] = re;
    xi[brev(k)] = im;
    if (k > 0u && k < N / 2u) {
      xr[brev(N - k)] = re;
      xi[brev(N - k)] = -im;
    }
  }
  butterflies(tid, 1.0);
  let inv = 1.0 / f32(N);
  for (var i: u32 = tid; i < N; i += WG) {
    dst[row * N + i] = xr[i] * inv;
  }
}
