// Radiative relaxation + drag with a MOVING point sun (T13b; docs/SPEC-T13-forcing.md). Same split step as
// swe-forcing.wgsl (exact exponentials, k = 1 - e^{-dt/tau}), but the equilibrium spectrum is rotated to the sun's
// current longitude first:   Phi_eq'(l, m) = c_l^m e^{-i m lonS},  c = the lonS = 0 spectrum (forcing buffer).
// (cos(m lonS), sin(m lonS)) for m = 0..T come from a per-step table computed in float64 on the CPU from the
// ABSOLUTE model time (forcing.js sunLon / rotationTable), so the phase has no accumulated drift and no f32 argument
// reduction error. The table slot of the step is selected with a DYNAMIC OFFSET on binding 2 (spectral-swe.js keeps a
// ring of slots, one per recorded step, so every step of a multi-step tick sees its own sun position).
// A separate module + pipeline from swe-forcing.wgsl: the static forcing kernel and everything else are untouched.
// spectral-swe.js prepends:  const TRUNC: u32;  const NLAT: u32;
//
// Buffers: state [zeta | delta | phi'] (3*SF f32), forc [c spectral (SF) | kr, kd, 0, 0],
//          rot (dynamic offset) [cos(m lonS), sin(m lonS)] x (T+1), consts = swe-sphere.wgsl constants buffer
//          (4 f32 per latitude, then per coefficient (lap, 1/lap, filter, m)) only for m.

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> fc_state : array<f32>;
@group(0) @binding(1) var<storage, read> fc_forc : array<f32>;
@group(0) @binding(2) var<storage, read> fc_rot : array<f32>;
@group(0) @binding(3) var<storage, read> fc_consts : array<f32>;

@compute @workgroup_size(64)
fn apply_forcing_diurnal(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  let m = u32(fc_consts[4u * (NLAT + gid.x) + 3u]);
  let cs = vec2<f32>(fc_rot[2u * m], fc_rot[2u * m + 1u]);
  let kr = fc_forc[SF];
  let kd = fc_forc[SF + 1u];
  let z = vec2<f32>(fc_state[i], fc_state[i + 1u]);
  let d = vec2<f32>(fc_state[SF + i], fc_state[SF + i + 1u]);
  let p = vec2<f32>(fc_state[2u * SF + i], fc_state[2u * SF + i + 1u]);
  let c0 = vec2<f32>(fc_forc[i], fc_forc[i + 1u]);
  let eq = vec2<f32>(c0.x * cs.x + c0.y * cs.y, c0.y * cs.x - c0.x * cs.y);
  let zo = z - kd * z;
  let dout = d - kd * d;
  let po = p - kr * (p - eq);
  fc_state[i] = zo.x;                 fc_state[i + 1u] = zo.y;
  fc_state[SF + i] = dout.x;          fc_state[SF + i + 1u] = dout.y;
  fc_state[2u * SF + i] = po.x;       fc_state[2u * SF + i + 1u] = po.y;
}
