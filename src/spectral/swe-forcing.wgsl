// Radiative relaxation + linear drag for the spectral sphere scheme (T13a; docs/SPEC-T13-forcing.md,
// float64 reference: swe-sphere-cpu.js applyForcing). Separate shader module, compiled by spectral-swe.js
// only when forcing is first enabled, so the unforced pipelines are untouched (bit-exact when off).
// spectral-swe.js prepends:  const TRUNC: u32;
//
// Operator split, recorded once per RK4 step after the last stage (which already applied the
// hyperdiffusion filter to s_n in place) and before the synthesis of s_{n+1}, exact exponentials:
//   Phi'        <- Phi' - (Phi' - Phi_eq') * kr,   kr = 1 - exp(-dt/tau_rad)
//   zeta, delta <- (zeta, delta) - kd * (zeta, delta),   kd = 1 - exp(-dt/tau_drag)
// (k = 1 - e^{-dt/tau} is computed with expm1 in float64 on the CPU: storing k rather than e^{-dt/tau} in
// f32 keeps the decay RATE accurate to f32 precision even for tau >> dt; k = 0 leaves the field exactly.)
// Phi_eq'_00 = 0 (and Phi'_00 = 0), so the (0,0) coefficient stays exactly 0 (mass conserved).
//
// Buffers: state [zeta | delta | phi'] (3*SF f32, triangular interleaved layout of swe-sphere.wgsl),
//          forcing [Phi_eq' spectral (SF) | kr, kd, 0, 0].
// dispatch ceil(NTRI/64), one thread per triangular coefficient.

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> fc_state : array<f32>;
@group(0) @binding(1) var<storage, read> fc_forc : array<f32>;

@compute @workgroup_size(64)
fn apply_forcing(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  let kr = fc_forc[SF];
  let kd = fc_forc[SF + 1u];
  let z = vec2<f32>(fc_state[i], fc_state[i + 1u]);
  let d = vec2<f32>(fc_state[SF + i], fc_state[SF + i + 1u]);
  let p = vec2<f32>(fc_state[2u * SF + i], fc_state[2u * SF + i + 1u]);
  let eq = vec2<f32>(fc_forc[i], fc_forc[i + 1u]);
  let zo = z - kd * z;
  let dout = d - kd * d;
  let po = p - kr * (p - eq);
  fc_state[i] = zo.x;                 fc_state[i + 1u] = zo.y;
  fc_state[SF + i] = dout.x;          fc_state[SF + i + 1u] = dout.y;
  fc_state[2u * SF + i] = po.x;       fc_state[2u * SF + i + 1u] = po.y;
}
