// Instantaneous height perturbation of the spectral sphere scheme (T20 click-to-perturb; docs/SPEC-T20-perturb.md).
// Separate shader module, compiled by spectral-swe.js on the first addPhiSpec() call, so runs that never click
// are untouched (no pipeline, no buffer, no change to any step list).
// spectral-swe.js prepends:  const TRUNC: u32;
//
//   Phi'  <-  Phi' + dPhi'        (spectral, triangular interleaved layout of swe-sphere.wgsl; dPhi' = g dh')
// The (0,0) coefficient is skipped (it is 0 in the uploaded spectrum already): Phi'_00, i.e. the mass, stays exactly 0.
// zeta and delta are not touched: the perturbation is pure height, geostrophically unbalanced.
//
// Buffers: state [zeta | delta | phi'] (3*SF f32), pert [dPhi' spectral (SF)].  dispatch ceil(NTRI/64).

const NTRI: u32 = (TRUNC + 1u) * (TRUNC + 2u) / 2u;
const SF: u32 = 2u * NTRI;

@group(0) @binding(0) var<storage, read_write> pt_state : array<f32>;
@group(0) @binding(1) var<storage, read> pt_pert : array<f32>;

@compute @workgroup_size(64)
fn add_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x == 0u || gid.x >= NTRI) { return; }
  let i = 2u * gid.x;
  pt_state[2u * SF + i] = pt_state[2u * SF + i] + pt_pert[i];
  pt_state[2u * SF + i + 1u] = pt_state[2u * SF + i + 1u] + pt_pert[i + 1u];
}
