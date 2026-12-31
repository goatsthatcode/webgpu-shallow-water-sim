// Shared Params uniform struct. Single source of truth for the WGSL side; the JS
// side of the layout lives in src/params.js (SLOTS) and must match slot-for-slot.
// Prepended (string-concatenated) to every shader that binds the params buffer.
//
//   [0]  width u32     [1]  height u32   [2]  dx f32      [3]  dt f32
//   [4]  step u32      [5]  f f32        [6]  H f32 (H1)  [7]  nu4 f32
//   [8]  A_eq f32      [9]  tau f32      [10] beta f32    [11] gain f32 (render)
//   [12] mode u32 (render)  [13] H2 f32  [14] g_prime f32 [15] layerMode u32
//   [16] q_sat f32 (render)  [17] h_ref f32 (sphere render)  [18] lambda f32 (latent heating)
//   [19] palette u32 (render; 0 = default, see src/palettes.js)
struct Params {
  width:     u32,  // [0]
  height:    u32,  // [1]
  dx:        f32,  // [2]
  dt:        f32,  // [3]
  step:      u32,  // [4]
  f:         f32,  // [5]  base Coriolis
  H:         f32,  // [6]  upper layer mean depth H1
  nu4:       f32,  // [7]  hyperdiffusion coefficient (unused in LF)
  A_eq:      f32,  // [8]  thermal forcing amplitude
  tau:       f32,  // [9]  Newtonian relaxation timescale
  beta:      f32,  // [10] beta-plane parameter
  gain:      f32,  // [11] display gain (render)
  mode:      u32,  // [12] display mode (render)
  H2:        f32,  // [13] lower layer mean depth
  g_prime:   f32,  // [14] reduced gravity
  layerMode: u32,  // [15] 0=single-layer, 1=two-layer
  q_sat:     f32,  // [16] tracer saturation threshold (render normalisation)
  h_ref:     f32,  // [17] sphere render: reference depth in m (area-mean h of the IC); unused elsewhere
  lambda:    f32,  // [18] latent heating (T8d): dh1/dt += lambda (P - mean P) in LF/RK4; 0 = off
  palette:   u32,  // [19] render colour palette index (src/palettes.js); 0 = the original map
}

