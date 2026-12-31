// Params uniform buffer: single JS definition of the slot layout.
// Must match src/shaders/params.wgsl slot-for-slot.
import paramsWGSL from './shaders/params.wgsl?raw';

export const DT           = 0.4;
export const PARAMS_SLOTS = 20;
export const PARAMS_BYTES = PARAMS_SLOTS * 4;

// name -> [slot index, type]
export const SLOTS = {
  width:     [0,  'u32'],
  height:    [1,  'u32'],
  dx:        [2,  'f32'],
  dt:        [3,  'f32'],
  step:      [4,  'u32'],
  f:         [5,  'f32'],
  H:         [6,  'f32'],
  nu4:       [7,  'f32'],
  A_eq:      [8,  'f32'],
  tau:       [9,  'f32'],
  beta:      [10, 'f32'],
  gain:      [11, 'f32'],
  mode:      [12, 'u32'],
  H2:        [13, 'f32'],
  g_prime:   [14, 'f32'],
  layerMode: [15, 'u32'],
  q_sat:     [16, 'f32'],
  h_ref:     [17, 'f32'], // sphere render only: reference depth (m); 0 and unused for flat
  lambda:    [18, 'f32'], // latent heating (T8d): h1 added per unit q precipitated (flat LF/RK4); default 0
  palette:   [19, 'u32'], // render colour palette (T16, src/palettes.js); 0 = default
};

// Prepend the shared Params struct to a shader's source.
export const withParams = src => paramsWGSL + src;

// Creates the GPU params buffer plus a CPU-side writer.
//   p.set({ f: 0.1, mode: 2, ... })  stages values
//   p.upload()                        writes the staged block to the GPU
export function createParams(device, nx, ny, dt = DT) {
  const buf = device.createBuffer({
    label: 'params', size: PARAMS_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const scratch = new ArrayBuffer(PARAMS_BYTES);
  const u32 = new Uint32Array(scratch);
  const f32 = new Float32Array(scratch);

  function set(values) {
    for (const [name, v] of Object.entries(values)) {
      const [slot, type] = SLOTS[name];
      (type === 'u32' ? u32 : f32)[slot] = v;
    }
  }
  set({ width: nx, height: ny, dx: 1.0, dt });

  return {
    buf, set,
    upload() { device.queue.writeBuffer(buf, 0, scratch); },
    destroy() { buf.destroy(); },
  };
}
