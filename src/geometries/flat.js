import renderWGSL from '../shaders/render.wgsl?raw';
import tracerWGSL from '../shaders/tracer.wgsl?raw';
import { createLaxFriedrichs } from '../schemes/lax-friedrichs.js';
import { createRK4 }           from '../schemes/rk4.js';
import { createSweState }      from '../swe-state.js';
import { DT }                 from '../params.js';
import { flatRows, rowInfoF32 } from '../tracer-physics.js';

const NX = 256;
const NY = 256;

// Doubly-periodic flat torus, unit grid spacing.
//
// Geometry interface:
//   { id, label, nx, ny, wrapY, metricBuf, createState(), schemes, defaultScheme,
//     renderConfig, hiddenControls, destroy() }
// Optional members used by sim.js / main.js (see sphere.js for the full list): dt, supportsTracer,
// displayModes, testCases, paramOverrides(), formatTime(t), statusInfo(), aspect, defaultGain,
// tracer ({ wgsl, rateScale, radius?, table? }, see src/tracer-state.js).
// hiddenControls: optional array of UI element ids main.js hides (with their label group) while active.
// metricBuf: per-row storage buffer, 4 f32 per row = (dx_eff, dy_eff, cosphi, f_row).
// For flat these are (1, 1, 1, 0); the beta-plane f_eff stays in the shaders for now.
export function createFlatGeometry(device) {
  const metric = new Float32Array(NY * 4);
  for (let j = 0; j < NY; j++) {
    metric[4 * j + 0] = 1; // dx_eff
    metric[4 * j + 1] = 1; // dy_eff
    metric[4 * j + 2] = 1; // cosphi
    metric[4 * j + 3] = 0; // f_row
  }
  const metricBuf = device.createBuffer({
    label: 'metric', size: metric.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(metricBuf, 0, metric);

  const geometry = {
    id: 'flat',
    label: 'flat (torus)',
    hiddenControls: ['omega-slider'], // sphere-only rotation-rate slider
    nx: NX,
    ny: NY,
    wrapY: true,
    dt: DT,              // 0.4, non-dimensional; sim.simTime = step * dt
    supportsTracer: true,
    tracer: { wgsl: tracerWGSL, rateScale: 1, rowInfo: rowInfoF32(flatRows(NY)) }, // semi-Lagrangian, torus wrap; rates per unit time; Tproxy -cos(2 pi j/ny), unit weights
    defaultGain: 5,      // display gain set on switching to this geometry
    metricBuf,
    // Scheme registry for this geometry: name -> factory(device, ctx)
    schemes: {
      'lax-friedrichs': createLaxFriedrichs,
      'rk4':            createRK4,
    },
    defaultScheme: 'lax-friedrichs',
    renderConfig: { wgsl: renderWGSL },
    // Allocates the shared SWE state buffers and returns an IC uploader.
    createState() { return createSweState(device, geometry, makeIC); },
    destroy() { metricBuf.destroy(); },
  };

  function makeIC(sigma) {
    const nx = NX, ny = NY;
    const data = new Float32Array(nx * ny * 6);
    const cx = nx / 2, cy = ny / 2;
    const sx = sigma * nx, sy = sigma * ny;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const dx = (i - cx) / sx;
        const dy = (j - cy) / sy;
        // Gaussian perturbation in upper layer h1 only; h2, velocities = 0
        data[j * nx + i] = Math.exp(-(dx * dx + dy * dy));
      }
    }
    return data;
  }

  return geometry;
}
