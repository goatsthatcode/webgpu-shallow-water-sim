import renderWGSL from '../shaders/render.wgsl?raw';
import tracerWGSL from '../shaders/tracer.wgsl?raw';
import { createLaxFriedrichs } from '../schemes/lax-friedrichs.js';
import { createRK4 }           from '../schemes/rk4.js';
import { createSweState }      from '../swe-state.js';
import { DT }                 from '../params.js';
import { flatRows, rowInfoF32 } from '../tracer-physics.js';
import { MOISTURE_CONTROLS, MOISTURE_MODES } from './moisture.js';

const DISPLAY_GAIN = { 6: 5, 7: 8, 8: 5 }; // 7: flat rain is weaker than the sphere's (max ~0.4 vs ~1.2 P_REF at k_evap 0.01), see render.wgsl

// Flat presets (see main.js applyPreset). 'default' restores exactly the page's initial state.
const PRESETS = [
  { id: 'default', label: 'default',
    values: { 'f-slider': 0, 'beta-slider': 0, 'Aeq-slider': 0.3, 'tau-slider': 300, 'H-slider': 0.25, 'H2-slider': 0.25,
              'gp-slider': 0.02, 'nu4-slider': 0.01, 'evap-slider': 0.01, 'prec-slider': 2, 'qsat-slider': 1,
              'sigma-slider': 0.1, 'speed-slider': 2, 'lambda-slider': 0 },
    scheme: 'lax-friedrichs', layers: 2, display: 0, moisture: true },
  // Plain shallow-water toy (T12): one layer, no moisture (no tracer / precipitation work at all, no latent
  // heating), RK4 (4th order: least numerical damping, so gravity-wave rings and the adjusted rotating flow
  // stay crisp; LF visibly smears them), weak rotation f = 0.02 (deformation radius sqrt(H)/f = 25 cells, a
  // clear geostrophically adjusted core inside the radiating wave rings), no beta, A_eq = 0 (no imposed
  // equatorial jet band: the only structure is the bump and its waves) with weak relaxation tau 1500, speed 4 steps/frame, display h anomaly (mode 0).
  { id: 'basic-swe', label: 'basic SWE (1 layer, no moisture)',
    values: { 'f-slider': 0.02, 'beta-slider': 0, 'Aeq-slider': 0, 'tau-slider': 1500, 'H-slider': 0.25,
              'nu4-slider': 0.01, 'sigma-slider': 0.1, 'speed-slider': 4, 'lambda-slider': 0 },
    scheme: 'rk4', layers: 1, display: 0, moisture: false },
  // The flat model is LINEAR (no self-advection), so its flow never stirs by itself: this preset starts from
  // a wide (sigma 0.2), geostrophically adjusted height bump (small H: deformation radius ~ 9 cells, bump
  // ~ 50) that stays put for a long time (tau 1500, f-plane + a little beta), so its rotating flow winds
  // the equatorial moisture band into filaments and spirals, while slow evaporation (k_evap 0.003) keeps the
  // band from re-equilibrating. Found by trial in headless Chrome (docs/SPEC-T8-tracers.md, T8c notes).
  { id: 'moisture-demo', label: 'moisture demo (jets + eddies)',
    values: { 'f-slider': 0.03, 'beta-slider': 0.002, 'Aeq-slider': 0.3, 'tau-slider': 1500, 'H-slider': 0.08, 'H2-slider': 0.08,
              'gp-slider': 0.02, 'nu4-slider': 0.01, 'evap-slider': 0.003, 'prec-slider': 2, 'qsat-slider': 1,
              'sigma-slider': 0.2, 'speed-slider': 10, 'lambda-slider': 0 },
    scheme: 'rk4', layers: 2, display: 6, moisture: true },
];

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
    moistureControls: MOISTURE_CONTROLS, // additionally hidden while the moisture switch is off (sim.hiddenControls)
    moistureModes: MOISTURE_MODES,       // display modes unavailable while it is off
    nx: NX,
    ny: NY,
    wrapY: true,
    dt: DT,              // 0.4, non-dimensional; sim.simTime = step * dt
    supportsTracer: true,
    tracer: { wgsl: tracerWGSL, rateScale: 1, rowInfo: rowInfoF32(flatRows(NY)) }, // semi-Lagrangian, torus wrap; rates per unit time; Tproxy -cos(2 pi j/ny), unit weights
    defaultGain: 5,      // display gain set on switching to this geometry
    // Default gain per display mode, applied by sim when the mode changes (setDisplayMode) and on
    // geometry switch. SWE views keep gain 5 (unchanged); moisture views (6 tracer q, 7 precip rate,
    // 8 accumulated precip) share the sphere's normalisation (render*.wgsl: gain 5 = full colour range
    // for q in 0..q_sat_eq, P_REF / ACC_REF) so the default is readable without touching gain.
    defaultGainFor(mode) { return DISPLAY_GAIN[mode] ?? 5; },
    moistureUnit: 'per time unit', // shown in the k_evap / k_prec labels (rateScale 1)
    // Latent-heating slider (T8d): lambda in h1 units per unit q precipitated. Moisture-demo runs (RK4,
    // 20000-40000 steps) stay bounded up to lambda ~0.2 (beyond it a moist runaway grows: 0.25 -> max|u|
    // 4x and still rising; no NaN even at 30, the flat model is linear); the slider max is half of that.
    latentHeating: { max: 0.1, step: 0.005, unit: 'h₁ per unit q', digits: 3 },
    // Presets: parameter sets applied by main.js (slider ids -> values, dispatched as slider input events,
    // so every listener runs), then scheme / layer count / display mode, then a reset. The first entry
    // is the page's initial state ('default' restores it); presets may be empty or absent.
    presets: PRESETS,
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
