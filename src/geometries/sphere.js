import sphereDisplayWGSL from '../shaders/sphere-display.wgsl?raw';
import renderSphereWGSL from '../shaders/render-sphere.wgsl?raw';
import renderGlobeWGSL from '../shaders/render-globe.wgsl?raw';
import tracerSphereWGSL from '../shaders/tracer-sphere.wgsl?raw';
import { sphereGrid } from '../tracer-sl-cpu.js';
import { sphereRows, rowInfoF32 } from '../tracer-physics.js';
import { createSpectralSWE, SPHERE_EARTH } from '../schemes/spectral-swe.js';
import { createSweState } from '../swe-state.js';
import { makeSphereIC, makeCoriolis, TEST_CASES } from './sphere-ic.js';
import { MOISTURE_CONTROLS, MOISTURE_MODES } from './moisture.js';
import { gaussLegendre } from '../spectral/legendre-cpu.js';

// Resolution: change T / NLAT / NLON together (T85 = 85, 128, 256). Requirements:
// NLON power of two >= 3T+1, NLAT even >= (3T+1)/2.
const T    = 42;
const NLAT = 64;
const NLON = 128;
const DT   = 600; // model seconds per step (RK4 stable to ~1500 s at T42; see docs/SPEC-T7)

const DAY = 86400;
// Tracer source rates (k_evap, k_prec sliders) are per model hour on the sphere: k_prec*dt stays
// <= 5*600/3600 = 0.83 over the slider range, so the explicit precipitation sink stays monotone.
const TRACER_RATE_UNIT = 3600; // s
// Default display gain per test case (set by sim on geometry switch / case change). The bump's
// anomaly decays to a few tens of metres within ~2 days, invisible at the WS5-tuned gain 5.
const DEFAULT_GAIN = { bump: 25, ws2: 5, 'ws2-tilt': 5, ws5: 5 };

// Sphere geometry: single-layer shallow water on a rotating sphere, SI units, spectral solver.
// Same geometry interface as flat.js, plus the optional members used by sim.js / main.js:
//   dt                  model seconds per step (sim.simTime = step * dt)
//   supportsTracer      true: sim.js ticks the tracer after every scheme step (one tick(encoder, 1)
//                       per substep, see sim.js)
//   tracer              { wgsl, rateScale, radius, table, rowInfo } for src/tracer-state.js (semi-Lagrangian,
//                       tracer-sphere.wgsl; table = Gaussian row table with pole continuation)
//   defaultGain         display gain applied by sim on geometry switch / test-case change (per case)
//   hiddenControls      ids of UI controls main.js hides (whole label group) while active; may be a
//                       getter (here it depends on the test case)
//   sliders             { id: {min,max,step,value,name,hint,title,fmt,set(v)} } re-purposes existing
//                       sliders (H -> mean depth) and drives geometry-only ones (omega-slider);
//                       sim.setGeometryParam(id, v) calls set(v) then scheme.refreshCoriolis?.()
//   defaultGainFor(mode) / moistureUnit / presets   per-mode default gain, rate unit text, preset list (see flat.js)
//   latentHeating       { max, step, unit, digits } range of the latent-heating slider (lambda, T8d)
//   displayModes        [{value, text}] display options valid here (render-sphere.wgsl modes)
//   testCases/testCase/setTestCase(id)   IC selector (sim.setTestCase resets)
//   paramOverrides()    extra Params values written every tick (h_ref = area-mean h of the IC, m)
//   formatTime(t) / statusInfo()   UI text (time in model days)
//   aspect              canvas width/height of the map view (equirectangular map is 2:1)
//   views / defaultView [{ id, label, wgsl, aspect, smooth, camera }]: selectable renderers (T10). `wgsl` is
//                       the full shader (shared sphere-display.wgsl + view code; src/render.js adds Params),
//                       `aspect` the canvas shape, `smooth` the default for bilinear sampling, `camera` true
//                       if the view is driven by the orbit camera (pointer controls, auto-rotate). Geometries
//                       without `views` (flat) get no view control and use renderConfig only.
//
// metricBuf layout (same as flat: 4 f32 per row j, j = 0 southernmost Gaussian row):
//   (dx_eff, dy_eff, cosphi, f_row) = (a cos(phi_j) 2 pi / nlon, a pi / nlat (mean spacing; Gaussian
//   rows are only near-uniform), cos(phi_j), 2 Omega sin(phi_j)).
// Informational only: spectral-swe ignores it (f comes from block 5, since the rotated f of
// Williamson 2 with alpha != 0 is not a per-row quantity).
export function createSphereGeometry(device) {
  const { a, Omega } = SPHERE_EARTH;
  const { mu } = gaussLegendre(NLAT);
  const tracerGrid = sphereGrid(NLAT, NLON);
  const metric = new Float32Array(NLAT * 4);
  for (let j = 0; j < NLAT; j++) {
    const c = Math.sqrt(1 - mu[j] * mu[j]);
    metric.set([a * c * 2 * Math.PI / NLON, a * Math.PI / NLAT, c, 2 * Omega * mu[j]], 4 * j);
  }
  const metricBuf = device.createBuffer({
    label: 'metric', size: metric.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(metricBuf, 0, metric);

  let testCase = 'bump';
  let meanDepth = 0; // set by each IC upload
  let bumpDepth = 5960; // resting depth of the bump case (m); takes effect on reset
  let omegaScale = 1;   // rotation rate in units of Earth's; rewrites the f grid live
  let state = null;

  const geometry = {
    id: 'sphere',
    label: 'sphere (spectral)',
    nx: NLON, ny: NLAT, wrapY: false,
    dt: DT,
    aspect: 2,
    supportsTracer: true,
    tracer: { wgsl: tracerSphereWGSL, rateScale: 1 / TRACER_RATE_UNIT, radius: a, table: tracerGrid.rowTable, rowInfo: rowInfoF32(sphereRows(tracerGrid)) }, // Tproxy cos(2 phi), Gaussian weights
    get defaultGain() { return DEFAULT_GAIN[testCase] ?? 5; },
    // Per display mode: SWE views follow the test case, moisture views (6 q, 7 precip rate, 8 accumulated
    // precip) use the shared normalisation (gain 5 = full range, see render-sphere.wgsl).
    defaultGainFor(mode) { return mode >= 6 ? 5 : (DEFAULT_GAIN[testCase] ?? 5); },
    moistureUnit: 'per model hour', // k_evap / k_prec labels (rateScale 1/3600)
    // Latent-heating slider (T8d): lambda in metres of depth per unit q precipitated. WS5 30-day runs
    // (k_evap 0.01): NaN by day 30 at 4000 m (day 24 at 5000), 3000 m survives 30 days with the layer
    // nearly emptied (h_min 350 m); the slider max is half of 3000. Above ~1000 m the moist feedback keeps
    // growing beyond 30 days (1000 m: max|u| 58 -> 127 m/s from day 30 to 60), so watch long runs.
    latentHeating: { max: 1500, step: 50, unit: 'm per unit q', digits: 0 },
    presets: [], // none yet (WS5 with moisture is already lively); same schema as flat.js PRESETS
    metricBuf,
    schemes: {
      'spectral-swe': (d, ctx) => createSpectralSWE(d, { ...ctx, T, dt: DT }),
    },
    defaultScheme: 'spectral-swe',
    renderConfig: { wgsl: sphereDisplayWGSL + renderSphereWGSL },
    views: [
      { id: 'map',   label: 'map',   aspect: 2, smooth: false, camera: false, wgsl: sphereDisplayWGSL + renderSphereWGSL },
      { id: 'globe', label: 'globe', aspect: 1, smooth: true,  camera: true,  wgsl: sphereDisplayWGSL + renderGlobeWGSL },
    ],
    defaultView: 'globe',
    // Flat-model parameters that have no meaning here are hidden, not greyed out. The moisture
    // sliders apply (T8b: q_sat(T) evaporation / RH_crit precipitation as on flat, rates per model hour).
    // Possible later mappings: nu4 <-> spectral filter strength (K, p), scheme select once a
    // second sphere scheme exists. sigma and the depth slider only act on the bump IC.
    moistureControls: MOISTURE_CONTROLS, // additionally hidden while the moisture switch is off (sim.hiddenControls)
    moistureModes: MOISTURE_MODES,       // display modes unavailable while it is off
    get hiddenControls() {
      const hide = [
        'H2-slider', 'gp-slider', 'f-slider', 'beta-slider', 'Aeq-slider', 'tau-slider',
        'nu4-slider', 'layers-group', 'scheme-select',
      ];
      if (testCase !== 'bump') hide.push('sigma-slider', 'H-slider');
      return hide;
    },
    sliders: {
      'H-slider': {
        min: 500, max: 10000, step: 100,
        get value() { return bumpDepth; },
        name: 'mean depth', hint: '(m, resets run)',
        title: 'Resting depth of the height-bump case (metres). Changing it resets the run (like σ). WS2/WS5 define their own depths.',
        fmt: v => String(Math.round(v)),
        set(v) { bumpDepth = v; },
      },
      'omega-slider': {
        get value() { return omegaScale; },
        fmt: v => v.toFixed(2),
        // Rewrites the f grid (block 5 of the state buffer); the run continues.
        set(v) {
          omegaScale = v;
          if (!state) return;
          const f = makeCoriolis(testCase, { nlat: NLAT, nlon: NLON, omegaScale });
          device.queue.writeBuffer(state.bufs[0], 5 * NLAT * NLON * 4, f);
        },
      },
    },
    displayModes: [
      { value: '0', text: 'h anomaly (h − mean depth)' },
      { value: '1', text: 'vorticity ζ' },
      { value: '2', text: 'raw h' },
      { value: '6', text: 'tracer q (moisture)' },
      { value: '7', text: 'precipitation rate' },
      { value: '8', text: 'accumulated precipitation' },
    ],
    testCases: TEST_CASES,
    get testCase() { return testCase; },
    setTestCase(id) {
      if (!TEST_CASES.some(c => c.id === id)) throw new Error(`unknown sphere test case '${id}'`);
      testCase = id; // takes effect on the next uploadIC (sim.setTestCase resets)
    },
    paramOverrides() { return { h_ref: meanDepth }; },
    formatTime(t) { return (t / DAY).toFixed(2) + ' d'; },
    statusInfo() { return `T${T} ${testCase} Ω×${omegaScale.toFixed(2)} dt=${DT}s`; },
    createState() { return (state = createSweState(device, geometry, makeIC)); },
    destroy() { metricBuf.destroy(); },
  };

  function makeIC(sigma) {
    const ic = makeSphereIC(testCase, { nlat: NLAT, nlon: NLON, sigma, omegaScale, bumpDepth });
    meanDepth = ic.meanDepth;
    return ic.data;
  }

  return geometry;
}
