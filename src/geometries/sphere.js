import sphereDisplayWGSL from '../shaders/sphere-display.wgsl?raw';
import renderSphereWGSL from '../shaders/render-sphere.wgsl?raw';
import renderGlobeWGSL from '../shaders/render-globe.wgsl?raw';
import tracerSphereWGSL from '../shaders/tracer-sphere.wgsl?raw';
import { sphereGrid } from '../tracer-sl-cpu.js';
import { sphereRows, rowInfoF32 } from '../tracer-physics.js';
import { createSpectralSWE, SPHERE_EARTH } from '../schemes/spectral-swe.js';
import { createSweState } from '../swe-state.js';
import { makeSphereIC, makeCoriolis, TEST_CASES, CASE_DEPTH } from './sphere-ic.js';
import { MOISTURE_CONTROLS, MOISTURE_MODES } from './moisture.js';
import { FORCING_DEFAULTS } from '../spectral/forcing.js';
import { FORCING_CONTROLS } from './forcing-controls.js';
import { gaussLegendre } from '../spectral/legendre-cpu.js';

// Spectral resolutions (T18), selectable at run time (sim.setResolution, UI 'resolution' select). Requirements
// (validateSHT / createFFT): NLON a power of two >= 3T+1 (64..512), NLAT even >= (3T+1)/2. T63: 3T+1 = 190, so
// NLON = 256 and NLAT = 96; T85: 256 x 128. dt (model s per step) from measured RK4 stability limits (largest
// stable dt over WS5, Galewsky (+ two-jet variant), RH4, Kelvin, a 10 km-deep bump and a forced solstice run with
// 52 m/s jets; docs/SPEC-T7-sphere-swe.md 'T18 results'): Galewsky binds at 1225 / 812 / 587 s, so 600 / 400 / 300 s
// keep a ~2x margin at every T (dt ~ 1/T). The hyperdiffusion filter (spectral-swe.js) is defined per unit TIME at
// the truncation wavenumber (e-folding 3 h at l = T for every T and dt), so it needs no per-resolution scaling.
// T42 is the default and its path is unchanged (bit-identical to the single-resolution build).
export const RESOLUTIONS = [
  { id: 'T42', T: 42, nlat: 64,  nlon: 128, dt: 600, label: 'T42 (64×128)' },
  { id: 'T63', T: 63, nlat: 96,  nlon: 256, dt: 400, label: 'T63 (96×256)' },
  { id: 'T85', T: 85, nlat: 128, nlon: 256, dt: 300, label: 'T85 (128×256)' },
];
export const DEFAULT_RESOLUTION = 'T42';
// Speed slider meaning on the sphere: 'T42 steps per frame', i.e. speed x 600 s of model time per frame at every
// resolution (main.js runs speed x speedScale steps per frame, speedScale = SPEED_REF_DT / dt, carrying fractions).
export const SPEED_REF_DT = 600;

// GPU memory needs of one resolution (bytes), from the buffer formulas of spectral-swe.js, tracer-state.js and
// swe-state.js: the largest single buffer (it must fit maxStorageBufferBindingSize and maxBufferSize) and the total
// of the per-geometry buffers. Also the largest workgroup count per dimension (FFT: 5 nlat rows).
export function sphereResourceNeeds({ T, nlat, nlon }) {
  const ntri = (T + 1) * (T + 2) / 2, SF = 2 * ntri, NG = nlat * nlon, FSPEC = nlat * (nlon / 2 + 1) * 2;
  const SLOT = Math.ceil(3 * SF / 64) * 64;
  const floats = {
    'legendre table (P, H)': 2 * ntri * nlat, 'consts': 4 * (nlat + ntri), 'work': 3 * SLOT + 4 * 7 * SF,
    'state x2 (6 NG)': 2 * 6 * NG, 'gridG (4 NG)': 4 * NG, 'gridP (5 NG)': 5 * NG, 'specIn (4 FSPEC)': 4 * FSPEC,
    'specOut (5 FSPEC)': 5 * FSPEC, 'phisGrid, fgrid': 2 * NG, 'spectral state + case': 5 * SF,
    'tracer x2, precip, accum': 4 * NG,
  };
  const single = { 'legendre table (P, H)': 2 * ntri * nlat, 'state (6 NG)': 6 * NG, 'specOut (5 FSPEC)': 5 * FSPEC,
    'gridP (5 NG)': 5 * NG, 'work': 3 * SLOT + 4 * 7 * SF };
  let largest = 0, largestName = '';
  for (const [k, v] of Object.entries(single)) if (4 * v > largest) { largest = 4 * v; largestName = k; }
  const total = 4 * Object.values(floats).reduce((x, y) => x + y, 0);
  return { largestBuffer: largest, largestName, totalBytes: total, maxWorkgroups: Math.max(5 * nlat, T + 1, Math.ceil(NG / 256)),
    workgroupSize: Math.min(256, Math.max(64, nlon / 2)) };
}
// Whether `limits` (GPUSupportedLimits, or the WebGPU defaults) can run a resolution; reason text if not.
export function resolutionFits(res, limits) {
  if (!limits) return { ok: true };
  const n = sphereResourceNeeds(res);
  const maxBuf = Math.min(limits.maxStorageBufferBindingSize ?? Infinity, limits.maxBufferSize ?? Infinity);
  if (n.largestBuffer > maxBuf) return { ok: false, reason: `needs a ${(n.largestBuffer / 2 ** 20).toFixed(1)} MiB buffer (limit ${(maxBuf / 2 ** 20).toFixed(0)} MiB)` };
  if (n.maxWorkgroups > (limits.maxComputeWorkgroupsPerDimension ?? Infinity)) return { ok: false, reason: `needs ${n.maxWorkgroups} workgroups per dimension` };
  if (n.workgroupSize > (limits.maxComputeInvocationsPerWorkgroup ?? Infinity) || n.workgroupSize > (limits.maxComputeWorkgroupSizeX ?? Infinity)) return { ok: false, reason: `needs workgroup size ${n.workgroupSize}` };
  return { ok: true };
}

const DAY = 86400;
// Tracer source rates (k_evap, k_prec sliders) are per model hour on the sphere: k_prec*dt stays
// <= 5*600/3600 = 0.83 over the slider range, so the explicit precipitation sink stays monotone.
const TRACER_RATE_UNIT = 3600; // s
// Default display gain per test case (set by sim on geometry switch / case change / display change):
// a number (all SWE modes) or { mode: gain, default } per display mode. The bump's anomaly decays to a
// few tens of metres within ~2 days, invisible at the WS5-tuned gain 5. Colour saturation at gain G:
// h anomaly 700 m x 5/G, vorticity 3e-5 /s x 5/G (sphere-display.wgsl). Tuned from screenshots (T11a).
const DEFAULT_GAIN = {
  bump: 25, manual: 25, ws2: 5, 'ws2-tilt': 5, ws5: 5,
  rh4: { 0: 5, 1: 2, default: 5 },             // h anomaly -810..+540 m, |zeta| <= ~1e-4
  kelvin: { 0: 150, 1: 40, default: 150 },     // 500 m depth: 50 m bump, ~20-26 m Kelvin crest (saturates at 23 m)
  galewsky: { 0: 5, 1: 2, default: 5 },        // jet h drop ~1100 m, |zeta| <= 1.1e-4
  'galewsky-sym': { 0: 5, 1: 2, default: 5 },
  rest: { 0: 5, 1: 8, default: 5 },            // forced spin-up (T13c): h anomaly +-1000 m, jets 10-50 m/s (modes 9, 10: 40 m/s at gain 5)
};
const gainOf = (tc, mode) => { const v = DEFAULT_GAIN[tc] ?? 5; return typeof v === 'number' ? v : (v[mode] ?? v.default); };

// Sphere presets (T11a), applied by main.js applyPreset: same schema as flat.js PRESETS plus
//   description  one line "what to look for" shown under the preset menu
//   testCase     sphere test case (set first; resets)        omega  rotation slider (x Earth)
//   depth        H slider = resting depth of bump / kelvin   sigma  bump width slider
//   view         'map' | 'globe'      camera { lon, lat, distance } globe camera (deg, distance from centre in radii)
//   gain         explicit display gain (else defaultGainFor(display))
//   terrain      true/false: terrain overlay on/off (default: on iff the case has topography)
//   forcing      radiative forcing settings { enabled, mode, declination (deg), subsolarLon (deg), DeltaH (m), tauRad,
//                tauDrag (days; Infinity = off), couple, diurnal (bool), dayLength (hours) } applied after the depth (T13c, T13b);
//                presets without it switch forcing off; a forcing preset without `diurnal` has a static sun
//   restoreDefaults  call geometry.restoreDefaults() first (per-case depths back to CASE_DEPTH)
// Numbers behind the choices: tests/sphere-demos.test.mjs (T11a report).
const SPEED = 'speed-slider';
const PRESETS = [
  { id: 'default', label: 'default',
    description: 'Page start state: height bump at 30N on a resting rotating sphere, moisture on.',
    restoreDefaults: true, testCase: 'bump', omega: 1, depth: 5960, sigma: 0.1,
    values: { [SPEED]: 2, 'evap-slider': 0.01, 'prec-slider': 2, 'qsat-slider': 1, 'lambda-slider': 0 },
    display: 0, moisture: true, view: 'globe', camera: { lon: 0, lat: 20, distance: 3.2 } },
  { id: 'rossby-wave', label: 'Rossby wave (Rossby-Haurwitz R=4)',
    description: 'Four highs and four lows drift WEST at ~22 deg/day (theory 24 for a rigid lid; the free surface slows it ~7%): a full lap in ~16 days. The pattern itself is a steady wave, not advected by the wind.',
    testCase: 'rh4', omega: 1, values: { [SPEED]: 4 }, display: 0, moisture: false,
    view: 'globe', camera: { lon: 180, lat: 50, distance: 3.2 } },
  { id: 'kelvin-wave', label: 'Kelvin wave (equator, 500 m)',
    description: 'Map view of the equator. A 50 m equatorial bump splits: a ~20 m Kelvin crest runs EAST along the equator at about sqrt(gH) = 70 m/s (+6%; one lap in ~6.3 days, it wraps the map edge), slower Rossby waves (two off-equator lobes) drift west at ~1/3 of that. Switch the view to globe to see it face-on.',
    testCase: 'kelvin', omega: 1, depth: 500, values: { [SPEED]: 2 }, display: 0, gain: 150, moisture: false,
    view: 'map', camera: { lon: 180, lat: 0, distance: 3.2 } },
  { id: 'adjustment-small', label: 'adjustment: small bump (radiates away)',
    description: 'Bump much smaller than the deformation radius (r0 640 km vs L_R 3300 km): it collapses into gravity waves and almost nothing (~1%) stays. Compare with "adjustment: large bump".',
    testCase: 'bump', omega: 1, depth: 5960, sigma: 0.05, values: { [SPEED]: 1 }, display: 0, gain: 25, moisture: false,
    view: 'globe', camera: { lon: 180, lat: 30, distance: 3.2 } },
  { id: 'adjustment-large', label: 'adjustment: large bump (stays, geostrophic)',
    description: 'Bump much larger than the deformation radius (r0 2550 km vs L_R 960 km at 500 m depth): a weak ring of gravity waves leaves, ~55% of the bump stays as a balanced anticyclone that slowly drifts west. Set Omega to 0 to see it all radiate away.',
    testCase: 'bump', omega: 1, depth: 500, sigma: 0.2, values: { [SPEED]: 2 }, display: 0, gain: 15, moisture: false,
    view: 'globe', camera: { lon: 160, lat: 30, distance: 3.2 } },
  { id: 'jet-instability', label: 'jet instability (Galewsky)',
    description: 'An 80 m/s jet at 45N with a small bump on it: the wave grows and rolls up into a chain of vortices by day 4-6 (vorticity). T42 resolves the roll-up only coarsely.',
    testCase: 'galewsky', omega: 1, values: { [SPEED]: 4 }, display: 1, moisture: false,
    view: 'globe', camera: { lon: 90, lat: 55, distance: 3.0 } },
  { id: 'jets-both', label: 'jet instability, both hemispheres',
    description: 'The Galewsky jet mirrored into the south: two jets roll up as mirror images (vorticity has opposite sign in the south).',
    testCase: 'galewsky-sym', omega: 1, values: { [SPEED]: 4 }, display: 1, moisture: false,
    view: 'globe', camera: { lon: 90, lat: 0, distance: 3.2 } },
  { id: 'mountain', label: 'flow over a mountain (WS5)',
    terrain: true, // overlay the mountain
    description: 'A 20 m/s westerly hits a 2 km mountain at 30N, 90W (vorticity): an anticyclone (dark) sits over the mountain and a Rossby wave train spreads downstream (east) and around the globe.',
    testCase: 'ws5', omega: 1, values: { [SPEED]: 4 }, display: 1, moisture: false,
    view: 'globe', camera: { lon: -90, lat: 35, distance: 3.2 } },
  { id: 'equinox-jets', label: 'equinox jets (radiative forcing)',
    description: 'Start from rest on a spinning planet and switch the sun on (equinox, day-averaged). The equator heats, the poles cool; rotation turns that temperature difference into a westerly jet in each hemisphere (map view, wind speed: two bright bands near 60 degrees N and S, mirror images; switch to globe to look at one). Jets reach ~15 m/s after 10 model days, ~25 m/s after 30 and settle near 28 m/s by day 60-90 (about a minute of run time at this speed). They are smooth and stable: no eddies in this single layer.',
    testCase: 'rest', omega: 1, depth: 5000, values: { [SPEED]: 4 }, display: 9, gain: 7, moisture: false, terrain: false,
    forcing: { enabled: true, mode: 'zonal-mean', declination: 0, subsolarLon: 180, DeltaH: FORCING_DEFAULTS.DeltaH,
               tauRad: FORCING_DEFAULTS.tauRad / DAY, tauDrag: FORCING_DEFAULTS.tauDrag / DAY, couple: false },
    view: 'map', camera: { lon: 180, lat: 45, distance: 3.2 } },
  { id: 'solstice-winter-jet', label: 'solstice: one strong winter jet',
    description: 'Same forcing with the sun over 23.5 N (northern summer solstice). The summer pole is the warmest place and the winter hemisphere has the big temperature drop, so it gets ONE strong westerly jet (about 45-50 m/s near 40 S after 30-60 model days; map, wind speed); the summer hemisphere stays nearly calm (weak easterlies). Compare with the two equal jets at equinox.',
    testCase: 'rest', omega: 1, depth: 5000, values: { [SPEED]: 4 }, display: 9, gain: 5, moisture: false, terrain: false,
    forcing: { enabled: true, mode: 'zonal-mean', declination: 23.5, subsolarLon: 180, DeltaH: FORCING_DEFAULTS.DeltaH,
               tauRad: FORCING_DEFAULTS.tauRad / DAY, tauDrag: FORCING_DEFAULTS.tauDrag / DAY, couple: false },
    view: 'map', camera: { lon: 180, lat: -40, distance: 3.2 } },
  { id: 'tidally-locked', label: 'tidally locked planet (point sun)',
    description: 'A fixed sun over 180 E on the equator of a shallower (1000 m), quickly relaxing layer (tau_rad 1 day, drag 5 days): a permanent hot day side (h anomaly: bright = warm = deep, about +110 m on the equator against 0 on the night side) and a cold night side and poles. The flow settles within ~10 model days into a steady day-night circulation with up to ~40 m/s winds (switch the display to wind speed). Drag the globe to see the night side. With the default 10-day relaxation on a 5000 m layer the day-night contrast almost vanishes (gravity waves flatten it): try it with the sliders.',
    testCase: 'rest', omega: 1, depth: 1000, values: { [SPEED]: 4 }, display: 0, gain: 12, moisture: false, terrain: false,
    forcing: { enabled: true, mode: 'point-sun', declination: 0, subsolarLon: 180, DeltaH: 600,
               tauRad: 1, tauDrag: 5, couple: false },
    view: 'globe', camera: { lon: 180, lat: 10, distance: 3.2 } },
  { id: 'diurnal-cycle', label: 'diurnal cycle (moving sun, 24 h day)',
    description: 'A point sun circles a shallow (1000 m), quickly relaxing planet once per 24 h day, moving WEST like the real sun (map, height anomaly: bright = warm = deep; the yellow dot is the subsolar point). The warm patch travels with it: a narrow tongue under the sun and a broader double lobe trailing to the east behind it, swinging by only about +-45 m on the equator (~190 m peak to peak over the globe). That is set by the relaxation time: within a day the layer manages only 1/sqrt(1 + (2 pi tau_rad/day)^2) = 16% of the equilibrium contrast at tau_rad 1 day (with the default 10-day tau_rad it would be ~8 m, invisible: shorten tau_rad to see more). At speed 1 a model day takes ~2.4 s at 60 fps (0.4 model days per second), so the patch laps the map every 2.4 s: pause or stay at speed 1 to follow it. Compare with slow-day.',
    testCase: 'rest', omega: 1, depth: 1000, values: { [SPEED]: 1 }, display: 0, gain: 40, moisture: false, terrain: false,
    forcing: { enabled: true, mode: 'point-sun', declination: 0, subsolarLon: 180, DeltaH: 600, tauRad: 1, tauDrag: 5, couple: false,
               diurnal: true, dayLength: 24 },
    view: 'map', camera: { lon: 180, lat: 10, distance: 3.2 } },
  { id: 'slow-day', label: 'slow day (10-day diurnal cycle)',
    description: 'The same planet with a 10-day solar day (the sun laps the planet westward in 10 model days), so the layer has time to respond: a pair of warm lobes, one either side of the equator, sits right under the sun and travels with it, swinging by about +-140 m (3x the 24 h preset), while the wind (try wind speed) streams along the equator in a long band trailing to the east behind the sun. At speed 4 one lap takes ~6 s (1.7 model days per second). Compare with the 24 h diurnal-cycle preset.',
    testCase: 'rest', omega: 1, depth: 1000, values: { [SPEED]: 4 }, display: 0, gain: 12, moisture: false, terrain: false,
    forcing: { enabled: true, mode: 'point-sun', declination: 0, subsolarLon: 180, DeltaH: 600, tauRad: 1, tauDrag: 5, couple: false,
               diurnal: true, dayLength: 240 },
    view: 'map', camera: { lon: 180, lat: 10, distance: 3.2 } },
  { id: 'sun-moisture', label: 'sun-driven moisture (coupled)',
    description: 'Equinox forcing with moisture whose saturation follows the forced temperature (coupling on): air over the warm equatorial belt holds more water, so evaporation and rain concentrate there while the cooler high latitudes stay dry. Tracer q fills in over ~10 model days and follows the warm belt as the height field spins up (~30 days); try the season slider to shift the belt.',
    testCase: 'rest', omega: 1, depth: 5000, values: { [SPEED]: 4 }, display: 6, moisture: true, terrain: false,
    forcing: { enabled: true, mode: 'zonal-mean', declination: 0, subsolarLon: 180, DeltaH: FORCING_DEFAULTS.DeltaH,
               tauRad: FORCING_DEFAULTS.tauRad / DAY, tauDrag: FORCING_DEFAULTS.tauDrag / DAY, couple: true },
    view: 'globe', camera: { lon: 180, lat: 20, distance: 3.2 } },
  // ---- precipitation phenomena (T15). Every claim below is measured in tests/sphere-demos.test.mjs (CPU float64
  // harness tests/precip-harness.mjs) and docs/SPEC-T8-tracers.md 'T15 results'. The tracer is an advected humidity with
  // a saturation q_sat(T) that depends only on the (static or coupled) temperature proxy, so rain appears where air is
  // carried into a cooler place (or q_sat falls): there is NO uplift mechanism, hence no true orographic rain.
  { id: 'mountain-rain', label: 'rain around a mountain (WS5)',
    terrain: true,
    description: 'Moisture in the WS5 mountain flow (precipitation rate). NOT classic orographic uplift (the model has no vertical motion): the flow is pushed around the mountain, and air that turns poleward cools and rains. Result from day ~3: the mountain itself is DRY (about 0.3x the rain of the same latitude elsewhere) and a heavy rain patch sits just DOWNSTREAM (east) of it, about 2x the rain upwind; the Rossby wave train then adds weaker wet and dry patches around the globe.',
    testCase: 'ws5', omega: 1, values: { [SPEED]: 4, 'evap-slider': 0.05, 'prec-slider': 2, 'qsat-slider': 1, 'lambda-slider': 0 },
    display: 7, gain: 2, moisture: true,
    view: 'globe', camera: { lon: -60, lat: 35, distance: 3.0 } },
  { id: 'sun-chasing-rain', label: 'rain follows the sun (10-day day, coupled)',
    description: 'The 10-day-day planet with moisture coupled to the temperature (precipitation rate, map). Two rain patches, one either side of the equator, follow the westward-moving sun but TRAIL it: the rain sits about 75 deg (~2 days) EAST of the subsolar point (yellow dot), and the day side gets about twice the rain of the night side. Needs ~10 days to settle. With the coupling switched off the pattern is much weaker (about half as concentrated) and sits on the other side of the sun.',
    testCase: 'rest', omega: 1, depth: 1000, values: { [SPEED]: 4, 'evap-slider': 0.05, 'prec-slider': 2, 'qsat-slider': 1, 'lambda-slider': 0 },
    display: 7, gain: 1, moisture: true, terrain: false,
    forcing: { enabled: true, mode: 'point-sun', declination: 0, subsolarLon: 180, DeltaH: 600, tauRad: 1, tauDrag: 5, couple: true,
               diurnal: true, dayLength: 240 },
    view: 'map', camera: { lon: 180, lat: 10, distance: 3.2 } },
  { id: 'rain-belt-solstice', label: 'seasonal rain belt (solstice, coupled)',
    description: 'Solstice forcing (sun over 23.5 N) with moisture whose saturation follows the forced temperature (precipitation rate, map; needs ~30 days to settle). Rain is a broad, smooth gradient that grows toward the warm summer side: the northern half gets about 2/3 of the global rain (the southern half 1/3) and the rain-weighted latitude sits ~11 deg north (0 at equinox). The wettest place is the SUMMER POLE, not a narrow tropical band: the model has no convergence, so this shows where the air can hold the most water, not an ITCZ. Move the season slider to see the pattern follow the sun.',
    testCase: 'rest', omega: 1, depth: 5000, values: { [SPEED]: 4, 'evap-slider': 0.05, 'prec-slider': 2, 'qsat-slider': 1, 'lambda-slider': 0 },
    display: 7, gain: 3, moisture: true, terrain: false,
    forcing: { enabled: true, mode: 'zonal-mean', declination: 23.5, subsolarLon: 180, DeltaH: FORCING_DEFAULTS.DeltaH,
               tauRad: FORCING_DEFAULTS.tauRad / DAY, tauDrag: FORCING_DEFAULTS.tauDrag / DAY, couple: true },
    view: 'map', camera: { lon: 180, lat: 10, distance: 3.2 } },
  { id: 'jet-rain', label: 'rain along the jet roll-up (Galewsky)',
    description: 'The Galewsky jet with moisture (precipitation rate). Day 1 is dry while the air fills up, then rain is a smooth zonal pattern, wetter toward the tropics. As the jet wave grows and rolls up (days 3-6) the rain breaks into wet and dry patches that follow the meanders: heavy where air flows poleward (cooling), dry where it flows equatorward (correlation with the north-south wind 0.8-0.97). Eddy rain grows ~50x from day 2 to day 6, tracking the roll-up. The latent-heating slider barely matters here (under 5% change in eddy vorticity at its maximum over 6 days).',
    testCase: 'galewsky', omega: 1, values: { [SPEED]: 4, 'evap-slider': 0.05, 'prec-slider': 2, 'qsat-slider': 1, 'lambda-slider': 0 },
    display: 7, gain: 3, moisture: true,
    view: 'globe', camera: { lon: 90, lat: 55, distance: 3.0 } },
  { id: 'click-to-perturb', label: 'click to perturb (sandbox)',
    description: 'A resting rotating sphere: click (or tap) the globe or map to drop a height bump there, shift-click (long-press on touch) for a dip. Watch gravity waves ring outward, bend with the rotation, and refocus on the opposite side after about a day. Width follows the sigma slider, size the perturb amplitude slider.',
    testCase: 'manual', omega: 1, values: { [SPEED]: 2, 'lambda-slider': 0 },
    display: 0, moisture: false, view: 'globe', camera: { lon: 0, lat: 20, distance: 3.2 } },
];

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
//   defaultGainFor(mode) / moistureUnit / presets   per-mode default gain, rate unit text, preset list (see PRESETS)
//   gainRange           { min, max } of the gain slider while active (main.js; default = the page's 1..40)
//   restoreDefaults()   called by presets with restoreDefaults: true (per-case depths)
//   latentHeating       { max, step, unit, digits } range of the latent-heating slider (lambda, T8d)
//   displayModes        [{value, text}] display options valid here (render-sphere.wgsl modes)
//   terrainInfo         { step, max } of the current case's topography or null (terrain overlay, T17)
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
//
// Resolution (T18): createSphereGeometry(device, { resolution = 'T42', carry }) builds one resolution of RESOLUTIONS
// (nx, ny, dt, scheme T follow it). geometry.resolutions = RESOLUTIONS entries + { available, reason } for this
// device's limits; geometry.resolution = the current id; geometry.speedScale = SPEED_REF_DT / dt.
// carryState() -> { testCase, depths, omegaScale }: the geometry-internal choices a resolution change keeps
// (sim.setResolution passes it back as `carry` to the new geometry).
export function createSphereGeometry(device, { resolution = DEFAULT_RESOLUTION, carry } = {}) {
  const res = RESOLUTIONS.find(r => r.id === resolution);
  if (!res) throw new Error(`unknown sphere resolution '${resolution}'`);
  const fits = resolutionFits(res, device.limits);
  if (!fits.ok) throw new Error(`sphere resolution ${res.id} does not fit this device: ${fits.reason}`);
  const { T, nlat: NLAT, nlon: NLON, dt: DT } = res;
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

  let testCase = carry?.testCase ?? 'bump';
  let meanDepth = 0; // set by each IC upload
  const depths = { ...CASE_DEPTH, ...(carry?.depths ?? {}) }; // resting depth (m) of the cases with a depth slider (bump, kelvin); on reset
  let omegaScale = carry?.omegaScale ?? 1;   // rotation rate in units of Earth's; rewrites the f grid live
  let state = null;

  const geometry = {
    id: 'sphere',
    label: 'sphere (spectral)',
    nx: NLON, ny: NLAT, wrapY: false,
    dt: DT,
    resolution: res.id,
    resolutions: RESOLUTIONS.map(r => { const f = resolutionFits(r, device.limits); return { ...r, available: f.ok, reason: f.reason }; }),
    speedScale: SPEED_REF_DT / DT, // speed slider = T42 steps per frame (main.js)
    carryState() { return { testCase, depths: { ...depths }, omegaScale }; },
    aspect: 2,
    supportsTracer: true,
    tracer: { coupling: true, wgsl: tracerSphereWGSL, rateScale: 1 / TRACER_RATE_UNIT, radius: a, table: tracerGrid.rowTable, rowInfo: rowInfoF32(sphereRows(tracerGrid)) }, // Tproxy cos(2 phi), Gaussian weights
    get defaultGain() { return gainOf(testCase, 0); },
    // Per display mode: SWE views follow the test case, moisture views (6 q, 7 precip rate, 8 accumulated
    // precip) use the shared normalisation (gain 5 = full range, see render-sphere.wgsl).
    defaultGainFor(mode) { return mode >= 6 ? 5 : gainOf(testCase, mode); },
    gainRange: { min: 1, max: 200 }, // gain slider range (main.js; flat keeps the page's 1..40). Kelvin uses 150.
    moistureUnit: 'per model hour', // k_evap / k_prec labels (rateScale 1/3600)
    // Latent-heating slider (T8d): lambda in metres of depth per unit q precipitated. WS5 30-day runs
    // (k_evap 0.01): NaN by day 30 at 4000 m (day 24 at 5000), 3000 m survives 30 days with the layer
    // nearly emptied (h_min 350 m); the slider max is half of 3000. Above ~1000 m the moist feedback keeps
    // growing beyond 30 days (1000 m: max|u| 58 -> 127 m/s from day 30 to 60), so watch long runs.
    latentHeating: { max: 1500, step: 50, unit: 'm per unit q', digits: 0 },
    presets: PRESETS, // GFD demos (T11a), see PRESETS above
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
    // second sphere scheme exists. sigma only acts on the bump IC, the depth slider on bump and kelvin.
    moistureControls: MOISTURE_CONTROLS, // additionally hidden while the moisture switch is off (sim.hiddenControls)
    moistureModes: MOISTURE_MODES,       // display modes unavailable while it is off
    forcingControls: FORCING_CONTROLS,   // radiative forcing UI (T13c); sim.hiddenControls hides the sub-controls while it is off
    get meanDepth() { return meanDepth; }, // area-mean h of the current IC (m); bounds DeltaH <= 0.6 x it (sim.js)
    get hiddenControls() {
      const hide = [
        'H2-slider', 'gp-slider', 'f-slider', 'beta-slider', 'Aeq-slider', 'tau-slider',
        'nu4-slider', 'layers-group', 'scheme-select',
      ];
      if (testCase !== 'bump') hide.push('sigma-slider'); // (sim.js shows it again while click-to-perturb is on, T20)
      if (!(testCase in depths)) hide.push('H-slider');
      return hide;
    },
    sliders: {
      'H-slider': {
        min: 500, max: 10000, step: 20, // step 20 so the defaults (5960, 500) are slider values
        get value() { return depths[testCase] ?? depths.bump; },
        name: 'mean depth', hint: '(m, resets run)',
        title: 'Resting depth of the height-bump and equatorial-bump (Kelvin) cases, in metres, remembered per case. Changing it resets the run (like σ). The other cases define their own depths.',
        fmt: v => String(Math.round(v)),
        set(v) { if (testCase in depths) depths[testCase] = v; },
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
      { value: '9', text: 'wind speed |u| (40 m/s at gain 5)' },
      { value: '10', text: 'zonal wind u (± 40 m/s at gain 5)' },
      { value: '6', text: 'tracer q (moisture)' },
      { value: '7', text: 'precipitation rate' },
      { value: '8', text: 'accumulated precipitation' },
    ],
    testCases: TEST_CASES,
    // Topography of the current test case ({ step, max } m, see TEST_CASES) or null: drives the UI's terrain checkbox.
    get terrainInfo() { return TEST_CASES.find(c => c.id === testCase)?.terrain ?? null; },
    get testCase() { return testCase; },
    setTestCase(id) {
      if (!TEST_CASES.some(c => c.id === id)) throw new Error(`unknown sphere test case '${id}'`);
      testCase = id; // takes effect on the next uploadIC (sim.setTestCase resets)
    },
    // 'default' preset: per-case depths back to their defaults (the test case / sliders are set by the preset).
    restoreDefaults() { Object.assign(depths, CASE_DEPTH); },
    paramOverrides() { return { h_ref: meanDepth }; },
    formatTime(t) { return (t / DAY).toFixed(2) + ' d'; },
    statusInfo() { return `T${T} ${testCase} Ω×${omegaScale.toFixed(2)} dt=${DT}s`; },
    createState() { return (state = createSweState(device, geometry, makeIC)); },
    destroy() { metricBuf.destroy(); },
  };

  function makeIC(sigma) {
    const ic = makeSphereIC(testCase, { nlat: NLAT, nlon: NLON, T, sigma, omegaScale, depth: depths[testCase] });
    meanDepth = ic.meanDepth;
    return ic.data;
  }

  return geometry;
}
