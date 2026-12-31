import { createSimulation } from './sim.js';
import { geometries }       from './geometries/index.js';
import { attachCameraControls } from './camera-controls.js';
import { attachPerturbControls } from './perturb-controls.js';
import { pickGlobe, pickMap } from './perturb.js';
import { PALETTES, PALETTE_IDS } from './palettes.js';

const status      = document.getElementById('status');
const pauseBtn    = document.getElementById('pause-btn');
const resetBtn      = document.getElementById('reset-btn');
const schemeSelect  = document.getElementById('scheme-select');
const geometrySelect = document.getElementById('geometry-select');
const speedSlider = document.getElementById('speed-slider');
const speedVal    = document.getElementById('speed-val');
const speedUnit   = document.getElementById('speed-unit');
const resolutionSelect = document.getElementById('resolution-select');
const sigmaSlider = document.getElementById('sigma-slider');
const sigmaVal    = document.getElementById('sigma-val');
const HSlider     = document.getElementById('H-slider');
const HVal        = document.getElementById('H-val');
const H2Slider    = document.getElementById('H2-slider');
const H2Val       = document.getElementById('H2-val');
const cbtVal      = document.getElementById('cbt-val');
const c1Val       = document.getElementById('c1-val');
const c1Display   = document.getElementById('c1-display');
const gpSlider    = document.getElementById('gp-slider');
const gpVal       = document.getElementById('gp-val');
const c2Val       = document.getElementById('c2-val');
const fSlider     = document.getElementById('f-slider');
const fVal        = document.getElementById('f-val');
const lrVal       = document.getElementById('lr-val');
const nu4Slider   = document.getElementById('nu4-slider');
const nu4Val      = document.getElementById('nu4-val');
const AeqSlider   = document.getElementById('Aeq-slider');
const AeqVal      = document.getElementById('Aeq-val');
const tauSlider   = document.getElementById('tau-slider');
const tauVal      = document.getElementById('tau-val');
const betaSlider    = document.getElementById('beta-slider');
const betaVal       = document.getElementById('beta-val');
const displaySelect = document.getElementById('display-select');
const gainSlider    = document.getElementById('gain-slider');
const gainVal       = document.getElementById('gain-val');
const paletteSelect = document.getElementById('palette-select');
const caseSelect    = document.getElementById('case-select');
const icGroup       = document.getElementById('ic-group'); // <details> 'advanced: initial conditions' (T19), holds the case select
const perturbCheck  = document.getElementById('perturb-check');
const perturbSlider = document.getElementById('perturb-slider');
const perturbVal    = document.getElementById('perturb-val');
const canvasEl      = document.getElementById('canvas');
const CANVAS_W      = canvasEl.width;
const viewSelect    = document.getElementById('view-select');
const viewLabel     = document.getElementById('view-label');
const viewSep       = document.getElementById('view-sep');
const smoothCheck   = document.getElementById('smooth-check');
const smoothLabel   = document.getElementById('smooth-label');
const smoothSep     = document.getElementById('smooth-sep');
const terrainCheck  = document.getElementById('terrain-check');
const terrainLabel  = document.getElementById('terrain-label');
const terrainNote   = document.getElementById('terrain-note');
const rotateCheck   = document.getElementById('rotate-check');
const rotateLabel   = document.getElementById('rotate-label');

const omegaSlider = document.getElementById('omega-slider');
const omegaVal    = document.getElementById('omega-val');

const evapSlider = document.getElementById('evap-slider');
const evapVal    = document.getElementById('evap-val');
const qsatSlider = document.getElementById('qsat-slider');
const qsatVal    = document.getElementById('qsat-val');
const precSlider = document.getElementById('prec-slider');
const precVal    = document.getElementById('prec-val');
const lambdaSlider = document.getElementById('lambda-slider');
const lambdaVal    = document.getElementById('lambda-val');
const lambdaLabel  = document.getElementById('lambda-label');
const lambdaHint   = document.getElementById('lambda-hint');

const moistureCheck = document.getElementById('moisture-check');

// Radiative forcing controls (T13c)
const forcingCheck   = document.getElementById('forcing-check');
const fmodeSelect    = document.getElementById('fmode-select');
const seasonSlider   = document.getElementById('season-slider');
const seasonVal      = document.getElementById('season-val');
const sunlonSlider   = document.getElementById('sunlon-slider');
const sunlonVal      = document.getElementById('sunlon-val');
const deltahSlider   = document.getElementById('deltah-slider');
const deltahVal      = document.getElementById('deltah-val');
const tauradSlider   = document.getElementById('taurad-slider');
const tauradVal      = document.getElementById('taurad-val');
const taudragSlider  = document.getElementById('taudrag-slider');
const taudragVal     = document.getElementById('taudrag-val');
const coupleCheck    = document.getElementById('couple-check');
const diurnalCheck   = document.getElementById('diurnal-check');
const daylenSlider   = document.getElementById('daylen-slider');
const daylenVal      = document.getElementById('daylen-val');
const sunnowVal      = document.getElementById('sunnow-val');

const presetSelect = document.getElementById('preset-select');
const presetLabel  = document.getElementById('preset-label');
const presetSep    = document.getElementById('preset-sep');
const presetDesc   = document.getElementById('preset-desc');
const evapLabel = document.getElementById('evap-label');
const precLabel = document.getElementById('prec-label');
const evapHint  = document.getElementById('evap-hint');
const precHint  = document.getElementById('prec-hint');
const baseTitles = { evap: evapLabel.title, prec: precLabel.title, lambda: lambdaLabel.title };

const layer1Btn  = document.getElementById('layer1-btn');
const layer2Btn  = document.getElementById('layer2-btn');
const h2Sep      = document.getElementById('h2-sep');
const h2Label    = document.getElementById('h2-label');
const gpSep      = document.getElementById('gp-sep');
const gpLabel    = document.getElementById('gp-label');
const h1Name     = document.getElementById('h1-name');
const h1Hint     = document.getElementById('h1-hint');
const h1LabelEl  = document.getElementById('h1-label-el');

let paused     = false;
let substeps   = parseInt(speedSlider.value);
let isTwoLayer = true;
let dirty      = true; // paused: a control changed, redraw one frame (see loop)
let stepCarry  = 0;    // fractional steps carried between frames (sphere speedScale != 1, T18)
let msPerStep  = NaN;  // status-line estimate (see loop)

// ── Display option sets ────────────────────────────────────────────────────
const singleLayerOpts = [
  { value: '0', text: 'h anomaly (h − h_eq)' },
  { value: '1', text: 'vorticity' },
  { value: '2', text: 'raw h' },
  { value: '6', text: 'tracer q (moisture)' },
  { value: '7', text: 'precipitation rate' },
  { value: '8', text: 'accumulated precipitation' },
];
const dualLayerOpts = [
  { value: '0', text: 'h₁ anomaly (h₁ − h_eq)' },
  { value: '1', text: 'vorticity layer 1' },
  { value: '2', text: 'raw h₁' },
  { value: '3', text: 'h₂ interface' },
  { value: '4', text: 'barotropic vorticity' },
  { value: '5', text: 'baroclinic vorticity (ζ₁−ζ₂)' },
  { value: '6', text: 'tracer q (moisture)' },
  { value: '7', text: 'precipitation rate' },
  { value: '8', text: 'accumulated precipitation' },
];

// Moisture switch (T12): the active sim, so option lists can drop the moisture modes (6-8) while it is off.
let simRef = null;
function rebuildDisplayOptions(opts) {
  if (simRef) opts = opts.filter(o => simRef.isModeAvailable(parseInt(o.value)));
  const curVal = displaySelect.value;
  while (displaySelect.options.length) displaySelect.remove(0);
  for (const { value, text } of opts) {
    displaySelect.add(new Option(text, value));
  }
  if (opts.some(o => o.value === curVal)) {
    displaySelect.value = curVal;
  } else {
    displaySelect.value = opts[0]?.value ?? '0'; // explicit: never leave the browser's implicit selection
  }
}

// ── Display helpers ────────────────────────────────────────────────────────
function updateHDisplay(H, H2) {
  HVal.textContent = H.toFixed(2);
  if (isTwoLayer) {
    H2Val.textContent  = H2.toFixed(2);
    cbtVal.textContent = Math.sqrt(H + H2).toFixed(2);
  } else {
    c1Val.textContent = Math.sqrt(H).toFixed(2);
  }
}

function updateGPDisplay(gp, H, H2) {
  if (!isTwoLayer) return;
  gpVal.textContent = gp.toFixed(2);
  const c2 = H > 0 && H2 > 0 ? Math.sqrt(gp * H * H2 / (H + H2)) : 0;
  c2Val.textContent = c2.toFixed(2);
}

function updateFDisplay(f, H, H2) {
  const c = isTwoLayer ? Math.sqrt(H + H2) : Math.sqrt(H);
  fVal.textContent = f.toFixed(3);
  lrVal.textContent = f > 0 ? (c / f).toFixed(1) : '∞';
}

// ── Layer mode toggle ──────────────────────────────────────────────────────
function setLayerUI(twoLayer, sim) {
  isTwoLayer = twoLayer;

  const hide = el => { el.style.display = 'none'; };
  const show = el => { el.style.display = ''; };

  if (twoLayer) {
    show(h2Sep); show(h2Label);
    show(gpSep); show(gpLabel);
    hide(c1Display);
    h1Name.textContent = 'H₁';
    h1Hint.textContent = '(upper depth)';
    h1LabelEl.title = 'Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).';
    rebuildDisplayOptions(dualLayerOpts);
    layer2Btn.classList.add('layer-active');
    layer1Btn.classList.remove('layer-active');
  } else {
    hide(h2Sep); hide(h2Label);
    hide(gpSep); hide(gpLabel);
    show(c1Display);
    h1Name.textContent = 'H';
    h1Hint.textContent = '(depth)';
    h1LabelEl.title = 'Mean layer depth. Wave speed c=√H.';
    const curMode = parseInt(displaySelect.value);
    rebuildDisplayOptions(singleLayerOpts);
    if (curMode >= 3 && curMode <= 5) { // two-layer-only views; the moisture modes (6-8) stay
      displaySelect.value = '0';
      sim.setDisplayMode(0);
      syncGain(sim);
    }
    layer1Btn.classList.add('layer-active');
    layer2Btn.classList.remove('layer-active');
  }

  sim.setLayerMode(twoLayer ? 1 : 0);
  sim.reset();

  const H  = parseFloat(HSlider.value);
  const H2 = parseFloat(H2Slider.value);
  updateHDisplay(H, H2);
  updateFDisplay(parseFloat(fSlider.value), H, H2);
  updateGPDisplay(parseFloat(gpSlider.value), H, H2);
}

const SCHEME_LABELS = {
  'lax-friedrichs': 'Lax-Friedrichs (1st order)',
  'rk4':            'RK4 (4th order)',
};

// ── Geometry-driven control visibility ─────────────────────────────────────
// A geometry lists the ids of controls that do not apply to it (hiddenControls, array or getter);
// sim.hiddenControls adds the geometry's moistureControls while the moisture switch is off.
// Hiding an element hides its whole group (the enclosing <label>, or the element itself when it is
// already a group such as #layers-group), then stray "|" separators and empty rows are tidied.
const GROUP_SEL = 'label, #layers-group';
let hiddenEls = [];

function tidyRows() {
  for (const row of document.querySelectorAll('.controls-row')) {
    let lastContent = false, pendingSep = null, anyContent = false;
    for (const el of row.children) {
      const isSep = el.classList.contains('dim') && el.textContent.trim() === '|';
      if (isSep) {
        if (el.style.display === 'none') continue; // managed by the layer / test-case code
        el.classList.remove('geo-hidden');
        if (!lastContent || pendingSep) el.classList.add('geo-hidden'); else pendingSep = el;
      } else if (getComputedStyle(el).display !== 'none') {
        lastContent = anyContent = true; pendingSep = null;
      }
    }
    if (pendingSep) pendingSep.classList.add('geo-hidden'); // trailing separator
    row.classList.toggle('geo-hidden', !anyContent);
  }
}

function applyHiddenControls(sim) {
  for (const el of hiddenEls) el.classList.remove('geo-hidden');
  hiddenEls = [];
  for (const id of sim.hiddenControls) {
    const el = document.getElementById(id);
    const group = el?.closest(GROUP_SEL) ?? el;
    if (group) { group.classList.add('geo-hidden'); hiddenEls.push(group); }
  }
  tidyRows();
}

// Slider re-purposing: geometry.sliders[id] overrides range/labels/value of an existing slider
// (sphere: H -> mean depth) or just supplies value + format for a geometry-only one (omega).
// Without an override the slider shows the flat meaning (restored from the page's own markup).
const flatH = { min: HSlider.min, max: HSlider.max, step: HSlider.step, title: h1LabelEl.title };
function applyHLabels(sim) {
  const o = sim.geometry.sliders?.['H-slider'];
  if (o) {
    HSlider.min = o.min; HSlider.max = o.max; HSlider.step = o.step; HSlider.value = o.value;
    HVal.textContent = o.fmt(o.value);
    h1Name.textContent = o.name; h1Hint.textContent = o.hint; h1LabelEl.title = o.title;
    c1Display.style.display = 'none';
  } else {
    HSlider.min = flatH.min; HSlider.max = flatH.max; HSlider.step = flatH.step; HSlider.value = sim.H;
    h1Name.textContent = isTwoLayer ? 'H₁' : 'H';
    h1Hint.textContent = isTwoLayer ? '(upper depth)' : '(depth)';
    h1LabelEl.title = isTwoLayer ? 'Mean depth of upper layer. Barotropic wave speed c=√(g·(H₁+H₂)).'
                                 : 'Mean layer depth. Wave speed c=√H.';
    c1Display.style.display = isTwoLayer ? 'none' : '';
    updateHDisplay(sim.H, sim.H2);
  }
  const om = sim.geometry.sliders?.['omega-slider'];
  if (om) { omegaSlider.value = om.value; omegaVal.textContent = om.fmt(om.value); }
}

// Populate the scheme dropdown from the active geometry and apply its hidden controls.
// Display dropdown: the geometry's own list if it declares one (sphere), else the layer-mode list.
function refreshDisplayOptions(sim) {
  rebuildDisplayOptions(sim.geometry.displayModes ?? (isTwoLayer ? dualLayerOpts : singleLayerOpts));
  const m = parseInt(displaySelect.value);
  if (m !== sim.mode) sim.setDisplayMode(m); // previous mode may not exist here (also resets the gain default)
}

// Preset hook: geometry.presets = [{ id, label, description?, values: { <slider id>: value }, scheme?,
// layers?: 1|2, display?: mode, gain?, moisture?, and (sphere) testCase?, omega?, depth?, sigma?, view?,
// camera?: { lon, lat, distance }, restoreDefaults? }]. Applied through the controls themselves (events), so
// every listener runs; then reset. `description` ("what to look for") is shown under the menu (#preset-desc);
// presets without one show nothing there.
function populatePresets(g) {
  const list = g.presets ?? [];
  while (presetSelect.options.length) presetSelect.remove(0);
  for (const p of list) presetSelect.add(new Option(p.label, p.id));
  presetLabel.style.display = presetSep.style.display = list.length ? '' : 'none';
  showPresetDescription(g);
}

const CUSTOM_ID = 'custom';
const CUSTOM_NOTE = 'Custom settings: a control was changed by hand after the scenario. Choose a scenario to restore it.';

function showPresetDescription(g) {
  const custom = presetSelect.value === CUSTOM_ID;
  const p = g.presets?.find(x => x.id === presetSelect.value);
  const text = custom ? CUSTOM_NOTE : (p?.description ?? '');
  presetDesc.textContent = text;
  presetDesc.style.display = text ? '' : 'none';
}

// "(custom)" state: as soon as the user changes any control a preset can set, the menu shows a disabled
// "(custom)" entry (added on demand, removed again when a preset is applied) and the description line is
// replaced by a neutral note. applyPreset drives the controls through their own events, so it raises
// `applyingPreset`; those events must not count as user edits.
let applyingPreset = false;
const NOT_PRESET_CONTROLS = new Set(['palette-select', 'perturb-check', 'perturb-slider', 'preset-select', 'geometry-select', 'resolution-select', 'smooth-check']);
function markCustom(g) {
  if (!(g.presets?.length) || presetSelect.value === CUSTOM_ID) return;
  const o = new Option('(custom)', CUSTOM_ID);
  o.disabled = true;
  presetSelect.add(o);
  presetSelect.value = CUSTOM_ID;
  showPresetDescription(g);
}
function clearCustom() {
  for (const o of [...presetSelect.options]) if (o.value === CUSTOM_ID) presetSelect.remove(o.index);
}

function fire(el, type) { el.dispatchEvent(new Event(type, { bubbles: true })); }

function applyPreset(sim, id) {
  const g = sim.geometry;
  const p = g.presets?.find(x => x.id === id);
  if (!p) return;
  applyingPreset = true;
  try { applyPresetControls(sim, g, p); } finally { applyingPreset = false; }
  clearCustom();
  presetSelect.value = p.id;
  showPresetDescription(g);
}

function applyPresetControls(sim, g, p) {
  if (p.restoreDefaults) g.restoreDefaults?.();
  // Presets turn moisture on unless they say otherwise (moisture: false), before anything else, so the moisture
  // sliders / display modes they set are available.
  setMoistureUI(sim, p.moisture ?? true);
  if (p.layers !== undefined && (p.layers === 2) !== isTwoLayer) (p.layers === 2 ? layer2Btn : layer1Btn).click();
  if (p.scheme && g.schemes[p.scheme]) { schemeSelect.value = p.scheme; fire(schemeSelect, 'change'); }
  // Test case first: the depth slider is per case and the case change resets the default gain.
  if (p.testCase !== undefined && g.testCases) { caseSelect.value = p.testCase; fire(caseSelect, 'change'); }
  const values = { ...(p.values ?? {}) };
  if (p.omega !== undefined) values['omega-slider'] = p.omega;
  if (p.depth !== undefined) values['H-slider'] = p.depth;
  if (p.sigma !== undefined) values['sigma-slider'] = p.sigma;
  for (const [sid, v] of Object.entries(values)) {
    const el = document.getElementById(sid);
    if (el) { el.value = v; fire(el, 'input'); }
  }
  // Forcing (T13c): applied through the sim API (after the depth, which bounds DeltaH), then the controls follow.
  // A preset without `forcing` switches it off (its other settings stay).
  setForcingUI(sim, p.forcing ?? { enabled: false });
  if (p.display !== undefined) { displaySelect.value = String(p.display); fire(displaySelect, 'change'); }
  // Explicit gain wins over defaultGainFor(display) (applied by the display change above); without one the
  // display / case default stays.
  if (p.gain !== undefined) { sim.setGain(p.gain); syncGain(sim); }
  // Optional palette id (T16, src/palettes.js); a preset without one leaves the user's palette alone (display setting).
  if (p.palette !== undefined && PALETTE_IDS.includes(p.palette)) { paletteSelect.value = p.palette; fire(paletteSelect, 'change'); }
  if (p.terrain !== undefined) applyTerrainUI(sim, p.terrain);
  if (p.view !== undefined && sim.views?.some(v => v.id === p.view)) { viewSelect.value = p.view; fire(viewSelect, 'change'); }
  if (p.camera && sim.views) {
    const c = p.camera;
    sim.camera.set({ lon: c.lon, lat: c.lat, roll: 0, ...(c.distance !== undefined ? { dist: c.distance } : {}) });
    sim.camera.autoRotate = !!p.autoRotate; // a framed view should not spin away
    rotateCheck.checked = sim.camera.autoRotate;
  }
  sim.reset();
}

// The gain is reset to geometry.defaultGain by sim on geometry switch / test-case change.
// Slider range: geometry.gainRange { min, max } if given (sphere 1..200), else the page's markup (1..40).
const pageGain = { min: gainSlider.min, max: gainSlider.max };
function applyGainRange(sim) {
  const r = sim.geometry.gainRange ?? pageGain;
  gainSlider.min = r.min; gainSlider.max = r.max;
}
function syncGain(sim) {
  gainSlider.value = sim.gain;
  gainVal.textContent = sim.gain.toFixed(0);
}

// Latent-heating slider: range and unit per geometry (geometry.latentHeating = { max, step, unit, digits });
// sim resets lambda to 0 on a geometry switch (the units differ), so the slider follows sim.lambda.
function fmtLambda(sim, v) { return v.toFixed(sim.geometry.latentHeating?.digits ?? 3); }
function applyLambdaRange(sim) {
  const lh = sim.geometry.latentHeating ?? { max: 0.1, step: 0.005, unit: '' };
  lambdaSlider.min = 0; lambdaSlider.max = lh.max; lambdaSlider.step = lh.step;
  lambdaSlider.value = sim.lambda;
  lambdaVal.textContent = fmtLambda(sim, sim.lambda);
  lambdaHint.textContent = `(${lh.unit})`;
  lambdaLabel.title = `${baseTitles.lambda} Units: ${lh.unit}; range 0..${lh.max}.`;
}

// Moisture switch: checkbox + sim + everything that depends on it (display list and fallback mode, gain,
// hidden moisture controls and the rows they leave empty). Idempotent.
function setMoistureUI(sim, on) {
  moistureCheck.checked = on;
  sim.setMoisture(on);
  refreshDisplayOptions(sim); // drops modes 6-8 while off; sim already fell back to mode 0
  syncGain(sim);
  syncForcingUI(sim);
}

// ── Radiative forcing (T13c) ───────────────────────────────────────────────
// tau_drag slider: the far right end (TAU_DRAG_OFF days) means "drag off" (Infinity).
const TAU_DRAG_OFF = 100;
const fmtDays = (d) => (Number.isInteger(d) ? String(d) : d.toFixed(2).replace(/0$/, ''));

// Put the sim's forcing state on the controls: values, DeltaH slider range (0..0.6 x depth, step 50), visibility.
function syncForcingUI(sim) {
  const f = sim.forcing;
  forcingCheck.checked = f.enabled;
  fmodeSelect.value = f.mode;
  seasonSlider.value = f.declination;  seasonVal.textContent = f.declination.toFixed(1);
  sunlonSlider.value = f.subsolarLon;  sunlonVal.textContent = String(Math.round(f.subsolarLon));
  const maxD = Number.isFinite(sim.maxDeltaH) ? Math.max(50, Math.floor(sim.maxDeltaH / 50) * 50) : 3000;
  deltahSlider.max = maxD;
  deltahSlider.value = f.DeltaH;
  deltahVal.textContent = String(Math.round(f.DeltaH));
  tauradSlider.value = f.tauRad;       tauradVal.textContent = fmtDays(f.tauRad);
  taudragSlider.value = Number.isFinite(f.tauDrag) ? f.tauDrag : TAU_DRAG_OFF;
  taudragVal.textContent = Number.isFinite(f.tauDrag) ? fmtDays(f.tauDrag) : 'off';
  coupleCheck.checked = sim.coupleMoisture;
  diurnalCheck.checked = f.diurnal;
  daylenSlider.value = f.dayLength;    daylenVal.textContent = String(Math.round(f.dayLength));
  sunnowVal.textContent = String(Math.round(sim.subsolarLonNow));
  applyHiddenControls(sim);
}

// Preset / programmatic entry: values in the sim's units (days, degrees, metres; tauDrag Infinity = off).
function setForcingUI(sim, o) {
  if (o.mode !== undefined) sim.setForcingMode(o.mode);
  if (o.declination !== undefined) sim.setDeclination(o.declination);
  if (o.subsolarLon !== undefined) sim.setSubsolarLon(o.subsolarLon);
  if (o.DeltaH !== undefined) sim.setDeltaH(o.DeltaH);
  if (o.tauRad !== undefined) sim.setTauRad(o.tauRad);
  if (o.tauDrag !== undefined) sim.setTauDrag(o.tauDrag);
  if (o.dayLength !== undefined) sim.setDayLength(o.dayLength);
  if (o.diurnal !== undefined) sim.setDiurnal(o.diurnal);
  else if (o.enabled !== undefined || o.mode !== undefined) sim.setDiurnal(false); // a preset states its own diurnal setting; the default is a static sun
  if (o.couple !== undefined) sim.setCoupleMoisture(o.couple);
  if (o.enabled !== undefined) sim.setForcingEnabled(o.enabled);
  syncForcingUI(sim);
}

// Resolution select (T18): options from geometry.resolutions (sphere); entries the device cannot run are disabled
// with the reason as tooltip. Hidden on geometries without resolutions (flat lists it in hiddenControls).
function applyResolutionUI(sim) {
  const list = sim.resolutions;
  while (resolutionSelect.options.length) resolutionSelect.remove(0);
  if (list) {
    for (const r of list) {
      const o = new Option(r.available === false ? `${r.label} (unavailable)` : r.label, r.id);
      o.disabled = r.available === false;
      if (r.reason) o.title = r.reason;
      resolutionSelect.add(o);
    }
    resolutionSelect.value = sim.resolution;
  }
  updateSpeedUnit(sim);
}

// Speed slider: steps per frame on flat (and sphere T42); on the sphere it means T42 steps (speed x 600 s of model
// time per frame), so other resolutions run speed x geometry.speedScale steps per frame (fractions carried over).
function updateSpeedUnit(sim) {
  const sc = sim.geometry.speedScale ?? 1;
  speedUnit.textContent = sc === 1 ? 'steps/frame'
    : `× ${Math.round(sim.geometry.dt * sc)} s/frame (${+(substeps * sc).toFixed(2)} steps of ${sim.geometry.dt} s)`;
}

function applyGeometryUI(sim) {
  const g = sim.geometry;
  applyResolutionUI(sim);
  while (schemeSelect.options.length) schemeSelect.remove(0);
  for (const name of Object.keys(g.schemes)) {
    schemeSelect.add(new Option(SCHEME_LABELS[name] ?? name, name));
  }
  schemeSelect.value = sim.scheme;
  geometrySelect.value = g.id;

  // Test-case selector: only for geometries that define test cases.
  const hasCases = !!g.testCases;
  icGroup.style.display = hasCases ? '' : 'none';
  if (hasCases) {
    while (caseSelect.options.length) caseSelect.remove(0);
    for (const c of g.testCases) caseSelect.add(new Option(c.label, c.id));
    caseSelect.value = g.testCase;
  }
  populatePresets(g);
  const unit = g.moistureUnit ?? '';
  evapHint.textContent = `(evaporation, ${unit})`;
  precHint.textContent = `(precipitation, ${unit})`;
  evapLabel.title = `${baseTitles.evap} Units: ${unit}.`;
  precLabel.title = `${baseTitles.prec} Units: ${unit}.`;
  applyLambdaRange(sim);
  applyGainRange(sim);
  refreshDisplayOptions(sim);
  syncGain(sim);
  applyHLabels(sim);
  applyHiddenControls(sim);
  applyViewUI(sim);
  setPerturbUI(sim, g.testCase === 'manual'); // click-to-perturb follows the test case (on only for 'manual'); hidden on flat
  syncForcingUI(sim);
}

// View control (geometry.views: sphere map / globe): shown only for geometries that provide views.
// The canvas aspect follows the active view (map 2:1, globe 1:1); the simulation is not touched.
// Terrain overlay (T17): the checkbox exists only while the geometry's current test case has topography
// (geometry.terrainInfo = { step, max } or null). Moving to a case with terrain turns it on, other cases off.
function applyTerrainUI(sim, enable) {
  const info = sim.terrainInfo;
  if (enable !== undefined) sim.setTerrain(enable && !!info);
  if (!info) sim.setTerrain(false);
  terrainLabel.style.display = info && sim.views ? '' : 'none';
  terrainCheck.checked = sim.terrain;
  terrainNote.textContent = info ? `terrain: contours every ${info.step} m, max ${info.max} m` : '';
  terrainNote.style.display = info && sim.views && sim.terrain ? '' : 'none';
}

// Click-to-perturb mode (T20): checkbox <-> sim flag, crosshair cursor, the amplitude / sigma sliders that go with it.
function setPerturbUI(sim, on) {
  if (on !== undefined) sim.setClickPerturb(on);
  perturbCheck.checked = sim.clickPerturb;
  canvasEl.classList.toggle('perturb-on', sim.clickPerturb);
  applyHiddenControls(sim);
}

function applyViewUI(sim) {
  const views = sim.views;
  const show = (el, on) => { el.style.display = on ? '' : 'none'; };
  show(viewLabel, !!views); show(viewSep, !!views);
  if (views) {
    while (viewSelect.options.length) viewSelect.remove(0);
    for (const v of views) viewSelect.add(new Option(v.label, v.id));
    viewSelect.value = sim.view;
  }
  show(smoothLabel, !!views); show(smoothSep, !!views); show(rotateLabel, sim.usesCamera);
  smoothCheck.checked = sim.smooth;
  applyTerrainUI(sim);
  rotateCheck.checked = sim.camera.autoRotate;
  canvasEl.height = Math.round(CANVAS_W / sim.aspect);
  canvasEl.classList.toggle('camera-view', sim.usesCamera);
}

async function main() {
  if (!navigator.gpu) {
    status.textContent = 'WebGPU not supported — use Chrome 113+ or Safari 18+';
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) { status.textContent = 'No GPU adapter found'; return; }

  // timestamp-query (optional) only drives the ms/step readout in the status line (T18); nothing else uses it.
  const hasTimestamps = adapter.features.has('timestamp-query');
  const device  = await adapter.requestDevice(hasTimestamps ? { requiredFeatures: ['timestamp-query'] } : undefined);
  // Test hook (tests/sphere-presets.html embeds this page as index.html?test in an iframe): the parent may wrap
  // the device before any buffer exists, and reads window.__app. Inert on normal page loads.
  const testParent = new URLSearchParams(location.search).has('test') ? window.parent : null;
  testParent?.__appDevice?.(device);
  const canvas  = document.getElementById('canvas');
  const context = canvas.getContext('webgpu');
  const format  = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const sim = createSimulation(device, format, undefined, 'sphere');
  simRef = sim;
  sim.onForcingChange = () => syncForcingUI(sim); // DeltaH clamped by a depth / case change
  if (testParent) window.__app = { sim, device };

  for (const id of Object.keys(geometries)) geometrySelect.add(new Option(id, id));

  const info     = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
  const gpuLabel = info.description || info.vendor || 'gpu';

  // Init displays to match sim defaults
  sigmaVal.textContent = sim.sigma.toFixed(2);
  sigmaSlider.value    = sim.sigma;
  HSlider.value        = sim.H;
  H2Slider.value       = sim.H2;
  gpSlider.value       = sim.g_prime;
  updateHDisplay(sim.H, sim.H2);
  updateGPDisplay(sim.g_prime, sim.H, sim.H2);
  updateFDisplay(sim.f, sim.H, sim.H2);
  nu4Slider.value      = sim.nu4;
  nu4Val.textContent   = sim.nu4.toFixed(3);
  AeqSlider.value      = sim.A_eq;
  AeqVal.textContent   = sim.A_eq.toFixed(2);
  tauSlider.value      = sim.tau;
  tauVal.textContent   = sim.tau.toFixed(0);
  betaSlider.value     = sim.beta;
  betaVal.textContent  = sim.beta.toFixed(3);
  gainSlider.value     = sim.gain;
  gainVal.textContent  = sim.gain.toFixed(0);
  displaySelect.value  = sim.mode.toString();
  for (const pal of PALETTES) { const o = new Option(pal.label, pal.id); o.title = pal.description; paletteSelect.add(o); }
  paletteSelect.value  = sim.palette;
  evapSlider.value     = sim.k_evap;
  evapVal.textContent  = sim.k_evap.toFixed(3);
  qsatSlider.value     = sim.q_sat;
  qsatVal.textContent  = sim.q_sat.toFixed(1);
  precSlider.value     = sim.k_prec;
  precVal.textContent  = sim.k_prec.toFixed(1);
  applyGeometryUI(sim); // after the flat-slider init above: it overrides H / omega for the sphere

  // ── Control listeners ────────────────────────────────────────────────────
  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.textContent = paused ? 'play' : 'pause';
  });

  speedSlider.addEventListener('input', () => {
    substeps = parseInt(speedSlider.value);
    speedVal.textContent = substeps;
    updateSpeedUnit(sim);
  });

  sigmaSlider.addEventListener('input', () => {
    const sigma = parseFloat(sigmaSlider.value);
    sigmaVal.textContent = sigma.toFixed(2);
    sim.setSigma(sigma);
    sim.reset();
  });

  HSlider.addEventListener('input', () => {
    const o = sim.geometry.sliders?.['H-slider'];
    if (o) { // geometry re-purposes this slider (sphere: mean depth, applied on reset)
      const v = parseFloat(HSlider.value);
      sim.setGeometryParam('H-slider', v);
      HVal.textContent = o.fmt(v);
      sim.reset();
      syncForcingUI(sim); // the DeltaH bound (0.6 x depth) follows the depth
      return;
    }
    const H = parseFloat(HSlider.value);
    const H2 = parseFloat(H2Slider.value);
    sim.setH(H);
    updateHDisplay(H, H2);
    updateFDisplay(parseFloat(fSlider.value), H, H2);
    updateGPDisplay(parseFloat(gpSlider.value), H, H2);
  });

  omegaSlider.addEventListener('input', () => {
    const v = parseFloat(omegaSlider.value);
    sim.setGeometryParam('omega-slider', v); // rewrites f live, no reset
    omegaVal.textContent = sim.geometry.sliders['omega-slider'].fmt(v);
  });

  H2Slider.addEventListener('input', () => {
    const H2 = parseFloat(H2Slider.value);
    const H  = parseFloat(HSlider.value);
    sim.setH2(H2);
    updateHDisplay(H, H2);
    updateFDisplay(parseFloat(fSlider.value), H, H2);
    updateGPDisplay(parseFloat(gpSlider.value), H, H2);
  });

  gpSlider.addEventListener('input', () => {
    const gp = parseFloat(gpSlider.value);
    sim.setGPrime(gp);
    updateGPDisplay(gp, parseFloat(HSlider.value), parseFloat(H2Slider.value));
  });

  fSlider.addEventListener('input', () => {
    const f = parseFloat(fSlider.value);
    sim.setF(f);
    updateFDisplay(f, parseFloat(HSlider.value), parseFloat(H2Slider.value));
  });

  nu4Slider.addEventListener('input', () => {
    const v = parseFloat(nu4Slider.value);
    sim.setNu4(v);
    nu4Val.textContent = v.toFixed(3);
  });

  AeqSlider.addEventListener('input', () => {
    const v = parseFloat(AeqSlider.value);
    sim.setAEq(v);
    AeqVal.textContent = v.toFixed(2);
  });

  tauSlider.addEventListener('input', () => {
    const v = parseFloat(tauSlider.value);
    sim.setTau(v);
    tauVal.textContent = v.toFixed(0);
  });

  betaSlider.addEventListener('input', () => {
    const v = parseFloat(betaSlider.value);
    sim.setBeta(v);
    betaVal.textContent = v.toFixed(3);
  });

  gainSlider.addEventListener('input', () => {
    const v = parseFloat(gainSlider.value);
    sim.setGain(v);
    gainVal.textContent = v.toFixed(0);
  });

  paletteSelect.addEventListener('change', () => { sim.setPalette(paletteSelect.value); });

  displaySelect.addEventListener('change', () => {
    sim.setDisplayMode(parseInt(displaySelect.value)); // also applies the geometry's default gain for the mode
    syncGain(sim);
  });

  moistureCheck.addEventListener('change', () => setMoistureUI(sim, moistureCheck.checked));

  forcingCheck.addEventListener('change', () => { sim.setForcingEnabled(forcingCheck.checked); syncForcingUI(sim); });
  fmodeSelect.addEventListener('change', () => { sim.setForcingMode(fmodeSelect.value); syncForcingUI(sim); });
  seasonSlider.addEventListener('input', () => {
    const v = parseFloat(seasonSlider.value); sim.setDeclination(v); seasonVal.textContent = v.toFixed(1);
  });
  sunlonSlider.addEventListener('input', () => {
    const v = parseFloat(sunlonSlider.value); sim.setSubsolarLon(v); sunlonVal.textContent = String(Math.round(v));
  });
  deltahSlider.addEventListener('input', () => {
    sim.setDeltaH(parseFloat(deltahSlider.value)); deltahVal.textContent = String(Math.round(sim.forcing.DeltaH));
  });
  tauradSlider.addEventListener('input', () => {
    const v = parseFloat(tauradSlider.value); sim.setTauRad(v); tauradVal.textContent = fmtDays(v);
  });
  taudragSlider.addEventListener('input', () => {
    const v = parseFloat(taudragSlider.value), off = v >= TAU_DRAG_OFF;
    sim.setTauDrag(off ? Infinity : v); taudragVal.textContent = off ? 'off' : fmtDays(v);
  });
  coupleCheck.addEventListener('change', () => sim.setCoupleMoisture(coupleCheck.checked));
  diurnalCheck.addEventListener('change', () => { sim.setDiurnal(diurnalCheck.checked); syncForcingUI(sim); });
  daylenSlider.addEventListener('input', () => {
    const v = parseFloat(daylenSlider.value); sim.setDayLength(v); daylenVal.textContent = String(Math.round(v));
  });

  presetSelect.addEventListener('change', () => { if (presetSelect.value !== CUSTOM_ID) applyPreset(sim, presetSelect.value); });
  // user edits of any preset-settable control (sliders, selects, checkboxes, layer buttons) -> "(custom)"
  const onUserEdit = (e) => {
    if (applyingPreset) return;
    const t = e.target;
    if (!t?.id || NOT_PRESET_CONTROLS.has(t.id)) return;
    if (e.type === 'click' ? (t.id === 'layer1-btn' || t.id === 'layer2-btn') : (t.matches?.('input, select'))) markCustom(sim.geometry);
  };
  for (const type of ['input', 'change', 'click']) document.addEventListener(type, onUserEdit);

  resetBtn.addEventListener('click', () => sim.reset());

  schemeSelect.addEventListener('change', () => {
    sim.setScheme(schemeSelect.value);
  });

  viewSelect.addEventListener('change', () => {
    sim.setView(viewSelect.value);
    applyViewUI(sim);
  });
  smoothCheck.addEventListener('change', () => sim.setSmooth(smoothCheck.checked));
  terrainCheck.addEventListener('change', () => applyTerrainUI(sim, terrainCheck.checked));
  rotateCheck.addEventListener('change', () => { sim.camera.autoRotate = rotateCheck.checked; });
  attachCameraControls(canvasEl, sim.camera, { isActive: () => sim.usesCamera, onChange: () => { dirty = true; } });
  // Click-to-perturb (T20): a click (not a drag) adds a Gaussian height bump to the running state at the clicked lat / lon.
  perturbCheck.addEventListener('change', () => setPerturbUI(sim, perturbCheck.checked));
  perturbSlider.addEventListener('input', () => { perturbVal.textContent = perturbSlider.value; });
  attachPerturbControls(canvasEl, {
    isEnabled: () => sim.clickPerturb,
    isCameraView: () => sim.usesCamera,
    onClick: ({ u, v, negative }) => {
      const hit = sim.usesCamera ? pickGlobe(sim.camera.state, u, v, sim.aspect) : pickMap(u, v);
      if (!hit) return false;
      const ok = sim.perturb({ lon: hit.lon, lat: hit.lat, amp: (negative ? -1 : 1) * parseFloat(perturbSlider.value) });
      if (ok) dirty = true; // paused: redraw the new field
      return ok;
    },
  });

  geometrySelect.addEventListener('change', () => {
    sim.setGeometry(geometrySelect.value); // resets state; may fall back to default scheme
    stepCarry = 0; msPerStep = NaN;
    applyGeometryUI(sim);
  });

  // Resolution (T18): restarts on the new grid, keeps all settings (sim.setResolution). The scenario menu, display
  // list, gain and sliders are unchanged, so only what depends on the grid / dt is refreshed.
  resolutionSelect.addEventListener('change', () => {
    sim.setResolution(resolutionSelect.value);
    stepCarry = 0; msPerStep = NaN;
    applyResolutionUI(sim);
    applyHLabels(sim);
    applyViewUI(sim);
    syncForcingUI(sim); // DeltaH bound (area-mean depth on the new grid)
  });

  caseSelect.addEventListener('change', () => {
    sim.setTestCase(caseSelect.value); // resets (and applies the case's default gain)
    syncGain(sim);
    applyHLabels(sim);         // the depth slider is remembered per case (sphere: bump, kelvin)
    applyHiddenControls(sim);  // visibility can depend on the case (sigma: bump; depth: bump, kelvin)
    applyTerrainUI(sim, true); // overlay on by default for cases with topography, checkbox hidden otherwise
    setPerturbUI(sim, caseSelect.value === 'manual'); // click-to-perturb is on for 'manual' and off for every other case (T20)
    syncForcingUI(sim);        // DeltaH bound follows the case's mean depth
  });

  evapSlider.addEventListener('input', () => {
    const v = parseFloat(evapSlider.value);
    sim.setKEvap(v);
    evapVal.textContent = v.toFixed(3);
  });

  qsatSlider.addEventListener('input', () => {
    const v = parseFloat(qsatSlider.value);
    sim.setQSat(v);
    qsatVal.textContent = v.toFixed(1);
  });

  precSlider.addEventListener('input', () => {
    const v = parseFloat(precSlider.value);
    sim.setKPrec(v);
    precVal.textContent = v.toFixed(1);
  });

  lambdaSlider.addEventListener('input', () => {
    const v = parseFloat(lambdaSlider.value);
    sim.setLambda(v); // live, no reset
    lambdaVal.textContent = fmtLambda(sim, v);
  });

  layer1Btn.addEventListener('click', () => {
    if (!isTwoLayer) return;
    setLayerUI(false, sim);
  });

  layer2Btn.addEventListener('click', () => {
    if (isTwoLayer) return;
    setLayerUI(true, sim);
  });

  // Any control interaction while paused redraws one frame (the display params are re-uploaded by
  // sim.redraw). Registered on the document so it runs after the specific listeners above.
  for (const type of ['input', 'change', 'click']) document.addEventListener(type, () => { dirty = true; });

  // ── Render loop ──────────────────────────────────────────────────────────
  // ms/step readout (status line): every MEASURE_EVERY frames, the GPU time of the frame's simulation passes (scheme
  // + tracer, between two timestamp writes; render excluded) divided by its steps, exponentially averaged. Without
  // timestamp-query: the wall time from submit to queue.onSubmittedWorkDone() of the whole frame per step, an upper
  // bound dominated by per-submit latency at small step counts (shown as '≤').
  const MEASURE_EVERY = 15;
  let frameNo = 0, measuring = false;
  const ts = hasTimestamps ? {
    set: device.createQuerySet({ type: 'timestamp', count: 2 }),
    resolve: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
    read: device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
  } : null;
  const stamp = (encoder, idx) => encoder.beginComputePass({ label: 'timestamp', timestampWrites: { querySet: ts.set,
    ...(idx === 0 ? { beginningOfPassWriteIndex: 0 } : { endOfPassWriteIndex: 1 }) } }).end();
  let lastFrame = performance.now();
  function loop(now = performance.now()) {
    const dt = Math.min((now - lastFrame) / 1000, 0.1);
    lastFrame = now;
    if (sim.usesCamera && sim.camera.update(dt)) dirty = true; // inertia / auto-rotate redraw while paused
    if (paused && dirty) {
      const encoder = device.createCommandEncoder({ label: 'redraw' });
      sim.redraw(encoder, context.getCurrentTexture().createView());
      device.queue.submit([encoder.finish()]);
    }
    dirty = false;
    if (!paused) {
      const encoder = device.createCommandEncoder({ label: 'frame' });
      const sc = sim.geometry.speedScale ?? 1;
      let n = substeps;
      if (sc !== 1) { stepCarry += substeps * sc; n = Math.floor(stepCarry + 1e-9); stepCarry -= n; }
      const measure = n > 0 && !measuring && ++frameNo % MEASURE_EVERY === 0;
      if (measure && ts) stamp(encoder, 0);
      if (n > 0) sim.tick(encoder, n);
      if (measure && ts) { stamp(encoder, 1); encoder.resolveQuerySet(ts.set, 0, 2, ts.resolve, 0); encoder.copyBufferToBuffer(ts.resolve, 0, ts.read, 0, 16); }
      sim.render(encoder, context.getCurrentTexture().createView());
      const t0 = performance.now();
      device.queue.submit([encoder.finish()]);
      if (measure) {
        measuring = true;
        const done = (ms) => { if (ms > 0) msPerStep = Number.isFinite(msPerStep) ? 0.7 * msPerStep + 0.3 * ms : ms; measuring = false; };
        if (ts) ts.read.mapAsync(GPUMapMode.READ).then(() => {
          const [b, e] = new BigUint64Array(ts.read.getMappedRange()); ts.read.unmap();
          done(Number(e - b) / 1e6 / n);
        }, () => { measuring = false; });
        else device.queue.onSubmittedWorkDone().then(() => done((performance.now() - t0) / n));
      }
    }
    const g = sim.geometry;
    const tText = g.formatTime ? g.formatTime(sim.simTime) : sim.simTime.toFixed(1);
    let extra = g.statusInfo ? ` | ${g.statusInfo()}` : '';
    if (!sim.moisture) extra += ' | moisture off';
    if (Number.isFinite(msPerStep)) extra += ` | ${ts ? '' : '≤'}${msPerStep < 1 ? msPerStep.toFixed(2) : msPerStep.toFixed(1)} ms/step`;
    if (sim.usesCamera) {
      const c = sim.camera;
      extra += ` | view ${c.lon.toFixed(0)}°E ${c.lat.toFixed(0)}°N ×${(1 / (c.dist - 1)).toFixed(1)}${c.roll ? ` tilt ${c.roll.toFixed(0)}°` : ''}`;
    }
    if (sim.diurnalActive) sunnowVal.textContent = String(Math.round(sim.subsolarLonNow) % 360); // moving sun readout (T13b)
    status.textContent = `${gpuLabel} | ${sim.nx}×${sim.ny}${extra} | t = ${tText}`;
    requestAnimationFrame(loop);
  }

  requestAnimationFrame(loop);
}

main().catch(err => {
  console.error(err);
  status.textContent = `Error: ${err.message}`;
});
