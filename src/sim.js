import { geometries }          from './geometries/index.js';
import { createParams }       from './params.js';
import { createTracer }       from './tracer-state.js';
import { createRenderer }     from './render.js';
import { GAMMA }              from './tracer-physics.js';
import { createCamera }       from './camera.js';
import { paletteIndex, PALETTE_IDS } from './palettes.js';
import { perturbSpec } from './perturb.js';
import { buildPhiEqSpec, FORCING_DEFAULTS, sunLon } from './spectral/forcing.js';

const DAY = 86400;
export const DELTAH_MAX_FRAC = 0.6; // DeltaH <= 0.6 x mean depth (docs/SPEC-T13-forcing.md: the cold pole must keep a positive depth)

export function createSimulation(device, canvasFormat, initialScheme, initialGeometry = 'flat') {
  // ── Mutable physics state (survives geometry switches) ───────────────────
  let step      = 0;
  let f         = 0.0;
  let H         = 0.25;
  let H2        = 0.25;
  let g_prime   = 0.02;
  let sigma     = 0.10;
  let nu4       = 0.01;
  let A_eq      = 0.3;
  let tau       = 300.0;
  let beta      = 0.0;
  let gain      = 5.0;
  let mode      = 0;
  let palette   = 0; // render colour palette (T16, src/palettes.js): a display setting like gain/mode, kept across reset / geometry / resolution switches
  let layerMode = 1; // 1 = two-layer (default), 0 = single-layer

  // Moisture (T8b): k_evap, k_prec are rates per model time unit (flat) / per model hour (sphere);
  // q_sat is q_sat0, the saturation humidity at Tproxy = 0 (see src/tracer-physics.js).
  let k_evap = 0.01;
  let k_prec = 2.0;
  let q_sat  = 1.0;
  let massFixer = true; // global moisture mass fixer on the advection step
  // Latent heating (T8d): depth added to the active layer per unit q precipitated, as the mean-free
  // source dh1/dt += lambda (P - mean P) (flat, model h units) / dPhi'/dt += g lambda (P - mean P)
  // (sphere, metres; P per second). Units differ per geometry, so it is reset to 0 on geometry switch.
  let lambda = 0;
  // Moisture switch (T12). Off: no tracer / mass-fixer / mean(P) pass is encoded (no GPU work), latent
  // heating is inactive (effLambda() = 0 whatever the slider holds, so the SWE fields are bit-identical to
  // moisture-on with lambda = 0), moisture display modes fall back to mode 0. The tracer buffers stay
  // allocated (fixed buffer count; geometry switches keep the flag). The tracer/precip/accum fields are
  // zeroed when switching off (no stale precip can reach a scheme) and again when switching on (dry restart).
  let moisture = true;
  const effLambda = () => (moisture ? lambda : 0);

  // Radiative forcing (T13c; sphere only, scheme.setForcing of spectral-swe.js). Settings live here, survive
  // reset / scheme rebuild / geometry switches and are re-applied by makeScheme; off by default (then nothing is
  // encoded and every result is bit-identical to a build without it). Angles in degrees, times in days (UI units).
  // `couple` = moisture q_sat follows the forced temperature proxy (tracer-state.js setCoupling); effective only
  // while forcing and moisture are on.
  const forcing = {
    enabled: false, couple: false, mode: FORCING_DEFAULTS.mode, declination: 0,
    subsolarLon: (FORCING_DEFAULTS.subsolarLon * 180) / Math.PI, DeltaH: FORCING_DEFAULTS.DeltaH,
    tauRad: FORCING_DEFAULTS.tauRad / DAY, tauDrag: FORCING_DEFAULTS.tauDrag / DAY, // days; tauDrag Infinity = drag off
    // Diurnal cycle (T13b): the point sun moves WEST across the surface, one lap per `dayLength` hours (the solar day),
    // starting from `subsolarLon` at t = 0. Active only in 'point-sun' mode (zonal-mean is already the day average).
    diurnal: false, dayLength: 24,
  };
  // Subsolar longitude (deg) at t = 0 of the CURRENT moving-sun phase law: = forcing.subsolarLon after reset / rebuild, and
  // re-anchored when the day length changes mid-run so the sun does not jump (lon(t) = sunLon0 - 360 t/dayLength).
  let sunLon0 = forcing.subsolarLon;
  const diurnalActive = () => forcing.enabled && forcing.diurnal && forcing.mode === 'point-sun';
  let onForcingChange = null; // main.js hook: the sim changed a forcing value itself (DeltaH clamp)

  // ── Per-geometry resources (rebuilt by setGeometry) ──────────────────────
  let geometry, nx, ny, swe, params, tracer, renderer, scheme, schemeName;

  // View (T10): geometries with `views` (sphere: map / globe) pick one; the camera and the bilinear flag
  // belong to the sim, so they survive view switches (the renderer is not rebuilt). viewDef is null for
  // geometries without views (flat).
  const camera = createCamera();
  let viewDef = null;
  let smooth = false;
  let terrain = false; // terrain overlay (T17); drawn only if the test case has topography (geometry.terrainInfo)
  function selectView(id) {
    viewDef = geometry.views?.find(v => v.id === id) ?? null;
    smooth = viewDef?.smooth ?? false;
    if (viewDef) renderer.setView(viewDef.id);
  }

  function makeScheme(name) {
    const factory = geometry.schemes[name];
    if (!factory) throw new Error(`scheme '${name}' not available for geometry '${geometry.id}'`);
    // precip / diag / precipRateScale: the tracer's precipitation rate (slider time unit), its diag
    // (diag[3] = mean P) and the rate unit in 1/s, for the latent-heating source (T8d).
    const s = factory(device, {
      bufs: swe.bufs, paramsBuf: params.buf, metricBuf: geometry.metricBuf, nx, ny,
      precip: tracer.precip, diag: tracer.diag, precipRateScale: geometry.tracer?.rateScale ?? 1,
    });
    s.setLambda?.(effLambda()); // schemes with their own uniforms (spectral-swe); flat ones read Params.lambda
    pushForcing(s, true);
    return s;
  }

  // ── Radiative forcing plumbing ───────────────────────────────────────────
  // Largest DeltaH allowed for the current state: 0.6 x the area-mean depth of the IC (geometries without
  // meanDepth, i.e. flat, have no forcing).
  const maxDeltaH = () => (geometry.meanDepth > 0 ? Math.round(DELTAH_MAX_FRAC * geometry.meanDepth * 1000) / 1000 : Infinity); // mm: the f32 area mean is 5000 +- 1e-10
  // Clamp DeltaH to the bound (after depth / test case / geometry changes). Returns true if it changed.
  function clampDeltaH() {
    const m = maxDeltaH();
    if (!(forcing.DeltaH > m)) return false;
    forcing.DeltaH = m;
    return true;
  }
  // Send the settings to scheme s (default: the active one). full: also (re)build and upload Phi_eq'
  // (needed after mode / declination / subsolarLon / DeltaH changes and on a new scheme); otherwise only the
  // switch and the two relaxation rates move. Disabled forcing never allocates anything on the scheme.
  function pushForcing(s = scheme, full = false) {
    if (!s.setForcing) return;
    const days = (d) => (d === Infinity ? Infinity : d * DAY);
    if (!forcing.enabled) { s.setForcing({ enabled: false }); return; }
    const o = { enabled: true, tauRad: days(forcing.tauRad), tauDrag: days(forcing.tauDrag) };
    const moving = diurnalActive();
    o.diurnal = { enabled: moving, dayLength: forcing.dayLength * 3600, lon0: sunLon0 * Math.PI / 180 };
    if (full) {
      const f = forcing;
      // moving sun: the scheme rotates the lonS = 0 spectrum itself
      o.phiEqSpec = (ctx) => buildPhiEqSpec({ ...ctx, mode: f.mode, declination: f.declination * Math.PI / 180,
        subsolarLon: moving ? 0 : f.subsolarLon * Math.PI / 180, DeltaH: f.DeltaH });
    }
    s.setForcing(o);
  }
  const couplingOn = () => forcing.enabled && forcing.couple && moisture && !!geometry.tracer?.coupling;
  function syncCoupling() { tracer.setCoupling({ on: couplingOn(), DeltaH: forcing.DeltaH }); }

  // The tracer computes mean(P) (diag[3]) only for schemes that read it (flat LF/RK4: needsPrecipMean)
  // and only while lambda != 0 (it costs a single-workgroup reduction per step).
  function syncLatent() {
    // The refresh inside setMeanNeeded(true) reads Params (nx, ny): before the first tick they were never
    // uploaded (all zero), which gave diag[3] = NaN and a NaN flat state (lambda set before any step, T12 test).
    stageParams();
    tracer.setMeanNeeded(effLambda() !== 0 && !!scheme.needsPrecipMean);
  }

  // Per-geometry factory options remembered across geometry switches (sphere: { resolution }, T18), so flat -> sphere
  // comes back at the last chosen resolution. Page start: none (sphere default T42).
  const geoOpts = {};

  function build(id, wantedScheme, carry) {
    const factory = geometries[id];
    if (!factory) throw new Error(`unknown geometry '${id}'`);
    geometry = factory(device, { ...(geoOpts[id] ?? {}), ...(carry ? { carry } : {}) });
    ({ nx, ny } = geometry);
    swe      = geometry.createState();
    params   = createParams(device, nx, ny, geometry.dt);
    tracer   = createTracer(device, geometry, swe, params, { k_evap, k_prec, q_sat, fixer: massFixer });
    renderer = createRenderer(device, canvasFormat, geometry, swe, tracer, params);
    selectView(geometry.defaultView ?? geometry.views?.[0].id);
    swe.uploadIC(sigma);
    tracer.reset();
    sunLon0 = forcing.subsolarLon;
    gain = defaultGainFor(mode); // display default per geometry (and display mode)
    schemeName = wantedScheme && geometry.schemes[wantedScheme] ? wantedScheme : geometry.defaultScheme;
    clampDeltaH();
    scheme = makeScheme(schemeName);
    syncLatent();
    syncCoupling();
  }

  // Default display gain for a display mode: geometry.defaultGainFor(mode) if it has one (per mode, and on
  // the sphere per test case), else geometry.defaultGain, else the current gain.
  function defaultGainFor(m) {
    return geometry.defaultGainFor?.(m) ?? geometry.defaultGain ?? gain;
  }

  function teardown() {
    scheme.destroy();
    renderer.destroy?.();
    tracer.destroy();
    swe.destroy();
    params.destroy();
    geometry.destroy();
  }

  const uploadTracerParams = () => tracer.setParams({ k_evap, k_prec, q_sat, fixer: massFixer });

  build(initialGeometry, initialScheme);

  // ── Tick / render ─────────────────────────────────────────────────────────
  function stageParams() {
    params.set({ step, f, H, nu4, A_eq, tau, beta, gain, mode, H2, g_prime, layerMode, palette, lambda: effLambda(),
                 q_sat: q_sat * Math.exp(GAMMA) }); // display scale = q_sat at the equator (render shaders normalise q by it)
    if (geometry.paramOverrides) params.set(geometry.paramOverrides());
    params.upload();
  }

  function tick(encoder, substeps = 1) {
    stageParams();

    // Geometries without a tracer: one scheme call for all substeps.
    if (geometry.supportsTracer === false) {
      scheme.tick(encoder, substeps, step);
      step += substeps;
      return;
    }

    // SWE + tracer one substep at a time, on both geometries. The semi-Lagrangian tracer has no CFL
    // limit, so a single tracer step of dt*substeps per frame would be stable, but per substep was
    // chosen because (1) the tracer then sees the velocity of every step (the sphere scheme only
    // writes grid u, v at the end of a tick), so trajectories do not depend on the speed slider;
    // (2) results are independent of how steps are grouped into frames; (3) the explicit
    // precipitation sink needs k_prec*dt small. Cost on the sphere: one compute pass + output
    // dispatch + tracer dispatch per substep instead of one pass per frame (measured in the T8a
    // report, well under 0.1 ms per step on the dev GPU). Trade-off: more interpolations = more SL
    // smoothing than fewer, longer steps.
    if (!moisture) { // moisture off: SWE only, no tracer encoded
      scheme.tick(encoder, substeps, step);
      step += substeps;
      return;
    }
    for (let s = 0; s < substeps; s++) {
      scheme.tick(encoder, 1, step + s); // step index = the model clock of the moving sun (T13b)
      tracer.tick(encoder, scheme.readBuf);
    }
    step += substeps;
  }

  // Render one frame without stepping (paused redraw): stage + upload the display params first, since
  // tick() normally does that. `step` is not advanced.
  function redraw(encoder, view) {
    stageParams();
    render(encoder, view);
  }

  function render(encoder, view) {
    renderer.draw(encoder, view, scheme.readBuf, viewDef && camera.uniform({ aspect: viewDef.aspect, interp: smooth, terrain: terrain ? (geometry.terrainInfo?.step ?? 0) : 0,
      // sun marker (T13b): while the point-sun forcing is on, a dot at the subsolar point (lon follows the moving sun)
      sun: forcing.enabled && forcing.mode === 'point-sun' ? { lon: currentSunLon(), lat: forcing.declination } : null }), palette);
  }

  function reset() {
    step = 0;
    sunLon0 = forcing.subsolarLon;
    swe.uploadIC(sigma); // may change the mean depth (rest / bump / kelvin cases follow the depth slider)
    if (clampDeltaH()) { pushForcing(scheme, true); syncCoupling(); onForcingChange?.(); }
    else if (diurnalActive()) pushForcing(scheme, false); // sun back to the slider longitude at t = 0
    scheme.setCur(0);
    tracer.reset();
  }

  // Click-to-perturb (T20, sphere): add a Gaussian height bump of `amp` metres (negative = depression) at (lon, lat) degrees to
  // the RUNNING state. Width = the sigma slider (e-folding radius 2 sigma rad, as the 'bump' IC). The spectrum is built on the
  // CPU (area mean removed: Phi'_00 stays 0) and added by the scheme (scheme.addPhiSpec), which also rewrites the grid fields.
  // Returns false (no-op) on geometries / schemes without it. `clickPerturb` is the UI mode flag (cursor, hidden sliders).
  let clickPerturb = false;
  function perturb({ lon, lat, amp }) {
    if (!scheme.addPhiSpec || !Number.isFinite(lon + lat + amp)) return false;
    const { spec } = perturbSpec({ T: scheme.T, nlat: ny, nlon: nx, lon, lat, sigma, amp });
    scheme.addPhiSpec(spec);
    return true;
  }

  // Geometry-specific IC selector (sphere test cases). Changing it resets the state.
  function setTestCase(id) {
    if (!geometry.setTestCase) throw new Error(`geometry '${geometry.id}' has no test cases`);
    geometry.setTestCase(id);
    gain = defaultGainFor(mode); // may depend on the case
    reset();
  }

  // Geometry-declared live parameter (geometry.sliders[id].set), e.g. sphere rotation rate.
  // The scheme is told to re-read any state-buffer data the geometry rewrote.
  function setGeometryParam(id, v) {
    const s = geometry.sliders?.[id];
    if (!s) throw new Error(`geometry '${geometry.id}' has no parameter '${id}'`);
    s.set(v);
    scheme.refreshCoriolis?.();
  }

  // Switch the sphere's renderer (map / globe) without touching the simulation; resets the bilinear flag
  // to the view's default. No-op error for geometries without that view.
  function setView(id) {
    if (!geometry.views?.some(v => v.id === id)) throw new Error(`geometry '${geometry.id}' has no view '${id}'`);
    selectView(id);
  }

  const isMoistureMode = (m) => !!geometry.moistureModes?.includes(m);
  const clampMode = (m) => (!moisture && isMoistureMode(m) ? 0 : m); // geometry's default SWE mode
  function setDisplayMode(v) { mode = clampMode(v); gain = defaultGainFor(mode); }

  function setScheme(name) {
    const prevCur = scheme.readBuf;
    scheme.destroy();
    scheme = makeScheme(name);
    schemeName = name;
    scheme.setCur(prevCur);
    syncLatent();
  }

  // Sun longitude (deg) at the model clock: sunLon0 - 360 t/dayLength (forcing.js sunLon, f64, turns reduced first).
  const currentSunLon = () => (diurnalActive()
    ? (sunLon(step * geometry.dt, { lon0: sunLon0 * Math.PI / 180, dayLength: forcing.dayLength * 3600 }) * 180) / Math.PI
    : forcing.subsolarLon);
  // lon0 such that the sun is at lonNow (deg) at time t (s) for a day of `hours`
  function anchorLon(lonNow, t, hours) {
    const turns = t / (hours * 3600);
    return (((lonNow + 360 * (turns - Math.floor(turns))) % 360) + 360) % 360;
  }

  // Phase law through the slider longitude AT THE CURRENT TIME (t = 0 after reset / rebuild, so the slider = longitude at t = 0).
  const anchorToSlider = () => { sunLon0 = anchorLon(forcing.subsolarLon, step * geometry.dt, forcing.dayLength); };

  // Forcing setters. Spectrum parameters rebuild Phi_eq' (~1 ms) and re-upload it; taus only move 2 rates.
  function setForcingValue(key, v, full) {
    forcing[key] = v;
    if (key === 'subsolarLon') { anchorToSlider(); if (diurnalActive()) full = false; } // moving sun: only the phase moves
    if (key === 'mode') anchorToSlider();
    if (key === 'DeltaH') clampDeltaH();
    pushForcing(scheme, full);
    if (key === 'DeltaH' && couplingOn()) syncCoupling();
    if (key === 'DeltaH' && forcing[key] !== v) onForcingChange?.();
  }

  // Geometry switch = full reset: grid shapes differ, so all state is rebuilt.
  // Physics parameters (sliders) are kept, except the display gain, which takes the new
  // geometry's defaultGain. Falls back to the new geometry's
  // defaultScheme if the current scheme is unsupported. Returns the active scheme.
  function setGeometry(id) {
    if (!geometries[id]) throw new Error(`unknown geometry '${id}'`);
    const wanted = schemeName;
    teardown();
    step = 0;
    lambda = 0; // per-geometry units (model h vs metres): never carry a value across
    build(id, wanted);
    return schemeName;
  }

  // Resolution switch (T18; geometries with `resolutions`, i.e. the sphere): rebuilds the geometry and all
  // per-geometry resources like setGeometry (grid shapes differ, so the run restarts at t = 0), but keeps every user
  // choice: the geometry's own state (test case, per-case depths, omega: geometry.carryState()), and here the display
  // mode and gain, view, bilinear flag, camera, terrain overlay, moisture switch and rates, lambda, sigma, forcing
  // settings (re-applied by makeScheme; Phi_eq' is rebuilt at the new T) and the scheme. No-op for the current id.
  function setResolution(id) {
    const list = geometry.resolutions;
    if (!list) throw new Error(`geometry '${geometry.id}' has no resolutions`);
    const r = list.find(x => x.id === id);
    if (!r) throw new Error(`unknown resolution '${id}' for geometry '${geometry.id}'`);
    if (r.available === false) throw new Error(`resolution ${id} is not available on this device: ${r.reason}`);
    if (id === geometry.resolution) return;
    const gid = geometry.id, wanted = schemeName, carry = geometry.carryState?.();
    const keep = { gain, view: viewDef?.id, smooth };
    teardown();
    step = 0;
    geoOpts[gid] = { ...(geoOpts[gid] ?? {}), resolution: id };
    build(gid, wanted, carry);
    gain = keep.gain;
    if (keep.view) { selectView(keep.view); smooth = keep.smooth; }
  }

  return {
    tick, render, redraw, reset, perturb, setScheme, setGeometry, setResolution, setTestCase, setGeometryParam, setView,
    get resolution()  { return geometry.resolution ?? null; },
    get resolutions() { return geometry.resolutions ?? null; },
    get nx() { return nx; },
    get ny() { return ny; },
    get geometry() { return geometry; },
    get views()    { return geometry.views ?? null; },
    get view()     { return viewDef?.id ?? null; },
    get camera()   { return camera; },
    get usesCamera() { return !!viewDef?.camera; },
    // Canvas width/height for the active view (geometry.aspect for geometries without views, else 1).
    get aspect()   { return viewDef?.aspect ?? geometry.aspect ?? 1; },
    get readBuf()  { return scheme.readBuf; }, // state buffer index the renderer reads (tests)
    get smooth()   { return smooth; },
    setSmooth(v)   { smooth = !!v; },
    get terrain()  { return terrain; },
    setTerrain(v)  { terrain = !!v; },
    get terrainInfo() { return geometry.terrainInfo ?? null; },
    get scheme()   { return schemeName; },
    get testCase() { return geometry.testCase; },
    setF(v)          { f = v; },
    setH(v)          { H = v; },
    setH2(v)         { H2 = v; },
    setGPrime(v)     { g_prime = v; },
    setSigma(v)      { sigma = v; },
    setNu4(v)        { nu4 = v; },
    setAEq(v)        { A_eq = v; },
    setTau(v)        { tau = v; },
    setBeta(v)       { beta = v; },
    setGain(v)       { gain = v; },
    setMode(v)       { mode = clampMode(v); },
    // Colour palette by id or index (PALETTES in src/palettes.js); renderer-only, never touches the simulation state.
    setPalette(v)    { palette = paletteIndex(v); },
    // UI entry point: switches the display mode and applies the geometry's default gain for it
    // (geometry.defaultGainFor(mode)); setMode leaves the gain alone.
    setDisplayMode,
    setLayerMode(v)  { layerMode = v; },
    setKEvap(v)      { k_evap = v; uploadTracerParams(); },
    setMassFixer(v)  { massFixer = !!v; uploadTracerParams(); },
    setKPrec(v)      { k_prec = v; uploadTracerParams(); },
    setQSat(v)       { q_sat  = v; uploadTracerParams(); },
    // Latent heating lambda (T8d): flat via Params (next tick), sphere via the scheme's own uniform.
    setLambda(v)     { lambda = v; scheme.setLambda?.(effLambda()); syncLatent(); },
    // Moisture switch (see `moisture` above). Returns nothing; the caller (main.js) refreshes the UI.
    setMoisture(on) {
      on = !!on;
      if (on === moisture) return;
      moisture = on;
      tracer.reset();           // off: drop stale precip; on: start dry (also the mass-fixer reference, which is recomputed each step)
      scheme.setLambda?.(effLambda());
      syncLatent();
      syncCoupling();
      if (!on && isMoistureMode(mode)) setDisplayMode(0);
    },
    get moisture()   { return moisture; },
    // Controls hidden by the active geometry plus, while moisture is off, its moisture controls.
    get perturbSupported() { return !!scheme.addPhiSpec; },
    get clickPerturb() { return clickPerturb && !!scheme.addPhiSpec; },
    setClickPerturb(on) { clickPerturb = !!on; },
    get hiddenControls() {
      let h = [...(geometry.hiddenControls ?? []), ...(moisture ? [] : geometry.moistureControls ?? [])];
      // click-to-perturb (T20): its checkbox exists on the sphere only; the amplitude slider and the width (sigma, normally
      // bump-only) slider show while the mode is on
      if (!scheme.addPhiSpec) h.push('perturb-check', 'perturb-slider');
      else if (!clickPerturb) h.push('perturb-slider');
      else h = h.filter((id) => id !== 'sigma-slider');
      const fc = geometry.forcingControls; // sphere: sub-controls only while forcing is on, sun longitude only for point-sun, coupling only with moisture
      if (fc) {
        if (!forcing.enabled) h.push(...fc.sub);
        else {
          if (forcing.mode !== 'point-sun') h.push(fc.sunLon, fc.diurnal);
          if (!diurnalActive()) h.push(fc.dayLength);
          if (!moisture) h.push(fc.couple);
        }
      }
      return h;
    },
    // Radiative forcing (T13c). Getters return the current settings (days / degrees / metres); setters apply
    // them to the scheme at once (no reset). setForcingEnabled(true) on a geometry without forcing is a no-op
    // on the scheme (the settings are kept for the sphere). maxDeltaH = 0.6 x mean depth (Infinity on flat).
    get forcing() { return { ...forcing }; },
    get forcingEnabled() { return forcing.enabled; },
    get forcingSupported() { return !!scheme.setForcing; },
    get maxDeltaH() { return maxDeltaH(); },
    set onForcingChange(fn) { onForcingChange = fn; },
    setForcingEnabled(on) {
      on = !!on;
      if (on === forcing.enabled) return;
      forcing.enabled = on;
      anchorToSlider();
      clampDeltaH();
      pushForcing(scheme, true);
      syncCoupling();
    },
    setForcingMode(m) { if (m !== 'zonal-mean' && m !== 'point-sun') throw new Error(`unknown forcing mode '${m}'`); setForcingValue('mode', m, true); },
    setDeclination(deg) { setForcingValue('declination', deg, true); },
    setSubsolarLon(deg) { setForcingValue('subsolarLon', deg, true); },
    setDeltaH(m) { setForcingValue('DeltaH', Math.max(0, m), true); },
    setTauRad(days) { setForcingValue('tauRad', days, false); },
    setTauDrag(days) { setForcingValue('tauDrag', days, false); }, // Infinity = drag off
    // Diurnal cycle (T13b). setDiurnal switches the moving point sun (kept while the mode is zonal-mean, where it has no
    // effect); setDayLength (hours, > 0) re-anchors the sun at its current longitude so it does not jump.
    setDiurnal(on) {
      on = !!on;
      if (on === forcing.diurnal) return;
      forcing.diurnal = on;
      anchorToSlider();
      pushForcing(scheme, true);
    },
    setDayLength(hours) {
      if (!(hours > 0)) throw new Error('day length must be > 0 hours');
      if (diurnalActive()) sunLon0 = anchorLon(currentSunLon(), step * geometry.dt, hours);
      forcing.dayLength = hours;
      pushForcing(scheme, false);
    },
    // Subsolar longitude now (deg east, [0, 360)): the moving sun's current position, else the slider value.
    get subsolarLonNow() { return currentSunLon(); },
    get diurnalActive() { return diurnalActive(); },
    setCoupleMoisture(on) { forcing.couple = !!on; syncCoupling(); },
    get coupleMoisture() { return forcing.couple; },
    get couplingActive() { return couplingOn(); },
    isModeAvailable(m) { return moisture || !isMoistureMode(m); },
    get step()       { return step; },
    get simTime()    { return step * geometry.dt; },
    get f()          { return f; },
    get H()          { return H; },
    get H2()         { return H2; },
    get g_prime()    { return g_prime; },
    get sigma()      { return sigma; },
    get nu4()        { return nu4; },
    get A_eq()       { return A_eq; },
    get tau()        { return tau; },
    get beta()       { return beta; },
    get gain()       { return gain; },
    get mode()       { return mode; },
    get palette()    { return PALETTE_IDS[palette]; },
    get layerMode()  { return layerMode; },
    get k_evap()     { return k_evap; },
    get tracer()     { return tracer; },
    get k_prec()     { return k_prec; },
    get q_sat()      { return q_sat; },
    get lambda()     { return lambda; },
  };
}
